use super::*;
use features::{Context, N, V};
use polyfish::ai::mapper::DecomposedMapper;
use std::io::Write;
use std::time::Instant;

mod adaptive;
mod arena;
mod catalog;
mod downstream;
mod exact;
mod features;
mod generator;
mod mcts;
mod native;
mod panel;
mod refresh;
mod school;
mod vocabulary;
pub(super) use panel::Bridge;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Deserialize)]
pub(super) struct Pruning {
    beam: usize,
    children: usize,
    through: usize,
    prior: f32,
    reorder: f32,
    #[serde(default)]
    after_goals: bool,
    margin: f32,
}

impl Pruning {
    fn valid(self) -> bool {
        (12..=24).contains(&self.beam)
            && (2..=8).contains(&self.children)
            && (2..=10).contains(&self.through)
            && (-1.0..=1.0).contains(&self.prior)
            && (0.0..=10.0).contains(&self.reorder)
            && (0.0..=5.0).contains(&self.margin)
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    pub pruning: Option<Pruning>,
    #[serde(default)]
    pub reveal_budget: usize,
    #[serde(default)]
    pub unique_exploration: bool,
    #[serde(default)]
    pub fog_audit: bool,
    pub kind: String,
    pub directory: PathBuf,
    #[serde(default)]
    pub depth: usize,
    #[serde(default)]
    pub width: usize,
    #[serde(default)]
    pub blind: bool,
    pub margin: Option<f32>,
    pub panel: Option<PathBuf>,
    pub follow: Option<PathBuf>,
    #[serde(default)]
    pub rerank: bool,
    #[serde(default)]
    pub binary: bool,
    #[serde(default)]
    pub overlap: bool,
    #[serde(default)]
    pub reference: bool,
    #[serde(default)]
    pub vacancies: bool,
    #[serde(default)]
    pub combat_vacancies: bool,
    #[serde(default)]
    pub refresh: usize,
    #[serde(default)]
    pub diverse: usize,
    #[serde(default)]
    pub open_margin: bool,
    #[serde(default)]
    pub envelope: bool,
    #[serde(default)]
    pub transitions: bool,
    #[serde(default)]
    pub reach: bool,
    pub teach: Option<PathBuf>,
    pub generator: Option<PathBuf>,
    #[serde(default)]
    pub burst: usize,
    adaptive: Option<adaptive::Mode>,
    pub energy_margin: Option<f64>,
    #[serde(default)]
    pub training_rows: bool,
    #[serde(default)]
    pub downstream: bool,
    #[serde(default)]
    pub goal_forks: usize,
    #[serde(default)]
    pub select_goals: bool,
    #[serde(default)]
    pub audit: bool,
    #[serde(default)]
    pub might: bool,
    #[serde(default)]
    pub full_strategist: bool,
    #[serde(default)]
    pub simulations: usize,
}

impl Config {
    fn check_seeds(&self, entries: &[SeedEntry]) -> Result<(), String> {
        if self.kind == "collect"
            || self.teach.is_some()
            || self.training_rows
            || self.goal_forks > 0
        {
            crate::seeding::check_training_seeds(entries)?;
        }
        Ok(())
    }
}

fn sample(mut board: Board, path: &Path) -> Result<Value, String> {
    let name = path.join(format!("{}.bin", board.seed));
    let mut file = std::io::BufWriter::new(fs::File::create_new(name).map_err(|e| e.to_string())?);
    let mut write = |x: &[f32]| -> Result<(), String> {
        for f in x {
            file.write_all(&f.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    let mut kinds = [0usize; 12];
    while !is_game_over(&board.game.state) {
        board.prepare()?;
        let seat = board.game.current_player_id();
        let view = observation(&board.game, seat);
        let choice = board.expert(&view)?;
        let ctx = Context::new(&view, board.portfolio.as_ref().unwrap(), false);
        let legal = &board.decision.as_ref().unwrap().legal;
        let k = move_code(legal[choice].as_ref(), 11)[0];
        kinds[k] += 1;
        write(&[
            legal.len() as f32,
            choice as f32,
            seat as f32,
            board.game.turn() as f32,
        ])?;
        write(&ctx.raw)?;
        for mv in legal {
            let code = move_code(mv.as_ref(), 11);
            write(&[code[3] as f32])?;
            write(&ctx.row(mv.as_ref(), true))?;
        }
        let start = ctx.raw;
        board.step(choice)?;
        let next = if k == 10 {
            start
        } else {
            features::state(&observation(&board.game, seat), seat)
        };
        write(&next)?;
    }
    let result = result_of(&board.game, 1).0;
    write(&[0., result])?;
    drop(write);
    file.flush().map_err(|e| e.to_string())?;
    Ok(json!({"seed":board.seed,"result":result,"actions":kinds}))
}

pub(super) fn run(
    args: &Args,
    entries: &[SeedEntry],
    pool: &rayon::ThreadPool,
    config: Config,
    bridge: Bridge,
) -> Result<Value, String> {
    let start = Instant::now();
    config.check_seeds(entries)?;
    if config.select_goals
        && (config.kind != "bound"
            || !config.full_strategist
            || !config.audit
            || config.unique_exploration
            || config.goal_forks != 0
            || config.burst != 1)
    {
        return Err("live goal selection requires a separate audited Full Strategist game".into());
    }
    if config.goal_forks > 0
        && (config.goal_forks > 4
            || config.kind != "bound"
            || !config.full_strategist
            || !config.audit
            || config.unique_exploration)
    {
        return Err(
            "goal forks require the audited Full Strategist mirror and at most four alternatives"
                .into(),
        );
    }
    if config.training_rows && (config.follow.is_none() || config.kind != "metal") {
        return Err("training requires a recorded Metal panel".into());
    }
    if config.downstream && (!config.training_rows || !config.full_strategist || config.burst != 1)
    {
        return Err(
            "downstream requires single-action training replay against Full Strategist".into(),
        );
    }
    adaptive::validate(&config)?;
    if config.reveal_budget > 0
        && (config.reveal_budget > 4
            || config.reveal_budget >= config.width
            || config.kind != "metal"
            || config.refresh != 0
            || config.blind
            || config.depth < 2
            || config.adaptive.is_some()
            || config.follow.is_some()
            || config.panel.is_some())
    {
        return Err("unsupported reveal reserve configuration".into());
    }
    if (config.unique_exploration || config.fog_audit)
        && (config.kind == "collect" || config.follow.is_some())
    {
        return Err("exploration options require live games".into());
    }
    let game = |entry, seat| {
        let mut b = Board::new(
            entry,
            args.max_turns,
            seat,
            MapSize::Tiny,
            if config.might {
                ModeType::Might
            } else {
                ModeType::Domination
            },
            config.full_strategist,
        );
        b.exploration.deconflict = config.unique_exploration;
        b.exploration.measure = config.fog_audit;
        if config.full_strategist {
            b.play_metrics = true;
            b.events.track_play_style();
        }
        b
    };
    if config.kind == "collect" {
        fs::create_dir_all(&config.directory).map_err(|e| e.to_string())?;
        let records = pool.install(|| {
            entries
                .par_iter()
                .map(|&entry| sample(game(entry, None), &config.directory))
                .collect::<Result<Vec<_>, _>>()
        })?;
        return Ok(json!({"games":records,"elapsed":start.elapsed().as_secs_f64()}));
    }
    if !matches!(
        config.kind.as_str(),
        "bound" | "policy" | "metal" | "exact" | "mcts"
    ) || (config.kind == "mcts" && (!(1..=4096).contains(&config.simulations) || config.blind))
        || (config.kind != "mcts" && config.simulations != 0)
        || !(1..=12).contains(&config.width)
        || !(1..=10).contains(&config.depth)
        || !(1..=10).contains(&config.burst)
        || (config.overlap && (!config.rerank || !config.binary))
        || (config.follow.is_some() && (config.panel.is_none() || !config.audit))
        || config.pruning.is_some_and(|s| {
            !s.valid()
                || config.generator.is_none()
                || config.refresh != 0
                || config.diverse != 0
                || config.open_margin
                || config.width != 12
        })
        || (config.reach && !config.transitions)
        || (config.transitions && !config.envelope)
        || (config.envelope && (config.kind != "metal" || config.blind))
        || (config.generator.is_some() && (!config.envelope || config.teach.is_some()))
        || (config.teach.is_some()
            && (!config.envelope
                || config.refresh == 0
                || config.panel.is_some()
                || config.rerank
                || config.reference))
        || config.refresh >= config.depth
        || config.diverse > config.depth
        || ((config.refresh > 0 || config.diverse > 0 || config.open_margin)
            && config.kind != "metal")
    {
        return Err("unsupported executor or invalid search limits".into());
    }
    let mut boards = Vec::new();
    for &entry in entries {
        for seat in [1, 2] {
            let mut board = game(entry, Some(seat));
            board.turn_details = Some(vec![]);
            board.advance_opponent()?;
            boards.push(board);
        }
    }
    arena::play(boards, pool, &config, bridge)
}
