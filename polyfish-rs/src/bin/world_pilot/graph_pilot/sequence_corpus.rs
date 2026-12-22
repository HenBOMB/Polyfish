use super::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::time::Instant;

#[path = "strategist_chunks.rs"]
mod strategist_chunks;
pub(super) use strategist_chunks::{ActionCorrection, ActorShard, ChunkTurn};

const SCHEMA: &str = "polyfish-action-sequences-v2";
const DEPTH: usize = 5;
// These are DecomposedMapper action codes, whose order differs from MoveType.
const ATTACK: usize = 1;
const STEP: usize = 2;
const CAPTURE: usize = 3;
const END_TURN: usize = 10;
type Code = [usize; 4];
type DraftsByPly = BTreeMap<usize, Vec<Vec<Code>>>;
type DraftsByBranch = BTreeMap<usize, DraftsByPly>;
type DraftsByTurn = BTreeMap<(i32, i32), DraftsByBranch>;

#[derive(Deserialize)]
struct DraftInput {
    turn: i32,
    seat: i32,
    branch: usize,
    ply: usize,
    moves: Vec<Code>,
}

fn read_drafts(path: &Path) -> Result<DraftsByTurn, String> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut drafts = DraftsByTurn::new();
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let location = || format!("{}:{}", path.display(), index + 1);
        let line = line.map_err(|e| format!("{}: {e}", location()))?;
        let draft: DraftInput =
            serde_json::from_str(&line).map_err(|e| format!("{}: {e}", location()))?;
        if !(1..=DEPTH).contains(&draft.moves.len())
            || !draft.moves[1..].iter().all(|&code| tactical(code))
            || draft.moves[..draft.moves.len() - 1]
                .iter()
                .any(|code| code[0] == END_TURN)
        {
            return Err(format!("{}: invalid model draft moves", location()));
        }
        drafts
            .entry((draft.turn, draft.seat))
            .or_default()
            .entry(draft.branch)
            .or_default()
            .entry(draft.ply)
            .or_default()
            .push(draft.moves);
    }
    Ok(drafts)
}

pub(super) fn tactical([family, source, target, option]: Code) -> bool {
    if option != 192 {
        return false;
    }
    if family == END_TURN {
        return source == 121 && target == 121;
    }
    if family == CAPTURE {
        return source < 121 && target == 121;
    }
    if source >= 121 || target >= 121 || source == target {
        return false;
    }
    let distance = (source / 11)
        .abs_diff(target / 11)
        .max((source % 11).abs_diff(target % 11));
    match family {
        ATTACK => distance <= 3,
        STEP => distance <= 2,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    Strategist,
    Directed,
    Random,
    Perturbed,
    ModelRepair,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Strategist => "strategist",
            Self::Directed => "directed",
            Self::Random => "random",
            Self::Perturbed => "perturbed",
            Self::ModelRepair => "model_repair",
        }
    }
}

#[derive(Serialize)]
struct PathRecord {
    source: Source,
    moves: Vec<Code>,
    states: Vec<usize>,
    stop: &'static str,
}

#[derive(Serialize)]
struct DraftRecord<'a> {
    moves: &'a [Code],
    states: Vec<usize>,
    first_invalid: Option<usize>,
    end_progress: i32,
    valid: bool,
    repair: usize,
}

struct Board {
    game: Game,
    moves: Vec<Box<dyn Move>>,
    codes: Vec<Code>,
    children: BTreeMap<Code, usize>,
}

impl Board {
    fn new(game: Game, seat: i32, ply: Option<usize>) -> Self {
        let view = polyfish::research::observation(&game, seat);
        let mut moves = if is_game_over(&game.state) || game.current_player_id() != seat {
            Vec::new()
        } else {
            legal_in_view(&game, &view)
        };
        if ply.is_some_and(|ply| ply + 1 >= MAX_PLIES) {
            moves.retain(|mv| mv.move_type() == MoveType::EndTurn);
        }
        let codes = moves.iter().map(|mv| move_code(mv.as_ref(), 11)).collect();
        Self {
            game,
            moves,
            codes,
            children: BTreeMap::new(),
        }
    }
}

fn follow(
    tree: &mut Vec<Board>,
    parent: usize,
    index: usize,
    seat: i32,
    ply: Option<usize>,
) -> Result<usize, String> {
    let board = &tree[parent];
    let code = board.codes[index];
    if let Some(&child) = board.children.get(&code) {
        return Ok(child);
    }
    let mut next = board.game.clone();
    drop(commit(&mut next, board.moves[index].as_ref())?);
    let child = tree.len();
    tree[parent].children.insert(code, child);
    tree.push(Board::new(next, seat, ply));
    Ok(child)
}

fn stop_after(code: Code, game: &Game, seat: i32) -> Option<&'static str> {
    if code[0] == END_TURN {
        Some("end_turn")
    } else if is_game_over(&game.state) {
        Some("terminal")
    } else if game.current_player_id() != seat {
        Some("turn_changed")
    } else {
        None
    }
}

fn archived_index(board: &Board, command: &Action) -> Option<usize> {
    board
        .moves
        .iter()
        .position(|mv| Action::from_move(mv.as_ref()).is_ok_and(|action| &action == command))
}

fn directed_index(board: &Board, goal: &Goal, eligible: &[usize], depth: usize) -> Option<usize> {
    let view = polyfish::research::observation(&board.game, board.game.current_player_id());
    let candidates: Vec<_> = eligible
        .iter()
        .map(|&i| dyn_clone::clone_box(board.moves[i].as_ref()))
        .collect();
    fork_panel::directed_index(&view, goal, &candidates, depth).map(|i| eligible[i])
}

fn choose(
    board: &Board,
    goal: &Goal,
    expert: Option<usize>,
    source: Source,
    depth: usize,
    perturb_at: usize,
    rng: &mut StdRng,
) -> Option<usize> {
    let allowed = |i: usize| depth == 0 || tactical(board.codes[i]);
    if source == Source::Strategist {
        return expert.filter(|&i| allowed(i));
    }
    if source == Source::Perturbed
        && depth != perturb_at
        && let Some(i) = expert.filter(|&i| allowed(i))
    {
        return Some(i);
    }
    let eligible: Vec<_> = (0..board.moves.len())
        .filter(|&i| {
            allowed(i) && !(source == Source::Perturbed && depth == perturb_at && expert == Some(i))
        })
        .collect();
    if eligible.is_empty() {
        return None;
    }
    if source == Source::Directed && depth > 0 {
        return directed_index(board, goal, &eligible, depth);
    }
    Some(eligible[rng.random_range(0..eligible.len())])
}

fn rollout(
    tree: &mut Vec<Board>,
    teacher: &[Action],
    goal: &Goal,
    seat: i32,
    source: Source,
    rng: &mut StdRng,
) -> Result<PathRecord, String> {
    let mut path = PathRecord {
        source,
        moves: Vec::new(),
        states: vec![0],
        stop: "depth",
    };
    let mut parent = 0;
    let perturb_at = if source == Source::Perturbed {
        rng.random_range(0..=1)
    } else {
        0
    };
    for depth in 0..DEPTH {
        let board = &tree[parent];
        let expert = teacher
            .get(depth)
            .and_then(|action| archived_index(board, action));
        let Some(index) = choose(board, goal, expert, source, depth, perturb_at, rng) else {
            path.stop = "no_supported_action";
            break;
        };
        let code = board.codes[index];
        let child = follow(tree, parent, index, seat, None)?;
        path.moves.push(code);
        path.states.push(child);
        if let Some(stop) = stop_after(code, &tree[child].game, seat) {
            path.stop = stop;
            break;
        }
        parent = child;
    }
    Ok(path)
}

fn replay_draft(
    tree: &mut Vec<Board>,
    draft: &[Code],
    seat: i32,
    ply: usize,
) -> Result<(PathRecord, Option<usize>), String> {
    let mut path = PathRecord {
        source: Source::ModelRepair,
        moves: Vec::new(),
        states: vec![0],
        stop: "completed_plan",
    };
    for (depth, &code) in draft.iter().enumerate() {
        let parent = *path.states.last().unwrap();
        if path.stop != "completed_plan" {
            return Ok((path, Some(depth)));
        }
        let Some(index) = tree[parent].codes.iter().position(|&legal| legal == code) else {
            if depth == 0 {
                return Err(format!(
                    "draft root {code:?} is absent from the exact legal list"
                ));
            }
            return Ok((path, Some(depth)));
        };
        let child = follow(tree, parent, index, seat, Some(ply + depth + 1))?;
        path.moves.push(code);
        path.states.push(child);
        if let Some(stop) = stop_after(code, &tree[child].game, seat) {
            path.stop = stop;
        }
    }
    Ok((path, None))
}

fn repair_suffix(
    tree: &mut Vec<Board>,
    path: &mut PathRecord,
    goal: &Goal,
    seat: i32,
    ply: usize,
) -> Result<(), String> {
    if path.stop != "completed_plan" {
        return Ok(());
    }
    path.stop = "depth";
    for depth in path.moves.len()..DEPTH {
        let parent = *path.states.last().unwrap();
        let board = &tree[parent];
        let eligible: Vec<_> = board
            .codes
            .iter()
            .enumerate()
            .filter_map(|(i, &code)| tactical(code).then_some(i))
            .collect();
        let Some(index) = directed_index(board, goal, &eligible, depth) else {
            path.stop = "no_supported_action";
            break;
        };
        let code = board.codes[index];
        let child = follow(tree, parent, index, seat, Some(ply + depth + 1))?;
        path.moves.push(code);
        path.states.push(child);
        if let Some(stop) = stop_after(code, &tree[child].game, seat) {
            path.stop = stop;
            break;
        }
    }
    Ok(())
}

fn draft_paths<'a>(
    tree: &mut Vec<Board>,
    inputs: &'a [Vec<Code>],
    goal: &Goal,
    seat: i32,
    ply: usize,
) -> Result<(Vec<PathRecord>, Vec<DraftRecord<'a>>), String> {
    let mut paths = Vec::new();
    let mut drafts = Vec::with_capacity(inputs.len());
    let mut indices = BTreeMap::new();
    for draft in inputs {
        let (mut path, first_invalid) = replay_draft(tree, draft, seat, ply)?;
        let states = path.states.clone();
        let end_progress =
            actor_search_probe::progress(&tree[*states.last().unwrap()].game, seat, goal);
        if first_invalid.is_some() {
            repair_suffix(tree, &mut path, goal, seat, ply)?;
        }
        let next_index = paths.len();
        let repair = *indices.entry(path.moves.clone()).or_insert(next_index);
        if repair == next_index {
            paths.push(path);
        }
        drafts.push(DraftRecord {
            moves: draft,
            states,
            first_invalid,
            end_progress,
            valid: first_invalid.is_none(),
            repair,
        });
    }
    Ok((paths, drafts))
}

#[derive(Serialize)]
struct Delta<'a> {
    observation: Vec<(usize, f32)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nodes: Option<&'a [[f32; 15]]>,
    village: Vec<(usize, f32)>,
    strategic: [f32; 4],
}

fn differences(before: &[f32], after: &[f32]) -> Vec<(usize, f32)> {
    before
        .iter()
        .zip(after)
        .enumerate()
        .filter_map(|(i, (a, b))| (a != b).then_some((i, *b)))
        .collect()
}

#[derive(Serialize)]
struct SavedNode<'a> {
    legal: &'a [Code],
    progress: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta: Option<Delta<'a>>,
}

fn saved_nodes<'a>(
    tree: &'a [Board],
    frames: &'a [Frame],
    seat: i32,
    goal: &Goal,
) -> Vec<SavedNode<'a>> {
    let before = &frames[0];
    tree.iter()
        .zip(frames)
        .enumerate()
        .map(|(index, (board, frame))| {
            saved_node(
                &board.codes,
                actor_search_probe::progress(&board.game, seat, goal),
                frame,
                (index != 0).then_some(before),
            )
        })
        .collect()
}

fn saved_node<'a>(
    legal: &'a [Code],
    progress: i32,
    frame: &'a Frame,
    before: Option<&Frame>,
) -> SavedNode<'a> {
    SavedNode {
        legal,
        progress,
        delta: before.map(|before| Delta {
            observation: differences(&before.observation, &frame.observation),
            nodes: (before.nodes != frame.nodes).then_some(frame.nodes.as_slice()),
            village: differences(&before.village, &frame.village),
            strategic: frame.strategic,
        }),
    }
}

fn sample_paths(
    tree: &mut Vec<Board>,
    teacher: &[Action],
    goal: &Goal,
    seat: i32,
    budget: usize,
    rng: &mut StdRng,
) -> Result<Vec<PathRecord>, String> {
    let mut seen = BTreeSet::new();
    let mut paths = Vec::new();
    let mut misses = 0;
    for attempt in 0..(budget * 5) {
        let source = if attempt == 0 {
            Source::Strategist
        } else {
            [Source::Directed, Source::Perturbed, Source::Random][(attempt - 1) % 3]
        };
        let path = rollout(tree, teacher, goal, seat, source, rng)?;
        if !path.moves.is_empty() && seen.insert(path.moves.clone()) {
            paths.push(path);
            misses = 0;
        } else {
            misses += 1;
        }
        if paths.len() == budget || misses >= 16 {
            break;
        }
    }
    Ok(paths)
}

fn save_decision(
    game: &Game,
    row: &move_forks::SavedTurn,
    ply: usize,
    goal: &Goal,
    draft_inputs: Option<&[Vec<Code>]>,
    budget: usize,
    rng: &mut StdRng,
    encoder: &mut Encoder,
    sink: &TrajectorySink,
    totals: &mut BTreeMap<&'static str, usize>,
) -> Result<(), String> {
    let mut tree = vec![Board::new(
        game.clone(),
        row.seat,
        draft_inputs.map(|_| ply),
    )];
    let (paths, drafts) = if let Some(inputs) = draft_inputs {
        let (paths, drafts) = draft_paths(&mut tree, inputs, goal, row.seat, ply)?;
        (paths, Some(drafts))
    } else {
        let paths = sample_paths(&mut tree, &row.commands[ply..], goal, row.seat, budget, rng)?;
        (paths, None)
    };
    if paths.is_empty() {
        return Err("sequence decision has no verified action".into());
    }
    for path in &paths {
        *totals.entry(path.source.name()).or_default() += 1;
    }
    let frames = tree
        .iter()
        .map(|board| encoder.frame(&board.game, row.seat, false))
        .collect::<Result<Vec<_>, String>>()?;
    let before = &frames[0];
    let states = saved_nodes(&tree, &frames, row.seat, goal);
    let mut saved = json!({
        "schema": SCHEMA, "type": "decision", "seed": row.seed,
        "turn": row.root, "seat": row.seat, "branch": row.chosen, "ply": ply,
        "goal": goal, "before": before, "states": states, "paths": paths,
    });
    if let Some(drafts) = drafts {
        saved["drafts"] = json!(drafts);
    }
    sink.write(&saved)
}

fn collect_seed(
    args: &Args,
    entry: SeedEntry,
    input: &Path,
    sink: &TrajectorySink,
) -> Result<(usize, BTreeMap<&'static str, usize>), String> {
    let mut draft_turns = args
        .sequence_draft_input
        .as_ref()
        .map(|dir| read_drafts(&dir.join(format!("{}.jsonl", entry.seed))))
        .transpose()?;
    let groups =
        move_forks::read_panel(&input.join(format!("{}.jsonl.gz", entry.seed)), entry.seed)?;
    let policy = move_forks::prefix_policy(&groups)?;
    let mut game = seed_game(entry, args.max_turns);
    let mut events = TerminalEvents::default();
    let mut bots = std::array::from_fn(|_| Strategist::new());
    let mut rng = StdRng::seed_from_u64(entry.seed as u64);
    let mut encoder = Encoder::new(false);
    let mut totals = BTreeMap::new();
    let mut decisions = 0;
    for ((turn, seat), rows) in groups {
        let mut draft_branches = if let Some(turns) = &mut draft_turns {
            if let Some(branches) = turns.remove(&(turn, seat)) {
                Some(branches)
            } else {
                continue;
            }
        } else {
            None
        };
        while (game.turn(), game.current_player_id()) != (turn, seat) && !is_game_over(&game.state)
        {
            fork_panel::fixed_turn(&mut game, &mut events, policy, &mut bots)?;
        }
        if is_game_over(&game.state) {
            return Err(format!(
                "seed {} ended before saved turn {turn} seat {seat}",
                entry.seed
            ));
        }
        for row in rows {
            let draft_plies = if let Some(branches) = &mut draft_branches {
                if let Some(plies) = branches.remove(&row.chosen) {
                    Some(plies)
                } else {
                    continue;
                }
            } else {
                None
            };
            let limit = match draft_plies
                .as_ref()
                .and_then(|plies| plies.last_key_value())
            {
                Some((&last, _)) if last < row.commands.len() => last + 1,
                Some((&last, _)) => {
                    return Err(format!(
                        "seed {} turn {turn} seat {seat} branch {} has no archived ply {last}",
                        entry.seed, row.chosen
                    ));
                }
                None => row.commands.len(),
            };
            let goal = row
                .catalog
                .get(row.chosen)
                .ok_or("saved goal index is invalid")?;
            let mut branch = game.clone();
            for (ply, command) in row.commands.iter().take(limit).enumerate() {
                let drafts = draft_plies.as_ref().and_then(|plies| plies.get(&ply));
                if draft_plies.is_none() || drafts.is_some() {
                    if encoder.frame(&branch, seat, false)? != row.turn.states[ply] {
                        return Err(format!(
                            "seed {} turn {turn} seat {seat} goal {} ply {ply} differs from archive",
                            entry.seed, row.chosen
                        ));
                    }
                    save_decision(
                        &branch,
                        &row,
                        ply,
                        goal,
                        drafts.map(Vec::as_slice),
                        args.sequence_paths_per_decision,
                        &mut rng,
                        &mut encoder,
                        sink,
                        &mut totals,
                    )
                    .map_err(|e| {
                        format!(
                            "seed {} turn {turn} seat {seat} branch {} ply {ply}: {e}",
                            entry.seed, row.chosen
                        )
                    })?;
                    decisions += 1;
                }
                if draft_plies.is_none() || ply + 1 < limit {
                    drop(branch.play(command).map_err(|e| e.to_string())?);
                }
            }
        }
        if let Some((branch, _)) = draft_branches
            .as_ref()
            .and_then(|branches| branches.first_key_value())
        {
            return Err(format!(
                "seed {} turn {turn} seat {seat} has no archived branch {branch}",
                entry.seed
            ));
        }
    }
    if let Some((&(turn, seat), _)) = draft_turns
        .as_ref()
        .and_then(|turns| turns.first_key_value())
    {
        return Err(format!(
            "seed {} has no archived turn {turn} seat {seat}",
            entry.seed
        ));
    }
    sink.write(&json!({"schema": SCHEMA, "type": "counts", "seed": entry.seed, "decisions": decisions, "sources": totals}))?;
    Ok((decisions, totals))
}

pub(in crate::graph_pilot) fn run(args: &Args) -> Result<(), String> {
    if let Some(split) = &args.strategist_chunks {
        return strategist_chunks::run(args, split);
    }
    let output = graph_output(args)?;
    let input = args
        .replay_input
        .as_deref()
        .ok_or("sequence corpus requires --replay-input")?;
    let entries = seeds(args)?;
    let started = Instant::now();
    pool(args)?.install(|| entries.par_iter().try_for_each(|&entry| {
        if output.join(format!("{}.jsonl.gz", entry.seed)).exists() {
            return Ok(());
        }
        let mut result = None;
        file_game(output, entry.seed, |sink| {
            result = Some(collect_seed(args, entry, input, sink)?);
            Ok(())
        })?;
        if let Some((decisions, sources)) = result {
            println!("{}", json!({"seed": entry.seed, "decisions": decisions, "sources": sources, "elapsed_seconds": started.elapsed().as_secs_f64()}));
        }
        Ok::<(), String>(())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tactical_followups_match_the_exported_vocabulary() {
        let mut counts = BTreeMap::new();
        for kind in [ATTACK, STEP, CAPTURE, END_TURN] {
            for source in 0..=121 {
                for dest in 0..=121 {
                    if tactical([kind, source, dest, 192]) {
                        *counts.entry(kind).or_insert(0) += 1;
                    }
                }
            }
        }
        assert_eq!(counts.values().sum::<usize>(), 6506);
        assert!(tactical([ATTACK, 79, 46, 192]));
        assert!(!tactical([STEP, 79, 46, 192]));
        assert_eq!(counts[&CAPTURE], 121);
        assert_eq!(counts[&END_TURN], 1);
    }

    #[test]
    fn draft_repair_preserves_verified_prefix_and_obeys_the_pass_guard() {
        let game = seed_game(
            SeedEntry {
                seed: 900001,
                tribes: None,
            },
            30,
        );
        let seat = game.current_player_id();
        let ply = MAX_PLIES - 2;
        let board = Board::new(game, seat, Some(ply));
        let step = *board
            .codes
            .iter()
            .find(|&&code| code[0] == STEP && tactical(code))
            .unwrap();
        let end = *board.codes.iter().find(|code| code[0] == END_TURN).unwrap();
        let goal = Goal {
            kind: 0,
            tile: step[2] as i32,
            reserve: 0,
        };
        let mut tree = vec![board];
        let inputs = [vec![step, step], vec![step, end]];
        let (paths, drafts) = draft_paths(&mut tree, &inputs, &goal, seat, ply).unwrap();

        assert!(!drafts[0].valid);
        assert_eq!(drafts[0].first_invalid, Some(1));
        assert_eq!(drafts[0].end_progress, 0);
        assert_eq!(drafts[0].moves, [step, step]);
        assert!(drafts[1].valid);
        assert_eq!(drafts[1].first_invalid, None);
        assert_eq!(drafts[0].repair, drafts[1].repair);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].source, Source::ModelRepair);
        assert_eq!(paths[0].moves, [step, end]);
        assert_eq!(paths[0].stop, "end_turn");
        assert!(paths[0].states.starts_with(&drafts[0].states));
        assert_eq!(tree[paths[0].states[1]].codes, [end]);
        assert!(tree[paths[0].states[2]].codes.is_empty());
    }
}
