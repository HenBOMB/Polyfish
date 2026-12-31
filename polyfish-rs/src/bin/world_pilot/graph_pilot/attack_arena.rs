//! Matched full games with short, observation-only attack plans.
use super::*;
use polyfish::{TurnRotation, functions::get_unit_max_health, research::observation};
use std::io::{BufRead, Write};

type Code = [usize; 4];
type Pick = [usize; 2];
const WIDTH: usize = 12;
const DEPTH: usize = 5;

struct Match {
    seed: i64,
    game: Game,
    pov: i32,
    bots: [Strategist; 2],
    events: TerminalEvents,
    ply: usize,
    history: Vec<(i32, i32, Code)>,
    searches: Vec<Value>,
    options: Vec<Box<dyn Move>>,
    plans: Vec<Vec<usize>>,
}

fn plans(codes: &[Code]) -> Vec<Vec<usize>> {
    let n = codes.len();
    let mut plans = Vec::new();
    for variant in 0..4 {
        for first in 0..n {
            let mut order: Vec<_> = (1..n).map(|k| (first + k) % n).collect();
            if variant % 2 == 1 {
                order.reverse();
            }
            if variant >= 2 {
                order.sort_by_key(|&i| codes[i][2] == codes[first][2]);
            }
            let mut path = vec![first];
            for i in order {
                if !path.iter().any(|&j| codes[i][1] == codes[j][1]) {
                    path.push(i);
                }
                if path.len() == DEPTH {
                    break;
                }
            }
            if !plans.contains(&path) {
                plans.push(path);
            }
            if plans.len() == WIDTH {
                return plans;
            }
        }
    }
    plans
}

fn material(game: &Game, pov: i32, code: Code) -> i32 {
    game.state
        .tribes
        .values()
        .flat_map(|t| &t.units)
        .filter(|u| code[1..3].contains(&(u.coords.idx as usize)))
        .map(|u| {
            let fraction = u.health as f32 / get_unit_max_health(u);
            let sign = if u.owner == pov { 1 } else { -1 };
            sign * (20 + (20.0 * fraction.clamp(0.0, 1.0)).round() as i32)
        })
        .sum()
}

fn visible(game: &Game, pov: i32) -> usize {
    game.state
        .tiles
        .values()
        .filter(|t| t.explorers.contains(&pov))
        .count()
}

fn simulate(
    game: &Game,
    pov: i32,
    codes: &[Code],
    actions: &[Action],
    path: &[usize],
    audit: bool,
) -> (Vec<i32>, Option<usize>) {
    let mut branch = game.clone();
    let mut deltas = Vec::new();
    let known = if audit { visible(game, pov) } else { 0 };
    let mut reveal = None;
    for &i in path {
        let before = material(&branch, pov, codes[i]);
        let result = if audit {
            branch.play(&actions[i])
        } else {
            branch.simulate(&actions[i], TurnRotation::SamePlayer)
        };
        if result.is_err() {
            break;
        }
        deltas.push(material(&branch, pov, codes[i]) - before);
        if audit && reveal.is_none() && visible(&branch, pov) > known {
            reveal = Some(deltas.len());
        }
        if is_game_over(&branch.state) || branch.current_player_id() != pov {
            break;
        }
    }
    (deltas, reveal)
}

fn best(values: &[Vec<i32>], depth: usize) -> Pick {
    let (mut value, mut pick) = (i64::MIN, [0, 0]);
    for (i, row) in values.iter().enumerate() {
        let mut total = 0i64;
        for (t, &delta) in row.iter().take(depth).enumerate() {
            total += i64::from(delta) * [10000, 9000, 8100, 7290, 6561][t];
            if total > value {
                value = total;
                pick = [i, t + 1];
            }
        }
    }
    pick
}

impl Match {
    fn apply(&mut self, mv: &dyn Move) -> Result<(), String> {
        let pov = self.game.current_player_id();
        self.history
            .push((self.game.turn(), pov, move_code(mv, 11)));
        self.events.apply(&mut self.game, mv)?;
        self.ply = if self.game.current_player_id() == pov {
            self.ply + 1
        } else {
            0
        };
        Ok(())
    }

    fn next(&mut self, needs_frame: bool) -> Result<Option<Value>, String> {
        while !is_game_over(&self.game.state) {
            let pov = self.game.current_player_id();
            let view = observation(&self.game, pov);
            let mut moves = legal_in_view(&self.game, &view);
            let choice = if self.ply + 1 >= MAX_PLIES {
                moves
                    .iter()
                    .position(|m| m.move_type() == MoveType::EndTurn)
            } else {
                self.bots[(pov - 1) as usize].choose(&view, &moves)
            }
            .ok_or("no available action")?;
            if self.ply >= MAX_PLIES {
                return Err("turn guard exceeded".into());
            }
            if pov == self.pov
                && moves[choice].move_type() == MoveType::Attack
                && moves
                    .iter()
                    .filter(|m| m.move_type() == MoveType::Attack)
                    .count()
                    >= 2
            {
                let first = moves.remove(choice);
                self.options = vec![first];
                self.options.extend(
                    moves
                        .into_iter()
                        .filter(|m| m.move_type() == MoveType::Attack)
                        .take(WIDTH - 1),
                );
                let codes: Vec<_> = self
                    .options
                    .iter()
                    .map(|m| move_code(m.as_ref(), 11))
                    .collect();
                if codes
                    .iter()
                    .any(|c| c[0] != 1 || c[1] >= 121 || c[2] >= 121)
                {
                    return Err("invalid attack encoding".into());
                }
                self.plans = plans(&codes);
                let mut row = json!({"codes": codes, "plans": self.plans});
                if needs_frame {
                    let frame =
                        Encoder::new(false).observed_frame(&self.game, &view.state, pov, false)?;
                    row["packed"] = json!(actor_search_probe::pack_base64(&frame));
                }
                return Ok(Some(row));
            }
            self.apply(moves[choice].as_ref())?;
        }
        Ok(None)
    }

    fn play(&mut self, arm: &str, predictions: &Predictions) -> Result<(), String> {
        let codes: Vec<_> = self
            .options
            .iter()
            .map(|m| move_code(m.as_ref(), 11))
            .collect();
        let mut log =
            json!({"turn":self.game.turn(),"ply":self.ply,"codes":codes,"plans":self.plans});
        let mut choice = [0, 1];
        if matches!(arm, "engine" | "greedy" | "panel") {
            let view = observation(&self.game, self.pov);
            let begin = Instant::now();
            let actions = self
                .options
                .iter()
                .map(|m| Action::from_move(m.as_ref()).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let depth = if arm == "greedy" { 1 } else { DEPTH };
            let scores: Vec<_> = self
                .plans
                .iter()
                .map(|path| {
                    simulate(
                        &view,
                        self.pov,
                        &codes,
                        &actions,
                        &path[..depth.min(path.len())],
                        false,
                    )
                    .0
                })
                .collect();
            let exact = best(&scores, depth);
            let elapsed = begin.elapsed().as_secs_f64();
            if scores.iter().any(Vec::is_empty) {
                return Err("root attack failed on observation".into());
            }
            log["engine_s"] = json!(elapsed);
            log["exact"] = json!(exact);
            log["scores"] = json!(scores);
            if arm == "panel" {
                log["greedy"] = json!(best(&scores, 1));
                let audits: Vec<_> = self
                    .plans
                    .iter()
                    .map(|path| simulate(&self.game, self.pov, &codes, &actions, path, true))
                    .collect();
                log["audits"] = json!(audits);
                for (name, &pick) in predictions {
                    let [i, n] = pick;
                    if n == 0 || !self.plans.get(i).is_some_and(|p| p.len() >= n) {
                        return Err("invalid predicted prefix".into());
                    }
                    log[name] = json!({"pick":pick});
                }
            } else {
                choice = exact;
            }
        } else {
            choice = *predictions.get(arm).ok_or("missing prediction")?;
        }
        let [i, n] = choice;
        if n == 0 || !self.plans.get(i).is_some_and(|p| p.len() >= n) {
            return Err("invalid selected plan".into());
        }
        let index = self.plans[i][0];
        log["choice"] = json!(choice);
        log["first"] = json!(index);
        self.searches.push(log);
        let mv = self.options.remove(index);
        self.apply(mv.as_ref())
    }

    fn finish(&self) -> Value {
        let (outcome, score_result, elimination) = result_of(&self.game, self.pov);
        json!({"seed":self.seed,"seat":self.pov,"outcome":outcome,"score_result":score_result,
               "elimination":elimination,"stats":self.events.outcome(&self.game,elimination),
               "history":self.history,"searches":self.searches})
    }
}

type Predictions = std::collections::BTreeMap<String, Pick>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_cover_every_opening_and_never_repeat_an_attacker() {
        let codes: Vec<Code> = (0..WIDTH).map(|i| [1, i / 2, 20 + i, 192]).collect();
        let paths = plans(&codes);
        assert_eq!(paths.len(), WIDTH);
        for (i, path) in paths.iter().enumerate() {
            assert_eq!(path[0], i);
            assert_eq!(path.len(), DEPTH);
            for (j, &index) in path.iter().enumerate() {
                assert!(path[..j].iter().all(|&a| codes[a][1] != codes[index][1]));
            }
        }
    }

    #[test]
    fn prefix_choice_matches_python_even_for_losses_and_ties() {
        assert_eq!(best(&[vec![4, -1], vec![4, 0]], 5), [0, 1]);
        assert_eq!(best(&[vec![4], vec![3, 2]], 5), [1, 2]);
        assert_eq!(best(&[vec![4], vec![3, 2]], 1), [0, 1]);
        assert_eq!(best(&[vec![-1], vec![-2]], 5), [0, 1]);
    }
}

pub(crate) fn run(args: &Args) -> Result<(), String> {
    let mut input = std::io::stdin().lock().lines();
    let mut read = || {
        input
            .next()
            .ok_or("missing arena input".to_string())?
            .map_err(|e| e.to_string())
    };
    let arm = read()?;
    let needs_frame = match arm.as_str() {
        "engine" | "greedy" => false,
        "panel" | "raw" | "local" => true,
        _ => return Err(format!("unknown arena arm {arm}")),
    };
    let workers = pool(args)?;
    let mut games = Vec::new();
    for entry in seeds(args)? {
        for pov in [1, 2] {
            games.push(Match {
                seed: entry.seed,
                game: seed_game(entry, args.max_turns),
                pov,
                bots: std::array::from_fn(|_| Strategist::new()),
                events: TerminalEvents::default(),
                ply: 0,
                history: vec![],
                searches: vec![],
                options: vec![],
                plans: vec![],
            });
        }
    }
    loop {
        let requests = workers.install(|| {
            games
                .par_iter_mut()
                .map(|game| game.next(needs_frame))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut pending: Vec<_> = games
            .iter_mut()
            .zip(requests)
            .filter_map(|(g, q)| q.map(|q| (g, q)))
            .collect();
        if pending.is_empty() {
            break;
        }
        let picks: Vec<Predictions> = if needs_frame {
            let rows: Vec<_> = pending.iter().map(|(_, q)| q).collect();
            println!("{}", json!({"batch":rows}));
            std::io::stdout().flush().map_err(|e| e.to_string())?;
            serde_json::from_str(&read()?).map_err(|e| e.to_string())?
        } else {
            vec![Predictions::default(); pending.len()]
        };
        if picks.len() != pending.len() {
            return Err("wrong number of picks".into());
        }
        workers.install(|| {
            pending
                .par_iter_mut()
                .zip(picks.par_iter())
                .try_for_each(|((g, _), p)| g.play(&arm, p))
        })?;
    }
    println!(
        "{}",
        json!({"games":games.iter().map(Match::finish).collect::<Vec<_>>()})
    );
    Ok(())
}
