//! Offline comparison of frozen sequence scores against bounded exact reachability.

use super::*;
use std::collections::HashMap;

const LENGTH: usize = 5;
const SLOTS: usize = LENGTH - 1;
type Code = [usize; 4];
type Vocabulary = HashMap<Code, usize>;

#[derive(Deserialize)]
pub(super) struct RankedRoot {
    index: usize,
    ranks: [Vec<u16>; SLOTS],
}

#[derive(Clone, Copy)]
enum Order {
    Engine,
    Heuristic { greedy: bool },
    Ranked { width: usize, greedy: bool },
}

#[derive(Clone, Serialize)]
struct SearchResult {
    status: &'static str,
    nodes: usize,
    moves: Vec<Code>,
}

struct Search<'a> {
    live: &'a Live,
    ranks: &'a [Vec<u16>; SLOTS],
    vocabulary: &'a Vocabulary,
    order: Order,
    authoritative: bool,
    tactical: bool,
    budget: usize,
    nodes: usize,
    capped: bool,
    longest: Vec<Code>,
}

impl Search<'_> {
    fn apply(&self, game: &Game, mv: &dyn Move) -> Result<Option<Game>, String> {
        let mut next = game.clone();
        if self.authoritative {
            drop(commit(&mut next, mv)?);
        } else {
            let action = Action::from_move(mv).map_err(|error| error.to_string())?;
            if next.simulate(&action, TurnRotation::SamePlayer).is_err() {
                return Ok(None);
            }
        }
        Ok(Some(next))
    }

    fn ordered_moves(&self, game: &Game, slot: usize) -> Vec<(Code, Box<dyn Move>)> {
        let mut moves = if self.authoritative {
            legal_in_view(game, &observation(game, self.live.pov))
        } else {
            let mut legal = game.legal_moves();
            legal.sort_by_cached_key(|mv| mv.serialize().to_string());
            legal
        };
        moves.retain(|mv| !matches!(mv.move_type(), MoveType::EndTurn | MoveType::Resign));
        let candidates = moves.into_iter().map(|mv| (move_code(mv.as_ref(), 11), mv));
        let mut candidates: Vec<_> = candidates
            .filter(|(code, _)| !self.tactical || self.vocabulary.contains_key(code))
            .collect();
        match self.order {
            Order::Engine => {}
            Order::Heuristic { greedy } => {
                let mut scored: Vec<_> = candidates
                    .into_iter()
                    .map(|entry| {
                        (
                            polyfish::ai::scoring::score_move(game, entry.1.as_ref()),
                            entry,
                        )
                    })
                    .collect();
                scored.sort_by(|left, right| right.0.total_cmp(&left.0));
                if greedy {
                    scored.truncate(1);
                }
                candidates = scored.into_iter().map(|(_, entry)| entry).collect();
            }
            Order::Ranked { width, greedy } => {
                let rank = |code: &Code| self.ranks[slot][self.vocabulary[code]] as usize;
                candidates.retain(|(code, _)| rank(code) <= width);
                candidates.sort_by_cached_key(|(code, _)| rank(code));
                if greedy {
                    candidates.truncate(1);
                }
            }
        }
        candidates
    }

    fn find(&mut self, game: &Game, path: &mut Vec<Code>) -> Result<bool, String> {
        if path.len() > self.longest.len() {
            self.longest.clone_from(path);
        }
        if path.len() == LENGTH {
            return Ok(true);
        }
        if game.current_player_id() != self.live.pov
            || is_game_over(&game.state)
            || self.live.plies + path.len() + 1 >= MAX_PLIES
        {
            return Ok(false);
        }
        for (code, mv) in self.ordered_moves(game, path.len() - 1) {
            if self.nodes == self.budget {
                self.capped = true;
                break;
            }
            self.nodes += 1;
            let Some(next) = self.apply(game, mv.as_ref())? else {
                continue;
            };
            path.push(code);
            let found = self.find(&next, path)?;
            path.pop();
            if found {
                return Ok(true);
            }
            if self.capped {
                break;
            }
        }
        Ok(false)
    }

    fn run(mut self, after_root: Option<&Game>, root: Code) -> Result<SearchResult, String> {
        let found = if let Some(game) = after_root {
            self.find(game, &mut vec![root])?
        } else {
            false
        };
        let status = match (found, self.capped, after_root.is_some()) {
            (true, _, _) => "found",
            (_, true, _) => "capped",
            (_, _, false) => "root_invalid_in_shadow",
            _ => "exhausted",
        };
        Ok(SearchResult {
            status,
            nodes: self.nodes,
            moves: self.longest,
        })
    }
}

fn evaluate(
    live: &Live,
    root: &RankedRoot,
    vocabulary: &Vocabulary,
    widths: &[usize],
    decoder_nodes: usize,
    oracle_nodes: usize,
    view: &Game,
) -> Result<Value, String> {
    let mv = live
        .moves
        .get(root.index)
        .ok_or("invalid sequence root index")?;
    if matches!(mv.move_type(), MoveType::EndTurn | MoveType::Resign) {
        return Err("sequence audit root must be a playable non-EndTurn action".into());
    }
    let code = move_code(mv.as_ref(), 11);
    let search = |order, authoritative, tactical, budget| Search {
        live,
        ranks: &root.ranks,
        vocabulary,
        order,
        authoritative,
        tactical,
        budget,
        nodes: 0,
        capped: false,
        longest: Vec::new(),
    };
    let greedy = || Order::Ranked {
        width: vocabulary.len(),
        greedy: true,
    };
    let observed = search(greedy(), false, true, decoder_nodes).apply(view, mv.as_ref())?;
    let mut decoded = BTreeMap::new();
    decoded.insert(
        "greedy".to_owned(),
        search(greedy(), false, true, decoder_nodes).run(observed.as_ref(), code)?,
    );
    for (name, greedy) in [("greedy_solver", true), ("solver", false)] {
        let result = search(Order::Heuristic { greedy }, false, true, decoder_nodes)
            .run(observed.as_ref(), code)?;
        decoded.insert(name.to_owned(), result);
    }
    for &width in widths {
        let order = Order::Ranked {
            width,
            greedy: false,
        };
        let result = search(order, false, true, decoder_nodes).run(observed.as_ref(), code)?;
        decoded.insert(format!("tree_{width}"), result);
    }

    // Freeze all observation-only decisions before reading authoritative continuations.
    let replay = decoded
        .iter()
        .map(|(name, result)| audit_path(live, &result.moves, None).map(|outcome| (name, outcome)))
        .collect::<Result<BTreeMap<_, _>, String>>()?;

    let exact = search(Order::Engine, true, true, oracle_nodes).apply(&live.game, mv.as_ref())?;
    let restricted = search(Order::Engine, true, true, oracle_nodes).run(exact.as_ref(), code)?;
    let unrestricted = if restricted.status == "found" {
        SearchResult {
            nodes: 0,
            ..restricted.clone()
        }
    } else {
        search(Order::Engine, true, false, oracle_nodes).run(exact.as_ref(), code)?
    };
    for witness in [&restricted, &unrestricted] {
        if witness.status == "found"
            && audit_path(live, &witness.moves, None)?["legal_prefix"] != LENGTH
        {
            return Err("reachability witness did not replay as a legal five-action path".into());
        }
    }
    Ok(
        json!({"root_index": root.index, "root": code, "decoded": decoded, "replay": replay,
        "restricted": restricted, "unrestricted": unrestricted}),
    )
}

pub(super) fn run(
    workers: &rayon::ThreadPool,
    live: &[Live],
    vocabulary: &[Code],
    boards: &[Vec<RankedRoot>],
    widths: &[usize],
    decoder_nodes: usize,
    oracle_nodes: usize,
) -> Result<Value, String> {
    let lookup: Vocabulary = vocabulary
        .iter()
        .copied()
        .enumerate()
        .map(|(i, code)| (code, i))
        .collect();
    if boards.len() != live.len()
        || lookup.len() != vocabulary.len()
        || vocabulary.is_empty()
        || vocabulary
            .iter()
            .any(|&code| code[0] == END_TURN || !super::sequence_corpus::tactical(code))
        || widths
            .iter()
            .any(|&width| width == 0 || width > vocabulary.len())
        || decoder_nodes < SLOTS
        || oracle_nodes < SLOTS
        || boards
            .iter()
            .flatten()
            .flat_map(|root| &root.ranks)
            .any(|ranks| ranks.len() != vocabulary.len())
    {
        return Err("invalid sequence decode audit inputs".into());
    }
    let result = workers.install(|| {
        live.par_iter()
            .zip(boards)
            .map(|(live, roots)| {
                let mut view = observation(&live.game, live.pov);
                view.state.settings.seed = 0;
                view.state.initial_seed = 0;
                roots
                    .iter()
                    .map(|root| {
                        evaluate(
                            live,
                            root,
                            &lookup,
                            widths,
                            decoder_nodes,
                            oracle_nodes,
                            &view,
                        )
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .collect::<Result<Vec<_>, String>>()
    })?;
    Ok(json!(result))
}
