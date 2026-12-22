use super::orders::ATTACK;
use super::*;
use polyfish::functions::{get_unit_at, is_tile_explored};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Serialize)]
pub(super) struct AttackCandidate {
    pub index: usize,
    pub first: usize,
    pub setup: bool,
}

fn visible(view: &Game, tile: usize) -> bool {
    is_tile_explored(&view.state, tile as i32, view.current_player_id())
}

pub(super) fn append_attacks(
    view: &Game,
    legal: &[Box<dyn Move>],
    scores: &[f32],
    candidates: &mut Vec<Order>,
) -> Vec<AttackCandidate> {
    let pov = view.current_player_id();
    let targets: BTreeSet<_> = view
        .state
        .tribes
        .get(&(3 - pov))
        .into_iter()
        .flat_map(|tribe| &tribe.cities)
        .map(|city| city.idx as usize)
        .filter(|&tile| visible(view, tile))
        .collect();
    if targets.is_empty() {
        return Vec::new();
    }
    let mut witnesses = BTreeMap::<(usize, usize), (usize, bool)>::new();
    let mut offer = |source, target, first: usize, setup| {
        let current = witnesses.entry((source, target)).or_insert((first, setup));
        if scores[first] > scores[current.0]
            || (scores[first] == scores[current.0] && current.1 && !setup)
        {
            *current = (first, setup);
        }
    };
    for (first, mv) in legal.iter().enumerate() {
        let (Ok(source), Ok(landing)) = (mv.source_idx(), mv.target_idx()) else {
            continue;
        };
        if !visible(view, landing) {
            continue;
        }
        if mv.move_type() == MoveType::Attack && targets.contains(&landing) {
            offer(source, landing, first, false);
        } else if mv.move_type() == MoveType::Step {
            if targets.contains(&landing) && get_unit_at(&view.state, landing as i32).is_none() {
                offer(source, landing, first, false);
            }
            let Some(after) = fork_panel::preview(view, mv.as_ref()) else {
                continue;
            };
            for hit in legal_in_view(&after, &after) {
                if hit.move_type() == MoveType::Attack
                    && hit.source_idx() == Ok(landing)
                    && let Ok(target) = hit.target_idx()
                    && targets.contains(&target)
                {
                    offer(source, target, first, true);
                }
            }
        }
    }
    witnesses
        .into_iter()
        .map(|((source, target), (first, setup))| {
            let index = candidates.len();
            candidates.push(Order(ATTACK, source, target));
            AttackCandidate {
                index,
                first,
                setup,
            }
        })
        .collect()
}

pub(super) fn owns(game: &Game, pov: i32, tile: usize) -> bool {
    game.state.tribes[&pov]
        .cities
        .iter()
        .any(|city| city.idx == tile as i32)
}

pub(super) fn occupies(game: &Game, pov: i32, tile: usize) -> bool {
    get_unit_at(&game.state, tile as i32).is_some_and(|unit| unit.owner == pov)
}

pub(super) fn sets_up_attack(view: &Game, mv: &dyn Move, tile: usize) -> bool {
    let Ok(landing) = mv.target_idx() else {
        return false;
    };
    if mv.move_type() != MoveType::Step || !visible(view, landing) || !visible(view, tile) {
        return false;
    }
    fork_panel::preview(view, mv).is_some_and(|after| {
        legal_in_view(&after, &after).iter().any(|hit| {
            hit.move_type() == MoveType::Attack
                && hit.source_idx() == Ok(landing)
                && hit.target_idx() == Ok(tile)
        })
    })
}

pub(super) struct Fork {
    pub root: String,
    pub index: usize,
    pub actions: Vec<Value>,
    pub pre: Option<[crate::terminal::TerminalSide; 2]>,
}

impl Fork {
    pub(super) fn finish(
        self,
        board: &mut Board,
        turn: TurnTrace,
        setup: &[Option<usize>],
        entry: &[bool],
        witnessed: &[bool],
    ) -> Result<Value, String> {
        let pov = turn.seat;
        let mut outcomes = Vec::new();
        let mut replies = Vec::new();
        let mut reply_stats = Vec::new();
        let mut reply_control = Vec::new();
        let mut values = Vec::new();
        let attack_orders: Vec<_> = turn
            .selected
            .iter()
            .enumerate()
            .filter_map(|(i, &selected)| {
                let order = turn.candidates[selected];
                (order.0 == ATTACK).then_some((i, order))
            })
            .collect();
        for opponent in [FixedPolicy::Strategist, FixedPolicy::Greedy] {
            let mut game = board.game.clone();
            let mut events = board.events.clone();
            let mut bots = board.bots.each_ref().map(Strategist::fork);
            if !is_game_over(&game.state) && game.current_player_id() != pov {
                fork_panel::fixed_turn(&mut game, &mut events, opponent, &mut bots)?;
            }
            let view = observation(&game, pov);
            let frame = board
                .encoder
                .observed_frame(&game, &view.state, pov, false)?;
            replies.push(pack_base64(&frame));
            reply_stats.push(events.outcome(&game, result_of(&game, pov).2).sides);
            reply_control.push(
                attack_orders
                    .iter()
                    .map(|&(_, Order(_, _, tile))| {
                        [owns(&game, pov, tile), occupies(&game, pov, tile)]
                    })
                    .collect::<Vec<_>>(),
            );
            for _ in 0..2 * (board.game.state.settings.max_turns + 2) {
                if is_game_over(&game.state) {
                    break;
                }
                let policy = if game.current_player_id() == pov {
                    FixedPolicy::Strategist
                } else {
                    opponent
                };
                fork_panel::fixed_turn(&mut game, &mut events, policy, &mut bots)?;
            }
            if !is_game_over(&game.state) {
                return Err("planner fork continuation did not reach a valid ending".into());
            }
            let (result, _, elimination) = result_of(&game, pov);
            values.push((result + 1.) / 2.);
            outcomes.push(events.outcome(&game, elimination));
        }
        let attacks: Vec<_> = attack_orders
            .iter()
            .enumerate()
            .map(|(slot, &(i, order @ Order(_, _, tile)))| {
                json!({"order":order,"setup":setup[i].is_some(),"entered":entry[i],"engaged":witnessed[i],
                "fulfilled":turn.completed[i],"own_end_owned":owns(&board.game,pov,tile),
                "own_end_occupied":occupies(&board.game,pov,tile),
                "reply_owned":reply_control[0][slot][0],"reply_occupied":reply_control[0][slot][1]})
            })
            .collect();
        Ok(
            json!({"terminal":true,"id":format!("{}:{}",self.root,self.index),"root":self.root,
            "branch":self.index,"seed":board.seed,"seat":pov,"turn":turn.turn,"actions":self.actions,
            "pre":turn.end,"reply":replies[0],"greedy_reply":replies[1],"pre_stats":self.pre,
            "reply_stats":reply_stats,"outcomes":outcomes,"value":(values[0]+values[1])/2.,
            "values":values,"completed":turn.completed,"attacks":attacks,"funding":turn.funding}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::coords::Coords;
    use polyfish::functions::get_chebyshev_distance;
    use polyfish::types::{TerrainType, UnitType};

    #[test]
    fn attack_setup_depends_on_public_moves_and_visible_city() {
        let mut game = crate::seeding::seed_game(
            SeedEntry {
                seed: 96572500,
                tribes: None,
            },
            30,
        );
        let pov = game.current_player_id();
        let city = game.state.tribes[&(3 - pov)].cities[0].idx;
        let home = game.state.tribes[&pov].cities[0].idx;
        let source = (0..121)
            .find(|&tile| tile != home && get_chebyshev_distance(tile, city, 11) == 2)
            .unwrap();
        let hidden: Vec<_> = (0..121)
            .filter(|&tile| {
                get_chebyshev_distance(tile, city, 11) > 4
                    && get_chebyshev_distance(tile, source, 11) > 4
                    && tile != home
            })
            .take(2)
            .collect();
        let unit = &mut game.state.tribes.get_mut(&pov).unwrap().units[0];
        unit.unit_type = UnitType::Warrior;
        unit.coords = Coords::from_index(source, 11);
        unit.prev_coords = unit.coords.clone();
        for (&idx, tile) in &mut game.state.tiles {
            tile.terrain_type = TerrainType::Field;
            tile._unit_owner_id = None;
            if hidden.contains(&idx) {
                tile.explorers.remove(&pov);
            } else {
                tile.explorers.insert(pov);
            }
        }
        let build = |hidden_tile| {
            let mut board = game.clone();
            let enemy = board.state.tribes.get_mut(&(3 - pov)).unwrap();
            let mut extra = enemy.units[0].clone();
            extra.coords = Coords::from_index(hidden_tile, 11);
            enemy.units.push(extra);
            board.post_load();
            board
        };
        let select = |board: &Game| {
            let view = observation(board, pov);
            let legal = legal_in_view(board, &view);
            let mut candidates = Vec::new();
            let attacks = append_attacks(&view, &legal, &vec![1.; legal.len()], &mut candidates);
            assert!(attacks.iter().any(|a| a.setup
                && candidates[a.index] == Order(ATTACK, source as usize, city as usize)
                && sets_up_attack(&view, legal[a.first].as_ref(), city as usize)));
            (candidates, json!(attacks))
        };
        assert_eq!(select(&build(hidden[0])), select(&build(hidden[1])));
        let mut executing = Board::from_game(
            build(hidden[0]),
            96572500,
            None,
            FixedPolicy::Strategist,
            false,
            false,
        );
        executing.teacher_goals = true;
        executing.state().unwrap();
        let decision = executing.decision.as_ref().unwrap();
        let assigned = decision
            .candidates
            .iter()
            .position(|&order| order == Order(ATTACK, source as usize, city as usize))
            .unwrap();
        executing.execute_turn(vec![assigned]).unwrap();
        assert_eq!(executing.metrics.orders[ATTACK as usize], 1);
        assert_eq!(executing.metrics.witnessed_met[ATTACK as usize], 1);

        let mut fogged = build(hidden[0]);
        fogged
            .state
            .tiles
            .get_mut(&city)
            .unwrap()
            .explorers
            .remove(&pov);
        let view = observation(&fogged, pov);
        let legal = legal_in_view(&fogged, &view);
        assert!(append_attacks(&view, &legal, &vec![1.; legal.len()], &mut Vec::new()).is_empty());
    }
}
