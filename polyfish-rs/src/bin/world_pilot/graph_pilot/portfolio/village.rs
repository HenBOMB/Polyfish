//! Screen legal Strategist openings before collecting any village priority outcomes.
use super::*;
use polyfish::functions::{get_capital_city, get_chebyshev_distance, get_unit_at};

// A cheap necessary condition. Python checks the exact legal steps for the same unit.
fn competing(view: &Game, support: i32) -> bool {
    let pov = view.current_player_id();
    let units = &view.state.tribes[&pov].units;
    let villages: Vec<_> = view
        .state
        .structures
        .keys()
        .copied()
        .filter(|&t| {
            orders::neutral_village(view, t as usize) && get_unit_at(&view.state, t).is_none()
        })
        .collect();
    if villages.len() < 2 {
        return false;
    }
    let distance = |a, b| get_chebyshev_distance(a, b, view.map_size());
    units.iter().any(|unit| {
        let src = unit.coords.idx;
        villages
            .iter()
            .filter(|&&t| {
                distance(src, t) <= 4
                    && units
                        .iter()
                        .all(|u| u.coords.idx == src || distance(u.coords.idx, t) >= support)
            })
            .take(2)
            .count()
            == 2
    })
}

pub(super) fn opening(
    entry: SeedEntry,
    turns: i32,
    through: i32,
    support: i32,
) -> Result<Option<(Board, Value)>, String> {
    let mut game =
        crate::seeding::seed_game_with_rules(entry, turns, MapSize::Tiny, ModeType::Might);
    let mut bots = std::array::from_fn(|_| Strategist::new());
    let mut events = TerminalEvents::default();
    while !is_game_over(&game.state) && game.turn() <= through {
        let pov = game.current_player_id();
        let view = observation(&game, pov);
        if competing(&view, support) {
            // Reset policy memory just as in Trial::planner_board when reopening a saved game.
            let id = format!("{}:{}:{pov}", entry.seed, game.turn());
            let mut root = Board::from_game(
                game,
                entry.seed,
                None,
                FixedPolicy::Strategist,
                false,
                false,
            );
            root.teacher_goals = true;
            root.planner_id = Some(id);
            let mut row = root.state()?;
            row["commitments"] = commitment::opportunities(&view);
            row["commitment_capital"] =
                json!(get_capital_city(&view.state, pov).map(|city| city.idx));
            return Ok(Some((root, row)));
        }
        fork_panel::fixed_turn(&mut game, &mut events, FixedPolicy::Strategist, &mut bots)?;
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::types::TribeType;

    #[test]
    fn village_opening_replays_the_same_observed_choice() {
        let entry = SeedEntry {
            seed: 98_100_025,
            tribes: Some((TribeType::Bardur, TribeType::XinXi)),
        };
        assert!(opening(entry, 30, 2, 3).unwrap().is_none());
        let (board, screen) = opening(entry, 30, 9, 3).unwrap().unwrap();
        let (_, replay) = opening(entry, 30, 9, 3).unwrap().unwrap();
        assert_eq!(screen["id"], "98100025:3:2");
        assert_eq!(screen["packed"], replay["packed"]);
        assert_eq!(screen["legal"], replay["legal"]);
        let view = observation(&board.game, board.game.current_player_id());
        for (site, dest) in [(48, 48), (85, 61)] {
            assert!(orders::neutral_village(&view, site));
            assert!(
                screen["legal"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|action| { action[0] == 2 && action[1] == 49 && action[2] == dest })
            );
        }
    }
}
