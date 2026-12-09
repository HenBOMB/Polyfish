use std::{hint::black_box, time::Instant};

use polyfish::replay::{ReplayPlayback, load_replay};
use polyfish::settlement::{Border, MapBelief, MapBeliefCache, Observation};
use polyfish::{GameState, StructureType, functions::get_structure_type_at, types::MapType};

fn time<T>(label: &str, iterations: u32, mut call: impl FnMut() -> T) {
    for _ in 0..100 {
        black_box(call());
    }
    let mut batches = [0.0; 5];
    for sample in &mut batches {
        let started = Instant::now();
        for _ in 0..iterations {
            black_box(call());
        }
        *sample = started.elapsed().as_secs_f64() * 1e6 / f64::from(iterations);
    }
    batches.sort_unstable_by(f64::total_cmp);
    println!("{label}: {:.2} us", batches[2]);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected a canonical replay file")?;
    if path == "--accuracy" {
        return accuracy(args);
    }
    let cursors = args
        .map(|arg| arg.parse())
        .collect::<Result<Vec<usize>, _>>()?;
    let mut replay = ReplayPlayback::new(load_replay(path)?)?;
    for cursor in selected_cursors(cursors, replay.total_commands()) {
        replay.seek(cursor)?;
        let state = &replay.game().state;
        let observer = observer_for(state);
        let observation = Observation::capture(state, observer);
        let belief = MapBelief::from_observation(&observation);
        println!(
            "cursor {cursor}, width {}, observer {observer}",
            observation.width
        );
        for index in [37, 38, 39, 51, 86] {
            println!(
                "  {index}: neutral {:.5}, city {:.5}, capital {:.5}",
                belief.p_village(index),
                belief.p_enemy_city(index),
                belief.p_capital(index)
            );
        }
        time("capture observation", 2000, || {
            Observation::capture(black_box(state), observer)
        });
        time("derive belief", 2000, || {
            MapBelief::from_observation(black_box(&observation))
        });
        let mut cache = MapBeliefCache::default();
        time("refresh observation and reuse belief", 2000, || {
            cache.get(black_box(state), observer)
        });
        time("rank five neutral village targets", 2000, || {
            belief.top_neutral_sites(black_box(state), 5)
        });

        let actual = squared_errors(state, &observation, &belief);
        let ablated = squared_errors(state, &observation, &without_edges(&observation));
        println!(
            "  city squared error with edges {:.5}, without edges {:.5}",
            actual[1], ablated[1]
        );
    }
    Ok(())
}

fn selected_cursors(cursors: Vec<usize>, total_commands: usize) -> Vec<usize> {
    if cursors.is_empty() {
        [0, 59, 60]
            .into_iter()
            .filter(|&cursor| cursor <= total_commands)
            .collect()
    } else {
        cursors
    }
}

fn observer_for(state: &GameState) -> i32 {
    let active = state.settings.current_player_turn_id;
    state
        .settings
        .research
        .map(|config| config.observing_player(active))
        .filter(|observer| state.tribes.contains_key(observer))
        .unwrap_or(active)
}

fn without_edges(observation: &Observation) -> MapBelief {
    let mut ablated = observation.clone();
    for tile in ablated.tiles.iter_mut().flatten() {
        tile.border = Border::default();
    }
    MapBelief::from_observation(&ablated)
}

fn squared_errors(state: &GameState, observation: &Observation, belief: &MapBelief) -> [f64; 2] {
    let mut errors = [0.0, 0.0];
    let enemies: Vec<_> = state
        .tribes
        .iter()
        .filter(|&(&id, _)| id != observation.observer)
        .flat_map(|(_, tribe)| tribe.cities.iter().map(|city| city.idx))
        .collect();
    for (index, tile) in observation.tiles.iter().enumerate() {
        if tile.is_some() {
            continue;
        }
        let index = index as i32;
        let village = state.tiles.get(&index).is_some_and(|tile| {
            tile.owner == 0
                && tile.capital_of == 0
                && get_structure_type_at(state, index) == Some(StructureType::Village)
        });
        let city = enemies.contains(&index);
        errors[0] += (f64::from(belief.p_village(index)) - f64::from(village)).powi(2);
        errors[1] += (f64::from(belief.p_enemy_city(index)) - f64::from(city)).powi(2);
    }
    errors
}

fn accuracy(paths: impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut errors = [[0.0; 2]; 2];
    let mut positions = 0;
    let mut hidden = 0;
    for path in paths {
        let mut replay = ReplayPlayback::new(load_replay(path)?)?;
        for cursor in (0..=replay.total_commands()).step_by(5) {
            replay.seek(cursor)?;
            let state = &replay.game().state;
            if state.tribes.len() != 2 || state.settings.map_type != MapType::Drylands {
                continue;
            }
            for &observer in state.tribes.keys() {
                let observation = Observation::capture(state, observer);
                if !observation.tiles.iter().flatten().any(|tile| {
                    tile.owner == observation.opponent
                        && tile.ruling_city.is_none()
                        && tile.border.edges != 0
                }) {
                    continue;
                }
                positions += 1;
                hidden += observation
                    .tiles
                    .iter()
                    .filter(|tile| tile.is_none())
                    .count();
                let belief = MapBelief::from_observation(&observation);
                let ablated = without_edges(&observation);
                for (errors, belief) in errors.iter_mut().zip([belief, ablated]) {
                    let actual = squared_errors(state, &observation, &belief);
                    errors[0] += actual[0];
                    errors[1] += actual[1];
                }
            }
        }
    }
    if hidden == 0 {
        return Err("expected replay positions with enemy border evidence and fog".into());
    }
    println!("{positions} observer positions, {hidden} hidden tile observations");
    for (label, error) in ["with edges", "without edges"].into_iter().zip(errors) {
        println!(
            "{label}: neutral village Brier {:.6}, enemy city Brier {:.6}",
            error[0] / hidden as f64,
            error[1] / hidden as f64,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_cursors_fit_replay_but_explicit_cursors_are_unchanged() {
        assert_eq!(selected_cursors(vec![], 59), vec![0, 59]);
        assert_eq!(selected_cursors(vec![], 60), vec![0, 59, 60]);
        assert_eq!(selected_cursors(vec![61], 59), vec![61]);
    }

    #[test]
    fn a_hidden_enemy_city_is_not_a_neutral_village() {
        use polyfish::states::{CityState, StructureState, TileState, TribeState};

        let mut state = GameState::default();
        state.tribes.insert(1, TribeState::default());
        state.tribes.insert(
            2,
            TribeState {
                cities: vec![CityState {
                    idx: 24,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        state.tiles.insert(
            24,
            TileState {
                owner: 2,
                capital_of: 2,
                ..Default::default()
            },
        );
        let observation = Observation::capture(&state, 1);
        let belief = MapBelief::from_observation(&observation);
        let before = squared_errors(&state, &observation, &belief);
        state.structures.insert(
            24,
            Some(StructureState {
                structure_type: StructureType::Village,
                ..Default::default()
            }),
        );
        assert_eq!(squared_errors(&state, &observation, &belief), before);
    }
}
