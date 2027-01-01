use super::super::{Game, features};
use polyfish::functions::get_tribe_spt;
use polyfish::settings::technology::get_technology_setting;
use polyfish::states::GameState;
use polyfish::types::TechnologyType;
use serde::{Deserialize, Serialize};
use strum::IntoEnumIterator;

pub const BOARD: usize = 121;
pub const OBS: usize = 8547;
pub const NODE: usize = 15;
pub const NODES: usize = 320;
pub const STRATEGIC: usize = 4;

#[derive(Deserialize, PartialEq, Serialize)]
pub struct Frame {
    pub observation: Vec<f32>,
    pub nodes: Vec<[f32; NODE]>,
    pub village: Vec<f32>,
    pub strategic: [f32; STRATEGIC],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enemy: Option<Vec<usize>>,
}

impl Frame {
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    pub fn pack_compact(&self) -> Vec<f32> {
        let mut packed = Vec::with_capacity(OBS + self.nodes.len() * NODE + BOARD);
        packed.extend_from_slice(&self.observation);
        packed.extend_from_slice(self.nodes.as_flattened());
        packed.extend_from_slice(&self.village);
        packed
    }

    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    pub fn pack(&self) -> Vec<f32> {
        let mut packed = Vec::with_capacity(OBS + NODES * NODE + BOARD);
        packed.extend(&self.observation);
        for node in &self.nodes {
            packed.extend(node);
        }
        packed.resize(OBS + NODES * NODE, 0.0);
        packed.extend(&self.village);
        packed
    }
}

fn node(kind: f32, side: f32, tile: usize) -> [f32; NODE] {
    let mut row = [0.0; NODE];
    row[..4].copy_from_slice(&[kind, side, tile as f32, 0.0]);
    row
}

fn known(state: &GameState, index: i32, pov: i32) -> bool {
    state
        .tiles
        .get(&index)
        .is_some_and(|tile| tile.explorers.contains(&pov))
}

pub(super) fn hidden_enemies(state: &GameState, pov: i32) -> Vec<usize> {
    state
        .tribes
        .get(&(3 - pov))
        .into_iter()
        .flat_map(|t| &t.units)
        .filter(|u| !known(state, u.coords.idx, pov))
        .map(|u| u.coords.idx as usize)
        .collect()
}

pub fn frame(game: &Game, pov: i32, labels: bool) -> Result<Frame, String> {
    let observed = polyfish::research::observation(game, pov);
    observed_frame(game, &observed.state, pov, labels)
}

pub fn observed_frame(
    game: &Game,
    view: &GameState,
    pov: i32,
    labels: bool,
) -> Result<Frame, String> {
    let mut observation = features::observation(view, pov).ok_or("graph expects an 11×11 board")?;
    if observation.len() != OBS {
        return Err("base observation width changed".into());
    }
    for idx in 0..BOARD {
        if !known(view, idx as i32, pov) {
            for channel in 0..8 {
                observation[channel * BOARD + idx] = 0.0;
            }
        }
    }
    let mut nodes = vec![node(1.0, 1.0, BOARD), node(1.0, -1.0, BOARD)];
    let own = view.tribes.get(&pov);
    let strategic = own.map_or([0.0; STRATEGIC], |tribe| {
        [
            tribe.stars as f32 / 30.0,
            get_tribe_spt(view, tribe) as f32 / 20.0,
            tribe.cities.len() as f32 / 10.0,
            tribe.units.len() as f32 / 20.0,
        ]
    });
    nodes[0][4..8].copy_from_slice(&strategic);
    nodes[0][8] = view.settings.turn as f32 / 30.0;
    nodes[0][9] = f32::from(view.settings.current_player_turn_id == pov);
    nodes[0][10] = 1.0;
    nodes[0][11] = own.map_or(0.0, |t| t.score as f32 / 2000.0);

    for (side, id) in [pov, 3 - pov].into_iter().enumerate() {
        let Some(tribe) = view.tribes.get(&id) else {
            continue;
        };
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let mut cities: Vec<_> = tribe
            .cities
            .iter()
            .filter(|city| known(view, city.idx, pov))
            .collect();
        cities.sort_by_key(|city| city.idx);
        for city in cities {
            let mut row = node(2.0, sign, city.idx as usize);
            row[4] = city.level as f32 / 10.0;
            row[5] = f32::from(city.has_walls());
            if side == 0 {
                row[6] = city.production as f32 / 20.0;
                row[7] = city.progress as f32 / 10.0;
                row[8] = f32::from(city.connected_to_capital);
                row[9] = 1.0;
            }
            row[12] = (side + 1) as f32;
            nodes.push(row);
        }

        let techs: Vec<_> = TechnologyType::iter()
            .filter(|&tech| (0..128).contains(&(tech as i32)))
            .collect();
        let mut ids = [0; 128];
        for (i, &tech) in techs.iter().enumerate() {
            ids[tech as usize] = nodes.len() + i + 1;
        }
        for tech in techs {
            let setting = get_technology_setting(tech);
            let mut row = node(3.0, sign, BOARD);
            row[3] = tech as i32 as f32;
            row[4] = setting.tier.unwrap_or(0) as f32 / 3.0;
            if side == 0 {
                row[5] = f32::from(
                    tribe
                        .tech_vanilla
                        .iter()
                        .any(|t| t.tech_type == tech && t.discovered),
                );
                row[6] = 1.0;
            }
            row[12] = (side + 1) as f32;
            row[13] = setting
                .requires
                .and_then(|t| ids.get(t as usize))
                .copied()
                .unwrap_or(0) as f32;
            nodes.push(row);
        }
    }
    if nodes.len() > NODES {
        return Err(format!("graph has {} nodes, capacity {NODES}", nodes.len()));
    }
    let enemy = labels.then(|| hidden_enemies(&game.state, pov));
    Ok(Frame {
        observation,
        nodes,
        village: vec![0.0; BOARD],
        strategic,
        enemy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SeedEntry, seed_game};

    #[test]
    fn graph_input_ignores_hidden_enemy_state() {
        let game = seed_game(
            SeedEntry {
                seed: 44,
                tribes: None,
            },
            8,
        );
        let pov = game.current_player_id();
        let mut altered = game.clone();
        let hidden = hidden_enemies(&game.state, pov);
        assert!(!hidden.is_empty());
        let enemy = altered.state.tribes.get_mut(&(3 - pov)).unwrap();
        enemy.stars += 100;
        for unit in &mut enemy.units {
            if hidden.contains(&(unit.coords.idx as usize)) {
                unit.health = 1.0;
            }
        }
        let first = frame(&game, pov, false).unwrap();
        let second = frame(&altered, pov, false).unwrap();
        assert_eq!(first.observation, second.observation);
        assert_eq!(first.nodes, second.nodes);
        assert_eq!(first.strategic, second.strategic);
    }
}
