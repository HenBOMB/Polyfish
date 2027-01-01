use super::{GameState, Goal, StructureType};

pub(super) fn distance(a: i32, b: i32) -> i32 {
    (a % 11 - b % 11).abs() + (a / 11 - b / 11).abs()
}

pub(super) fn catalog(state: &GameState, pov: i32) -> Vec<Goal> {
    let mut zones = Vec::new();
    let units = state.tribes.get(&pov).map(|t| &t.units);
    for (&tile, structure) in &state.structures {
        let Some(structure) = structure else { continue };
        if !matches!(
            structure.structure_type,
            StructureType::Village | StructureType::Ruin
        ) {
            continue;
        }
        if !state
            .tiles
            .get(&tile)
            .is_some_and(|t| t.explorers.contains(&pov) && t.owner != pov)
        {
            continue;
        }
        let d = units.map_or(100, |u| {
            u.iter()
                .map(|u| distance(u.coords.idx, tile))
                .min()
                .unwrap_or(100)
        });
        if !units.is_some_and(|u| u.iter().any(|u| u.coords.idx == tile)) {
            zones.push((0, d, tile));
        }
    }
    if let Some(enemy) = state
        .tribes
        .get(&(3 - pov))
        .filter(|_| std::env::var("POLYFISH_PILOT_ATTACK_GOALS").as_deref() == Ok("1"))
    {
        for city in &enemy.cities {
            let tile = city.idx;
            if !state
                .tiles
                .get(&tile)
                .is_some_and(|t| t.explorers.contains(&pov))
                || units.is_some_and(|u| u.iter().any(|u| u.coords.idx == tile))
            {
                continue;
            }
            let d = units.map_or(100, |u| {
                u.iter()
                    .map(|u| distance(u.coords.idx, tile))
                    .min()
                    .unwrap_or(100)
            });
            zones.push((1, d, tile));
        }
    }
    for (&tile, cell) in &state.tiles {
        if !cell.explorers.contains(&pov) || cell.owner == pov {
            continue;
        }
        let x = tile % 11;
        let y = tile / 11;
        let neighbours = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
        let frontier = neighbours.into_iter().any(|(nx, ny)| {
            nx >= 0
                && ny >= 0
                && nx < 11
                && ny < 11
                && !state
                    .tiles
                    .get(&(ny * 11 + nx))
                    .is_some_and(|t| t.explorers.contains(&pov))
        });
        if frontier && !units.is_some_and(|u| u.iter().any(|u| u.coords.idx == tile)) {
            let d = units.map_or(100, |u| {
                u.iter()
                    .map(|u| distance(u.coords.idx, tile))
                    .min()
                    .unwrap_or(100)
            });
            zones.push((2, d, tile));
        }
    }
    zones.sort_unstable();
    let selected = diverse_zones(&zones);
    let mut goals: Vec<Goal> = selected
        .into_iter()
        .map(|tile| Goal {
            kind: 0,
            tile,
            reserve: 0,
        })
        .collect();
    if let Some(tribe) = state.tribes.get(&pov) {
        let visible_enemies = state
            .tribes
            .get(&(3 - pov))
            .map(|t| t.units.as_slice())
            .unwrap_or(&[]);
        let mut threatened = Vec::new();
        for city in &tribe.cities {
            let threat = visible_enemies
                .iter()
                .map(|u| distance(u.coords.idx, city.idx))
                .min();
            if let Some(threat) = threat.filter(|&d| d <= 4) {
                threatened.push((threat, city.idx));
            }
        }
        threatened.sort_unstable();
        goals.extend(threatened.into_iter().take(2).map(|(_, tile)| Goal {
            kind: 1,
            tile,
            reserve: 0,
        }));
        if goals.is_empty() {
            if let Some(city) = tribe.cities.first() {
                goals.push(Goal {
                    kind: 1,
                    tile: city.idx,
                    reserve: 0,
                });
            }
        }
        goals.push(Goal {
            kind: 2,
            tile: -1,
            reserve: tribe.stars,
        });
    }
    goals
}

fn diverse_zones(zones: &[(i32, i32, i32)]) -> Vec<i32> {
    let mut selected: Vec<i32> = Vec::new();
    for category in [Some(0), Some(1), Some(2), None] {
        for &(kind, _, tile) in zones {
            if category.is_some_and(|category| category != kind)
                || selected.iter().any(|&prior| {
                    (prior % 11 - tile % 11).abs() <= 1 && (prior / 11 - tile / 11).abs() <= 1
                })
            {
                continue;
            }
            selected.push(tile);
            if selected.len() == 4 {
                return selected;
            }
            if category.is_some() {
                break;
            }
        }
    }
    selected
}

#[cfg(test)]
#[test]
fn spaced_frontier_survives_four_higher_priority_targets() {
    let zones = [
        (0, 1, 0),
        (0, 2, 3),
        (0, 3, 6),
        (0, 4, 9),
        (2, 1, 1),
        (2, 2, 70),
    ];
    assert_eq!(diverse_zones(&zones), vec![0, 70, 3, 6]);
}

pub(super) fn goal_reached(state: &GameState, pov: i32, goal: &Goal) -> bool {
    let Some(tribe) = state.tribes.get(&pov) else {
        return false;
    };
    match goal.kind {
        0 => tribe.units.iter().any(|u| u.coords.idx == goal.tile),
        1 => tribe.cities.iter().any(|c| c.idx == goal.tile),
        2 => tribe.stars >= goal.reserve,
        _ => false,
    }
}
