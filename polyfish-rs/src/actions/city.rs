//! City-related actions (population, territory)

use crate::{PlayerId, StructureType};
use crate::actions::discovery::discover_tiles;
use crate::actions::{UndoCallback, chain_undos};
use crate::coords::Coords;
use crate::functions::get_structure_type_at;
use crate::states::GameState;

/// Add population to a city
///
/// This handles:
/// - Adding population
/// - Leveling up if threshold reached
/// - Generating rewards (stubbed for now)
/// - Updating score
pub fn add_population(state: &mut GameState, city_tile_idx: i32, amount: i32) -> UndoCallback {
    let pov_id = state.settings.current_player_turn_id;

    // Find the city. Capture only the fields this function mutates — a
    // whole-struct clone would clobber sibling undos (e.g. the
    // connected_to_capital restore in update_capital_connections) when
    // chained in the same move.
    let (city_idx, old_population, old_progress, old_level, old_production) = {
        let tribe = match state.tribes.get(&pov_id) {
            Some(t) => t,
            None => return Box::new(|_| {}),
        };
        match tribe
            .cities
            .iter()
            .enumerate()
            .find(|(_, c)| c.idx == city_tile_idx)
        {
            Some((idx, c)) => (idx, c.population, c.progress, c.level, c.production),
            None => return Box::new(|_| {}),
        }
    };

    let mut undos: Vec<UndoCallback> = Vec::new();

    // Update city
    if let Some(tribe) = state.tribes.get_mut(&pov_id) {
        if let Some(city) = tribe.cities.get_mut(city_idx) {
            city.population += amount;
            city.progress += amount;

            // println!("City at {} progress {}", city_tile_idx, city.progress);

            // Capture old structure level for undo
            let old_struct_level = state
                .structures
                .get(&city_tile_idx)
                .and_then(|s| s.as_ref())
                .map(|s| s.level);

            // Incremental score: 5 per population point
            let pop_score_gain = amount * crate::score::CITY_POPULATION_SCORE;
            tribe.score += pop_score_gain;

            let mut total_score = pop_score_gain;

            while city.progress >= city.level + 1 {
                let next = city.level + 1;
                city.level += 1;
                city.progress -= next;
                city.production += 1; // Level up bonus

                // Update structure level if it exists
                if let Some(Some(struct_state)) = state.structures.get_mut(&city_tile_idx) {
                    struct_state.level += 1;
                }

                // Level up is worth 50 points
                let lvl_score_gain = crate::score::CITY_LEVEL_UP_SCORE;
                tribe.score += lvl_score_gain;
                total_score += lvl_score_gain;

                // println!(
                //     "City at {} leveled up to level {}",
                //     city_tile_idx, city.level
                // );
            }

            while city.progress < 0 && city.level > 1 {
                city.progress += city.level;
                city.level -= 1;
                city.production = (city.production - 1).max(1);

                // Update structure level if it exists
                if let Some(Some(struct_state)) = state.structures.get_mut(&city_tile_idx) {
                    struct_state.level = struct_state.level.saturating_sub(1).max(1);
                }

                // Level down removes the 50 point bonus
                let lvl_score_loss = crate::score::CITY_LEVEL_UP_SCORE;
                tribe.score -= lvl_score_loss;
                total_score -= lvl_score_loss;
            }

            if total_score != 0 {
                undos.push(Box::new(move |s: &mut GameState| {
                    if let Some(t) = s.tribes.get_mut(&pov_id) {
                        t.score -= total_score;
                    }
                    // Restore structure level
                    if let Some(old_lvl) = old_struct_level {
                        if let Some(Some(st)) = s.structures.get_mut(&city_tile_idx) {
                            st.level = old_lvl;
                        }
                    }
                }));
            }
            // No level up = NO score awarded (matching TS behavior)
        }
    }

    // Restore city state on undo (only the fields mutated above)
    undos.push(Box::new(move |s: &mut GameState| {
        if let Some(tribe) = s.tribes.get_mut(&pov_id) {
            if let Some(city) = tribe.cities.get_mut(city_idx) {
                city.population = old_population;
                city.progress = old_progress;
                city.level = old_level;
                city.production = old_production;
            }
        }
    }));

    chain_undos(undos)
}

/// Claim territory for a city
pub fn claim_territory(
    state: &mut GameState,
    territory: &[i32],
    city_tile_idx: i32,
    force: bool,
) -> UndoCallback {
    let pov_id = state.settings.current_player_turn_id;
    let city_coords = Coords::from_index(city_tile_idx, state.settings.size);

    let tiles_to_claim: Vec<i32> = if !force {
        territory
            .iter()
            .cloned()
            .filter(|&idx| {
                state.tiles.get(&idx).is_some_and(|tile| tile.owner == 0)
                    && (idx == city_tile_idx
                        || get_structure_type_at(state, idx) != Some(StructureType::Village))
            })
            .collect()
    } else {
        territory.to_vec()
    };

    if tiles_to_claim.is_empty() {
        return Box::new(|_| {});
    }

    // Claim tiles
    let mut old_owners: Vec<(i32, i32, Option<Coords>)> = Vec::with_capacity(tiles_to_claim.len());

    for &idx in &tiles_to_claim {
        if let Some(tile) = state.tiles.get_mut(&idx) {
            old_owners.push((idx, tile.owner, tile.ruling_city_coords.clone()));
            tile.owner = pov_id;
            tile.ruling_city_coords = Some(city_coords.clone());
        }
    }

    // Update city's own territory list
    let mut added_indices = Vec::new();
    let mut city_idx_in_tribe = None;
    if let Some(tribe) = state.tribes.get_mut(&pov_id) {
        if let Some(pos) = tribe.cities.iter().position(|c| c.idx == city_tile_idx) {
            let city = &mut tribe.cities[pos];
            for &idx in &tiles_to_claim {
                if !city._territory.contains(&idx) {
                    city._territory.push(idx);
                    added_indices.push(idx);
                }
            }
            city_idx_in_tribe = Some(pos);
        }
    }

    // Score the ownership *transitions*: each tile is worth 20 plus whatever
    // structure stands on it, and only tiles that changed hands move score.
    // The recompute reads the same per-tile value off tile ownership (#40).
    let mut score_gain = 0;
    let mut old_owner_deductions: Vec<(PlayerId, i32)> = Vec::new();
    for (idx, owner, _coords) in &old_owners {
        if *owner == pov_id {
            continue;
        }
        let tile_score = crate::score::get_tile_score(state, *idx);
        score_gain += tile_score;
        if *owner != 0 {
            old_owner_deductions.push((*owner, tile_score));
        }
    }
    if let Some(tribe) = state.tribes.get_mut(&pov_id) {
        tribe.score += score_gain;
    }
    for (owner, amount) in &old_owner_deductions {
        if let Some(old_tribe) = state.tribes.get_mut(owner) {
            old_tribe.score -= amount;
        }
    }

    let num_newly_added = added_indices.len();
    Box::new(move |s| {
        // Undo score
        if let Some(tribe) = s.tribes.get_mut(&pov_id) {
            tribe.score -= score_gain;
        }

        // Restore old owner scores
        for (owner, amount) in old_owner_deductions {
            if let Some(tribe) = s.tribes.get_mut(&owner) {
                tribe.score += amount;
            }
        }

        // Restore city's own territory list
        if let Some(tribe_idx) = city_idx_in_tribe {
            if let Some(tribe) = s.tribes.get_mut(&pov_id) {
                if let Some(city) = tribe.cities.get_mut(tribe_idx) {
                    // Remove the last N indices that were added
                    let new_len = city._territory.len().saturating_sub(num_newly_added);
                    city._territory.truncate(new_len);
                }
            }
        }

        // Restore tiles
        for (idx, owner, ruling_coords) in old_owners {
            if let Some(tile) = s.tiles.get_mut(&idx) {
                tile.owner = owner;
                tile.ruling_city_coords = ruling_coords;
            }
        }
    })
}

/// Capture a city or village
pub fn capture_city(state: &mut GameState, tile_idx: i32) -> Result<UndoCallback, String> {
    use crate::actions::units::remove_unit;
    use crate::functions::get_square_indices;
    use crate::states::CityState;
    use crate::types::TribeType;

    let pov_id = state.settings.current_player_turn_id;
    let mut undos: Vec<UndoCallback> = Vec::new();
    let tile_owner = state.tiles.get(&tile_idx).map(|t| t.owner).unwrap_or(0);

    // Case 1: Capture Enemy City
    if tile_owner > 0 && tile_owner != pov_id {
        let mut old_city: Option<CityState> = None;
        let mut old_city_idx: Option<usize> = None;

        // Remove from old tribe
        if let Some(old_tribe) = state.tribes.get_mut(&tile_owner) {
            if let Some(pos) = old_tribe.cities.iter().position(|c| c.idx == tile_idx) {
                old_city_idx = Some(pos);
                old_city = Some(old_tribe.cities.remove(pos));
            }
        }

        if let Some(mut city) = old_city {
            let city_name_old = city.name.clone();
            let old_capital_val = state
                .tiles
                .get(&tile_idx)
                .map(|t| t.capital_of)
                .unwrap_or(0);
            if state.settings.mode == crate::types::ModeType::Might
                && state.tribes.len() == 2
                && old_capital_val != 0
                && state.tribes[&tile_owner].starting_tile_coords.idx == tile_idx
            {
                let old_winner = state.settings.might_winner.replace(pov_id);
                let old_game_over = std::mem::replace(&mut state.settings._game_over, true);
                undos.push(Box::new(move |s| {
                    s.settings.might_winner = old_winner;
                    s.settings._game_over = old_game_over;
                }));
            }

            // Update city ownership and name
            city.owner = pov_id;
            let tribe_type = state
                .tribes
                .get(&pov_id)
                .map(|t| t.tribe_type)
                .unwrap_or(TribeType::None);

            city.name = format!(
                "{:?} {}",
                tribe_type,
                if old_capital_val > 0 {
                    "Capital"
                } else {
                    "City"
                }
            ).into();

            // Ownership of the city tile itself is transferred by the
            // `claim_territory` call below, so that its 20 points move with it.
            if let Some(tile) = state.tiles.get_mut(&tile_idx) {
                if tile.capital_of > 0 {
                    tile.capital_of = pov_id;
                }
            }

            // What the city itself carries: level, population and parks. Its
            // territory (and the structures on it) is moved by the
            // `claim_territory` call below, per tile (#40).
            let city_score = crate::score::get_city_transfer_score(&city);

            // Add to new owner
            if let Some(new_tribe) = state.tribes.get_mut(&pov_id) {
                new_tribe.score += city_score;
                new_tribe.cities.push(city.clone());
            }

            // Subtract from old owner (Separate borrow to avoid conflict)
            if let Some(old_tribe) = state.tribes.get_mut(&tile_owner) {
                old_tribe.score -= city_score;
            }

            // Tribe elimination check
            let is_eliminated = state
                .tribes
                .get(&tile_owner)
                .map(|t| t.cities.is_empty())
                .unwrap_or(false);

            if is_eliminated {
                // Collect unit count first to avoid borrow issues during cleanup
                let unit_count = if let Some(old_tribe) = state.tribes.get_mut(&tile_owner) {
                    old_tribe.killed_turn = state.settings.turn;
                    old_tribe.killer_id = pov_id;
                    old_tribe.units.len()
                } else {
                    0
                };

                // Remove all units
                for i in (0..unit_count).rev() {
                    undos.push(remove_unit(state, tile_owner, i, Some(pov_id), None));
                }
            }

            // Undo logic
            let c_clone = city.clone();
            undos.push(Box::new(move |s| {
                // Restore tribe status
                if let Some(ot) = s.tribes.get_mut(&tile_owner) {
                    if ot.killer_id == pov_id && ot.killed_turn == s.settings.turn {
                        ot.killer_id = 0;
                        ot.killed_turn = 0;
                    }
                }
                // Remove from new
                if let Some(nt) = s.tribes.get_mut(&pov_id) {
                    if let Some(p) = nt.cities.iter().position(|c| c.idx == c_clone.idx) {
                        // println!(
                        //     "🐛 CaptureUndo: Removing city at {} from tribe {}",
                        //     c_clone.idx, pov_id
                        // );
                        nt.cities.remove(p);
                    } else {
                        eprintln!(
                            "🐛 CaptureUndo: FAILED to find city at {} in tribe {}",
                            c_clone.idx, pov_id
                        );
                    }
                }
                // Restore tiles
                if let Some(tile) = s.tiles.get_mut(&c_clone.idx) {
                    tile.owner = tile_owner;
                    if old_capital_val > 0 {
                        tile.capital_of = tile_owner;
                    }
                }
                // Add back to old
                let mut restored = c_clone.clone();
                restored.owner = tile_owner;
                restored.name = city_name_old;

                let city_score = crate::score::get_city_transfer_score(&restored);

                // Undo score transfer - New Owner (sequential borrow)
                if let Some(nt) = s.tribes.get_mut(&pov_id) {
                    nt.score -= city_score;
                }

                // Undo score transfer and restoration - Old Owner (sequential borrow)
                if let Some(ot) = s.tribes.get_mut(&tile_owner) {
                    ot.score += city_score;
                    if let Some(pos) = old_city_idx {
                        ot.cities.insert(pos, restored);
                    } else {
                        ot.cities.push(restored);
                    }
                }
            }));

            // Claim territory — the city tile included, since older cities do
            // not list their own tile in `_territory`.
            let mut claimed = city._territory.clone();
            if !claimed.contains(&tile_idx) {
                claimed.push(tile_idx);
            }
            undos.push(claim_territory(state, &claimed, tile_idx, true));
            undos.push(discover_tiles(
                state,
                pov_id,
                None,
                Some(city._territory.clone()),
            ));

            // Refresh connections for BOTH tribes
            undos.push(crate::actions::connection::update_capital_connections(
                state, pov_id,
            ));
            undos.push(crate::actions::connection::update_capital_connections(
                state, tile_owner,
            ));
        }
    } else {
        // Case 2: Capture Neutral Village (New City)
        let territory = get_square_indices(tile_idx, 1, state.settings.size);
        let tribe_type = state
            .tribes
            .get(&pov_id)
            .map(|t| t.tribe_type)
            .unwrap_or(TribeType::None);

        let created_city = CityState {
            idx: tile_idx,
            name: format!("{:?} City", tribe_type).into(),
            population: 0,
            progress: 0,
            border_size: 1,
            connected_to_capital: false,
            level: 1,
            production: 1,
            owner: pov_id,
            rewards: Vec::new(),
            _territory: Vec::new(),
        };

        if let Some(tribe) = state.tribes.get_mut(&pov_id) {
            // New City Base (100)
            tribe.score += crate::score::CITY_BASE_SCORE;
            tribe.cities.push(created_city.clone());
        }

        undos.push(Box::new(move |s| {
            if let Some(tribe) = s.tribes.get_mut(&pov_id) {
                tribe.score -= crate::score::CITY_BASE_SCORE;
                tribe.cities.pop();
            }
        }));

        undos.push(claim_territory(state, &territory, tile_idx, false));
        undos.push(discover_tiles(state, pov_id, None, Some(territory)));

        // Refresh connection for capturer
        undos.push(crate::actions::connection::update_capital_connections(
            state, pov_id,
        ));
    }

    Ok(chain_undos(undos))
}
