//! Constructive Tiny Drylands duels. Public routing stays in V1 until cutover.

use super::{MapGenSettings, MapgenProfile, board, players, quota::reserve, start_board};
use crate::coords::Coords;
use crate::dotnet_rng::DotNetRandom;
use crate::states::{GameState, ResourceState, StructureState, TileState};
use crate::types::{MapSize, MapType, ResourceType, StructureType, TerrainType, TribeType};

mod distribution;
mod terrain;

const WIDTH: i32 = 11;
const AREA: i32 = WIDTH * WIDTH;
const LAST: i32 = AREA - 1;

#[derive(Clone, Copy)]
enum Feature {
    Empty,
    Village,
    Resource(ResourceType),
    Ruin,
    Lighthouse,
}

#[derive(Clone, Copy)]
struct Plot {
    ground: TerrainType,
    climate: TribeType,
    feature: Feature,
}

type Fields = [Plot; AREA as usize];

struct Home {
    tribe: TribeType,
    start: reserve::Start,
}

struct Plan {
    first: Home,
    second: Home,
    symmetric: bool,
    lights: bool,
}

impl Home {
    fn reserved(&self, key: i32) -> Option<Plot> {
        let start = &self.start;
        if key == start.capital {
            Some(Plot {
                ground: TerrainType::Field,
                climate: self.tribe,
                feature: Feature::Village,
            })
        } else if (key == start.first && start.count >= 1)
            || (key == start.second && start.count >= 2)
        {
            Some(Plot {
                ground: start.terrain,
                climate: self.tribe,
                feature: Feature::Resource(start.resource),
            })
        } else {
            None
        }
    }
}

impl Plan {
    fn choose(a: TribeType, b: TribeType, symmetric: bool, version: i32, draw: i32) -> Self {
        // Opposite Tiny quadrants. A symmetric second capital rotates around the board center.
        let (left, right) = match draw % 4 {
            0 => (24, 84),
            1 => (29, 79),
            2 => (79, 29),
            _ if symmetric => (96, 24),
            _ => (84, 24),
        };
        let right = if symmetric { LAST - left } else { right };
        let first = reserve::for_sites(left, left - 1, left + 1, a);
        let mut second = reserve::for_sites(right, right - WIDTH - 1, right - WIDTH + 1, b);
        if symmetric && first.resource == second.resource {
            second.first = LAST - first.first;
            second.second = LAST - first.second;
        }
        Self {
            first: Home {
                tribe: a,
                start: first,
            },
            second: Home {
                tribe: b,
                start: second,
            },
            symmetric,
            lights: version >= 114,
        }
    }

    fn direct(&self, key: i32) -> Option<Plot> {
        match self.first.reserved(key) {
            Some(plot) => Some(plot),
            None => self.second.reserved(key),
        }
    }

    fn reserved(&self, key: i32) -> Option<Plot> {
        if let Some(plot) = self.direct(key) {
            return Some(plot);
        }
        if self.symmetric {
            if let Some(mut plot) = self.direct(LAST - key) {
                plot.climate = self.opposite(plot.climate);
                return Some(plot);
            }
        }
        if self.lights && matches!(key, 0 | 10 | 110 | 120) {
            return Some(Plot {
                ground: TerrainType::Field,
                climate: TribeType::Nature,
                feature: Feature::Lighthouse,
            });
        }
        None
    }

    fn opposite(&self, tribe: TribeType) -> TribeType {
        if tribe == self.first.tribe {
            self.second.tribe
        } else {
            self.first.tribe
        }
    }

    // A symmetric pair has a single mutable slot. Reservations never live in that layer.
    fn slot(&self, key: i32) -> i32 {
        if self.symmetric && key > LAST / 2 {
            LAST - key
        } else {
            key
        }
    }

    fn read(&self, fields: &Fields, key: i32) -> Plot {
        if let Some(plot) = self.reserved(key) {
            return plot;
        }
        let slot = self.slot(key);
        let mut plot = fields[slot as usize];
        if slot != key {
            plot.climate = self.opposite(plot.climate);
        }
        plot
    }

    fn finish(&self, fields: &Fields, cfg: &MapGenSettings, profile: MapgenProfile) -> GameState {
        let mut layout = board::Layout::new(AREA as usize);
        let mut key = 0;
        while key < AREA {
            let plot = self.read(fields, key);
            let tile = TileState {
                coords: Coords::from_index(key, WIDTH),
                terrain_type: plot.ground,
                climate: match plot.ground {
                    TerrainType::Water => TribeType::Nature,
                    _ => super::tribe_to_climate(plot.climate),
                },
                ..TileState::default()
            };
            let (structure, resource) = contents(plot.feature);
            layout.push(tile, structure, resource);
            key += 1;
        }
        let capitals = [
            Coords::from_index(self.first.start.capital, WIDTH),
            Coords::from_index(self.second.start.capital, WIDTH),
        ];
        let prepared = board::prepare(cfg, profile, layout, &capitals, self.symmetric);
        players::finish(prepared, &cfg.tribes)
    }
}

fn contents(feature: Feature) -> (Option<StructureState>, Option<ResourceState>) {
    let structure_type = match feature {
        Feature::Empty => return (None, None),
        Feature::Resource(resource_type) => return (None, Some(ResourceState { resource_type })),
        Feature::Village => StructureType::Village,
        Feature::Ruin => StructureType::Ruin,
        Feature::Lighthouse => StructureType::Lighthouse,
    };
    (
        Some(StructureState {
            structure_type,
            ..StructureState::default()
        }),
        None,
    )
}

// Any stride from 1 to 10 is coprime to 11², so a pass visits every index exactly once.
struct Order {
    offset: i32,
    stride: i32,
}

impl Order {
    fn draw(rng: &mut DotNetRandom) -> Self {
        Self {
            offset: rng.internal_sample() % AREA,
            stride: rng.internal_sample() % (WIDTH - 1) + 1,
        }
    }

    fn at(&self, step: i32) -> i32 {
        (self.offset + step * self.stride) % AREA
    }
}

pub(crate) fn tiny_duel(cfg: &MapGenSettings, profile: MapgenProfile) -> Option<GameState> {
    if !matches!(cfg.size, MapSize::Tiny)
        || !matches!(cfg.map_type, MapType::Drylands)
        || cfg.tribes.len() != 2
        || (cfg.symmetric && !matches!(profile, MapgenProfile::Legacy))
    {
        return None;
    }
    let mut rng = DotNetRandom::new(start_board::rng_seed(cfg.seed));
    let plan = Plan::choose(
        cfg.tribes[0],
        cfg.tribes[1],
        cfg.symmetric,
        cfg.version,
        rng.internal_sample(),
    );
    let mut fields = plan.biomes(&mut rng);
    plan.villages(&mut fields, profile, &mut rng);
    plan.resources(&mut fields, &mut rng);
    plan.balance(&mut fields, &mut rng);
    plan.ruins(&mut fields, &mut rng);
    Some(plan.finish(&fields, cfg, profile))
}

#[cfg(test)]
mod tests;
