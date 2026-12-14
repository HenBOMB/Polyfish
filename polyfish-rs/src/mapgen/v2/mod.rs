//! Constructive Drylands maps. Public routing stays in V1 until cutover.

use super::{MapGenSettings, MapgenProfile, board, players, quota::reserve, start_board};
use crate::coords::Coords;
use crate::dotnet_rng::DotNetRandom;
use crate::states::{GameState, ResourceState, StructureState, TileState};
use crate::types::{MapType, ResourceType, StructureType, TerrainType, TribeType};

mod distribution;
mod terrain;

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

type Fields = [Plot; 900];

struct Home {
    tribe: TribeType,
    start: reserve::Start,
}

struct Plan {
    width: i32,
    area: i32,
    last: i32,
    homes: Vec<Home>,
    capitals: Vec<Coords>,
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

struct Frame {
    x0: i32,
    x1: i32,
    middle: i32,
    y0: i32,
    y1: i32,
}

impl Frame {
    fn new(width: i32, crowded: bool, symmetric: bool, draw: i32) -> Self {
        let middle = 2 + width / 3;
        let high = if symmetric {
            width - 3
        } else if crowded {
            2 + 2 * (width / 3)
        } else {
            2 + width / 2
        };
        let (x0, x1) = if draw % 2 == 0 { (2, high) } else { (high, 2) };
        let (y0, y1) = if draw % 4 < 2 { (2, high) } else { (high, 2) };
        Self {
            x0,
            x1,
            middle,
            y0,
            y1,
        }
    }

    fn site(&self, width: i32, seat: usize) -> i32 {
        let (x, y) = match seat {
            0 => (self.x0, self.y0),
            1 => (self.x1, self.y1),
            2 => (self.x0, self.y1),
            3 => (self.x1, self.y0),
            4 => (self.middle, self.y0),
            _ => (self.middle, self.y1),
        };
        y * width + x
    }
}

impl Home {
    fn new(
        tribe: TribeType,
        center: i32,
        width: i32,
        reflect: bool,
        previous: ResourceType,
    ) -> Self {
        let mut start = reserve::for_sites(center, center - 1, center + 1, tribe);
        if reflect {
            if start.resource == previous {
                start.first = center + 1;
                start.second = center - 1;
            } else {
                start.first = center - width - 1;
                start.second = center - width + 1;
            }
        }
        Self { tribe, start }
    }
}

impl Plan {
    fn choose(cfg: &MapGenSettings, width: i32, draw: i32) -> Self {
        let area = width * width;
        let n = cfg.tribes.len();
        let symmetric = cfg.symmetric && n == 2;
        let frame = Frame::new(width, n >= 5, symmetric, draw);
        let mut homes = Vec::with_capacity(n);
        let mut capitals = Vec::with_capacity(n);
        let mut previous = ResourceType::None;
        while homes.len() < n {
            let i = homes.len();
            let center = frame.site(width, i);
            let home = Home::new(cfg.tribes[i], center, width, symmetric && i == 1, previous);
            previous = home.start.resource;
            homes.push(home);
            capitals.push(Coords::from_index(center, width));
        }
        Self {
            width,
            area,
            last: area - 1,
            homes,
            capitals,
            symmetric,
            lights: cfg.version >= 114,
        }
    }

    #[cfg(test)]
    fn duel(a: TribeType, b: TribeType, symmetric: bool, version: i32, draw: i32) -> Self {
        Self::choose(
            &MapGenSettings {
                tribes: vec![a, b],
                symmetric,
                version,
                ..Default::default()
            },
            11,
            draw,
        )
    }

    fn direct(&self, key: i32) -> Option<Plot> {
        let mut i = 0;
        while i < self.homes.len() {
            if let Some(plot) = self.homes[i].reserved(key) {
                return Some(plot);
            }
            i += 1;
        }
        None
    }

    fn reserved(&self, key: i32) -> Option<Plot> {
        if let Some(plot) = self.direct(key) {
            return Some(plot);
        }
        if self.symmetric {
            if let Some(mut plot) = self.direct(self.last - key) {
                plot.climate = self.opposite(plot.climate);
                return Some(plot);
            }
        }
        None
    }

    fn opposite(&self, tribe: TribeType) -> TribeType {
        if self.homes.len() != 2 {
            return tribe;
        }
        if tribe == self.homes[0].tribe {
            self.homes[1].tribe
        } else {
            self.homes[0].tribe
        }
    }

    // A symmetric pair has a single mutable slot. Reservations never live in that layer.
    fn slot(&self, key: i32) -> i32 {
        if self.symmetric && key > self.last / 2 {
            self.last - key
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
        let mut layout = board::Layout::new(self.area as usize);
        let mut key = 0;
        while key < self.area {
            let plot = self.read(fields, key);
            let tile = TileState {
                coords: Coords::from_index(key, self.width),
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
        let prepared = board::prepare(cfg, profile, layout, &self.capitals, self.symmetric);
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

// These primes are coprime to every board area and spread short passes across rows.
struct Order {
    offset: i32,
    stride: i32,
}

impl Order {
    fn draw(rng: &mut DotNetRandom, p: &Plan) -> Self {
        let offset = rng.internal_sample() % p.area;
        let stride = if rng.internal_sample() % 2 == 0 {
            149
        } else {
            541
        };
        Self { offset, stride }
    }

    fn at(&self, step: i32, area: i32) -> i32 {
        (self.offset + step * self.stride) % area
    }
}

pub(crate) fn drylands(cfg: &MapGenSettings, profile: MapgenProfile) -> Option<GameState> {
    let width = cfg.size.get_size();
    if !matches!(cfg.map_type, MapType::Drylands)
        || cfg.tribes.len() > 6
        || !profile.supports(width, cfg.map_type, cfg.tribes.len(), cfg.symmetric)
    {
        return None;
    }
    let mut rng = DotNetRandom::new(start_board::rng_seed(cfg.seed));
    let plan = Plan::choose(cfg, width, rng.internal_sample());
    let mut fields = plan.biomes(&mut rng);
    plan.villages(&mut fields, profile, &mut rng);
    plan.resources(&mut fields, &mut rng);
    plan.balance(&mut fields, &mut rng);
    plan.ruins(&mut fields, &mut rng);
    Some(plan.finish(&fields, cfg, profile))
}

#[cfg(test)]
mod roster_tests;
#[cfg(test)]
mod tests;
