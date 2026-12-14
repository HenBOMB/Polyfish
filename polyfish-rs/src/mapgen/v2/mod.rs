//! Reserve starting sites and shorelines before filling mutable plots.

use super::{MapGenSettings, MapgenProfile, board, players, quota::reserve, start_board};
use crate::coords::Coords;
use crate::dotnet_rng::DotNetRandom;
use crate::states::{GameState, ResourceState, StructureState, TileState};
use crate::types::{MapType, ResourceType, StructureType, TerrainType, TribeType};

mod distribution;
mod geography;
mod terrain;
mod water_shapes;

pub(crate) fn offshore_site(
    kind: MapType,
    width: i32,
    players: usize,
    symmetric: bool,
    x: i32,
    y: i32,
) -> bool {
    match kind {
        MapType::Pangea => water_shapes::offshore(width, players, symmetric, x, y),
        MapType::Continents => geography::offshore(width, symmetric, x, y),
        _ => false,
    }
}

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
    kind: MapType,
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
    fn dry(width: i32, crowded: bool, symmetric: bool) -> Self {
        let middle = 2 + width / 3;
        let high = if symmetric {
            width - 3
        } else if crowded {
            2 + 2 * (width / 3)
        } else {
            2 + width / 2
        };
        Self {
            x0: 2,
            x1: high,
            middle,
            y0: 2,
            y1: high,
        }
    }

    fn axes(width: i32, crowded: bool, symmetric: bool, kind: MapType) -> Self {
        match kind {
            MapType::Drylands => Self::dry(width, crowded, symmetric),
            MapType::Continents => {
                let depth = (width + 2) / 4;
                Self {
                    x0: 2,
                    x1: width - 3,
                    middle: width / 2,
                    y0: depth - 1,
                    y1: width - depth,
                }
            }
            MapType::Pangea | MapType::None => {
                let (x, y) = match width {
                    11 => (2, 2),
                    14 => (2, 3),
                    16 | 18 => (2, 4),
                    20 => (3, 4),
                    _ => (6, 4),
                };
                Self {
                    x0: x,
                    x1: width - 1 - x,
                    middle: width / 2,
                    y0: y,
                    y1: width - 1 - y,
                }
            }
            _ => {
                let high = if crowded {
                    2 + 2 * (width / 3)
                } else if width == 11 && !symmetric {
                    7
                } else {
                    width - 3
                };
                Self {
                    x0: 2,
                    x1: high,
                    middle: 2 + width / 3,
                    y0: 2,
                    y1: high,
                }
            }
        }
    }

    fn new(width: i32, crowded: bool, symmetric: bool, draw: i32, kind: MapType) -> Self {
        let f = Self::axes(width, crowded, symmetric, kind);
        let (x0, x1) = if draw % 2 == 0 {
            (f.x0, f.x1)
        } else {
            (f.x1, f.x0)
        };
        let (y0, y1) = if draw % 4 < 2 {
            (f.y0, f.y1)
        } else {
            (f.y1, f.y0)
        };
        Self {
            x0,
            x1,
            middle: f.middle,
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
    fn line(kind: MapType, pos: Coords, w: i32, fish: bool, extra: bool) -> (i32, i32) {
        let upper = pos.y * 2 < w;
        let inward = if upper { w } else { 0 - w };
        match kind {
            MapType::WaterWorld | MapType::Archipelago => {
                let channel = if pos.x > 2 + w / 3 { -1 } else { 1 };
                let dx = if fish {
                    channel
                } else if extra {
                    0 - channel
                } else {
                    0
                };
                (dx, w)
            }
            MapType::Pangea | MapType::None => {
                let dy = if fish {
                    0 - inward
                } else if extra {
                    inward
                } else {
                    0
                };
                (dy, 1)
            }
            MapType::Drylands => (if extra { 0 - w } else { 0 }, 1),
            _ => {
                let dy = if fish {
                    inward
                } else if extra {
                    0 - inward
                } else {
                    0
                };
                (dy, 1)
            }
        }
    }

    fn new(
        tribe: TribeType,
        center: i32,
        width: i32,
        reflect: bool,
        previous: ResourceType,
        kind: MapType,
    ) -> Self {
        let mut start = reserve::for_sites(center, center - 1, center + 1, tribe);
        let same = start.resource == previous;
        let pos = Coords::from_index(center, width);
        let (shift, step) = Self::line(
            kind,
            pos,
            width,
            matches!(start.terrain, TerrainType::Water),
            reflect & !same,
        );
        let mid = center + shift;
        let gap = if reflect & same { 0 - step } else { step };
        start.first = mid - gap;
        start.second = mid + gap;
        Self { tribe, start }
    }
}

impl Plan {
    fn choose(cfg: &MapGenSettings, width: i32, draw: i32) -> Self {
        let area = width * width;
        let n = cfg.tribes.len();
        let symmetric = cfg.symmetric && n == 2;
        let frame = Frame::new(width, n >= 5, symmetric, draw, cfg.map_type);
        let mut homes = Vec::with_capacity(n);
        let mut capitals = Vec::with_capacity(n);
        let mut previous = ResourceType::None;
        while homes.len() < n {
            let i = homes.len();
            let center = frame.site(width, i);
            let home = Home::new(
                cfg.tribes[i],
                center,
                width,
                symmetric && i == 1,
                previous,
                cfg.map_type,
            );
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
            kind: cfg.map_type,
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
            let plot = self.output(fields, key);
            let tile = TileState {
                coords: Coords::from_index(key, self.width),
                terrain_type: plot.ground,
                climate: match plot.ground {
                    TerrainType::Water | TerrainType::Ocean => TribeType::Nature,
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

pub(crate) fn generate(cfg: &MapGenSettings, profile: MapgenProfile) -> Option<GameState> {
    let width = cfg.size.get_size();
    if cfg.tribes.len() > 6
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
#[cfg(test)]
mod water_tests;
