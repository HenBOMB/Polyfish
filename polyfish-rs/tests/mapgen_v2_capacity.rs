//! Concrete Tiny layout witnesses for the proposed mapgen v2 rules.
//! These fixtures exercise feasibility independently of the current generator.

use polyfish::types::{MapSize, MapType, ResourceType, TerrainType, TribeType};

const WIDTH: usize = 11;
const AREA: usize = WIDTH * WIDTH;

const CONTINENTS: [&str; WIDTH] = [
    "...........",
    ".#.##.##.#.",
    ".#########.",
    ".#.##.##.#.",
    "....####...",
    ".##..#...#.",
    ".###...#...",
    ".#.##.##.#.",
    ".#########.",
    ".#.##.##.#.",
    "...........",
];

const WATER_WORLD: [&str; WIDTH] = [
    "...........",
    "..#..#..#..",
    "..#..#..#..",
    "..#..#..#..",
    "..#..#..#..",
    "..#..#..#..",
    "..#..#.....",
    "..#..#..#..",
    "..#..#..#..",
    "..#..#..#..",
    "...........",
];

const CAPITALS: [Coord; 6] = [
    Coord(2, 2),
    Coord(5, 2),
    Coord(8, 2),
    Coord(5, 8),
    Coord(8, 8),
    Coord(2, 8),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Coord(usize, usize);

impl Coord {
    fn index(self) -> usize {
        self.1 * WIDTH + self.0
    }

    fn edge_distance(self) -> usize {
        self.0.min(self.1).min(WIDTH - 1 - self.0.max(self.1))
    }

    fn distance(self, other: Self) -> usize {
        self.0.abs_diff(other.0).max(self.1.abs_diff(other.1))
    }

    fn neighbors(self, diagonals: bool) -> impl Iterator<Item = Self> {
        (-1isize..=1).flat_map(move |dy| {
            (-1isize..=1).filter_map(move |dx| {
                let steps = dx.abs() + dy.abs();
                if steps == 0 || (!diagonals && steps > 1) {
                    return None;
                }
                let x = self.0.checked_add_signed(dx)?;
                let y = self.1.checked_add_signed(dy)?;
                (x < WIDTH && y < WIDTH).then_some(Self(x, y))
            })
        })
    }
}

fn coordinates() -> impl Iterator<Item = Coord> {
    (0..AREA).map(|i| Coord(i % WIDTH, i / WIDTH))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Settlement {
    Capital(usize),
    Village,
}

#[derive(Clone, Copy)]
struct Tile {
    terrain: TerrainType,
    resource: ResourceType,
    owner: Option<usize>,
    settlement: Option<Settlement>,
}

struct Start {
    capital: Coord,
    tribe: TribeType,
    territory: Vec<Coord>,
}

struct Witness {
    tiles: [Tile; AREA],
    starts: Vec<Start>,
}

fn quota(tribe: TribeType) -> Option<(TerrainType, ResourceType, usize)> {
    use ResourceType::{Crop, Fish, Fruit, Game, Spores};
    use TerrainType::{Field, Forest, Water};
    use TribeType::*;
    Some(match tribe {
        Imperius => (Field, Fruit, 2),
        Bardur | Elyrion => (Forest, Game, 2),
        Zebasi => (Field, Crop, 1),
        Kickoo | Aquarion => (Water, Fish, 2),
        Cymanti => (Field, Spores, 2),
        _ => return Option::None,
    })
}

impl Tile {
    fn land(self) -> bool {
        matches!(self.terrain, TerrainType::Field | TerrainType::Forest)
    }
}

impl Witness {
    fn tile(&self, pos: Coord) -> Tile {
        self.tiles[pos.index()]
    }

    fn new(map_type: MapType, roster: &[TribeType]) -> Self {
        let (shape, mut villages) = match map_type {
            MapType::Continents => (CONTINENTS, vec![Coord(2, 5), Coord(5, 5)]),
            MapType::WaterWorld => (WATER_WORLD, vec![Coord(8, 5)]),
            _ => unreachable!(),
        };
        if map_type == MapType::WaterWorld && roster.len() == 5 {
            villages.push(CAPITALS[5]);
        }
        assert!(shape.iter().all(|row| row.len() == WIDTH));
        let dry = |Coord(x, y): Coord| shape[y].as_bytes()[x] == b'#';
        let mut board = Self {
            tiles: std::array::from_fn(|i| {
                let pos = Coord(i % WIDTH, i / WIDTH);
                let terrain = if dry(pos) {
                    TerrainType::Field
                } else if pos.neighbors(false).any(dry) {
                    TerrainType::Water
                } else {
                    TerrainType::Ocean
                };
                Tile {
                    terrain,
                    resource: ResourceType::None,
                    owner: None,
                    settlement: None,
                }
            }),
            starts: Vec::new(),
        };
        for pos in villages {
            board.tiles[pos.index()].settlement = Some(Settlement::Village);
        }
        for (i, (&capital, &tribe)) in CAPITALS.iter().zip(roster).enumerate() {
            let seat = i + 1;
            let territory: Vec<_> = std::iter::once(capital)
                .chain(capital.neighbors(true))
                .collect();
            for &pos in &territory {
                assert_eq!(board.tiles[pos.index()].owner.replace(seat), None);
            }
            assert_eq!(
                board.tiles[capital.index()]
                    .settlement
                    .replace(Settlement::Capital(seat)),
                None,
            );
            if let Some((terrain, resource, count)) = quota(tribe) {
                let sites: Vec<_> = capital
                    .neighbors(true)
                    .filter(|&pos| {
                        let tile = board.tile(pos);
                        if terrain == TerrainType::Water {
                            tile.terrain == TerrainType::Water
                        } else {
                            tile.land()
                        }
                    })
                    .take(count)
                    .collect();
                for pos in sites {
                    let tile = &mut board.tiles[pos.index()];
                    tile.terrain = terrain;
                    tile.resource = resource;
                }
            }
            board.starts.push(Start {
                capital,
                tribe,
                territory,
            });
        }
        board
    }

    fn check(&self, map_type: MapType, roster: &[TribeType]) {
        if map_type == MapType::Continents {
            // The crowded witness also fits the established duel land range.
            let land = self.tiles.iter().filter(|tile| tile.land()).count();
            assert!((44 * AREA..=57 * AREA).contains(&(100 * land)));
        }
        let settlements: Vec<_> = coordinates()
            .filter_map(|pos| {
                self.tile(pos)
                    .settlement
                    .map(|settlement| (pos, settlement))
            })
            .collect();
        assert_eq!(self.starts.len(), roster.len());
        assert_eq!(
            settlements
                .iter()
                .filter(|(_, s)| matches!(s, Settlement::Capital(_)))
                .count(),
            roster.len(),
        );
        assert!(settlements.iter().any(|(_, s)| *s == Settlement::Village));
        for (i, &(pos, settlement)) in settlements.iter().enumerate() {
            assert!(self.tile(pos).land(), "{settlement:?} at {pos:?}");
            match settlement {
                Settlement::Capital(_) => assert!(pos.edge_distance() >= 2),
                Settlement::Village => {
                    assert!(pos.edge_distance() >= 2);
                    assert_eq!(self.tile(pos).owner, None);
                }
            }
            for &(other, _) in &settlements[..i] {
                assert!(pos.distance(other) >= 3, "{pos:?} and {other:?}");
            }
            if map_type == MapType::WaterWorld {
                assert!(
                    pos.neighbors(false)
                        .any(|near| self.tile(near).terrain == TerrainType::Water)
                );
            }
        }
        let open_water = flood(
            coordinates().filter(|pos| pos.edge_distance() == 0),
            false,
            |pos| !self.tile(pos).land(),
        );
        for (i, (start, &tribe)) in self.starts.iter().zip(roster).enumerate() {
            let seat = i + 1;
            let capital = self.tile(start.capital);
            assert_eq!(start.tribe, tribe);
            assert_eq!(capital.settlement, Some(Settlement::Capital(seat)));
            assert_eq!(capital.owner, Some(seat));
            assert!(start.territory.contains(&start.capital));
            let owned = |pos| self.tile(pos).owner == Some(seat) && start.territory.contains(&pos);
            let neighbors: Vec<_> = start
                .capital
                .neighbors(true)
                .filter(|&pos| owned(pos))
                .collect();
            if let Some((terrain, resource, count)) = quota(start.tribe) {
                let matching = neighbors.iter().filter(|&&pos| {
                    let tile = self.tile(pos);
                    tile.terrain == terrain
                        && tile.resource == resource
                        && tile.settlement.is_none()
                });
                assert!(
                    matching.count() >= count,
                    "{map_type:?}, {roster:?}, seat {seat}"
                );
            }
            if map_type == MapType::WaterWorld {
                assert!(start.capital.neighbors(false).any(|pos| {
                    owned(pos)
                        && self.tile(pos).terrain == TerrainType::Water
                        && open_water[pos.index()]
                }));
            }
        }
        assert_eq!(
            self.check_topology(map_type),
            Ok(()),
            "{map_type:?}, {roster:?}"
        );
    }

    fn check_topology(&self, map_type: MapType) -> Result<(), &'static str> {
        let mut visited = [false; AREA];
        let mut capital_counts = Vec::new();
        let mut settlement_counts = Vec::new();
        for pos in coordinates().filter(|&pos| self.tile(pos).land()) {
            if visited[pos.index()] {
                continue;
            }
            let connected = flood([pos], true, |pos| self.tile(pos).land());
            let mut capitals = 0;
            let mut settlements = 0;
            for pos in coordinates().filter(|pos| connected[pos.index()]) {
                visited[pos.index()] = true;
                match self.tile(pos).settlement {
                    Some(Settlement::Capital(_)) => {
                        capitals += 1;
                        settlements += 1;
                    }
                    Some(Settlement::Village) => settlements += 1,
                    None => {}
                }
            }
            if capitals > 0 {
                if map_type == MapType::Continents
                    && connected.iter().filter(|&&land| land).count() < AREA / 9
                {
                    return Err("occupied continent too small");
                }
                capital_counts.push(capitals);
            }
            settlement_counts.push(settlements);
        }
        match map_type {
            MapType::Continents => {
                if capital_counts.len() < 2 {
                    return Err("too few occupied continents");
                }
                if capital_counts.iter().max().unwrap() - capital_counts.iter().min().unwrap() > 1 {
                    return Err("unbalanced continents");
                }
            }
            MapType::WaterWorld => {
                if settlement_counts.len() < 3 {
                    return Err("too few Water World islands");
                }
                if settlement_counts.into_iter().any(|count| count > 2) {
                    return Err("overcrowded Water World island");
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

fn flood(
    seeds: impl IntoIterator<Item = Coord>,
    diagonals: bool,
    passable: impl Fn(Coord) -> bool,
) -> [bool; AREA] {
    let mut visited = [false; AREA];
    let mut stack: Vec<_> = seeds.into_iter().filter(|&pos| passable(pos)).collect();
    while let Some(pos) = stack.pop() {
        if !std::mem::replace(&mut visited[pos.index()], true) {
            stack.extend(pos.neighbors(diagonals).filter(|&near| passable(near)));
        }
    }
    visited
}

#[test]
fn crowded_tiny_layouts_fit_both_quota_geometries() {
    use TribeType::*;
    let tribes = [
        Imperius, Bardur, Elyrion, Zebasi, Kickoo, Aquarion, Cymanti, Oumaji,
    ];
    assert_eq!(MapSize::Tiny.get_size(), WIDTH as i32);
    for map_type in [MapType::Continents, MapType::WaterWorld] {
        for players in [5, 6] {
            for water_seats in 0..(1 << players) {
                let roster: Vec<_> = (0..players)
                    .map(|seat| [Imperius, Kickoo][(water_seats >> seat) & 1])
                    .collect();
                Witness::new(map_type, &roster).check(map_type, &roster);
            }
            for offset in 0..tribes.len() {
                let roster: Vec<_> = tribes
                    .iter()
                    .cycle()
                    .skip(offset)
                    .take(players)
                    .copied()
                    .collect();
                Witness::new(map_type, &roster).check(map_type, &roster);
            }
        }
    }
}

#[test]
fn a_diagonal_land_bridge_breaks_continents() {
    let map_type = MapType::Continents;
    let mut board = Witness::new(map_type, &[TribeType::Imperius; 6]);
    assert_eq!(board.check_topology(map_type), Ok(()));
    board.tiles[Coord(3, 5).index()].terrain = TerrainType::Field;
    assert_eq!(
        board.check_topology(map_type),
        Err("too few occupied continents")
    );
}

#[test]
fn a_four_to_two_capital_split_is_unbalanced() {
    let map_type = MapType::Continents;
    let mut board = Witness::new(map_type, &[TribeType::Imperius; 6]);
    let north = Coord(5, 5).index();
    let south = CAPITALS[5].index();
    let village = board.tiles[north].settlement;
    board.tiles[north].settlement = board.tiles[south].settlement;
    board.tiles[south].settlement = village;
    assert_eq!(board.check_topology(map_type), Err("unbalanced continents"));
}
