use std::collections::{BTreeMap, VecDeque};

use polyfish::coords::Coords;
use polyfish::functions::{get_chebyshev_distance, get_square_indices, get_structure_type_at};
use polyfish::mapgen::{
    MapGenSettings, MapgenProfile, generate_with_profile, village_terrain_allows,
};
use polyfish::moves::{compute_shortest_path, legal_step_targets};
use polyfish::settings::has_skill;
use polyfish::states::{GameState, PlayerId};
use polyfish::{MapSize, MapType, SkillType, StructureType, TerrainType, TribeType::*};

const PROFILES: [MapgenProfile; 4] = [
    MapgenProfile::Legacy,
    MapgenProfile::DrylandsEdge,
    MapgenProfile::DrylandsSpacing,
    MapgenProfile::DenseDrylands,
];
const WIDTH: i32 = 11;

#[derive(Default)]
struct Metrics {
    nearest: BTreeMap<i32, usize>,
    capture: BTreeMap<i32, usize>,
    villages: usize,
    eligible: usize,
    starts: usize,
}

impl Metrics {
    fn observe(
        &mut self,
        board: &mut GameState,
        profile: MapgenProfile,
        capitals: &[i32],
        villages: &[i32],
    ) {
        self.villages += villages.len();
        self.eligible += check_placement(board, profile, capitals, villages);
        let width = board.settings.size;
        for player in [1, 2] {
            self.starts += 1;
            let start = board.tribes[&player].units[0].coords.idx;
            let distance = villages
                .iter()
                .map(|&tile| get_chebyshev_distance(start, tile, width))
                .min()
                .unwrap_or(0);
            *self.nearest.entry(distance).or_default() += 1;
            if width == WIDTH {
                *self
                    .capture
                    .entry(first_capture(board, player, villages))
                    .or_default() += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        for (&turn, &count) in &other.capture {
            *self.capture.entry(turn).or_default() += count;
        }
        for (&distance, &count) in &other.nearest {
            *self.nearest.entry(distance).or_default() += count;
        }
        self.villages += other.villages;
        self.eligible += other.eligible;
        self.starts += other.starts;
    }

    fn probability(&self, range: impl std::ops::RangeBounds<i32>) -> f64 {
        self.nearest
            .range(range)
            .map(|(_, count)| count)
            .sum::<usize>() as f64
            / self.starts as f64
    }

    fn print(&self, profile: MapgenProfile) {
        let mean_villages = 2.0 * self.villages as f64 / self.starts as f64;
        let within_three = 100.0 * self.probability(1..=3);
        let five_or_more = 100.0 * self.probability(5..);
        let base_rate = self.villages as f64 / self.eligible as f64;
        println!(
            "{profile:?}: villages/map={mean_villages:.3} within 3={within_three:.3}% 5+={five_or_more:.3}% prior={base_rate:.6}"
        );
        println!("  nearest {:?}", self.nearest);
        if self.capture.is_empty() {
            return;
        }
        let mut seen = 0;
        let p90 = self.capture.range(1..).find_map(|(&turn, count)| {
            seen += count;
            (seen >= (self.starts * 9).div_ceil(10)).then_some(turn)
        });
        let tail_size = self.starts.div_ceil(10);
        let tail_mean = (self.capture.get(&0).copied().unwrap_or_default() == 0).then(|| {
            let mut left = tail_size;
            let mut total = 0;
            for (&turn, &count) in self.capture.iter().rev() {
                let weight = left.min(count);
                total += turn as usize * weight;
                left -= weight;
            }
            total as f64 / tail_size as f64
        });
        println!(
            "  capture {:?}; p90={p90:?}; slowest decile mean={tail_mean:.4?}",
            self.capture
        );
    }
}

fn check_placement(
    board: &GameState,
    profile: MapgenProfile,
    capitals: &[i32],
    villages: &[i32],
) -> usize {
    let seed = board.settings.seed;
    let width = board.settings.size;
    let min_neutral = match profile {
        MapgenProfile::Legacy | MapgenProfile::DrylandsEdge => 3,
        MapgenProfile::DrylandsSpacing | MapgenProfile::DenseDrylands => 2,
    };
    let eligible: Vec<_> = (0..width * width)
        .filter(|&tile| {
            let (x, y) = (tile % width, tile / width);
            let edge = x.min(y).min(width - 1 - x).min(width - 1 - y);
            let edge_legal = match profile {
                MapgenProfile::DrylandsEdge | MapgenProfile::DenseDrylands => edge >= 1,
                MapgenProfile::Legacy | MapgenProfile::DrylandsSpacing => edge >= 2 && edge != 3,
            };
            edge_legal
                && village_terrain_allows(board.tiles[&tile].terrain_type)
                && capitals
                    .iter()
                    .all(|&capital| get_chebyshev_distance(tile, capital, width) >= 3)
        })
        .collect();
    for (slot, &village) in villages.iter().enumerate() {
        assert!(
            eligible.contains(&village),
            "{profile:?} seed {seed}: illegal village {village}"
        );
        assert!(
            villages[..slot]
                .iter()
                .all(|&other| get_chebyshev_distance(village, other, width) >= min_neutral),
            "{profile:?} seed {seed}: village spacing at {village}"
        );
    }
    for &tile in &eligible {
        assert!(
            villages
                .iter()
                .any(|&village| get_chebyshev_distance(tile, village, width) < min_neutral),
            "{profile:?} seed {seed}: unfilled eligible tile {tile}"
        );
    }
    eligible.len()
}

// One legal step per turn with fog, then a fresh turn to capture. Zero means unreachable.
fn first_capture(board: &mut GameState, player: PlayerId, villages: &[i32]) -> i32 {
    if villages.is_empty() {
        return 0;
    }
    let mut unit = board.tribes[&player].units[0].clone();
    let initial = unit.coords;
    let mut explored = board.tiles.iter().fold(0_u128, |mask, (&idx, tile)| {
        mask | (u128::from(tile.explorers.contains(&player)) << idx)
    });
    let scout = has_skill(unit.unit_type, SkillType::Scout);
    let vision: [u128; (WIDTH * WIDTH) as usize] = std::array::from_fn(|idx| {
        let idx = idx as i32;
        let range = if scout || board.tiles[&idx].terrain_type == TerrainType::Mountain {
            2
        } else {
            1
        };
        get_square_indices(idx, range, WIDTH)
            .into_iter()
            .fold(0, |mask, i| mask | 1 << i)
    });
    let targets = villages.iter().fold(0_u128, |mask, &idx| mask | 1 << idx);
    let mut queue = VecDeque::from([(initial.idx, 1, explored)]);
    let mut visited: [Vec<u128>; (WIDTH * WIDTH) as usize] = std::array::from_fn(|_| Vec::new());
    visited[initial.idx as usize].push(explored);
    let capture = 'search: {
        while let Some((tile, turn, visible)) = queue.pop_front() {
            let mut changed = explored ^ visible;
            while changed != 0 {
                let idx = changed.trailing_zeros() as i32;
                let bit = 1 << idx;
                if visible & bit != 0 {
                    board.tiles[&idx].explorers.insert(player);
                } else {
                    board.tiles[&idx].explorers.remove(&player);
                }
                changed ^= bit;
            }
            explored = visible;
            unit.coords = Coords::from_index(tile, WIDTH);
            board.tribes.get_mut(&player).unwrap().units[0].coords = unit.coords;
            for next in legal_step_targets(board, &unit) {
                if targets & (1 << next) != 0 {
                    break 'search turn + 1;
                }
                let path =
                    compute_shortest_path(board, &unit, next).expect("legal step has a path");
                let revealed = path
                    .into_iter()
                    .chain([tile])
                    .fold(visible, |mask, idx| mask | vision[idx as usize]);
                let previously_seen = &mut visited[next as usize];
                if !previously_seen.iter().any(|&seen| seen | revealed == seen) {
                    previously_seen.push(revealed);
                    queue.push_back((next, turn + 1, revealed));
                }
            }
        }
        0
    };
    board.tribes.get_mut(&player).unwrap().units[0].coords = initial;
    capture
}

fn main() {
    let count = std::env::args()
        .nth(1)
        .map_or(10_000, |arg| arg.parse::<i64>().unwrap());
    let first_seed = std::env::args()
        .nth(2)
        .map_or(0, |arg| arg.parse::<i64>().unwrap());
    assert!(count > 0);
    if std::env::args().nth(3).as_deref() == Some("all") {
        for size in polyfish::research::BOARD_SIZES {
            report(size, count, first_seed);
        }
    } else {
        report(MapSize::Tiny, count, first_seed);
    }
}

fn report(size: MapSize, count: i64, first_seed: i64) {
    let width = size.get_size();
    let mut totals = PROFILES.map(|_| Metrics::default());
    println!(
        "{width}×{width}: seeds {first_seed}..{}, {count} per pairing. Bucket 0 means none or unreachable.",
        first_seed + count
    );
    for tribes in [
        [Oumaji, Bardur],
        [Imperius, Bardur],
        [Imperius, Oumaji],
        [XinXi, Bardur],
    ] {
        let mut pair = PROFILES.map(|_| Metrics::default());
        for seed in first_seed..first_seed + count {
            let mut legacy_capitals = Vec::new();
            for (slot, profile) in PROFILES.into_iter().enumerate() {
                let mut board = generate_with_profile(
                    MapGenSettings {
                        size,
                        map_type: MapType::Drylands,
                        tribes: tribes.to_vec(),
                        seed,
                        ..Default::default()
                    },
                    profile,
                )
                .unwrap();
                if width == WIDTH {
                    board.settings._are_you_sure = true;
                    for player in [1, 2] {
                        let _ = polyfish::actions::update_exploration(&mut board, player);
                    }
                }
                let capitals: Vec<_> = board
                    .tribes
                    .values()
                    .map(|tribe| tribe.cities[0].idx)
                    .collect();
                if slot == 0 {
                    legacy_capitals.clone_from(&capitals);
                } else {
                    assert_eq!(
                        capitals, legacy_capitals,
                        "capital placement changed for seed {seed}"
                    );
                }
                let villages: Vec<_> = (0..width * width)
                    .filter(|&tile| {
                        board.tiles[&tile].owner == 0
                            && get_structure_type_at(&board, tile) == Some(StructureType::Village)
                    })
                    .collect();
                pair[slot].observe(&mut board, profile, &capitals, &villages);
            }
        }
        println!("{tribes:?}");
        for ((total, metrics), profile) in totals.iter_mut().zip(&pair).zip(PROFILES) {
            metrics.print(profile);
            total.merge(metrics);
        }
    }
    println!("All pairings");
    for (metrics, profile) in totals.iter().zip(PROFILES) {
        metrics.print(profile);
    }
}
