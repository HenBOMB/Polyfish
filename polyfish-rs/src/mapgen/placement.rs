use crate::functions::get_chebyshev_distance;
use crate::{MapType, TerrainType};
use serde::{Deserialize, Serialize};

mod village_spacing;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MapgenProfile {
    #[default]
    Legacy,
    DrylandsEdge,
    DrylandsSpacing,
    DenseDrylands,
}

impl MapgenProfile {
    pub fn is_legacy(&self) -> bool {
        *self == Self::Legacy
    }

    pub fn supports(self, width: i32, map_type: MapType, players: usize, symmetric: bool) -> bool {
        self.is_legacy()
            || (matches!(width, 11 | 14 | 16 | 18 | 20 | 30)
                && map_type == MapType::Drylands
                && players == 2
                && !symmetric)
    }

    pub fn village_edge_allows(self, index: i32, width: i32) -> bool {
        let (x, y) = (index % width, index / width);
        let edge = x.min(y).min(width - 1 - x).min(width - 1 - y);
        match self {
            Self::DrylandsEdge | Self::DenseDrylands => edge >= 1,
            Self::Legacy | Self::DrylandsSpacing => edge >= 2 && edge != 3,
        }
    }

    pub fn settlement_spacing(self, capital: bool) -> i32 {
        village_spacing::required_spacing(self.relaxes_village_spacing(), capital)
    }

    pub fn blocks_village(
        self,
        candidate: i32,
        settlement: i32,
        width: i32,
        capital: bool,
    ) -> bool {
        village_spacing::blocks_village_at_distance(
            get_chebyshev_distance(candidate, settlement, width),
            self.relaxes_village_spacing(),
            capital,
        )
    }

    pub(super) fn village_candidate_allows(
        self,
        index: i32,
        width: i32,
        terrain: TerrainType,
        is_land: bool,
        settlements: &[i32],
    ) -> bool {
        let legal_terrain = if self.is_legacy() {
            terrain != TerrainType::Mountain
        } else {
            village_terrain_allows(terrain)
        };
        is_land
            && settlements[index as usize] == 0
            && legal_terrain
            && self.village_edge_allows(index, width)
            && self.village_clearance_allows(index, width, settlements)
    }

    fn village_clearance_allows(self, index: i32, width: i32, settlements: &[i32]) -> bool {
        let mut settlement = 0;
        while settlement < settlements.len() {
            let status = settlements[settlement];
            if status != 0 && self.blocks_village(index, settlement as i32, width, status == 2) {
                return false;
            }
            settlement += 1;
        }
        true
    }

    pub(super) fn prune_village_candidates(
        self,
        candidates: &mut Vec<i32>,
        selected: i32,
        width: i32,
    ) {
        super::village_candidates::retain(candidates, |candidate| {
            !self.blocks_village(candidate, selected, width, false)
        });
    }

    fn relaxes_village_spacing(self) -> bool {
        matches!(self, Self::DrylandsSpacing | Self::DenseDrylands)
    }

    /// Initial occupancy given eligible terrain and no capital within its clearance.
    pub fn village_base_rate(self, width: i32) -> f32 {
        // Pooled estimates from four tribe pairings in drylands_geometry.
        let (edge, spacing, dense) = match width {
            14 => (0.1287, 0.3680, 0.2622),
            16 => (0.1197, 0.3430, 0.2487),
            18 => (0.1116, 0.3235, 0.2422),
            20 => (0.1079, 0.3114, 0.2369),
            30 => (0.0977, 0.2695, 0.2248),
            _ => (0.1380, 0.4624, 0.2658),
        };
        match self {
            Self::Legacy => 0.1664,
            Self::DrylandsEdge => edge,
            Self::DrylandsSpacing => spacing,
            Self::DenseDrylands => dense,
        }
    }
}

pub fn village_terrain_allows(terrain: TerrainType) -> bool {
    matches!(terrain, TerrainType::Field | TerrainType::Forest)
}
