use std::ops::Deref;

use crate::types::MapType;

pub(super) struct SettlementHandoff {
    map_type: MapType,
    shape_water: bool,
    statuses: Vec<i32>,
}

impl SettlementHandoff {
    pub(super) fn new(
        map_type: MapType,
        player_count: usize,
        symmetric: bool,
        statuses: Vec<i32>,
    ) -> Self {
        let shape_water = player_count == 2
            && !symmetric
            && matches!(
                map_type,
                MapType::Lakes
                    | MapType::Continents
                    | MapType::Pangea
                    | MapType::Archipelago
                    | MapType::WaterWorld
            );
        Self {
            map_type,
            shape_water,
            statuses,
        }
    }

    pub(super) fn shapes_water(&self) -> bool {
        self.shape_water
    }

    pub(super) fn enable_tiny_continents_duel(&mut self) {
        self.shape_water = true;
    }

    pub(super) fn mark_before_placement(&mut self, index: usize, status: i32) {
        if self.map_type != MapType::Drylands {
            self.statuses[index] = status;
        }
    }

    pub(super) fn water_statuses(&mut self) -> Option<&mut [i32]> {
        if self.shape_water {
            Some(&mut self.statuses)
        } else {
            None
        }
    }

    pub(super) fn place_post_terrain(self, place: impl FnOnce(Vec<i32>) -> Vec<i32>) -> Vec<i32> {
        if (!self.shape_water || self.map_type == MapType::Lakes)
            && matches!(
                self.map_type,
                MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld
            )
        {
            place(self.statuses)
        } else {
            self.statuses
        }
    }
}

impl Deref for SettlementHandoff {
    type Target = [i32];

    fn deref(&self) -> &Self::Target {
        &self.statuses
    }
}

#[cfg(test)]
#[path = "settlement_handoff_tests.rs"]
mod tests;
