//! Settlement inference from one observer's map facts, shared by play and replay.

mod borders;
mod capital;
mod ctx;
mod observation;
mod params;
mod quadrants;
mod resources;
mod targets;
#[cfg(test)]
mod tests;
mod villages;

use std::cell::RefCell;
use std::sync::Arc;

use crate::{GameState, MapType, PlayerId};

use ctx::Ctx;
pub(crate) use observation::record_observation;
pub use observation::{
    BORDER_DIRECTIONS, Border, Observation, ObservationHistory, ObservedTile, SettlementMemory,
    Site,
};
pub use params::{C3_EVIDENCE, P_BASE, RESOURCE_INNER_OUTER_RATIO};
pub use quadrants::{capital_support_by_quad, quad_of};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fidelity {
    #[default]
    Generator,
    LegacyBugs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Evidence {
    Prior,
    Packing(i32),
    ResourceZone(i32),
    Sighted,
    Border(i32),
    Ruin(i32),
    Spacing(i32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeliefKey(u64);

#[derive(Debug, Clone)]
pub struct MapBelief {
    pub observer: PlayerId,
    pub opponent: PlayerId,
    pub size: i32,
    key: BeliefKey,
    village: Vec<f32>,
    enemy_city: Vec<f32>,
    own_city: Vec<bool>,
    affinity: Vec<f32>,
    capital: Vec<f32>,
    capital_confirmed: Option<i32>,
    why: Vec<Option<Evidence>>,
}

impl MapBelief {
    pub fn observe(state: &GameState, observer: PlayerId) -> Self {
        if let Some(belief) = frozen(state, observer) {
            return belief.as_ref().clone();
        }
        Self::from_observation(&Observation::capture(state, observer))
    }

    pub fn observe_with(state: &GameState, observer: PlayerId, fidelity: Fidelity) -> Self {
        Self::derive(&Observation::capture(state, observer), fidelity)
    }

    pub fn from_observation(observation: &Observation) -> Self {
        Self::derive(observation, Fidelity::Generator)
    }

    fn derive(observation: &Observation, fidelity: Fidelity) -> Self {
        let count = observation.tiles.len();
        let mut belief = Self {
            observer: observation.observer,
            opponent: observation.opponent,
            size: observation.width,
            key: BeliefKey(observation.key()),
            village: vec![0.0; count],
            enemy_city: vec![0.0; count],
            own_city: vec![false; count],
            affinity: vec![0.0; count],
            capital: vec![0.0; count],
            capital_confirmed: None,
            why: vec![None; count],
        };
        if count == 0 {
            return belief;
        }
        let ctx = Ctx::new(observation, fidelity);
        if ctx.has_opponent {
            belief.solve_capital(&ctx);
        }
        belief.solve_borders(&ctx);
        if ctx.has_opponent {
            belief.fill_affinity(&ctx);
        }
        belief.solve_villages(&ctx);
        if fidelity == Fidelity::Generator {
            belief.apply_resource_likelihood(&ctx);
        }
        belief
    }

    pub fn key_of(state: &GameState, observer: PlayerId) -> BeliefKey {
        if let Some(belief) = frozen(state, observer) {
            return belief.key();
        }
        BeliefKey(Observation::capture(state, observer).key())
    }

    pub fn key(&self) -> BeliefKey {
        self.key
    }
    pub fn p_village(&self, index: i32) -> f32 {
        at(&self.village, index)
    }
    pub fn p_enemy_city(&self, index: i32) -> f32 {
        at(&self.enemy_city, index)
    }
    pub fn p_capital(&self, index: i32) -> f32 {
        at(&self.capital, index)
    }
    pub fn p_opponent_affinity(&self, index: i32) -> f32 {
        at(&self.affinity, index)
    }
    pub fn p_settlement(&self, index: i32) -> f32 {
        if self.own_city.get(index as usize) == Some(&true) {
            1.0
        } else {
            (self.p_village(index) + self.p_enemy_city(index)).min(1.0)
        }
    }
    pub fn capital_map(&self) -> Option<i32> {
        self.capital_confirmed
            .or_else(|| self.capital_top(1).first().map(|&(index, _)| index))
    }
    pub fn capital_confidence(&self) -> f32 {
        self.capital_map()
            .map_or(0.0, |index| self.p_capital(index))
    }
    pub fn capital_top(&self, count: usize) -> Vec<(i32, f32)> {
        let mut sites: Vec<_> = self
            .capital
            .iter()
            .enumerate()
            .filter_map(|(index, &p)| (p > 0.0).then_some((index as i32, p)))
            .collect();
        sites.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        sites.truncate(count);
        sites
    }
    pub fn capital_live(&self) -> usize {
        self.capital.iter().filter(|&&p| p > 0.0).count()
    }
    pub fn evidence_at(&self, index: i32) -> Option<Evidence> {
        self.why.get(index as usize).copied().flatten()
    }
}

fn at(grid: &[f32], index: i32) -> f32 {
    grid.get(index as usize).copied().unwrap_or_default()
}

pub fn c1_applies(map_type: MapType) -> bool {
    crate::mapgen::packs_post_terrain_villages(map_type, false)
}

pub fn edge_legal(index: i32, width: i32) -> bool {
    (0..width.saturating_mul(width)).contains(&index)
        && crate::mapgen::MapgenProfile::Legacy.village_edge_allows(index, width)
}

pub fn known_sites(state: &GameState, observer: PlayerId) -> Vec<i32> {
    Observation::capture(state, observer)
        .tiles
        .into_iter()
        .enumerate()
        .filter_map(|(index, tile)| {
            matches!(
                tile.map(|tile| tile.site),
                Some(Site::Village | Site::City { .. })
            )
            .then_some(index as i32)
        })
        .collect()
}

#[derive(Default, Clone, Debug)]
pub struct MapBeliefCache {
    observed: Option<(Observation, Arc<MapBelief>)>,
}

impl MapBeliefCache {
    pub fn get(&mut self, state: &GameState, observer: PlayerId) -> Arc<MapBelief> {
        if let Some(belief) = frozen(state, observer) {
            return Arc::clone(belief);
        }
        Arc::clone(&self.observe(state, observer).1)
    }

    pub(crate) fn observe(
        &mut self,
        state: &GameState,
        observer: PlayerId,
    ) -> &(Observation, Arc<MapBelief>) {
        let snapshot = Observation::capture(state, observer);
        if self
            .observed
            .as_ref()
            .is_none_or(|(previous, _)| *previous != snapshot)
        {
            let belief = Arc::new(MapBelief::from_observation(&snapshot));
            self.observed = Some((snapshot, belief));
        }
        self.observed.as_ref().unwrap()
    }
}

fn frozen(state: &GameState, observer: PlayerId) -> Option<&Arc<MapBelief>> {
    state
        ._settlement_frozen
        .as_ref()
        .filter(|belief| belief.observer == observer)
}

thread_local! {
    static MEMO: RefCell<MapBeliefCache> = RefCell::new(MapBeliefCache::default());
}

pub fn observe_cached(state: &GameState, observer: PlayerId) -> Arc<MapBelief> {
    if let Some(belief) = frozen(state, observer) {
        return Arc::clone(belief);
    }
    MEMO.with(|cache| cache.borrow_mut().get(state, observer))
}
