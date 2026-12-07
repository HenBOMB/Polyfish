//! Research move
//!
//! Research a new technology.

use crate::moves::{Move, MoveResult};
use crate::states::GameState;
use crate::types::{MoveType, TechnologyType};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResearchMove {
    pub tech_type: TechnologyType,
}

impl ResearchMove {
    pub fn new(tech: TechnologyType) -> Self {
        Self { tech_type: tech }
    }
}

impl Move for ResearchMove {
    fn move_type(&self) -> MoveType {
        MoveType::Research
    }

    fn execute(
        &self,
        state: &mut GameState,
        _: crate::moves::MoveExecution,
    ) -> Result<MoveResult, String> {
        let pov_id = state.settings.current_player_turn_id;

        // Validation
        if let Some(tribe) = state.tribes.get(&pov_id) {
            let tech_cost = crate::functions::get_tech_cost(tribe, self.tech_type);
            if tribe.stars < tech_cost {
                return Err(format!(
                    "Insufficient stars for research: need {} (Cities: {}), have {}",
                    tech_cost,
                    tribe.cities.len(),
                    tribe.stars
                ));
            }
        } else {
            return Err("Tribe not found".to_string());
        }

        // Logic
        let undo = crate::actions::tech::unlock_tech(state, self.tech_type, false)?;
        Ok(MoveResult {
            undo,
            rewards: None,
        })
    }

    fn describe(&self, _state: &GameState) -> String {
        format!("Research {:?}", self.tech_type)
    }

    fn serialize(&self) -> serde_json::Value {
        serde_json::json!({
            "moveType": self.move_type(),
            "type": self.tech_type,
        })
    }

    #[inline]
    fn tech_type(&self) -> Result<TechnologyType, String> {
        Ok(self.tech_type)
    }
}

/// Forward unlocks and backward prerequisites available from an owned technology.
pub(crate) fn research_neighbors(
    tech: TechnologyType,
    tribe: crate::types::TribeType,
) -> impl Iterator<Item = TechnologyType> {
    use crate::settings::technology::{resolve_tech_for_tribe, technology_setting};
    let settings = technology_setting(tech);
    let parent = settings.requires.or_else(|| {
        settings
            .replaces_tech
            .and_then(|replaced| technology_setting(replaced).requires)
    });
    settings
        .next
        .iter()
        .copied()
        .chain(parent)
        .map(move |next| resolve_tech_for_tribe(next, tribe))
}

/// Generate research moves
pub fn generate_research_moves(state: &GameState, moves: &mut Vec<Box<dyn Move>>) {
    let pov_id = state.settings.current_player_turn_id;
    if let Some(tribe) = state.tribes.get(&pov_id) {
        // Collect available techs based on what we have
        let mut available_techs = std::collections::HashSet::new();

        for entry in &tribe.tech_vanilla {
            available_techs.extend(research_neighbors(entry.tech_type, tribe.tribe_type));
        }

        // Sorted: a HashSet's iteration order varies between instances, so the
        // ResearchMove block landed in a different order each run and no search
        // could be replayed (audit T3).
        let mut available_techs: Vec<_> = available_techs.into_iter().collect();
        available_techs.sort_by_key(|t| *t as i8);

        for tech in available_techs {
            // Check if already discovered
            if tribe.tech_vanilla.iter().any(|t| t.tech_type == tech) {
                continue;
            }

            // Check cost
            let cost = crate::functions::get_tech_cost(tribe, tech);
            if tribe.stars >= cost {
                moves.push(Box::new(ResearchMove::new(tech)));
            }
        }
    }
}
