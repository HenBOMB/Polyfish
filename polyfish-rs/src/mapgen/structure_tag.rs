use crate::states::StructureState;
use crate::types::StructureType;

pub(super) fn from_tag(tag: &str) -> Option<StructureState> {
    let structure_type = match tag {
        "village" | "capital" => StructureType::Village,
        "lighthouse" => StructureType::Lighthouse,
        "ruin" => StructureType::Ruin,
        _ => return None,
    };
    Some(StructureState {
        structure_type,
        ..StructureState::default()
    })
}
