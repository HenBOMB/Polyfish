use super::{GenTile, structure_tag};
use crate::states::StructureState;

pub(super) fn visit_materialization<Prepared>(
    tiles: Vec<GenTile>,
    prepare: &mut impl FnMut(&GenTile) -> Prepared,
    emit: &mut impl FnMut(GenTile, Prepared, Option<StructureState>),
) {
    for tile in tiles {
        let prepared = prepare(&tile);
        let structure = match &tile.above {
            Some(tag) => structure_tag::from_tag(tag.as_str()),
            None => None,
        };
        emit(tile, prepared, structure);
    }
}

pub(super) fn insert_structure(
    index: i32,
    structure: Option<StructureState>,
    insert: &mut impl FnMut(i32, Option<StructureState>),
) -> bool {
    if let Some(value) = structure {
        insert(index, Some(value));
        true
    } else {
        false
    }
}
