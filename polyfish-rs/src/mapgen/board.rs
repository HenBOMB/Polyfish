use super::{
    MapGenSettings, MapgenProfile,
    final_structure_frame::starting_unit,
    players::{Prepared, Seat},
};
use crate::coords::Coords;
use crate::states::{
    BoardResources, BoardStructures, BoardTiles, CityState, GameState, ResourceState,
    StructureState, TileState, TribeState,
};
use crate::types::{ResourceType, TribeType};

pub(super) struct Layout {
    tiles: Vec<(i32, TileState)>,
    structures: Vec<Option<Option<StructureState>>>,
    structure_order: Vec<i32>,
    resources: Vec<Option<Option<ResourceState>>>,
    resource_order: Vec<u16>,
}

impl Layout {
    pub(super) fn new(count: usize) -> Self {
        Self {
            tiles: Vec::with_capacity(count),
            structures: Vec::with_capacity(count),
            structure_order: Vec::new(),
            resources: Vec::with_capacity(count),
            resource_order: Vec::new(),
        }
    }

    pub(super) fn push(
        &mut self,
        tile: TileState,
        structure: Option<StructureState>,
        resource: Option<ResourceState>,
    ) {
        let key = self.tiles.len() as i32;
        self.tiles.push((key, tile));
        if let Some(item) = structure {
            self.structures.push(Some(Some(item)));
            self.structure_order.push(key);
        } else {
            self.structures.push(None);
        }
        if let Some(item) = resource {
            self.resources.push(Some(Some(item)));
            self.resource_order.push(key as u16);
        } else {
            self.resources.push(None);
        }
    }
}

pub(super) fn resource(tag: Option<&str>) -> Option<ResourceState> {
    let resource_type = match tag? {
        "fruit" => ResourceType::Fruit,
        "crop" => ResourceType::Crop,
        "game" => ResourceType::Game,
        "fish" => ResourceType::Fish,
        "metal" => ResourceType::Metal,
        "starfish" => ResourceType::Starfish,
        "spores" => ResourceType::Spores,
        _ => return None,
    };
    Some(ResourceState { resource_type })
}

fn seat(tribe: TribeType, owner: i32, capital: Coords) -> Seat {
    let mut player = TribeState::default();
    player.stars = match tribe {
        TribeType::Luxidoor => 2,
        TribeType::Oumaji => 6,
        TribeType::Hoodrick | TribeType::XinXi | TribeType::Quetzali | TribeType::Yadakk => 7,
        _ => 5,
    };

    use crate::states::TechnologyState;
    use crate::types::TechnologyType;
    let mut starting_tech = Vec::with_capacity(2);
    starting_tech.push(TechnologyState {
        tech_type: TechnologyType::Basic,
        discovered: true,
        discovered_turn: 0,
    });
    let tech_type = match tribe {
        TribeType::Imperius => Some(TechnologyType::Organization),
        TribeType::Bardur => Some(TechnologyType::Hunting),
        TribeType::Kickoo => Some(TechnologyType::Fishing),
        TribeType::Oumaji => Some(TechnologyType::Riding),
        TribeType::XinXi => Some(TechnologyType::Climbing),
        TribeType::Zebasi => Some(TechnologyType::Farming),
        TribeType::AiMo => Some(TechnologyType::Philosophy),
        TribeType::Hoodrick => Some(TechnologyType::Archery),
        TribeType::Vengir => Some(TechnologyType::Smithery),
        TribeType::Quetzali => Some(TechnologyType::Strategy),
        TribeType::Yadakk => Some(TechnologyType::Roads),
        TribeType::Polaris => Some(TechnologyType::Frostwork),
        TribeType::Cymanti => Some(TechnologyType::Farming),
        TribeType::Elyrion => Some(TechnologyType::ForestMagic),
        TribeType::Aquarion => Some(TechnologyType::Riding),
        _ => None,
    };
    if let Some(t) = tech_type {
        starting_tech.push(TechnologyState {
            tech_type: t,
            discovered: true,
            discovered_turn: 0,
        });
    }
    player.tech_vanilla = starting_tech;

    player.units.push(starting_unit(tribe, owner, capital));
    let mut city = CityState::default();
    if let TribeType::Luxidoor = tribe {
        city.level = 3;
        city.population = 5;
    }
    city.production = city.level;
    Seat {
        player,
        city,
        capital,
    }
}

fn seats(tribes: &[TribeType], capitals: &[Coords]) -> Vec<Seat> {
    let mut output = Vec::with_capacity(capitals.len());
    let mut i = 0;
    while i < capitals.len() {
        output.push(seat(tribes[i], i as i32 + 1, capitals[i]));
        i += 1;
    }
    output
}

pub(super) fn prepare(
    settings: &MapGenSettings,
    profile: MapgenProfile,
    layout: Layout,
    capitals: &[Coords],
    symmetric: bool,
) -> Prepared {
    let size = settings.size.get_size();
    let mut board = GameState::default();
    board.settings.size = size;
    board.settings.tile_count = size * size;
    board.settings.map_type = settings.map_type;
    board.settings.mapgen_profile = profile;
    board.settings.symmetric = if symmetric { Some(true) } else { None };
    board.settings.version = settings.version;
    board.settings._max_tribe_count = settings.tribes.len() as i32;
    board.settings.seed = settings.seed;
    board.tiles = BoardTiles::from_rows(layout.tiles);
    board.structures = BoardStructures::from_rows(layout.structures, layout.structure_order);
    board.resources = BoardResources::from_rows(layout.resources, layout.resource_order);
    Prepared {
        board,
        seats: seats(&settings.tribes, capitals),
    }
}
