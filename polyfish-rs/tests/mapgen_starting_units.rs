use polyfish::mapgen::{
    MapGenSettings, MapgenProfile, generate, generate_for_simulator, generate_with_profile,
};
use polyfish::{Coords, GameState, MapSize, MapType, TribeType, UnitType};

fn check_units(state: GameState, expected: &[(TribeType, UnitType)], route: &str) {
    assert_eq!(state.tribes.len(), expected.len(), "{route}");
    let tiles = state.tiles.values();
    let occupied = tiles.filter(|tile| tile._unit_owner_id.is_some()).count();
    assert_eq!(occupied, expected.len(), "{route}");
    for (seat, &(tribe, unit_type)) in expected.iter().enumerate() {
        let id = seat as i32 + 1;
        let label = format!("{route}, seat {id} ({tribe:?})");
        let player = &state.tribes[&id];
        assert_eq!((player.id, player.tribe_type), (id, tribe), "{label}");
        assert_eq!(player.units.len(), 1, "{label}");
        assert_eq!(player.cities.len(), 1, "{label}");
        let (unit, city) = (&player.units[0], &player.cities[0]);
        let capital = Coords::from_index(city.idx, state.settings.size);
        assert_eq!(city.owner, id, "{label}");
        assert_eq!(player.starting_tile_coords, capital, "{label}");
        let tile = &state.tiles[&capital.idx];
        assert_eq!((tile.coords, tile.capital_of), (capital, id), "{label}");
        assert_eq!(tile.owner, id, "{label}");
        assert_eq!(tile._unit_owner_id, Some(id), "{label}");
        assert_eq!((unit.owner, unit.unit_type), (id, unit_type), "{label}");
        assert_eq!(unit.health, 10.0, "{label}");
        assert!(unit.effects.is_empty(), "{label}");
        assert_eq!(unit.coords, capital, "{label}");
        assert_eq!(unit.prev_coords, capital, "{label}");
        assert_eq!(unit.home_coords, Some(capital), "{label}");
        assert_eq!((unit.created_turn, unit.kills), (0, 0), "{label}");
        assert!(!unit.veteran && !unit.moved && !unit.attacked, "{label}");
    }
}

#[test]
fn all_playable_tribes_start_with_their_unit_on_their_capital() {
    use MapgenProfile::*;
    use TribeType::*;
    use UnitType::*;
    let all = [
        (AiMo, MindBender),
        (Aquarion, Amphibian),
        (Bardur, Warrior),
        (Elyrion, Warrior),
        (Hoodrick, Archer),
        (Imperius, Warrior),
        (Kickoo, Warrior),
        (Luxidoor, Warrior),
        (Oumaji, Rider),
        (Quetzali, Defender),
        (Vengir, Swordsman),
        (XinXi, Warrior),
        (Yadakk, Warrior),
        (Zebasi, Warrior),
        (Polaris, Mooni),
        (Cymanti, Shaman),
    ];
    let crowded = [(Aquarion, Amphibian), (Cymanti, Shaman)].repeat(3);
    for expected in all.chunks_exact(2).chain([crowded.as_slice()]) {
        let duel = expected.len() == 2;
        let settings = MapGenSettings {
            size: MapSize::Tiny,
            map_type: if duel {
                MapType::Drylands
            } else {
                MapType::WaterWorld
            },
            tribes: expected.iter().map(|&(tribe, _)| tribe).collect(),
            seed: 42,
            version: 115,
            symmetric: false,
        };
        check_units(generate(settings.clone()), expected, "generate");
        let simulator = generate_for_simulator(settings.clone());
        check_units(simulator, expected, "generate_for_simulator");
        let profiles = [Legacy, DrylandsEdge, DrylandsSpacing, DenseDrylands];
        let count = if duel { profiles.len() } else { 1 };
        for profile in profiles.into_iter().take(count) {
            let state = generate_with_profile(settings.clone(), profile).unwrap();
            check_units(state, expected, &format!("{profile:?}"));
        }
    }
}
