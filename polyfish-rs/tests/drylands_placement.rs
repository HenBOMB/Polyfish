use polyfish::mapgen::{
    MapGenSettings, MapgenProfile, generate, generate_for_simulator, generate_with_profile,
};
use polyfish::{GameState, MapSize, MapType, TribeType};

#[test]
fn legacy_mapgen_reproduces_existing_boards() {
    use TribeType::*;

    for (seed, tribes, map_type, expected) in [
        (19, vec![Oumaji, Bardur], MapType::Drylands, 0x4556d72c),
        (0, vec![Imperius, Bardur], MapType::Drylands, 0x49ad804c),
        (-5, vec![XinXi, Oumaji], MapType::Drylands, 0x9937a424),
        (23, vec![Oumaji, Bardur], MapType::Lakes, 0x9cd8b80c),
    ] {
        let board = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type,
            tribes,
            seed,
            ..Default::default()
        });
        let json = serde_json::to_value(&board).unwrap();
        assert!(json["settings"].get("mapgenProfile").is_none());
        assert_eq!(
            polyfish::hash::xxhash32(&serde_json::to_vec(&json).unwrap(), 0),
            expected,
            "legacy board changed for seed {seed}"
        );
        let loaded: GameState = serde_json::from_value(json).unwrap();
        assert_eq!(loaded.settings.mapgen_profile, MapgenProfile::Legacy);
    }
}

#[test]
fn extra_placement_rules_are_scoped_to_asymmetric_drylands_duels() {
    let tiny = MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        ..Default::default()
    };
    let unsupported = [
        MapGenSettings {
            map_type: MapType::Lakes,
            ..tiny.clone()
        },
        MapGenSettings {
            symmetric: true,
            ..tiny.clone()
        },
        MapGenSettings {
            tribes: vec![TribeType::Imperius; 3],
            ..tiny.clone()
        },
    ];
    for profile in [
        MapgenProfile::DrylandsEdge,
        MapgenProfile::DrylandsSpacing,
        MapgenProfile::DenseDrylands,
    ] {
        for size in polyfish::research::BOARD_SIZES {
            assert!(
                generate_with_profile(
                    MapGenSettings {
                        size,
                        ..tiny.clone()
                    },
                    profile
                )
                .is_ok()
            );
        }
        for settings in &unsupported {
            assert!(generate_with_profile(settings.clone(), profile).is_err());
        }
    }
    for size in polyfish::research::BOARD_SIZES {
        let settings = MapGenSettings {
            size,
            ..tiny.clone()
        };
        let simulator = generate_for_simulator(settings.clone());
        let dense = generate_with_profile(settings.clone(), MapgenProfile::DenseDrylands).unwrap();
        assert_eq!(
            serde_json::to_value(simulator).unwrap(),
            serde_json::to_value(dense).unwrap()
        );
        assert_eq!(
            generate(settings).settings.mapgen_profile,
            MapgenProfile::Legacy
        );
        for (map_type, _, _) in polyfish::research::MAP_TYPES {
            if map_type != MapType::Drylands {
                let board = generate_for_simulator(MapGenSettings {
                    size,
                    map_type,
                    ..tiny.clone()
                });
                assert_eq!(board.settings.mapgen_profile, MapgenProfile::Legacy);
            }
        }
    }
    for settings in unsupported {
        assert_eq!(
            generate_for_simulator(settings).settings.mapgen_profile,
            MapgenProfile::Legacy
        );
    }
}
