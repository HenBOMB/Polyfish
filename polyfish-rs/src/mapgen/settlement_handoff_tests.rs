use super::*;

#[test]
fn handoff_preserves_drylands_capital_statuses() {
    let statuses = vec![0, 2, 0, 2];
    let mut handoff = SettlementHandoff::new(MapType::Drylands, 2, false, statuses.clone());
    handoff.mark_before_placement(1, 1);
    handoff.mark_before_placement(3, 0);
    assert!(handoff.water_statuses().is_none());
    let result = handoff.place_post_terrain(|mut incoming| {
        assert_eq!(incoming, statuses);
        incoming[0] = 1;
        incoming
    });
    assert_eq!(result, [1, 2, 0, 2]);
}

#[test]
fn handoff_dispatch_matches_previous_generator_routes() {
    for (kind, shapes_water, places_legacy) in [
        (MapType::None, false, false),
        (MapType::Drylands, false, true),
        (MapType::Lakes, true, true),
        (MapType::Continents, true, false),
        (MapType::Pangea, true, false),
        (MapType::Archipelago, true, true),
        (MapType::WaterWorld, true, true),
    ] {
        for players in [0, 1, 2, 3, usize::MAX] {
            for symmetric in [false, true] {
                let expected_water = shapes_water && players == 2 && !symmetric;
                let expected_placement =
                    places_legacy && (!expected_water || kind == MapType::Lakes);
                let mut handoff = SettlementHandoff::new(kind, players, symmetric, vec![2, 0]);
                assert_eq!(handoff.shapes_water(), expected_water);
                assert_eq!(handoff.water_statuses().is_some(), expected_water);
                handoff.mark_before_placement(1, 1);
                let mut calls = 0;
                let statuses = handoff.place_post_terrain(|mut statuses| {
                    calls += 1;
                    statuses[0] = 1;
                    statuses
                });
                assert_eq!(calls, usize::from(expected_placement));
                assert_eq!(
                    statuses,
                    [
                        2 - i32::from(expected_placement),
                        i32::from(kind != MapType::Drylands)
                    ]
                );
            }
        }
    }
}
