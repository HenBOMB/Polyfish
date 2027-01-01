use super::*;
use catalog::{Input, Row};

#[test]
fn held_out_maps_allow_evaluation_but_reject_training_exports() {
    let fresh = SeedEntry {
        seed: 98_201_000,
        tribes: None,
    };
    let reserved = SeedEntry {
        seed: 1_787_500_020,
        tribes: None,
    };
    let mut cfg: Config = serde_json::from_value(serde_json::json!({
        "kind":"metal", "directory":".", "depth":10, "width":12, "audit":true
    }))
    .unwrap();
    cfg.check_seeds(&[reserved]).unwrap();
    cfg.training_rows = true;
    assert!(cfg.check_seeds(&[fresh, reserved]).is_err());
    cfg.training_rows = false;
    cfg.teach = Some("teacher.bin".into());
    assert!(cfg.check_seeds(&[reserved]).is_err());
    cfg.teach = None;
    cfg.goal_forks = 1;
    for seed in [reserved.seed, -reserved.seed, reserved.seed + (1_i64 << 32)] {
        let alias = SeedEntry { seed, ..reserved };
        assert!(cfg.check_seeds(&[alias]).is_err());
    }
    cfg.goal_forks = 0;
    cfg.kind = "collect".into();
    assert!(cfg.check_seeds(&[reserved]).is_err());
    cfg.check_seeds(&[fresh]).unwrap();
}

fn row(kind: usize, s: usize, d: usize, opt: usize, complete: u32) -> Row {
    let mut r = [0.; 64];
    r[kind] = 1.;
    r[48..52].copy_from_slice(&[kind, s, d, opt].map(|i| i as f32));
    r[52] = complete as f32;
    r[56] = 192.;
    r[57] = 121.;
    r[59] = 121.;
    r
}

#[test]
fn intermediate_pruning_diversifies_only_within_goal_tiers() {
    if apple_metal::MetalDevice::system_default().is_none() {
        return;
    }
    let mut cfg: Config = serde_json::from_value(serde_json::json!({
        "kind":"metal", "directory":".", "depth":3, "width":12, "rerank":true, "panel":"unused",
        "pruning":{"beam":20,"children":6,"through":3,"prior":0.0,"reorder":1.0,"margin":0.75}
    }))
    .unwrap();
    let mut gpu = native::Metal::configured(&vec![0.; 106059], cfg.pruning).unwrap();
    let rows: Vec<_> = (0..12).map(|i| row(2, i, 30 + i, 192, 0)).collect();
    let mut batch = [
        board(&rows, rows.len()),
        board(&[row(10, 121, 121, 192, 0)], 1),
    ];
    let pairs = |g: &native::Metal| {
        let stride = rows.len() + 11;
        g.layers[0]
            .chunks_exact(stride)
            .skip(20)
            .take(20)
            .map(|slot| {
                assert_eq!(slot[0], 2);
                (slot[1].min(slot[2]), slot[1].max(slot[2]))
            })
            .collect::<std::collections::BTreeSet<_>>()
    };
    let lines = gpu.finalists(&batch, &cfg).unwrap();
    assert_eq!(lines[0].len(), 12);
    assert_eq!(lines[1].len(), 1);
    assert_eq!(lines[1][0].ids, [0]);
    assert_eq!(pairs(&gpu).len(), 20);
    cfg.pruning.as_mut().unwrap().reorder = 0.;
    gpu.finalists(&batch, &cfg).unwrap();
    assert!(pairs(&gpu).len() < 20);

    cfg.pruning.as_mut().unwrap().reorder = 1.;
    batch[0].rows[0][52] = 1.;
    batch[0].rows[1][52] = 2.;
    let lines = gpu.finalists(&batch, &cfg).unwrap();
    assert!(
        lines[0]
            .iter()
            .all(|l| l.ids.contains(&0) && l.ids.contains(&1))
    );
    assert!(lines[0].iter().any(|l| l.ids.starts_with(&[0, 1])));
    assert!(lines[0].iter().any(|l| l.ids.starts_with(&[1, 0])));
}

#[test]
fn guarded_beam_uses_original_fanout_only_for_unfinished_boards() {
    if apple_metal::MetalDevice::system_default().is_none() {
        return;
    }
    let mut cfg: Config = serde_json::from_value(serde_json::json!({
        "kind":"metal", "directory":".", "depth":3, "width":12, "rerank":true, "panel":"unused",
        "pruning":{"beam":24,"children":6,"through":3,"prior":0.0,"reorder":1.0,
        "margin":1.1,"after_goals":true}
    }))
    .unwrap();
    let w = vec![0.; 106059];
    let mut gpu = native::Metal::configured(&w, cfg.pruning).unwrap();
    let rows: Vec<_> = (0..12).map(|i| row(2, i, 30 + i, 192, 0)).collect();
    let mut inputs = [board(&rows, 12), board(&rows, 12)];
    inputs[0].unfinished = true;
    let paths = |lines: &[native::Line]| lines.iter().map(|l| l.ids.clone()).collect::<Vec<_>>();
    let guarded = gpu.finalists(&inputs, &cfg).unwrap();
    let live = |i: usize| {
        gpu.layers[i]
            .chunks_exact(23)
            .skip(24)
            .take(24)
            .filter(|r| r[0] == 2)
            .count()
    };
    assert_eq!((live(0), live(1)), (12, 24));
    cfg.pruning.as_mut().unwrap().after_goals = false;
    let wide = gpu.finalists(&inputs, &cfg).unwrap();
    cfg.pruning = None;
    let original = native::Metal::new(&w)
        .unwrap()
        .finalists(&inputs, &cfg)
        .unwrap();
    assert_eq!(paths(&guarded[0]), paths(&original[0]));
    assert_eq!(paths(&guarded[1]), paths(&wide[1]));
    assert_ne!(paths(&wide[0]), paths(&original[0]));
}

fn board(rows: &[Row], real: usize) -> Input {
    Input {
        reveal: None,
        goals: [0, 0, 0, 6],
        unfinished: false,
        rows: rows.to_vec(),
        real,
        original: rows.len(),
        facts: vec![],
        fights: vec![],
        branches: Default::default(),
    }
}

#[test]
fn gpu_honors_goals_unlocks_and_own_turn() {
    if apple_metal::MetalDevice::system_default().is_none() {
        return;
    }
    let mut cfg = Config {
        pruning: None,
        reveal_budget: 0,
        unique_exploration: false,
        fog_audit: false,
        kind: "metal".into(),
        margin: Some(100.),
        panel: None,
        follow: None,
        rerank: false,
        binary: false,
        overlap: false,
        reference: false,
        vacancies: true,
        combat_vacancies: false,
        refresh: 0,
        diverse: 0,
        open_margin: false,
        envelope: false,
        transitions: false,
        reach: false,
        teach: None,
        generator: None,
        directory: PathBuf::new(),
        depth: 10,
        width: 12,
        burst: 3,
        adaptive: None,
        energy_margin: None,
        training_rows: false,
        downstream: false,
        goal_forks: 0,
        select_goals: false,
        blind: false,
        audit: false,
        might: false,
        full_strategist: false,
        simulations: 0,
    };
    let mut weights = vec![0.; 106059];
    weights[2] = 1.;
    weights[7744] = 4.;
    weights[7744 + 32] = 2.;
    weights[8173] = 1.;
    weights[8185] = 1.;
    let mut gpu = native::Metal::new(&weights).unwrap();
    let pass = row(10, 121, 121, 192, 0);
    let step = row(2, 7, 8, 192, 0);
    let cap = row(3, 7, 121, 192, 1);
    let mut dash = row(1, 8, 9, 192, 1);
    dash[57] = 7.;
    let mut research = row(8, 121, 121, 119, 0);
    research[23] = 0.5;
    let mut farm = row(7, 121, 1, 1, 1);
    farm[56] = 119.;
    farm[23] = 0.1;
    let mut too_expensive = farm;
    too_expensive[23] = 0.2;
    let mut reveal = step;
    reveal[62] = 1.;
    let mut large = reveal;
    large[52] = 1.;
    large[61] = 1.;
    let mut small = row(2, 12, 13, 192, 2);
    small[62] = 1.;
    let mut assigned = step;
    assigned[52] = 1.;
    let mut follow = row(2, 6, 7, 192, 1);
    follow[58] = 2.;
    let batch = vec![
        board(&[pass, step, cap], 3),
        board(&[pass, step, dash], 2),
        board(&[pass, research, farm], 2),
        board(&[pass], 1),
        board(&[pass, reveal, dash], 2),
        board(&[pass, research, too_expensive], 2),
        board(&[pass, step], 2),
        board(&[pass, large, small], 3),
        board(&[pass, assigned, row(3, 7, 121, 192, 0)], 3),
        board(&[pass, step, follow], 2),
        board(&[pass, follow], 1),
    ];
    let result = gpu.submit(&batch, &cfg).unwrap();
    assert_eq!(result[0][0], 2);
    assert_eq!(&result[1][..2], &[1, 2]);
    assert_eq!(&result[2][..2], &[1, 2]);
    assert_eq!(result[3], vec![0]);
    assert_eq!(result[4], vec![1]);
    assert!(!result[5].contains(&2));
    assert_eq!(result[6][0], 1);
    assert_eq!(result[7], vec![2]);
    assert_eq!(result[8][0], 1);
    assert_eq!(&result[9][..2], &[1, 2]);
    assert_eq!(result[10], vec![0]);
    let mut summon = row(5, 7, 121, 48, 1);
    summon[58] = 1.;
    let attack = row(1, 7, 8, 192, 0);
    for outcome in 0..4 {
        let mut w = weights.clone();
        w[106059 - 6 + outcome] = 2.;
        let mut predictor = native::Metal::new(&w).unwrap();
        let mut b = board(&[attack, summon], 1);
        b.fights.push([0.; 184]);
        assert!(!predictor.submit(std::slice::from_ref(&b), &cfg).unwrap()[0].contains(&1));
        b.allow_combat_vacancies();
        assert_eq!(
            predictor.submit(&[b], &cfg).unwrap()[0].contains(&1),
            matches!(outcome, 1 | 3)
        );
    }

    // For equal progress, the move with higher predicted strength beats the higher prior.
    weights[7744] = -4.;
    let mut counter = native::Metal::new(&weights).unwrap();
    let tied = [board(&[pass, step], 2)];
    assert_eq!(counter.submit(&tied, &cfg).unwrap()[0][0], 1);
    cfg.kind = "policy".into();
    assert_eq!(counter.submit(&tied, &cfg).unwrap()[0][0], 0);
    let policy = gpu.submit(&batch, &cfg).unwrap();
    assert_eq!(policy[0], vec![2]);
    assert_eq!(policy[1], vec![1]);
    assert!(policy.iter().all(|p| p.len() == 1));
}

#[test]
fn refreshed_slots_follow_their_parent_and_resume_with_moved_rows() {
    if apple_metal::MetalDevice::system_default().is_none() {
        return;
    }
    let mut cfg: Config = serde_json::from_value(serde_json::json!({
        "kind":"metal", "directory":".", "depth":1, "width":2, "rerank":true,
        "margin":100.0
    }))
    .unwrap();
    let mut gpu = native::Metal::new(&vec![0.; 106059]).unwrap();
    let roots = [row(2, 7, 8, 192, 0), row(2, 13, 14, 192, 0)];
    let mut batch = [board(&roots, 2), board(&roots, 2)];
    let paths = |lines: Vec<Vec<native::Line>>| {
        lines
            .into_iter()
            .map(|options| options.into_iter().map(|line| line.ids).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let start = paths(gpu.finalists(&batch, &cfg).unwrap());
    assert_eq!(start[1], vec![vec![0], vec![1]]);
    batch[0].rows.extend([
        row(7, 121, 5, 1, 1),
        row(7, 121, 6, 1, 1),
        row(7, 121, 9, 1, 1),
    ]);
    batch[0].branches = refresh::Choices::fixture(2, vec![vec![vec![2, 3], vec![4]]]);
    batch[1].rows.push(row(7, 121, 2, 1, 1));
    batch[1].branches = refresh::Choices::fixture(2, vec![vec![vec![], vec![2]]]);
    cfg.depth = 2;
    let resumed = paths(gpu.run_layers(&batch, &cfg, 1).unwrap());
    assert_eq!(resumed, paths(gpu.finalists(&batch, &cfg).unwrap()));
    assert_eq!(resumed[0], vec![vec![0, 2], vec![0, 3]]);
    assert_eq!(resumed[1], vec![vec![1, 2], vec![0]]);
    cfg.diverse = 2;
    let diverse = paths(gpu.finalists(&batch, &cfg).unwrap());
    assert_eq!(diverse[0], vec![vec![0, 2], vec![1, 4]]);
    batch[0].rows[4][52] = 0.;
    let priority = paths(gpu.finalists(&batch, &cfg).unwrap());
    assert_eq!(priority[0], resumed[0]);
    cfg.depth = 3;
    let fallback = paths(gpu.run_layers(&batch, &cfg, 2).unwrap());
    assert_eq!(fallback, paths(gpu.finalists(&batch, &cfg).unwrap()));
    assert!(
        fallback
            .iter()
            .flatten()
            .all(|ids| ids.len() < 3 || ids[2] < 2)
    );
}

#[test]
fn metal_generator_uses_its_own_prefix_and_never_masks_the_root() {
    if apple_metal::MetalDevice::system_default().is_none() {
        return;
    }
    let mut gpu = native::Metal::new(&vec![0.; 106059]).unwrap();
    let mut weights = vec![0f32; 16404];
    // Require kind 5 and a predicted vacancy (bit 23).
    for byte in 0..256 {
        weights[byte * 16] = f32::from((byte & 15) == 5);
        weights[8192 + byte * 16] = f32::from((byte & 128) != 0);
    }
    weights[16384] = 1.;
    weights[16400] = -1.5;
    let path = std::env::temp_dir().join(format!("polyfish-proposal-{}.f32", std::process::id()));
    let mut fp = fs::File::create_new(&path).unwrap();
    fp.write_all(
        &weights
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    drop(fp);
    gpu.load_generator(&path).unwrap();
    fs::remove_file(&path).unwrap();
    let cfg: Config = serde_json::from_value(serde_json::json!({
        "kind":"metal","directory":".","depth":2,"width":2,"rerank":true,
        "envelope":true,"generator":"test","transitions":true
    }))
    .unwrap();
    let mut batch = [
        board(&[row(2, 7, 8, 192, 0), row(2, 13, 14, 192, 0)], 2),
        board(&[row(2, 17, 18, 192, 0), row(2, 23, 24, 192, 0)], 2),
    ];
    batch[0].rows.push(row(5, 7, 121, 48, 1));
    batch[1].rows.push(row(5, 23, 121, 48, 1));
    let out = gpu.finalists(&batch, &cfg).unwrap();
    assert_eq!(out[0][0].ids, [0, 2]);
    assert_eq!(out[0][1].ids, [1]);
    assert_eq!(out[1][0].ids, [1, 2]);
    assert_eq!(out[1][1].ids, [0]);
}

#[test]
fn binary_bridge_advances_only_while_rankings_are_pending() {
    use adaptive::Ranking::Compact;
    use std::cell::Cell;
    let worked = Cell::new(false);
    let mut replies = std::iter::once_with(|| {
        assert!(worked.get());
        Ok("[2,1]".to_string())
    });
    let mut bytes = vec![];
    let mut bridge = Bridge {
        input: &mut replies,
        output: &mut bytes,
    };
    let fixed = bridge
        .binary(&[vec![], vec![]], || panic!("no pending rows"))
        .unwrap();
    assert_eq!(fixed, [Compact(0), Compact(0)]);
    let picks = bridge
        .binary(&[vec![1, 2], vec![], vec![3]], || {
            assert!(!worked.replace(true));
            Ok(())
        })
        .unwrap();
    assert_eq!(picks, [Compact(2), Compact(0), Compact(1)]);
    assert_eq!(&bytes, b"L1B1 2 3\n\x01\x02\x03");
}

#[test]
fn adaptive_wire_maps_corrected_scores_only_to_active_roots() {
    use adaptive::Ranking::{Compact, Corrected};
    let mut replies = std::iter::once(Ok("[[1,[0.25,0.5]],[0,[2.0,2.0]]]".to_string()));
    let mut output = vec![];
    let mut bridge = Bridge {
        input: &mut replies,
        output: &mut output,
    };
    let picks = bridge
        .binary(&[vec![1], vec![], vec![2]], || Ok(()))
        .unwrap();
    assert_eq!(
        picks,
        [
            Corrected(1, vec![0.25, 0.5]),
            Compact(0),
            Corrected(0, vec![2., 2.]),
        ]
    );
}

#[test]
fn adaptive_uses_semantic_prefixes_and_distinct_action_maxima() {
    use adaptive::{Gate, Ranking, Stats};
    use native::Line;
    let input = board(
        &[
            row(1, 0, 1, 0, 0),
            row(2, 1, 2, 0, 0),
            row(2, 1, 3, 0, 0),
            row(10, 121, 121, 192, 0),
            row(1, 0, 1, 0, 0),
        ],
        4,
    );
    let line = |ids: &[usize], key, total| Line {
        ids: ids.to_vec(),
        key,
        total,
        prefix: 1,
        partial: 0.,
    };
    let mut lines = vec![
        line(&[2, 1], 2, 4.),
        line(&[0, 1, 2, 3], 2, 3.),
        line(&[4, 1, 3], 2, 2.),
        line(&[0, 1, 2, 1], 2, 1.),
        line(&[0, 2], 1, 100.),
    ];
    let cfg: Config = serde_json::from_value(json!({
        "kind":"metal", "directory":".", "rerank":true, "adaptive":"energy",
        "energy_margin":0.25, "burst":5
    }))
    .unwrap();
    let path: Vec<_> = lines[1].ids.iter().map(|&i| input.code(i)).collect();
    let pick = Ranking::Corrected(1, vec![1., 3., 2.5, 2.75]);
    let gates = adaptive::gates(&input, &lines, &pick, &path, &cfg).unwrap();
    assert_eq!(gates[1], Gate::Agreed);
    assert_eq!(
        gates[2],
        Gate::Split {
            gap: 0.5,
            corrected: true
        }
    );
    assert_eq!(
        gates[3],
        Gate::Split {
            gap: 0.25,
            corrected: true
        }
    );
    let mut stats = Stats::default();
    assert!(!stats.allow(gates[2], None));
    assert!(stats.allow(gates[2], cfg.energy_margin));
    assert!(!stats.allow(gates[3], cfg.energy_margin));
    assert!(adaptive::gates(&input, &lines, &Ranking::Compact(0), &path, &cfg).is_err());
    lines.iter_mut().for_each(|l| l.prefix = 0);
    let path: Vec<_> = lines[0].ids.iter().map(|&i| input.code(i)).collect();
    let gates = adaptive::gates(&input, &lines, &Ranking::Compact(0), &path, &cfg).unwrap();
    assert_eq!(gates[1], Gate::Single);
}

#[test]
fn adaptive_keeps_ranking_horizon_and_stops_at_uncertainty() {
    use adaptive::{Gate, Ranking};
    use native::Line;
    let mut cfg: Config = serde_json::from_value(json!({
        "kind":"metal", "directory":".", "rerank":true, "adaptive":"consensus", "burst":5
    }))
    .unwrap();
    let mut input = board(&[row(1, 0, 1, 0, 0), row(2, 2, 3, 0, 0)], 2);
    let mut lines: Vec<_> = [0, 1]
        .into_iter()
        .map(|i| Line {
            ids: vec![0, 1, 0, i, 1],
            key: 1,
            total: 0.,
            prefix: 3,
            partial: 0.,
        })
        .collect();
    let path: Vec<_> = lines[0].ids.iter().map(|&i| input.code(i)).collect();
    assert_eq!(panel::selection(&input, &lines, &cfg), (2, false));
    let ranking = Ranking::Compact(0);
    let gates = adaptive::gates(&input, &lines, &ranking, &path, &cfg).unwrap();
    assert_eq!(
        gates[3],
        Gate::Split {
            gap: 0.,
            corrected: false
        }
    );
    assert_eq!(gates[4], Gate::Single);
    input.rows[1][62] = 1.;
    assert_eq!(
        adaptive::gates(&input, &lines, &ranking, &path, &cfg).unwrap()[2],
        Gate::Closed
    );
    cfg.burst = 1;
    lines[1].ids[1] = 0;
    assert_eq!(panel::selection(&input, &lines, &cfg), (2, true));
    cfg.burst = 6;
    assert!(adaptive::validate(&cfg).is_err());
    cfg.adaptive = None;
    assert!(adaptive::validate(&cfg).is_ok());
}

#[test]
fn adaptive_consensus_fast_skips_only_proven_splits() {
    use adaptive::{Gate, Mode, Ranking, Stats};
    use native::Line;
    let input = board(
        &[
            row(1, 0, 1, 0, 0),
            row(2, 1, 2, 0, 0),
            row(2, 1, 3, 0, 0),
            row(10, 121, 121, 192, 0),
            row(1, 0, 1, 0, 0),
            row(2, 1, 2, 0, 0),
        ],
        4,
    );
    let line = |ids: &[usize]| Line {
        ids: ids.to_vec(),
        key: 1,
        total: 0.,
        prefix: 1,
        partial: 0.,
    };
    let mut cfg: Config = serde_json::from_value(json!({
        "kind":"metal", "directory":".", "rerank":true, "adaptive":"consensus_fast", "burst":5
    }))
    .unwrap();
    assert!(adaptive::validate(&cfg).is_ok());
    for (alternative, split) in [(vec![0, 2], 1), (vec![0, 1, 3], 2)] {
        let mut lines = [
            line(&[0, 1, 2]),
            line(&alternative),
            line(&[0, 1, 2]),
            line(&[2]),
        ];
        lines[3].key = 0;
        let path: Vec<_> = lines[0].ids.iter().map(|&id| input.code(id)).collect();
        assert_eq!(panel::selection(&input, &lines, &cfg), (3, false));
        let fast = adaptive::gates(&input, &lines, &Ranking::Compact(0), &path, &cfg).unwrap();
        assert!(matches!(
            fast[split],
            Gate::Split {
                corrected: false,
                ..
            }
        ));
        cfg.adaptive = Some(Mode::Consensus);
        assert_eq!(panel::selection(&input, &lines, &cfg), (3, true));
        let path: Vec<_> = lines[1].ids.iter().map(|&id| input.code(id)).collect();
        let ranked = Ranking::Corrected(1, vec![1., 3., 2.]);
        let standard = adaptive::gates(&input, &lines, &ranked, &path, &cfg).unwrap();
        assert_eq!(&fast[..split], &standard[..split]);
        for gate in [fast[split], standard[split]] {
            assert!(!Stats::default().allow(gate, None));
        }
        cfg.adaptive = Some(Mode::ConsensusFast);
    }

    for other in [&[2, 1, 3][..], &[4, 1, 3], &[0, 5, 3], &[0], &[0, 1]] {
        let lines = [line(&[0, 1, 2]), line(other), line(&[0, 1, 3])];
        assert_eq!(panel::selection(&input, &lines, &cfg), (3, true));
    }
}
