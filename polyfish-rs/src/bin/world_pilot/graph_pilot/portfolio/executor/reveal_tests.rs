use super::*;

fn action(kind: usize, from: usize, to: usize, goal: u32) -> Row {
    let mut row = [0.; 64];
    row[kind] = 1.;
    row[48..52].copy_from_slice(&[kind, from, to, 192].map(|x| x as f32));
    row[52] = goal as f32;
    row[56] = 192.;
    row[57] = 121.;
    row[59] = 121.;
    row
}

fn fixture() -> Input {
    let mut step = action(2, 8, 9, 4);
    step[62] = 1.;
    let mut summon = action(5, 23, 121, 2);
    summon[23] = 0.3;
    let mut info = Opportunities {
        explore: 4,
        actions: vec![0, 1, 2],
        ..Default::default()
    };
    info.fog[2] = 1 << 10;
    Input {
        goals: [0, 0, 0, 3],
        real: 3,
        original: 3,
        rows: vec![action(1, 5, 6, 1), summon, step],
        reveal: Some(info),
        ..Default::default()
    }
}

fn line(ids: &[usize], done: u32) -> Line {
    Line {
        ids: ids.to_vec(),
        total: 0.,
        key: exact::priority(done, 0, 0, 0, 0, 0),
        prefix: ids.len() - 1,
        partial: 0.,
    }
}

fn projected(b: &Input, path: &[usize], done: u32) -> Option<u32> {
    estimate(b, b.reveal.as_ref().unwrap(), &line(path, done), done)
}

#[test]
fn reveal_preserves_the_prefix_without_appending_hypothetical_moves() {
    let mut stats = Stats::default();
    let mut lines = vec![line(&[0, 1], 3)];
    stats.merge(&fixture(), &mut lines, vec![(line(&[2], 4), 4)], 1, 2);
    assert_eq!(lines[0].ids, [2]);
    assert_eq!(lines[0].key, line(&[2], 7).key);
    assert_eq!(stats.promoted, 1);
    assert_eq!(stats.first, 1);
}

#[test]
fn reveal_accounts_for_source_destination_and_remaining_stars() {
    let mut b = fixture();
    b.rows[0][49] = 8.;
    assert_eq!(projected(&b, &[2], 4), Some(line(&[2], 6).key));
    b.rows[1][49] = 9.;
    assert_eq!(projected(&b, &[2], 4), None);
    b.rows[1][49] = 23.;
    b.goals[3] = 2;
    assert_eq!(projected(&b, &[2], 4), None);
    b.goals[3] = 3;
    b.rows[0][49] = 5.;
    b.rows[0][23] = 0.1;
    assert_eq!(projected(&b, &[0, 2], 5), None);
    b.rows[0][23] = 0.;
    assert_eq!(projected(&b, &[0, 2], 5), Some(line(&[2], 7).key));
    b.real = 2;
    assert_eq!(projected(&b, &[2], 4), None);
}

#[test]
fn reveal_rejects_repeated_fog_and_lost_garrisons() {
    let mut b = fixture();
    b.rows[0] = action(2, 5, 6, 1);
    b.rows[0][62] = 1.;
    b.goals[3] = 0;
    let info = b.reveal.as_mut().unwrap();
    info.explore = 5;
    info.fog[0] = info.fog[2];
    assert_eq!(projected(&b, &[2], 4), None);
    b.reveal.as_mut().unwrap().fog[0] |= 1 << 7;
    assert_eq!(projected(&b, &[2], 4), Some(line(&[2], 5).key));
    b.goals[0] = 8;
    b.goals[1] = 8;
    b.rows[0][53] = 8.;
    assert_eq!(projected(&b, &[2], 12), None);
    b.rows[2][53] = 8.;
    assert_eq!(projected(&b, &[2], 4), None);
}

#[test]
fn reveal_funds_only_route_research_and_retains_overlap_penalty() {
    let mut b = fixture();
    b.goals[2] = 3;
    b.rows[0] = action(8, 121, 121, 1);
    b.rows[0][23] = 0.3;
    b.rows[1] = action(8, 121, 121, 2);
    b.rows[1][23] = 0.3;
    b.rows[2][61] = 1.;
    assert_eq!(projected(&b, &[2], 4), Some(line(&[2], 5).key - (1 << 21)));
    b.rows[0][63] = 1.;
    assert_eq!(
        projected(&b, &[2], 4),
        Some(exact::priority(5, 0, 0, 0, 0, 1) - (1 << 21))
    );
}

#[test]
fn reveal_yields_to_a_root_winning_capture() {
    let mut b = fixture();
    b.rows[0] = action(3, 5, 121, 1);
    b.reveal.as_mut().unwrap().win = Some(0);
    let mut lines = vec![line(&[2], 4)];
    let mut stats = Stats::default();
    stats.merge(&b, &mut lines, vec![], 1, 2);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].ids, [0]);
    assert_eq!(stats.terminal, 1);
}

#[test]
fn metal_reveal_archive_survives_pruning_in_a_mixed_batch() {
    if apple_metal::MetalDevice::system_default().is_none() {
        return;
    }
    let mut gpu = Metal::new(&vec![0.; 106059]).unwrap();
    let mut config: Config = serde_json::from_value(json!({
        "kind":"metal", "directory":".", "depth":3, "width":3, "rerank":true
    }))
    .unwrap();
    let inputs = [
        fixture(),
        Input {
            rows: vec![action(10, 121, 121, 0)],
            real: 1,
            ..Default::default()
        },
        fixture(),
    ];
    let ordinary = gpu.finalists(&inputs, &config).unwrap();
    assert!(ordinary[0].iter().all(|l| l.ids != [2]));
    config.reveal_budget = 1;
    let results = gpu.finalists(&inputs, &config).unwrap();
    assert_eq!(results[1][0].ids, [0]);
    for board in [0, 2] {
        assert!(
            results[board]
                .iter()
                .any(|l| l.ids == [2] && l.key == line(&[2], 7).key)
        );
    }
    assert_eq!(gpu.reveal_stats()["archived_boards"], 2);
    assert_eq!(gpu.reveal_stats()["top_tier_boards"], 2);
}
