use super::*;
use catalog::Code;
use std::collections::BTreeMap;

// Indices 0..=9 mirror trace_layer. A proposal (8) needs the next beam to tell if it survived.
const LABELS: [&str; 12] = [
    "missing",
    "not_legal_root",
    "closed",
    "reward_gate",
    "stars",
    "conflict_or_prerequisite",
    "margin",
    "proposal_limit",
    "beam",
    "generator",
    "lost_after_endpoint",
    "finalist",
];

fn progress(stage: usize) -> usize {
    match stage {
        9 => 6,
        6..=8 => stage + 1,
        _ => stage,
    }
}

/// Read the original search's proposals under every retained parent up to the exact Step.
/// A GPU proposal can be illegal in the real state. Check its prefix with the engine.
pub(in super::super) fn stages(
    input: &Input,
    cfg: &Config,
    layers: &[u32],
    Order(kind, source, target): Order,
) -> Result<Value, String> {
    let slots = cfg.pruning.map_or(12, |p| p.beam);
    let stride = input.rows.len() + 11;
    if kind != 2 || !(1..=10).contains(&cfg.depth) || layers.len() != cfg.depth * slots * stride {
        return Err("invalid exploration order or Metal trace dimensions".into());
    }
    let matches = |a: &Code| a[..3] == [2, source, target];
    let steps: Vec<_> = (0..input.rows.len())
        .filter(|&i| matches(&input.code(i)))
        .collect();
    if steps.is_empty() {
        return Ok(json!({"opening":"missing","stage":"missing","depth":1,
            "paths":[],"rejected":[],"counts":{"missing":1}}));
    }

    let mut parents = vec![(0, Vec::<Code>::new())];
    let mut proposals = BTreeMap::new();
    let mut retained = BTreeMap::new();
    for (t, layer) in layers.chunks_exact(slots * stride).enumerate() {
        for (k, prefix) in parents.drain(..) {
            for &id in &steps {
                let stage = layer[k * stride + 11 + id] as usize;
                if stage > 9 {
                    return Err("invalid Metal proposal stage".into());
                }
                let mut path = prefix.clone();
                path.push(input.code(id));
                let best = proposals.entry(path).or_insert(0);
                if progress(stage) > progress(*best) {
                    *best = stage;
                }
            }
        }
        for (k, slot) in layer.chunks_exact(stride).enumerate() {
            let n = slot[0] as usize;
            if n == 0 {
                continue;
            }
            if n > t + 1 || slot[1..=n].iter().any(|&i| i as usize >= input.rows.len()) {
                return Err("invalid Metal beam prefix".into());
            }
            let path: Vec<_> = slot[1..=n]
                .iter()
                .map(|&i| input.code(i as usize))
                .collect();
            if let Some(end) = path.iter().position(matches) {
                let hit = &path[..=end];
                if proposals.get(hit) != Some(&8) {
                    return Err("retained exploration step absent from proposals".into());
                }
                retained.insert(hit.to_vec(), t + 1);
            } else {
                parents.push((k, path));
            }
        }
    }

    let mut counts = BTreeMap::new();
    let mut paths = Vec::new();
    let mut rejected = Vec::new();
    let mut opening = 0;
    let mut best = 0;
    let mut depth = 1;
    for (path, stage) in proposals {
        let n = path.len();
        let survived_to = retained.get(&path).copied().unwrap_or(n - 1);
        let stage = if survived_to == cfg.depth {
            11
        } else if survived_to >= n {
            10
        } else {
            stage
        };
        if n == 1 && progress(stage) > progress(opening) {
            opening = stage;
        }
        if progress(stage) > progress(best) || (stage == best && n < depth) {
            best = stage;
            depth = n;
        }
        *counts.entry(LABELS[stage]).or_insert(0usize) += 1;
        if stage == 2 {
            continue;
        }
        let entry = json!({"path":path,"stage":LABELS[stage],"depth":n,"survived_to":survived_to});
        if matches!(stage, 8 | 10 | 11) {
            paths.push(entry);
        } else {
            rejected.push(entry);
        }
    }
    Ok(
        json!({"opening":LABELS[opening],"stage":LABELS[best],"depth":depth,
        "paths":paths,"rejected":rejected,"counts":counts}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Input, Config, Vec<u32>) {
        let mut input = Input::default();
        for i in 0..4 {
            let mut row = [0.; 64];
            row[48..52].copy_from_slice(&[2., i as f32, (30 + i) as f32, 192.]);
            input.rows.push(row);
        }
        let cfg = serde_json::from_value(json!({
            "kind":"metal", "directory":".", "depth":3, "width":12,
            "pruning":{"beam":24,"children":6,"through":9,"prior":0.0,"reorder":1.0,"margin":1.1}
        }))
        .unwrap();
        (input, cfg, vec![0; 3 * 24 * 15])
    }

    // Slot paths are post-prune. The action stages in the same slot refer to the prior layer.
    fn slot(trace: &mut [u32], depth: usize, k: usize, next: &[u32], stage: u32) {
        let start = ((depth - 1) * 24 + k) * 15;
        trace[start] = next.len() as u32;
        trace[start + 1..start + 1 + next.len()].copy_from_slice(next);
        trace[start + 11] = stage;
    }

    #[test]
    fn follows_every_proposed_hit_through_pruning_and_closed_holds() {
        let (input, cfg, mut trace) = fixture();
        slot(&mut trace, 1, 0, &[1], 8);
        slot(&mut trace, 1, 1, &[2], 0);
        slot(&mut trace, 1, 2, &[3], 0);
        slot(&mut trace, 2, 0, &[3, 0], 8);
        slot(&mut trace, 2, 1, &[1, 0], 8);
        slot(&mut trace, 2, 2, &[], 8);
        slot(&mut trace, 3, 0, &[1, 0], 2);
        slot(&mut trace, 3, 1, &[], 2);
        let out = stages(&input, &cfg, &trace, Order(2, 0, 30)).unwrap();
        assert_eq!(out["opening"], "beam");
        assert_eq!(out["stage"], "finalist");
        assert_eq!(out["depth"], 2);
        assert_eq!(
            out["counts"],
            json!({"beam":2,"lost_after_endpoint":1,"finalist":1})
        );
        let paths = out["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 4);
        assert_eq!(paths[1]["path"], json!([input.code(1), input.code(0)]));
        assert_eq!(paths[1]["survived_to"], 3);
        assert_eq!(paths[2]["survived_to"], 1);
        assert_eq!(paths[3]["survived_to"], 2);
    }

    #[test]
    fn separates_generator_and_shortlist_on_distinct_parents() {
        let (input, cfg, mut trace) = fixture();
        slot(&mut trace, 1, 0, &[1], 1);
        slot(&mut trace, 1, 1, &[2], 0);
        slot(&mut trace, 1, 2, &[3], 0);
        slot(&mut trace, 2, 0, &[], 9);
        slot(&mut trace, 2, 1, &[], 6);
        slot(&mut trace, 2, 2, &[], 7);
        let out = stages(&input, &cfg, &trace, Order(2, 0, 30)).unwrap();
        assert_eq!(out["opening"], "not_legal_root");
        assert_eq!(out["stage"], "proposal_limit");
        assert_eq!(out["paths"], json!([]));
        assert_eq!(out["rejected"][1]["stage"], "generator");
        assert_eq!(out["rejected"][2]["stage"], "margin");
        assert_eq!(out["rejected"][3]["stage"], "proposal_limit");
    }
}
