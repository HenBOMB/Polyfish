use super::*;
use crate::Goal;

#[test]
#[ignore = "local Metal profiling with saved actor observations"]
fn frozen_inference_batch() {
    let root = "diagnostics/world_pilot_20261114";
    let model = format!("{root}/train_model_actor_own_w1_actor_only/pilot_1.pt");
    let artifact = format!("{root}/native_metal_v1");
    let source = std::fs::read_to_string(format!("{root}/pooled_geo_100_8_behavior.jsonl"))
        .expect("saved full-trace turns");
    let legal_target = std::env::var("POLYFISH_PILOT_PROFILE_LEGAL")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(36);
    let mut actors = Vec::new();
    let mut plans = Vec::new();
    for line in source.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        if plans.len() < 16 {
            let mut goals: Vec<Goal> = serde_json::from_value(row["catalog"].clone()).unwrap();
            goals.truncate(4);
            plans.push(PlanInput {
                obs: serde_json::from_value(row["observation"].clone()).unwrap(),
                goals,
            });
        }
        if actors.len() < 48 {
            for step in row["steps"].as_array().unwrap() {
                let mut legal: Vec<[usize; 4]> =
                    serde_json::from_value(step["legal"].clone()).unwrap();
                if legal.len() < legal_target {
                    continue;
                }
                legal.truncate(legal_target);
                actors.push(ActorInput {
                    obs: serde_json::from_value(step["observation"].clone()).unwrap(),
                    goal: serde_json::from_value(row["goal"].clone()).unwrap(),
                    target: vec![0.0; LATENT],
                    legal,
                    shared_board: None,
                });
                if actors.len() == 48 {
                    break;
                }
            }
        }
    }
    assert_eq!(actors.len(), 48);
    assert_eq!(plans.len(), 16);
    let scenario =
        std::env::var("POLYFISH_PILOT_PROFILE_SCENARIO").unwrap_or_else(|_| "mixed".to_owned());
    if scenario == "actor" {
        plans.clear();
    } else {
        assert_eq!(scenario, "mixed");
    }
    let pilot = MetalPilot::load(&artifact, &model).unwrap();
    let iterations = std::env::var("POLYFISH_PILOT_PROFILE_ITERS")
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
        .unwrap_or(100);
    for _ in 0..5 {
        pilot
            .submit(plans.clone(), actors.clone())
            .unwrap()
            .finish()
            .unwrap();
    }
    let start = Instant::now();
    let mut checksum = 0usize;
    for _ in 0..iterations {
        let (_, chosen) = pilot
            .submit(plans.clone(), actors.clone())
            .unwrap()
            .finish()
            .unwrap();
        checksum += chosen.iter().sum::<usize>();
    }
    println!(
        "{}",
        json!({
            "scenario":scenario,
            "legal_per_actor":legal_target,
            "skip_fast_block":std::env::var_os("POLYFISH_PILOT_SKIP_FAST_BLOCK").is_some(),
            "iterations":iterations,
            "wall_seconds":start.elapsed().as_secs_f64(),
            "checksum":checksum,
            "profile":pilot.timing_report(),
        })
    );
}

#[test]
#[ignore = "local Metal parity probe with saved observations"]
fn real_encoder_head_parity() {
    let root = "diagnostics/world_pilot_20261114";
    let model = format!("{root}/train_model_actor_own_w1_actor_only/pilot_1.pt");
    let artifact = format!("{root}/native_metal_v1");
    let source = std::fs::read_to_string(format!("{root}/pooled_geo_100_8_behavior.jsonl"))
        .expect("saved full-trace turns");
    let plan_count = std::env::var("POLYFISH_PILOT_PARITY_PLANS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(4);
    let actor_count = std::env::var("POLYFISH_PILOT_PARITY_ACTORS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(4);
    let legal_target = std::env::var("POLYFISH_PILOT_PARITY_LEGAL")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(8);
    let mut plans = Vec::new();
    let mut actors = Vec::new();
    for line in source.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        if plans.len() < plan_count {
            let mut goals: Vec<Goal> = serde_json::from_value(row["catalog"].clone()).unwrap();
            goals.truncate(4);
            plans.push(PlanInput {
                obs: serde_json::from_value(row["observation"].clone()).unwrap(),
                goals,
            });
        }
        for step in row["steps"].as_array().unwrap() {
            if actors.len() == actor_count {
                break;
            }
            let mut legal: Vec<[usize; 4]> = serde_json::from_value(step["legal"].clone()).unwrap();
            if legal.len() < legal_target {
                continue;
            }
            legal.truncate(legal_target);
            actors.push(ActorInput {
                obs: serde_json::from_value(step["observation"].clone()).unwrap(),
                goal: serde_json::from_value(row["goal"].clone()).unwrap(),
                target: vec![0.0; LATENT],
                legal,
                shared_board: None,
            });
        }
        if plans.len() == plan_count && actors.len() == actor_count {
            break;
        }
    }
    assert_eq!(plans.len(), plan_count);
    assert_eq!(actors.len(), actor_count);
    let raw = |pilot: &MetalPilot| {
        let mut pending = pilot.submit(plans.clone(), actors.clone()).unwrap();
        pending.wait();
        let read_started = Instant::now();
        let arrays = pending
            .outputs
            .iter()
            .map(|tensor| tensor.read_f32().unwrap())
            .collect::<Vec<_>>();
        pending.release(read_started);
        arrays
    };
    let mut encoder = MetalPilot::load(&artifact, &model).unwrap();
    encoder.encoder_only = true;
    let embeddings = raw(&encoder);
    assert_eq!(embeddings.len(), 2);
    let fused = MetalPilot::load(&artifact, &model).unwrap();
    let full = raw(&fused);
    let mut heads = MetalPilot::load(&artifact, &model).unwrap();
    heads.feed_embeddings = true;
    heads
        .test_embeddings
        .replace(Some((embeddings[0].clone(), embeddings[1].clone())));
    let split = raw(&heads);
    assert_eq!(full.len(), split.len());
    let differences = full
        .iter()
        .zip(&split)
        .map(|(left, right)| {
            assert_eq!(left.len(), right.len());
            left.iter()
                .zip(right)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max)
        })
        .collect::<Vec<_>>();
    println!("{}", json!({"max_abs_differences":differences}));
    assert!(differences.iter().all(|value| *value < 5e-4));
}
