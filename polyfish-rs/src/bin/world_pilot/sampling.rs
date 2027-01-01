#[derive(Clone, Copy)]
pub(super) struct SamplingSpec {
    pub(super) temperature: f64,
    pub(super) draw: f64,
}

#[derive(Clone, Copy)]
pub(super) struct ActorDecision {
    pub(super) index: usize,
    pub(super) behavior_logp: Option<f64>,
}

fn mix(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

pub(super) fn decision_seed(
    run_seed: u64,
    replica: u64,
    map_seed: i64,
    seat: i32,
    turn: i32,
    ply: usize,
) -> u64 {
    let mut value = mix(run_seed ^ replica.wrapping_mul(0x9e3779b97f4a7c15));
    for part in [map_seed as u64, seat as u64, turn as u64, ply as u64] {
        value = mix(value ^ part);
    }
    value
}

pub(super) fn draw(
    run_seed: u64,
    replica: u64,
    map_seed: i64,
    seat: i32,
    turn: i32,
    ply: usize,
) -> f64 {
    let value = decision_seed(run_seed, replica, map_seed, seat, turn, ply);
    ((value >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64)
}

pub(super) fn choose(
    scores: &[f32],
    sampling: Option<SamplingSpec>,
) -> Result<ActorDecision, String> {
    if scores.is_empty() {
        return Err("actor returned no scores".into());
    }
    let mut best = 0;
    for index in 1..scores.len() {
        if scores[index].total_cmp(&scores[best]).is_gt() {
            best = index;
        }
    }
    let Some(spec) = sampling else {
        return Ok(ActorDecision {
            index: best,
            behavior_logp: None,
        });
    };
    if !spec.temperature.is_finite()
        || spec.temperature <= 0.0
        || !spec.draw.is_finite()
        || !(0.0..1.0).contains(&spec.draw)
        || scores.iter().any(|score| !score.is_finite())
    {
        return Err("invalid sampled actor scores or sampling parameters".into());
    }
    let max = scores[best] as f64 / spec.temperature;
    let weights: Vec<f64> = scores
        .iter()
        .map(|&score| (score as f64 / spec.temperature - max).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let threshold = spec.draw * total;
    let mut cumulative = 0.0;
    let mut chosen = scores.len() - 1;
    for (index, weight) in weights.iter().enumerate() {
        cumulative += weight;
        if cumulative > threshold {
            chosen = index;
            break;
        }
    }
    Ok(ActorDecision {
        index: chosen,
        behavior_logp: Some(weights[chosen].ln() - total.ln()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_is_deterministic_and_preserves_argmax() {
        let scores = [0.0, 1.0, 1.0];
        assert_eq!(choose(&scores, None).unwrap().index, 1);
        let uniform = draw(7, 2, 19, 1, 5, 3);
        assert_eq!(uniform, draw(7, 2, 19, 1, 5, 3));
        assert!(uniform > 0.0 && uniform < 1.0);
        let selected = choose(
            &scores,
            Some(SamplingSpec {
                temperature: 0.2,
                draw: uniform,
            }),
        )
        .unwrap();
        assert!(selected.index < scores.len());
        assert!(selected.behavior_logp.unwrap().is_finite());
    }
}
