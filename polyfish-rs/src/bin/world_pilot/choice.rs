use super::{Goal, GoalChoice};
use serde_json::Value;

pub(super) fn value_choice(values: &[f32], proposal: &[f32]) -> Option<usize> {
    const EPS: f32 = 1e-6;
    (0..values.len()).reduce(|best, index| {
        let gap = values[index] - values[best];
        if gap > EPS
            || (gap.abs() <= EPS
                && (proposal[index] > proposal[best] + EPS
                    || ((proposal[index] - proposal[best]).abs() <= EPS && index < best)))
        {
            index
        } else {
            best
        }
    })
}

pub(super) fn select(
    goals: &[Goal],
    plan: Option<&Value>,
    mode: GoalChoice,
    margin: f64,
) -> Result<usize, String> {
    let first_reach = || goals.iter().position(|g| g.kind == 0).unwrap_or(0);
    let Some(plan) = plan else {
        return Ok(first_reach());
    };
    match mode {
        GoalChoice::FirstReach => Ok(first_reach()),
        GoalChoice::ReachValue => {
            let scores = plan["values"].as_array().ok_or("plan missing values")?;
            if scores.len() != goals.len() {
                return Err("plan values length mismatch".into());
            }
            Ok(goals
                .iter()
                .enumerate()
                .filter(|(_, goal)| goal.kind == 0)
                .filter_map(|(i, _)| {
                    scores[i]
                        .as_f64()
                        .filter(|score| score.is_finite())
                        .map(|score| (i, score))
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
                .unwrap_or_else(first_reach))
        }
        GoalChoice::Guarded => {
            let scores = plan["values"].as_array().ok_or("plan missing values")?;
            if scores.len() != goals.len() {
                return Err("plan values length mismatch".into());
            }
            let base = first_reach();
            let base_score = scores[base].as_f64().ok_or("invalid base value")?;
            let best = scores
                .iter()
                .enumerate()
                .filter_map(|(i, x)| x.as_f64().filter(|s| s.is_finite()).map(|s| (i, s)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .ok_or("plan values has no scores")?;
            Ok(if best.1 > base_score + margin {
                best.0
            } else {
                base
            })
        }
        GoalChoice::Model => plan["chosen"]
            .as_u64()
            .map(|v| v as usize)
            .ok_or("plan missing chosen".into()),
        GoalChoice::PolicyOnly | GoalChoice::Direct | GoalChoice::SlowOnly => {
            let field = match mode {
                GoalChoice::PolicyOnly => "proposal",
                GoalChoice::Direct => "direct",
                _ => "values",
            };
            let scores = plan[field]
                .as_array()
                .ok_or(format!("plan missing {field}"))?;
            if scores.len() != goals.len() {
                return Err(format!("plan {field} length mismatch"));
            }
            scores
                .iter()
                .enumerate()
                .filter_map(|(i, x)| x.as_f64().map(|s| (i, s)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|x| x.0)
                .ok_or(format!("plan {field} has no scores"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ablations_choose_their_own_ranker() {
        let goals = vec![
            Goal {
                kind: 0,
                tile: 1,
                reserve: 0,
            },
            Goal {
                kind: 0,
                tile: 2,
                reserve: 0,
            },
            Goal {
                kind: 2,
                tile: -1,
                reserve: 5,
            },
        ];
        let plan = json!({"chosen": 1, "proposal": [0.0, 1.0, 2.0],
                          "direct": [2.0, 1.0, 0.0], "values": [0.0, 3.0, 1.0]});
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::Model, 0.25).unwrap(),
            1
        );
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::FirstReach, 0.25).unwrap(),
            0
        );
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::ReachValue, 0.25).unwrap(),
            1
        );
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::PolicyOnly, 0.25).unwrap(),
            2
        );
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::Direct, 0.25).unwrap(),
            0
        );
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::SlowOnly, 0.25).unwrap(),
            1
        );
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::Guarded, 3.25).unwrap(),
            0
        );
        assert_eq!(
            select(&goals, Some(&plan), GoalChoice::Guarded, 2.0).unwrap(),
            1
        );
    }

    #[test]
    fn saturated_value_tie_uses_proposal_then_index() {
        assert_eq!(
            value_choice(&[-0.99986720, -0.99986726], &[-0.326, -0.159]),
            Some(1)
        );
        assert_eq!(value_choice(&[0.0, 0.5, 0.5], &[0.0, 0.0, 0.0]), Some(1));
    }

    #[test]
    fn high_value_goal_wins_even_with_lowest_proposal() {
        assert_eq!(
            value_choice(&[0.1, 0.2, 0.3, 0.4, 0.9], &[4.0, 3.0, 2.0, 1.0, 0.0]),
            Some(4)
        );
    }
}
