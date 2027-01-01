use super::GoalChoice;

fn value_choice(values: &[f32], proposal: &[f32]) -> Option<usize> {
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

pub(super) fn select(values: &[f32], proposal: &[f32], mode: GoalChoice) -> Result<usize, String> {
    match mode {
        GoalChoice::Model => value_choice(values, proposal),
        GoalChoice::SlowOnly => (0..values.len()).max_by(|&a, &b| values[a].total_cmp(&values[b])),
    }
    .ok_or_else(|| "empty graph goal catalog".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_model_breaks_value_ties_by_proposal() {
        let scores = [1., 1.];
        let priors = [0.7, 0.3];
        assert_eq!(select(&scores, &priors, GoalChoice::Model).unwrap(), 0);
        assert_eq!(select(&scores, &priors, GoalChoice::SlowOnly).unwrap(), 1);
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
