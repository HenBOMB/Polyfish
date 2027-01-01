use super::catalog::Code;
use super::exact::{Beam, Tree};
use super::*;

#[derive(Default, Serialize)]
pub(super) struct Metrics {
    forced: usize,
    searched: usize,
    simulations: usize,
    expanded: usize,
    max_depth: usize,
}

#[derive(Default)]
struct Stats {
    visits: usize,
    best_goal: u32,
    at_best: usize,
    total: f32,
}

impl Stats {
    fn observe(&mut self, goal: u32, strength: f32) {
        self.visits += 1;
        if goal > self.best_goal {
            self.best_goal = goal;
            self.at_best = 0;
            self.total = 0.;
        }
        if goal == self.best_goal {
            self.at_best += 1;
            self.total += strength;
        }
    }

    fn mean(&self) -> f32 {
        self.total / self.at_best.max(1) as f32
    }

    fn uct(&self, parent_visits: usize) -> f32 {
        self.mean() + 0.6 * ((parent_visits as f32).ln() / self.visits as f32).sqrt()
    }
}

struct Node {
    position: Beam,
    children: Option<Vec<Node>>,
    stats: Stats,
}

impl Node {
    fn new(position: Beam) -> Self {
        Self {
            position,
            children: None,
            stats: Stats::default(),
        }
    }

    fn expand(&mut self, tree: &Tree<'_>, metrics: &mut Metrics) -> Result<(), String> {
        let mut moves = Vec::new();
        tree.expand(&self.position, &mut moves)?;
        metrics.expanded += moves.len();
        self.children = Some(moves.into_iter().map(Self::new).collect());
        Ok(())
    }

    fn visit(&mut self, tree: &Tree<'_>, metrics: &mut Metrics) -> Result<(u32, f32), String> {
        if self.stats.visits != 0 && self.children.is_none() {
            self.expand(tree, metrics)?;
        }
        let visits = self.stats.visits;
        let result = if let Some(children) = self.children.as_mut().filter(|v| !v.is_empty()) {
            let i = choose(children.iter().map(|n| &n.stats), Some(visits));
            children[i].visit(tree, metrics)?
        } else {
            metrics.max_depth = metrics.max_depth.max(self.position.plan.len());
            (self.position.key, (0.5 * self.position.value).tanh())
        };
        self.stats.observe(result.0, result.1);
        Ok(result)
    }
}

// Explore each proposal once. Within the best observed goal tier, use UCT for
// traversal and root visits for play. Preserve the actor's order on ties.
fn choose<'a>(candidates: impl Iterator<Item = &'a Stats>, parent: Option<usize>) -> usize {
    let mut best: Option<(usize, &Stats)> = None;
    for (i, s) in candidates.enumerate() {
        if s.visits == 0 {
            if parent.is_some() {
                return i;
            }
            continue;
        }
        let better = best.is_none_or(|(_, other)| {
            if s.best_goal != other.best_goal {
                return s.best_goal > other.best_goal;
            }
            match parent {
                Some(n) => s.uct(n) > other.uct(n),
                None => {
                    s.visits > other.visits || (s.visits == other.visits && s.mean() > other.mean())
                }
            }
        });
        if better {
            best = Some((i, s));
        }
    }
    best.expect("no searched action").0
}

pub(super) fn search(
    b: &Board,
    view: Game,
    w: &[f32],
    cfg: &Config,
    metrics: &mut Metrics,
) -> Result<(usize, Vec<Code>), String> {
    let (tree, start) = Tree::new(b, view, w, cfg);
    let mut root = Node::new(start);
    root.expand(&tree, metrics)?;
    let actions = root.children.as_ref().unwrap();
    let index = match actions.len() {
        0 => return Err("no viable MCTS action".into()),
        1 => {
            metrics.forced += 1;
            0
        }
        _ => {
            metrics.searched += 1;
            for _ in 0..cfg.simulations {
                root.visit(&tree, metrics)?;
            }
            metrics.simulations += root.stats.visits;
            choose(
                root.children.as_ref().unwrap().iter().map(|n| &n.stats),
                None,
            )
        }
    };
    let choice = &root.children.as_ref().unwrap()[index].position;
    Ok((choice.first, choice.plan.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explore_then_respect_priority_and_use_visits() {
        let mut stats = [Stats::default(), Stats::default()];
        for _ in 0..10 {
            stats[0].observe(1, 0.9);
        }
        assert_eq!(choose(stats.iter(), Some(10)), 1);
        stats[1].observe(1, 0.85);
        assert_eq!(choose(stats.iter(), Some(11)), 1);
        assert_eq!(choose(stats.iter(), None), 0);
        stats[1].observe(2, -0.5);
        stats[1].observe(0, 1.0);
        assert_eq!(stats[1].mean(), -0.5);
        assert_eq!(choose(stats.iter(), Some(13)), 1);
        assert_eq!(choose(stats.iter(), None), 1);
    }
}
