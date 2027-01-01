use super::*;
use catalog::{Code, Input};
use native::Line;

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    Consensus,
    ConsensusFast,
    Energy,
}

pub(super) fn validate(cfg: &Config) -> Result<(), String> {
    if cfg.adaptive.is_some()
        && (cfg.kind != "metal" || !cfg.rerank || !(1..=5).contains(&cfg.burst))
    {
        return Err("adaptive commitment requires Metal reranking and a cap of 1..5".into());
    }
    match (cfg.adaptive, cfg.energy_margin) {
        (Some(Mode::Energy), Some(m)) if m.is_finite() && m >= 0. => Ok(()),
        (Some(Mode::Energy), _) => Err("energy requires a finite nonnegative margin".into()),
        (_, Some(_)) => Err("energy_margin requires energy mode".into()),
        _ => Ok(()),
    }
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub(super) enum Ranking {
    Compact(usize),
    Corrected(usize, Vec<f64>),
}

impl Ranking {
    pub fn index(&self) -> usize {
        match self {
            Self::Compact(i) | Self::Corrected(i, _) => *i,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Gate {
    Single,
    Agreed,
    Split { gap: f64, corrected: bool },
    Closed,
}

pub(super) type Gates = [Gate; 5];

// All winners commit the same prefix before this first disputed action.
pub(super) fn guaranteed_split(input: &Input, tier: &[Line]) -> bool {
    let first = &tier[0].ids;
    for j in 0..3 {
        if tier.iter().any(|line| line.ids.len() <= j) {
            return false;
        }
        if tier[1..].iter().any(|line| line.ids[j] != first[j]) {
            return j > 0
                && tier[1..]
                    .iter()
                    .any(|line| input.code(line.ids[j]) != input.code(first[j]));
        }
    }
    false
}

pub(super) fn gates(
    input: &Input,
    lines: &[Line],
    ranking: &Ranking,
    path: &[Code],
    cfg: &Config,
) -> Result<Gates, String> {
    let winner = &lines[ranking.index()];
    let (n, useful) = panel::selection(input, lines, cfg);
    let scores = match ranking {
        Ranking::Corrected(_, scores)
            if useful && scores.len() == n && scores.iter().all(|x| x.is_finite()) =>
        {
            Some(scores)
        }
        Ranking::Compact(0) if !useful => None,
        _ => return Err("missing or inconsistent adaptive scores".into()),
    };
    let mut result = [Gate::Closed; 5];
    for j in 1..path.len().min(cfg.burst) {
        if input.rows[winner.ids[j - 1]][62] > 0. || (j == 1 && path[0][0] == 9) {
            break;
        }
        let mut same = 0;
        let mut best = f64::NEG_INFINITY;
        let mut other = f64::NEG_INFINITY;
        for (i, line) in lines[..n].iter().enumerate() {
            if line.ids.len() <= j
                || !line.ids[..j]
                    .iter()
                    .map(|&id| input.code(id))
                    .eq(path[..j].iter().copied())
            {
                continue;
            }
            let score = scores.map_or(f64::from(line.total), |s| s[i]);
            if input.code(line.ids[j]) == path[j] {
                same += 1;
                best = best.max(score);
            } else {
                other = other.max(score);
            }
        }
        result[j] = if other.is_finite() {
            Gate::Split {
                gap: best - other,
                corrected: scores.is_some(),
            }
        } else if same > 1 {
            Gate::Agreed
        } else {
            Gate::Single
        };
    }
    Ok(result)
}

#[derive(Default, serde::Serialize)]
pub(super) struct Stats {
    single: usize,
    agreed: usize,
    splits: usize,
    stopped: usize,
    confident: usize,
    corrected_splits: usize,
    compact_splits: usize,
    gap_sum: f64,
}

impl Stats {
    pub fn allow(&mut self, gate: Gate, margin: Option<f64>) -> bool {
        match gate {
            Gate::Closed => return false,
            Gate::Single => self.single += 1,
            Gate::Agreed => self.agreed += 1,
            Gate::Split { gap, corrected } => {
                self.splits += 1;
                self.gap_sum += gap;
                self.corrected_splits += usize::from(corrected);
                self.compact_splits += usize::from(!corrected);
                if !margin.is_some_and(|m| gap > m) {
                    self.stopped += 1;
                    return false;
                }
                self.confident += 1;
            }
        }
        true
    }

    pub fn merge(&mut self, other: &Self) {
        self.single += other.single;
        self.agreed += other.agreed;
        self.splits += other.splits;
        self.stopped += other.stopped;
        self.confident += other.confident;
        self.corrected_splits += other.corrected_splits;
        self.compact_splits += other.compact_splits;
        self.gap_sum += other.gap_sum;
    }
}
