use super::Analysis;
use super::investment::{Investment, Key};

#[derive(Clone, Copy)]
struct Active {
    key: Key,
    expires: i32,
    cost: i32,
    player: i32,
}

#[derive(Clone, Default)]
pub(super) struct Savings {
    active: Option<Active>,
    blocked: Option<(Key, i32, i32)>,
    pub floor: i32,
    pub reason: &'static str,
}

impl Savings {
    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub fn cancel(&mut self, reason: &'static str) {
        self.active = None;
        self.floor = 0;
        self.reason = reason;
    }

    #[cfg(feature = "strategist-study")]
    pub fn deadline(&self) -> Option<i32> {
        self.active.map(|active| active.expires)
    }

    pub fn reprice(
        &mut self,
        turn: i32,
        analysis: &Analysis,
        candidate: Option<Investment>,
        allowed: bool,
    ) {
        self.floor = 0;
        if !allowed {
            self.cancel("emergency or early recruitment");
            return;
        }
        let Some(candidate) = candidate else {
            self.cancel("no feasible investment");
            return;
        };
        if let Some(active) = self.active {
            let remaining = (active.expires - turn).max(0);
            let reason = if active.player != analysis.player {
                Some("player changed")
            } else if active.key != candidate.key {
                Some("investment changed")
            } else if turn >= active.expires {
                Some("deadline expired")
            } else if candidate.cost > analysis.stars + remaining * analysis.income {
                Some("no longer feasible")
            } else {
                None
            };
            if let Some(reason) = reason {
                self.blocked = Some((active.key, active.cost, analysis.income));
                self.cancel(reason);
                if active.key == candidate.key {
                    return;
                }
            } else {
                self.active = Some(Active {
                    cost: candidate.cost,
                    ..active
                });
            }
        }
        if candidate.cost <= analysis.stars {
            self.cancel("investment affordable");
            return;
        }
        if self.blocked == Some((candidate.key, candidate.cost, analysis.income)) {
            self.reason = "released investment";
            return;
        }
        if self.active.is_none() {
            if analysis.income <= 0 || candidate.cost > analysis.stars + 4 * analysis.income {
                self.cancel("cannot fund within four incomes");
                return;
            }
            self.active = Some(Active {
                key: candidate.key,
                expires: turn + 4,
                cost: candidate.cost,
                player: analysis.player,
            });
            self.blocked = None;
        }
        let active = self.active.unwrap();
        self.floor = (candidate.cost - (active.expires - turn) * analysis.income).max(0);
        self.reason = "funding within fixed deadline";
    }
}

#[cfg(test)]
#[path = "savings_tests.rs"]
mod tests;
