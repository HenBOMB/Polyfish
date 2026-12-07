use super::*;
use std::collections::HashMap;
use std::hash::Hasher;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Plan,
    Actor,
}

struct Seen {
    obs: Vec<f32>,
    batch: u64,
    worker: usize,
    kind: Kind,
}

pub(super) struct ObsProbe {
    seen: lru::LruCache<u64, Vec<Seen>>,
    batches: u64,
    requests: u64,
    unique: u64,
    repeats: u64,
    plan_repeats: u64,
    actor_repeats: u64,
    same_batch: u64,
    later_batch: u64,
    cross_worker: u64,
    plan_to_actor: u64,
    hash_collisions: u64,
    batches_with_pad_savings: u64,
    padded_rows_saved: u64,
    elapsed_ns: u128,
}

impl ObsProbe {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            seen: lru::LruCache::new(NonZeroUsize::new(capacity.max(1)).unwrap()),
            batches: 0,
            requests: 0,
            unique: 0,
            repeats: 0,
            plan_repeats: 0,
            actor_repeats: 0,
            same_batch: 0,
            later_batch: 0,
            cross_worker: 0,
            plan_to_actor: 0,
            hash_collisions: 0,
            batches_with_pad_savings: 0,
            padded_rows_saved: 0,
            elapsed_ns: 0,
        }
    }

    pub(super) fn record(&mut self, plans: &[PlanJob], actors: &[ActorJob], worker: usize) {
        let started = Instant::now();
        self.batches += 1;
        let batch = self.batches;
        let mut batch_unique: HashMap<u64, Vec<&[f32]>> = HashMap::new();
        for (kind, obs) in plans
            .iter()
            .map(|job| (Kind::Plan, job.input.obs.as_slice()))
            .chain(
                actors
                    .iter()
                    .map(|job| (Kind::Actor, job.input.obs.as_slice())),
            )
        {
            self.requests += 1;
            let key = fingerprint(obs);
            let same = |previous: &[f32]| {
                previous.len() == obs.len()
                    && previous
                        .iter()
                        .zip(obs)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            };
            let in_batch = batch_unique.entry(key).or_default();
            if !in_batch.iter().any(|previous| same(previous)) {
                in_batch.push(obs);
            }
            let bucket = self.seen.get_mut(&key);
            if let Some(bucket) = bucket {
                if let Some(previous) = bucket.iter_mut().find(|entry| same(&entry.obs)) {
                    self.repeats += 1;
                    self.plan_repeats += (kind == Kind::Plan) as u64;
                    self.actor_repeats += (kind == Kind::Actor) as u64;
                    self.same_batch += (previous.batch == batch) as u64;
                    self.later_batch += (previous.batch != batch) as u64;
                    self.cross_worker += (previous.worker != worker) as u64;
                    self.plan_to_actor +=
                        (previous.kind == Kind::Plan && kind == Kind::Actor) as u64;
                    previous.batch = batch;
                    previous.worker = worker;
                    previous.kind = kind;
                    continue;
                }
                self.hash_collisions += 1;
                bucket.push(Seen {
                    obs: obs.to_vec(),
                    batch,
                    worker,
                    kind,
                });
            } else {
                self.seen.put(
                    key,
                    vec![Seen {
                        obs: obs.to_vec(),
                        batch,
                        worker,
                        kind,
                    }],
                );
            }
            self.unique += 1;
        }
        let rows = plans.len() + actors.len();
        let unique = batch_unique.values().map(Vec::len).sum::<usize>();
        let saved = rows.next_power_of_two() - unique.next_power_of_two();
        self.batches_with_pad_savings += (saved > 0) as u64;
        self.padded_rows_saved += saved as u64;
        self.elapsed_ns += started.elapsed().as_nanos();
    }

    pub(super) fn report(&self) -> Value {
        json!({"requests":self.requests,"unique_insertions":self.unique,
            "cache_capacity":self.seen.cap().get(),
            "repeats":self.repeats,"plan_repeats":self.plan_repeats,
            "actor_repeats":self.actor_repeats,"same_batch":self.same_batch,
            "later_batch":self.later_batch,"cross_worker":self.cross_worker,
            "plan_to_actor":self.plan_to_actor,
            "hash_collisions":self.hash_collisions,
            "batches":self.batches,"batches_with_pad_savings":self.batches_with_pad_savings,
            "theoretical_padded_rows_saved":self.padded_rows_saved,
            "probe_seconds":self.elapsed_ns as f64/1e9})
    }
}

fn fingerprint(obs: &[f32]) -> u64 {
    let mut hasher = rustc_hash::FxHasher::default();
    for value in obs {
        hasher.write_u32(value.to_bits());
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_covers_all_features() {
        let first = vec![0.0; 8547];
        let mut changed = first.clone();
        changed[123] = 1.0;
        assert_ne!(fingerprint(&first), fingerprint(&changed));
    }
}
