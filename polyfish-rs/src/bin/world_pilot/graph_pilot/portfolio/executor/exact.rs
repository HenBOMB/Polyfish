use super::*;
use catalog::{Code, Row};
use polyfish::{Action, TurnRotation};

pub(super) fn priority(
    done: u32,
    protect: u32,
    setup: u32,
    stars: i32,
    reserve: i32,
    funded: u32,
) -> u32 {
    let order = done.reverse_bits() >> 25;
    let strategic = ((done & protect).count_ones() * 8 + done.count_ones()) * 1024 + order;
    let progress = (setup & !done).count_ones() * 1024
        + funded.min(7) * 128
        + stars.clamp(0, reserve.clamp(0, 127)) as u32;
    (strategic << 14) + progress
}

fn prior(row: &Row, w: &[f32]) -> f32 {
    let mut y = w[8160];
    for h in 0..32 {
        let mut a = w[1536 + h] + w[1568 + row[51] as usize * 32 + h];
        for i in 0..48 {
            a = row[i].mul_add(w[48 * h + i], a);
        }
        y = a.max(0.).mul_add(w[7744 + h], y);
    }
    y
}

pub(super) struct Beam {
    branch: Game,
    pub(super) first: usize,
    pub plan: Vec<Code>,
    closed: bool,
    done: u32,
    setup: u32,
    route: u32,
    pub key: u32,
    pub value: f32,
    logit: f32,
}

pub(super) struct Tree<'a> {
    board: &'a Board,
    initial: [f32; V],
    protect: u32,
    weights: &'a [f32],
    cfg: &'a Config,
}

impl<'a> Tree<'a> {
    pub fn new(b: &'a Board, view: Game, w: &'a [f32], cfg: &'a Config) -> (Self, Beam) {
        let root = Context::new(&view, b.portfolio.as_ref().unwrap(), cfg.blind);
        let tree = Self {
            board: b,
            initial: root.raw,
            protect: root.held,
            weights: w,
            cfg,
        };
        let done = root.complete;
        (
            tree,
            Beam {
                branch: view,
                first: 0,
                plan: vec![],
                closed: false,
                done,
                setup: 0,
                route: 0,
                key: 0,
                value: 0.,
                logit: 0.,
            },
        )
    }

    pub fn expand(&self, p: &Beam, next: &mut Vec<Beam>) -> Result<(), String> {
        let (b, cfg, w, protect, initial) = (
            self.board,
            self.cfg,
            self.weights,
            self.protect,
            &self.initial,
        );
        let portfolio = b.portfolio.as_ref().unwrap();
        let seat = p.branch.current_player_id();
        let depth = p.plan.len();
        if p.closed || depth >= cfg.depth {
            return Ok(());
        }
        let mut generated;
        let legal = if depth == 0 {
            &b.decision.as_ref().unwrap().legal
        } else {
            generated = p.branch.legal_moves();
            generated.retain(|a| a.move_type() != MoveType::Resign);
            generated.sort_by_cached_key(|a| a.serialize().to_string());
            &generated
        };
        let mut ctx = Context::new(&p.branch, portfolio, cfg.blind);
        ctx.complete = p.done;
        let tribe = &p.branch.state.tribes[&seat];
        let reserve = ctx
            .route
            .iter()
            .map(|&tech| polyfish::functions::get_tech_cost(tribe, tech))
            .sum::<i32>();
        let mut candidates = Vec::with_capacity(legal.len());
        for (i, m) in legal.iter().enumerate() {
            let r = catalog::describe(&ctx, m.as_ref());
            let cost = (r[23] * 10.).round() as i32;
            let done = (p.done & !(r[53] as u32)) | r[52] as u32;
            let setup = p.setup | r[55] as u32;
            let route = p.route + r[63] as u32;
            let budget = reserve - if r[63] > 0. { cost } else { 0 };
            let key = priority(done, protect, setup, tribe.stars - cost, budget, route);
            let overlap = (r[61] as u32) << 21;
            candidates.push((
                key - overlap,
                prior(&r, w),
                i,
                done,
                setup,
                route,
                r[62] > 0.,
                overlap,
            ));
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
        let base = priority(p.done, protect, p.setup, tribe.stars, reserve, p.route);
        let Some(&(top, first, ..)) = candidates.first() else {
            return Ok(());
        };
        for (key, score, i, mut done, setup, route, stop, overlap) in candidates
            .into_iter()
            .take(if depth == 0 { cfg.width } else { 4 })
        {
            if key <= base && (key < top || score < first - cfg.margin.unwrap_or(0.75)) {
                break;
            }
            let mv = legal[i].as_ref();
            let code = move_code(mv, 11);
            let mut branch = p.branch.clone();
            let mut closed = stop || code[0] == 10 || (depth == 0 && code[0] == 9);
            if code[0] != 10 {
                let action = Action::from_move(mv).map_err(|e| e.to_string())?;
                if branch.simulate(&action, TurnRotation::SamePlayer).is_err() {
                    continue;
                }
                closed |= is_game_over(&branch.state);
            }
            let after = features::state(&branch, seat);
            closed |= after[11] > initial[11];
            for (j, &order) in ctx.orders.iter().enumerate() {
                if !matches!(order.0, 2 | 5) {
                    done = (done & !(1 << j))
                        | (u32::from(orders::completed(order, &portfolio.before, &branch, seat))
                            << j);
                }
            }
            let cost = (ctx.raw[0] - after[0]) as i32;
            let budget = reserve - if route > p.route { cost } else { 0 };
            let key = priority(done, protect, setup, after[0] as i32, budget, route);
            let value = (0..V)
                .map(|k| (after[k] - initial[k]) * w[8173 + k] / features::SCALE[k])
                .sum();
            let mut plan = p.plan.clone();
            plan.push(code);
            next.push(Beam {
                branch,
                first: if depth == 0 { i } else { p.first },
                plan,
                closed,
                done,
                setup,
                route,
                key: key.saturating_sub(overlap),
                value,
                logit: p.logit + score,
            });
        }

        Ok(())
    }
}

pub fn search(
    b: &Board,
    view: Game,
    w: &[f32],
    cfg: &Config,
) -> Result<(usize, Vec<Code>), String> {
    let best = winner(b, view, w, cfg)?;
    Ok((best.first, best.plan))
}

pub(super) fn winner(b: &Board, view: Game, w: &[f32], cfg: &Config) -> Result<Beam, String> {
    let (tree, root) = Tree::new(b, view, w, cfg);
    let mut beams = vec![root];
    for _ in 0..cfg.depth {
        let mut next = Vec::new();
        for p in beams {
            if p.closed {
                next.push(p);
            } else {
                tree.expand(&p, &mut next)?;
            }
        }
        next.sort_by(|a, b| {
            b.key
                .cmp(&a.key)
                .then(b.value.total_cmp(&a.value))
                .then(b.logit.total_cmp(&a.logit))
        });
        next.truncate(cfg.width);
        beams = next;
        if beams.iter().all(|p| p.closed) {
            break;
        }
    }
    let best = beams
        .into_iter()
        .next()
        .ok_or("no viable engine sequence")?;
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranking_preserves_held_and_prefers_completion() {
        assert!(priority(1, 1, 0, 0, 0, 0) > priority(126, 1, 1, 200, 200, 7));
        assert!(priority(3, 0, 0, 0, 0, 0) > priority(1, 0, 126, 200, 200, 7));
        assert!(priority(0, 0, 1, 0, 0, 0) > priority(0, 0, 0, 99, 99, 0));
    }
}
