use super::*;
use polyfish::functions::{get_city_unit_count, get_structure_at, get_tech_cost, get_unit_at};
use polyfish::moves::{AttackMove, BuildMove, HarvestMove, ResearchMove, RewardMove, SummonMove};
use polyfish::settings::technology::get_unlocked_units;
use polyfish::settings::{get_resource_setting, get_unit_setting};
use polyfish::types::{CityRewardType as Reward, SkillType, UnitType};
use std::collections::BTreeSet;

pub type Code = [usize; 4];
pub type Row = [f32; 64];

#[derive(Default)]
pub(super) struct Opportunities {
    pub explore: u32,
    pub fog: [u128; MAX_ORDERS],
    pub actions: Vec<usize>,
    pub win: Option<usize>,
}

impl Opportunities {
    fn observed(ctx: &Context, legal: &[Row]) -> Option<Self> {
        let mut open = Self::default();
        let enemy = 3 - ctx.seat;
        let state = &ctx.view.state;
        if state.settings.mode == ModeType::Might && state.tribes.len() == 2 {
            open.win = legal.iter().position(|r| {
                r[48] == 3.
                    && state.tiles.get(&(r[49] as i32)).is_some_and(|tile| {
                        tile.owner == enemy
                            && tile.capital_of == enemy
                            && tile.coords.idx == state.tribes[&enemy].starting_tile_coords.idx
                    })
            });
        }
        if open.win.is_some() {
            return Some(open);
        }
        for (i, &Order(kind, source, target)) in ctx.orders.iter().enumerate() {
            if kind == orders::EXPLORE && ctx.complete & (1 << i) == 0 {
                open.fog[i] = orders::undiscovered(ctx.view, ctx.seat, source, target)
                    .fold(0u128, |bits, j| bits | (1u128 << j));
                if open.fog[i] != 0 {
                    open.explore |= 1 << i;
                }
            }
        }
        if open.explore == 0 {
            return None;
        }
        for (i, r) in legal.iter().enumerate() {
            if r[52] as u32 & !ctx.complete != 0 && matches!(r[48] as u8, 1 | 2 | 3 | 5 | 8) {
                open.actions.push(i);
            }
        }
        Some(open)
    }
}

#[derive(Default)]
pub struct Input {
    pub(super) reveal: Option<Opportunities>,
    pub rows: Vec<Row>,
    pub real: usize,
    pub original: usize,
    pub facts: Vec<u32>,
    pub goals: [u32; 4],
    pub unfinished: bool,
    pub fights: Vec<[f32; 184]>,
    pub branches: refresh::Choices,
}
impl Input {
    pub fn allow_combat_vacancies(&mut self) {
        for row in &mut self.rows[self.real..] {
            if row[48] == 5. && row[58] == 1. {
                row[58] = 3.;
            }
        }
    }

    pub fn code(&self, i: usize) -> Code {
        std::array::from_fn(|j| self.rows[i][48 + j] as usize)
    }
}

pub(super) fn technology(t: TechnologyType) -> usize {
    DecomposedMapper::map_tech(t).unwrap_or(192)
}

pub fn describe(ctx: &Context, m: &dyn Move) -> Row {
    let code = move_code(m, 11);
    let [k, s, d, opt] = code;
    let mut row = [0.; 64];
    row[..N].copy_from_slice(&ctx.row(m, false));
    row[48..52].copy_from_slice(&code.map(|i| i as f32));
    let mut gain = 0;
    let mut lose = 0;
    let mut partial = 0;
    let mut defend = 0;
    for (i, &Order(kind, source, goal)) in ctx.orders.iter().enumerate() {
        let hit = match kind {
            0 => k == 3 && s == goal && row[40] < 0.5,
            1 | 3 => (k == 2 && d == goal) || (k == 5 && s == goal),
            2 => k == 2 && s == source && goal == d && row[39] > 0.,
            4 => k == 8 && ctx.route.last().is_some_and(|&t| technology(t) == opt),
            5 => matches!(k, 1 | 2) && d == goal,
            _ => false,
        };
        if hit {
            gain |= 1 << i;
        }
        if matches!(kind, 1 | 3) && matches!(k, 1 | 2) && s == goal {
            lose |= 1 << i;
        }
        if kind == 3 && goal == s && k == 1 {
            defend |= 1 << i;
        }
        if (kind == 5 && k == 2 && source == s && ctx.setup(s, d, goal))
            || (kind == 4 && k == 8 && row[47] > 0. && !hit)
        {
            partial |= 1 << i;
        }
    }
    if k == 2 && gain != 0 && row[39] > 0. {
        let revealed = orders::undiscovered(ctx.view, ctx.seat, s, d)
            .fold(0u128, |bits, i| bits | (1u128 << i));
        for (i, &Order(kind, source, goal)) in ctx.orders.iter().enumerate() {
            if kind != 2 || (ctx.complete | gain) & (1 << i) != 0 {
                continue;
            }
            let other = orders::undiscovered(ctx.view, ctx.seat, source, goal)
                .fold(0u128, |bits, j| bits | (1u128 << j));
            row[61] += f32::from(other != 0 && other & !revealed == 0);
        }
    }
    row[52] = gain as f32;
    row[53] = lose as f32;
    row[54] = defend as f32;
    row[55] = partial as f32;
    row[56] = 192.;
    row[57] = 121.;
    row[59] = 121.;
    let st = &ctx.view.state;
    if matches!(k, 6 | 7 | 9) && d < 121 {
        let home = if k == 9 {
            d
        } else {
            st.tiles
                .get(&(d as i32))
                .and_then(|t| t.ruling_city_coords)
                .map_or(121, |c| c.idx as usize)
        };
        if let Some(c) = st.tribes[&ctx.seat]
            .cities
            .iter()
            .find(|c| c.idx == home as i32)
        {
            row[59] = home as f32;
            row[60] = (c.level + 1 - c.progress) as f32;
        }
    }
    row[62] = f32::from(
        (k == 2 && row[39] > 0.)
            || (k == 3 && row[40] > 0.)
            || (k == 9 && matches!(opt, 184 | 185 | 186)),
    );
    row[63] = f32::from(k == 8 && row[47] > 0.);
    row
}

pub(super) fn battle_features(obs: &[f32], action: usize, row: &Row) -> [f32; 184] {
    let mut out = [0.; 184];
    let (a, b) = (row[49] as usize, row[50] as usize);
    let origin = if row[57] < 121. { row[57] as usize } else { a };
    for (index, (unit, site)) in [(origin, a), (b, b)].into_iter().enumerate() {
        let p = &mut out[index * 89..(index + 1) * 89];
        let kind = (0..6)
            .map(|i| (obs[(64 + i) * 121 + unit] as usize) << i)
            .sum::<usize>();
        let terrain = (0..8)
            .find(|i| obs[i * 121 + site] > 0.5)
            .map_or(0, |t| t + 1);
        let owner = (obs[31 * 121 + site] as i32).rem_euclid(3) as usize;
        p[kind] = 1.;
        p[64 + terrain] = 1.;
        p[73 + owner] = 1.;
        for (j, c) in [45, 47, 48, 50, 30, 35, 12, 8, 9, 34]
            .into_iter()
            .enumerate()
        {
            p[76 + j] = obs[c * 121 + if c >= 45 { unit } else { site }];
        }
        let hp = obs[26 * 121 + unit];
        p[86] = hp * 3.;
        p[87] = hp * hp;
        p[88] = hp * p[76];
    }
    out[178
        + (a % 11)
            .abs_diff(b % 11)
            .max((a / 11).abs_diff(b / 11))
            .min(4)] = 1.;
    out[183] = action as f32;
    out
}

pub fn input(board: &Board, config: &Config) -> Result<Input, String> {
    let d = board.decision.as_ref().unwrap();
    let seat = board.game.current_player_id();
    let view = observation(&board.game, seat);
    let ctx = Context::new(&view, board.portfolio.as_ref().unwrap(), config.blind);
    let st = &view.state;
    let t = &st.tribes[&seat];
    let budget = ctx
        .route
        .iter()
        .map(|&tech| get_tech_cost(t, tech))
        .sum::<i32>()
        .max(0);
    let mut batch = Input {
        real: d.legal.len(),
        unfinished: ctx.complete.count_ones() as usize != ctx.orders.len(),
        goals: [ctx.complete, ctx.held, budget as u32, t.stars.max(0) as u32],
        ..Default::default()
    };
    let mut known = BTreeSet::new();
    for mv in &d.legal {
        batch.rows.push(describe(&ctx, mv.as_ref()));
        known.insert(move_code(mv.as_ref(), 11));
    }
    if config.reveal_budget > 0 {
        batch.reveal = Opportunities::observed(&ctx, &batch.rows);
    }
    if config.kind == "metal" && config.depth > 1 && d.legal[0].move_type() != MoveType::Reward {
        let mut add = |m: &dyn Move, req: usize, origin: usize, empty: bool| {
            let code = move_code(m, 11);
            if !known.insert(code) {
                return;
            }
            let mut r = describe(&ctx, m);
            r[56] = req as f32;
            r[57] = origin as f32;
            r[58] = f32::from(empty);
            if origin < 121 {
                if let Some(unit) = get_unit_at(st, origin as i32) {
                    let stats = get_unit_setting(unit.unit_type);
                    r[34] = unit.health / polyfish::functions::get_unit_max_health(unit).max(1.);
                    r[35] = stats.attack / 4.;
                    r[36] = stats.defense / 4.;
                }
            }
            batch.rows.push(r);
        };
        let mut soon = BTreeSet::new();
        for m in &d.legal {
            if let Ok(tech) = m.tech_type() {
                soon.insert(tech as i8);
            }
            if m.move_type() != MoveType::Step {
                continue;
            }
            let [_, s, b, _] = move_code(m.as_ref(), 11);
            let Some(u) = get_unit_at(st, s as i32) else {
                continue;
            };
            let cfg = get_unit_setting(u.unit_type);
            if u.attacked || !cfg.skills.contains(&SkillType::Dash) {
                continue;
            }
            for enemy in &st.tribes[&(3 - seat)].units {
                let target = enemy.coords.idx as usize;
                if (b % 11)
                    .abs_diff(target % 11)
                    .max((b / 11).abs_diff(target / 11))
                    <= cfg.range as usize
                {
                    add(&AttackMove::new(b as i32, target as i32), 192, s, false);
                }
            }
        }
        for (i, &tech) in ctx.route.iter().enumerate() {
            let req = if i > 0 {
                technology(ctx.route[i - 1])
            } else {
                192
            };
            soon.insert(tech as i8);
            add(&ResearchMove::new(tech), req, 121, false);
        }
        for c in &t.cities {
            let idx = c.idx;
            let rewards = match c.level {
                1 => [Reward::Explorer, Reward::Workshop],
                2 => [Reward::CityWall, Reward::Resources],
                3 => [Reward::PopGrowth, Reward::BorderGrowth],
                _ => [Reward::SuperUnit, Reward::Park],
            };
            for reward in rewards {
                add(&RewardMove::new(idx, reward), 192, 121, false);
            }
            let occupant = get_unit_at(st, idx);
            if get_city_unit_count(st, c) <= c.level && !occupant.is_some_and(|u| u.owner != seat) {
                let empty = occupant.is_some();
                add(&SummonMove::new(idx, UnitType::Warrior), 192, 121, empty);
                for (tech, prereq) in t.tech_vanilla.iter().map(|t| (t.tech_type, 192)).chain(
                    soon.iter()
                        .filter_map(|&x| TechnologyType::from_repr(x))
                        .map(|tech| (tech, technology(tech))),
                ) {
                    for u in get_unlocked_units(tech, t.tribe_type) {
                        let setting = get_unit_setting(u);
                        if setting.cost > 0 && setting.upgrade_from.is_none() {
                            add(&SummonMove::new(idx, u), prereq, 121, empty);
                        }
                    }
                }
            }
            for &tile in &c._territory {
                if get_structure_at(st, tile).is_some()
                    || get_unit_at(st, tile).is_some_and(|u| u.owner != seat)
                {
                    continue;
                }
                let Some(Some(res)) = st.resources.get(&tile) else {
                    continue;
                };
                let r = get_resource_setting(res.resource_type);
                let tech = r.tech_required;
                if !soon.contains(&(tech as i8)) {
                    continue;
                }
                if let Some(kind) = r.struct_required {
                    add(&BuildMove::new(tile, kind), technology(tech), 121, false);
                } else if !r.requires_capture {
                    add(&HarvestMove::new(tile), technology(tech), 121, false);
                }
            }
        }
        if config.vacancies {
            let origins: BTreeSet<_> = d
                .legal
                .iter()
                .filter(|a| a.move_type() == MoveType::Step)
                .filter_map(|a| a.source_idx().ok())
                .collect();
            if !origins.is_empty() && t.units.iter().filter(|u| !u.moved).count() > 1 {
                // Reachability can traverse friendly tiles. Occupied destinations still need a witnessed departure.
                let mut free = st.clone();
                free.tribes.get_mut(&seat).unwrap().units.clear();
                for u in t.units.iter().filter(|u| !u.moved) {
                    for dest in polyfish::moves::legal_step_targets(&free, u) {
                        if !origins.contains(&(dest as usize)) {
                            continue;
                        }
                        let action = polyfish::moves::StepMove::new(u.coords.idx, dest);
                        if !known.insert(move_code(&action, 11)) {
                            continue;
                        }
                        let mut r = describe(&ctx, &action);
                        r[37] = 0.;
                        r[38] = 0.;
                        r[58] = 2.;
                        batch.rows.push(r);
                    }
                }
            }
        }
    }
    batch.original = batch.rows.len();
    if config.envelope && d.legal[0].move_type() != MoveType::Reward {
        generator::envelope(
            &ctx,
            &mut batch,
            &mut known,
            config.transitions,
            config.reach,
        );
    }
    if batch.rows.iter().any(|r| r[48] == 1.) {
        let obs = crate::features::observation(st, seat).ok_or("attack encoding unavailable")?;
        for (i, r) in batch.rows.iter().enumerate() {
            if r[48] == 1. && r[34] > 0. && r[37] > 0. {
                batch.fights.push(battle_features(&obs, i, r));
            }
        }
    }
    Ok(batch)
}
