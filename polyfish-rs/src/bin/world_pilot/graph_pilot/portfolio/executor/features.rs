use super::*;
use polyfish::functions::{get_structure_at, get_tech_cost, get_unit_at, get_unit_max_health};
use polyfish::settings::{get_resource_setting, get_structure_setting, get_unit_setting};
use polyfish::types::{AbilityType, CityRewardType, StructureType};

pub const N: usize = 48;
pub const V: usize = 12;
pub type Features = [f32; N];

fn dist(a: usize, b: usize) -> usize {
    (a % 11).abs_diff(b % 11).max((a / 11).abs_diff(b / 11))
}

fn side(view: &Game, seat: i32) -> [f32; 4] {
    let Some(t) = view.state.tribes.get(&seat) else {
        return [0.; 4];
    };
    let mut value = 0.;
    let mut hp = 0.;
    for u in &t.units {
        let frac = u.health / get_unit_max_health(u).max(1.);
        value += (get_unit_setting(u.unit_type).cost as f32).max(2.) * (0.5 + 0.5 * frac);
        hp += u.health;
    }
    [t.cities.len() as f32, t.units.len() as f32, value, hp]
}

pub fn state(view: &Game, seat: i32) -> [f32; V] {
    let Some(t) = view.state.tribes.get(&seat) else {
        return [0.; V];
    };
    let a = side(view, seat);
    let b = side(view, 3 - seat);
    let known = view
        .state
        .tiles
        .values()
        .filter(|v| v.explorers.contains(&seat))
        .count();
    [
        t.stars as f32,
        get_tribe_spt(&view.state, t) as f32,
        a[0],
        a[1],
        a[2],
        a[3],
        b[0],
        b[1],
        b[2],
        b[3],
        t.tech_vanilla.len() as f32,
        known as f32,
    ]
}

pub const SCALE: [f32; V] = [20., 15., 6., 12., 40., 150., 5., 8., 30., 100., 12., 121.];

pub fn price(view: &Game, m: &dyn Move) -> (i32, i32) {
    let t = &view.state.tribes[&view.current_player_id()];
    match m.move_type() {
        MoveType::Research => (
            m.tech_type()
                .map(|tech| get_tech_cost(t, tech))
                .unwrap_or_default(),
            0,
        ),
        MoveType::Summon => (
            m.unit_type()
                .map(|u| get_unit_setting(u).cost)
                .unwrap_or_default(),
            0,
        ),
        MoveType::Build => m
            .structure_type()
            .map(|s| {
                let p = get_structure_setting(s);
                (p.cost.unwrap_or(0) - p.reward_stars, p.reward_pop)
            })
            .unwrap_or_default(),
        MoveType::Harvest => m
            .target_idx()
            .ok()
            .and_then(|i| view.state.resources.get(&(i as i32))?.as_ref())
            .map(|r| {
                let p = get_resource_setting(r.resource_type);
                (p.cost.unwrap_or(0) - p.reward_stars, p.reward_pop)
            })
            .unwrap_or_default(),
        MoveType::Reward => match m.reward_type().ok() {
            Some(CityRewardType::Resources) => (-5, 0),
            Some(CityRewardType::PopGrowth) => (0, 3),
            _ => (0, 0),
        },
        MoveType::Ability => (
            match m.ability_type().ok() {
                Some(AbilityType::EstablishEmbassy | AbilityType::GrowForest) => 5,
                Some(AbilityType::BurnForest) => {
                    polyfish::version_sync::get_burn_forest_cost(&view.state)
                }
                Some(AbilityType::EnchantAnimal) => {
                    polyfish::version_sync::get_polytaur_cost(&view.state)
                }
                _ => 0,
            },
            0,
        ),
        _ => (0, 0),
    }
}

pub struct Context<'a> {
    pub view: &'a Game,
    pub seat: i32,
    pub raw: [f32; V],
    pub orders: &'a [Order],
    pub active: &'a [bool],
    pub held: u32,
    pub complete: u32,
    pub route: Vec<TechnologyType>,
    villages: Vec<usize>,
    enemies: Vec<usize>,
    cities: Vec<usize>,
}

impl<'a> Context<'a> {
    pub fn new(view: &'a Game, p: &'a Portfolio, blind: bool) -> Self {
        let seat = view.current_player_id();
        let orders = if blind { &[][..] } else { &p.orders };
        let mine = &view.state.tribes[&seat];
        let mut complete = 0;
        let mut held = 0;
        let mut route = vec![];
        for (i, &order) in orders.iter().enumerate() {
            let met = if order.0 == 2 {
                p.witnessed[i]
            } else {
                (order.0 == ATTACK && p.witnessed[i])
                    || orders::completed(order, &p.before, view, seat)
            };
            if met {
                complete |= 1 << i;
            }
            if met && matches!(order.0, 1 | 3) {
                held |= 1 << i;
            }
            if let Some(tech) = order.technology() {
                route = polyfish::ai::strategist::technology_route(mine, tech).unwrap_or_default();
            }
        }
        let villages = (0..121)
            .filter(|&i| orders::neutral_village(view, i))
            .collect();
        let enemy = &view.state.tribes[&(3 - seat)];
        Self {
            view,
            seat,
            raw: state(view, seat),
            orders,
            active: &p.remaining,
            held,
            complete,
            route,
            villages,
            enemies: enemy.units.iter().map(|u| u.coords.idx as usize).collect(),
            cities: enemy.cities.iter().map(|c| c.idx as usize).collect(),
        }
    }

    pub fn setup(&self, source: usize, landing: usize, target: usize) -> bool {
        get_unit_at(&self.view.state, source as i32).is_some_and(|unit| {
            let cfg = get_unit_setting(unit.unit_type);
            !unit.attacked
                && cfg.skills.contains(&polyfish::types::SkillType::Dash)
                && dist(landing, target) <= cfg.range as usize
                && get_unit_at(&self.view.state, target as i32)
                    .is_some_and(|u| u.owner != self.seat)
        })
    }

    pub fn row(&self, m: &dyn Move, teacher: bool) -> Features {
        let [k, s, d, _] = move_code(m, 11);
        let mut x = [0.; N];
        x[k] = 1.;
        for i in 0..V {
            x[11 + i] = self.raw[i] / SCALE[i];
        }
        let a = if s < 121 { s } else { d };
        let b = if d < 121 { d } else { s };
        let v = self.view;
        let state = &v.state;
        let (price, pop) = price(v, m);
        x[23] = price as f32 / 10.;
        x[24] = pop as f32 / 3.;
        x[25] = v.turn() as f32 / 30.;
        if b < 121 {
            let nearest = |tile, sites: &[usize]| {
                sites.iter().map(|&j| dist(tile, j)).min().unwrap_or(12) as f32
            };
            for (i, sites) in [&self.villages, &self.enemies, &self.cities]
                .iter()
                .enumerate()
            {
                x[26 + 2 * i] = nearest(b, sites) / 11.;
                x[27 + 2 * i] = (nearest(a, sites) - nearest(b, sites)) / 3.;
            }
            x[32] = f32::from(self.villages.contains(&b));
            x[33] = f32::from(self.cities.contains(&b));
            if let Some(unit) = get_unit_at(state, a as i32) {
                let setting = get_unit_setting(unit.unit_type);
                x[34] = unit.health / get_unit_max_health(unit).max(1.);
                x[35] = setting.attack / 4.;
                x[36] = setting.defense / 4.;
            }
            if let Some(unit) = get_unit_at(state, b as i32) {
                x[37] = unit.health / get_unit_max_health(unit).max(1.);
                x[38] = get_unit_setting(unit.unit_type).cost as f32 / 10.;
            }
            if k == 2 {
                x[39] = orders::undiscovered(v, self.seat, a, b).count() as f32 / 8.;
            }
            x[40] = f32::from(
                get_structure_at(state, b as i32)
                    .is_some_and(|r| r.structure_type == StructureType::Ruin),
            );
            x[41] = f32::from(
                state.tribes[&self.seat]
                    .cities
                    .iter()
                    .any(|c| c.idx == a as i32),
            );
        }
        for (i, &o) in self.orders.iter().enumerate() {
            if self.complete & (1 << i) != 0 {
                if o.2 == s && self.held & (1 << i) != 0 {
                    x[45] = 1.;
                }
            } else if self.active[i] {
                let ready = if !teacher && o.0 == ATTACK && k == 2 {
                    s == o.1 && (d == o.2 || self.setup(s, d, o.2))
                } else {
                    orders::ready(o, v, m)
                };
                if ready {
                    x[42] = 1.;
                    x[43] = 1. / (1. + i as f32);
                }
                if o.1 == s && s < 121 {
                    x[44] = 1.;
                }
            }
        }
        x[46] = f32::from(!self.route.is_empty());
        x[47] = f32::from(k == 8 && m.tech_type().ok().is_some_and(|t| self.route.contains(&t)));
        x
    }
}
