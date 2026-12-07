use polyfish::{Action, Game, StructureType, UnitType, functions::get_structure_at};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone)]
struct Seen {
    owner: i32,
    tile: i32,
    created: i32,
    home: Option<i32>,
    health: f32,
}

fn seen(game: &Game) -> Vec<Seen> {
    game.state
        .tribes
        .values()
        .flat_map(|tribe| &tribe.units)
        .filter(|u| u.unit_type == UnitType::Knight || u.passenger_type == Some(UnitType::Knight))
        .map(|u| Seen {
            owner: u.owner,
            tile: u.coords.idx,
            created: u.created_turn,
            home: u.home_coords.map(|c| c.idx),
            health: u.health,
        })
        .collect()
}

fn source(action: &Action) -> Option<i32> {
    match action {
        Action::Step { source, .. }
        | Action::Attack { source, .. }
        | Action::Capture { source, .. }
        | Action::Upgrade { source, .. } => Some(*source),
        Action::Ability { source, .. } => *source,
        _ => None,
    }
}

fn target(action: &Action) -> Option<i32> {
    match action {
        Action::Step { target, .. } | Action::Attack { target, .. } => Some(*target),
        _ => None,
    }
}

#[derive(Serialize)]
struct Life {
    id: usize,
    seat: i32,
    created_turn: i32,
    observed_turn: i32,
    recruited: bool,
    first_useful_turn: Option<i32>,
    first_useful_kind: Option<String>,
    lost_turn: Option<i32>,
    loss_reason: Option<String>,
    identity_censored: bool,
    attacks: u32,
    kills: u32,
    enemy_value_killed: f32,
    enemy_value_damaged: f32,
    enemy_hp_removed: f32,
    captures: u32,
    healing: f32,
    #[serde(skip)]
    live: Option<Seen>,
}

#[derive(Default, Serialize)]
struct Chain {
    seat: i32,
    turn: i32,
    knight_id: usize,
    attacks: u32,
    kills: u32,
    enemy_value_killed: f32,
    complete_turn: bool,
}

#[derive(Serialize)]
struct Forecast {
    seat: i32,
    turn: i32,
    knight_id: usize,
    action: String,
    predicted: u8,
    kills_before: u32,
    realized_remaining: Option<u32>,
    complete_turn: bool,
}

struct Victim {
    owner: i32,
    tile: i32,
    health: f32,
    maximum: f32,
    cost: f32,
}

pub(super) struct Pending {
    seat: i32,
    turn: i32,
    action: Action,
    actor: Option<usize>,
    capture_home: Option<i32>,
    victim: Option<Victim>,
    prediction: Option<u8>,
}

#[derive(Default)]
pub(super) struct KnightStats {
    lives: Vec<Life>,
    chains: BTreeMap<(i32, i32, usize), Chain>,
    forecasts: Vec<Forecast>,
}

impl KnightStats {
    pub fn new(game: &Game) -> Self {
        let mut stats = Self::default();
        for unit in seen(game) {
            stats.add(unit, game.turn(), false);
        }
        stats
    }

    fn add(&mut self, unit: Seen, turn: i32, recruited: bool) {
        self.lives.push(Life {
            id: self.lives.len(),
            seat: unit.owner,
            created_turn: unit.created,
            observed_turn: turn,
            recruited,
            first_useful_turn: None,
            first_useful_kind: None,
            lost_turn: None,
            loss_reason: None,
            identity_censored: false,
            attacks: 0,
            kills: 0,
            enemy_value_killed: 0.0,
            enemy_value_damaged: 0.0,
            enemy_hp_removed: 0.0,
            captures: 0,
            healing: 0.0,
            live: Some(unit),
        });
    }

    pub fn before(&self, game: &Game, action: &Action, prediction: Option<u8>) -> Pending {
        let seat = game.current_player_id();
        let actor = source(action).and_then(|tile| {
            self.lives
                .iter()
                .find(|life| {
                    life.live
                        .as_ref()
                        .is_some_and(|unit| unit.owner == seat && unit.tile == tile)
                })
                .map(|life| life.id)
        });
        let capture_home = match action {
            Action::Capture { source, .. }
                if get_structure_at(&game.state, *source).is_some_and(|structure| {
                    structure.structure_type == StructureType::Village
                }) =>
            {
                Some(*source)
            }
            _ => None,
        };
        let victim = if let Action::Attack { target, .. } = action {
            polyfish::functions::get_enemy_at(&game.state, *target, seat).map(|u| Victim {
                owner: u.owner,
                tile: u.coords.idx,
                health: u.health,
                maximum: polyfish::functions::get_unit_max_health(u),
                cost: (polyfish::settings::get_unit_setting(u.unit_type).cost
                    + u.passenger_type
                        .map_or(0, |p| polyfish::settings::get_unit_setting(p).cost))
                    as f32,
            })
        } else {
            None
        };
        Pending {
            seat,
            turn: game.turn(),
            action: action.clone(),
            actor,
            capture_home,
            victim,
            prediction,
        }
    }

    pub fn after(&mut self, pending: Pending, game: &Game) {
        let after = seen(game);
        let mut assigned = vec![false; after.len()];
        let mut matches = vec![None; self.lives.len()];
        // Match unchanged locations first; an attacking Knight may advance onto its victim.
        for life in &self.lives {
            let Some(old) = &life.live else {
                continue;
            };
            let is_actor = pending.actor == Some(life.id);
            let wanted = is_actor.then(|| target(&pending.action)).flatten();
            let home = if is_actor {
                pending.capture_home.or(old.home)
            } else {
                old.home
            };
            let found = wanted
                .and_then(|tile| {
                    after
                        .iter()
                        .enumerate()
                        .find(|(i, unit)| {
                            !assigned[*i]
                                && unit.owner == old.owner
                                && unit.tile == tile
                                && unit.created == old.created
                                && unit.home == old.home
                        })
                        .map(|(i, _)| i)
                })
                .or_else(|| {
                    after
                        .iter()
                        .enumerate()
                        .find(|(i, unit)| {
                            !assigned[*i]
                                && unit.owner == old.owner
                                && unit.tile == old.tile
                                && unit.created == old.created
                                && unit.home == home
                        })
                        .map(|(i, _)| i)
                });
            if let Some(i) = found {
                matches[life.id] = Some(i);
                assigned[i] = true;
            }
        }
        // Pushes have no unit IDs. Resolve unique birth/home matches and censor ambiguity.
        for life in &mut self.lives {
            let Some(old) = &life.live else {
                continue;
            };
            if matches[life.id].is_some()
                || (pending.actor == Some(life.id) && pending.capture_home.is_some())
            {
                continue;
            }
            let candidates: Vec<_> = after
                .iter()
                .enumerate()
                .filter(|(i, unit)| {
                    !assigned[*i]
                        && unit.owner == old.owner
                        && unit.created == old.created
                        && unit.home == old.home
                })
                .map(|(i, _)| i)
                .collect();
            if candidates.len() == 1 {
                let i = candidates[0];
                matches[life.id] = Some(i);
                assigned[i] = true;
            } else if candidates.len() > 1 {
                life.identity_censored = true;
            }
        }
        if let Some(id) = pending.actor {
            let key = (pending.seat, pending.turn, id);
            let chain = self.chains.entry(key).or_insert_with(|| Chain {
                seat: pending.seat,
                turn: pending.turn,
                knight_id: id,
                ..Default::default()
            });
            if let Some(predicted) = pending.prediction {
                if matches!(pending.action, Action::Step { .. } | Action::Attack { .. }) {
                    self.forecasts.push(Forecast {
                        seat: pending.seat,
                        turn: pending.turn,
                        knight_id: id,
                        action: format!("{:?}", pending.action),
                        predicted,
                        kills_before: chain.kills,
                        realized_remaining: None,
                        complete_turn: false,
                    });
                }
            }
            let life = &mut self.lives[id];
            let mut useful = None;
            if let Some(victim) = &pending.victim {
                chain.attacks += 1;
                life.attacks += 1;
                let survivor = game
                    .state
                    .tribes
                    .get(&victim.owner)
                    .and_then(|t| t.units.iter().find(|u| u.coords.idx == victim.tile));
                let remaining = survivor.map_or(0.0, |u| u.health.max(0.0));
                let damage = (victim.health - remaining).clamp(0.0, victim.health);
                life.enemy_hp_removed += damage;
                life.enemy_value_damaged += victim.cost * damage / victim.maximum.max(1.0);
                if damage > 0.0 {
                    useful = Some("damage");
                }
                if survivor.is_none() {
                    chain.kills += 1;
                    chain.enemy_value_killed += victim.cost;
                    life.kills += 1;
                    life.enemy_value_killed += victim.cost;
                    useful = Some("kill");
                }
            }
            if matches!(pending.action, Action::Capture { .. }) {
                life.captures += 1;
                useful = Some("capture");
            }
            if let (Some(old), Some(i)) = (&life.live, matches[id]) {
                let healed = (after[i].health - old.health).max(0.0);
                life.healing += healed;
                if healed > 0.0 {
                    useful = Some("heal");
                }
            }
            if life.first_useful_turn.is_none() {
                if let Some(kind) = useful {
                    life.first_useful_turn = Some(pending.turn);
                    life.first_useful_kind = Some(kind.to_owned());
                }
            }
        }
        for life in &mut self.lives {
            if life.live.is_none() {
                continue;
            }
            if let Some(i) = matches[life.id] {
                life.live = Some(after[i].clone());
            } else {
                life.live = None;
                if !life.identity_censored {
                    life.lost_turn = Some(pending.turn);
                    life.loss_reason = Some(match &pending.action {
                        Action::Ability {
                            ability: polyfish::AbilityType::Disband,
                            ..
                        } if pending.actor == Some(life.id) => "disband".to_owned(),
                        Action::Attack { .. } => "combat".to_owned(),
                        _ => format!("{:?}", pending.action),
                    });
                }
            }
        }
        for (i, unit) in after.into_iter().enumerate() {
            if !assigned[i] {
                let recruited = matches!(pending.action, Action::Summon { target, unit: UnitType::Knight }
                    if target == unit.tile && unit.owner == pending.seat);
                self.add(unit, pending.turn, recruited);
            }
        }
        if matches!(pending.action, Action::EndTurn) || game.is_game_over() {
            self.complete(pending.seat, pending.turn);
        }
    }

    fn complete(&mut self, seat: i32, turn: i32) {
        for chain in self
            .chains
            .values_mut()
            .filter(|c| c.seat == seat && c.turn == turn)
        {
            chain.complete_turn = true;
        }
        for forecast in self
            .forecasts
            .iter_mut()
            .filter(|f| f.seat == seat && f.turn == turn)
        {
            forecast.realized_remaining = self
                .chains
                .get(&(seat, turn, forecast.knight_id))
                .map(|c| c.kills.saturating_sub(forecast.kills_before));
            forecast.complete_turn = !self.lives[forecast.knight_id].identity_censored;
        }
    }

    pub fn finish(mut self) -> Value {
        for forecast in &mut self.forecasts {
            if forecast.realized_remaining.is_none() {
                forecast.realized_remaining = self
                    .chains
                    .get(&(forecast.seat, forecast.turn, forecast.knight_id))
                    .map(|c| c.kills.saturating_sub(forecast.kills_before));
            }
        }
        let summaries: Vec<_> = [1, 2].into_iter().map(|seat| {
            let lives: Vec<_> = self.lives.iter().filter(|l| l.seat == seat).collect();
            let forecasts: Vec<_> = self.forecasts.iter().filter(|f| f.seat == seat && f.complete_turn).collect();
            let chains: Vec<_> = self.chains.values().filter(|c| c.seat == seat).collect();
            json!({
                "seat": seat, "observed": lives.len(),
                "recruited": lives.iter().filter(|l| l.recruited).count(),
                "losses": lives.iter().filter(|l| l.lost_turn.is_some() && l.loss_reason.as_deref() != Some("disband")).count(),
                "disbanded": lives.iter().filter(|l| l.loss_reason.as_deref() == Some("disband")).count(),
                "lost_before_useful": lives.iter().filter(|l| l.lost_turn.is_some() && l.first_useful_turn.is_none() && l.loss_reason.as_deref() != Some("disband")).count(),
                "useful": lives.iter().filter(|l| l.first_useful_turn.is_some()).count(),
                "identity_censored": lives.iter().filter(|l| l.identity_censored).count(),
                "kills": lives.iter().map(|l| l.kills).sum::<u32>(),
                "enemy_value_killed": lives.iter().map(|l| l.enemy_value_killed).sum::<f32>(),
                "enemy_value_damaged": lives.iter().map(|l| l.enemy_value_damaged).sum::<f32>(),
                "multi_kill_turns": chains.iter().filter(|c| c.kills >= 2).count(),
                "max_chain": chains.iter().map(|c| c.kills).max().unwrap_or(0),
                "completed_forecasts": forecasts.len(),
                "predicted_multi_kill": forecasts.iter().filter(|f| f.predicted >= 2).count(),
                "realized_multi_kill": forecasts.iter().filter(|f| f.predicted >= 2 && f.realized_remaining.unwrap_or(0) >= 2).count(),
                "forecast_overestimates": forecasts.iter().filter(|f| f.predicted as u32 > f.realized_remaining.unwrap_or(0)).count(),
            })
        }).collect();
        json!({
            "value_unit": "unit star cost; damaged value is HP fraction of maximum health",
            "useful_definition": "positive attack damage, a kill, capture, or healing; movement alone is excluded",
            "chain_definition": "kills by the same Knight during one player-turn, including interleaved actions",
            "seats": summaries, "lifetimes": self.lives,
            "chains": self.chains.into_values().collect::<Vec<_>>(), "forecasts": self.forecasts,
        })
    }
}

#[cfg(test)]
#[path = "knight_stats_tests.rs"]
mod tests;
