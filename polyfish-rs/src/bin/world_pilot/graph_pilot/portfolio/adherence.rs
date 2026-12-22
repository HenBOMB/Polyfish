use super::*;
use flate2::read::GzDecoder;
use polyfish::ai::mapper::DecomposedMapper;
use polyfish::ai::strategist::OrderKind;
use polyfish::functions::{get_chebyshev_distance, get_unit_at, is_tile_explored};
use polyfish::settings::get_unit_setting;
use polyfish::types::TerrainType;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[path = "adherence_contract.rs"]
mod contract;
use contract::Contract;

const EXPLORE: u8 = 2;
const DEFEND: u8 = 3;
const ATTACK: u8 = 5;
const SEARCH_WIDTH: usize = 6;

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Method {
    Progress,
    Search,
    Intent,
    Contract,
    Review,
}

#[derive(Clone, Copy, Default, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Position {
    #[default]
    First,
    Middle,
    Late,
    All,
    Every,
}

#[derive(Deserialize)]
pub(super) struct Edit {
    pub root: String,
    pub first: usize,
    pub next: Option<[usize; 4]>,
    pub reason: String,
}

#[derive(Deserialize)]
struct RecordedTurn {
    turn: i32,
    seat: i32,
    start: String,
    moves: Vec<RecordedMove>,
}

#[derive(Deserialize)]
struct RecordedMove {
    chosen: usize,
    legal: Vec<[usize; 4]>,
    before: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Grade {
    #[serde(skip_serializing_if = "is_zero")]
    held: usize,
    completed: usize,
    progress: i32,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

#[derive(Clone, Copy, Serialize)]
struct IntentOutcome {
    kind: u8,
    initially_met: bool,
    completed: bool,
    advanced: bool,
}

pub(super) struct Trial {
    pub(super) id: String,
    turn_id: String,
    seed: i64,
    position: Position,
    prefix_len: usize,
    turn_start: Arc<Game>,
    root: Game,
    game: Game,
    pov: i32,
    orders: Vec<Order>,
    bot: Strategist,
    actual: usize,
    trace: Vec<[usize; 4]>,
    factual: Grade,
    factual_intent: Grade,
    factual_contract: Option<Grade>,
    packed: String,
    ply: usize,
    done: bool,
    contract: Option<Contract>,
}

fn packed(encoder: &mut Encoder, game: &Game, view: &Game, pov: i32) -> Result<String, String> {
    encoder
        .observed_frame(game, &view.state, pov, false)
        .map(|frame| pack_base64(&frame))
}

pub(super) fn technology_codes(
    assigned: &[Order],
    view: &Game,
    legal: &[Box<dyn Move>],
) -> Vec<Option<usize>> {
    assigned
        .iter()
        .map(|&order| {
            order.technology()?;
            legal
                .iter()
                .find(|action| orders::ready(order, view, action.as_ref()))
                .and_then(|action| action.tech_type().ok())
                .and_then(DecomposedMapper::map_tech)
        })
        .collect()
}

fn assignments(view: &Game, moves: &[Box<dyn Move>], bot: &mut Strategist) -> Vec<Order> {
    let mut candidates = orders::candidates(view, moves);
    let (choice, scores) = bot.choose_and_score(view, moves);
    let tech = intended_technology(bot, choice.map(|i| moves[i].as_ref()));
    orders::add_funding_candidate(&mut candidates, view, tech);
    let mut chosen: Vec<_> = orders::teacher_plan(&candidates, moves, &scores, tech, 3)
        .into_iter()
        .map(|i| candidates[i])
        .collect();
    let pov = view.current_player_id();
    let tribe = &view.state.tribes[&pov];
    let attack = view.state.tribes[&(3 - pov)]
        .cities
        .iter()
        .filter_map(|city| {
            let tile = view.state.tiles.get(&city.idx)?;
            if matches!(tile.terrain_type, TerrainType::Fog | TerrainType::None) {
                return None;
            }
            tribe
                .units
                .iter()
                .filter_map(|unit| {
                    let distance = get_chebyshev_distance(unit.coords.idx, city.idx, 11);
                    let order = Order(ATTACK, unit.coords.idx as usize, city.idx as usize);
                    (distance <= 4 && chosen.iter().all(|other| other.compatible(order)))
                        .then_some((distance, order.1, order.2))
                })
                .min()
        })
        .min();
    if let Some((_, source, target)) = attack {
        chosen.push(Order(ATTACK, source, target));
    }
    chosen
}

pub(super) fn replay(
    entry: SeedEntry,
    path: &Path,
    turns: i32,
    per_game: usize,
    position: Position,
    goal_contract: bool,
    trace_contract: bool,
    planner_roots: bool,
    expected_mode: Option<ModeType>,
    requested_roots: Option<&BTreeSet<String>>,
) -> Result<Vec<Trial>, String> {
    let name = path.join(format!("{}.jsonl.gz", entry.seed));
    let source = fs::File::open(&name).map_err(|error| error.to_string())?;
    let mut rows = Vec::new();
    let mut mode = ModeType::Domination;
    let mut max_turns = turns;
    for line in std::io::BufReader::new(GzDecoder::new(source)).lines() {
        let value: Value = serde_json::from_str(&line.map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
        if value["seed"] != entry.seed {
            return Err(format!("wrong seed in {}", name.display()));
        }
        if value["type"] == "turn" {
            rows.push(serde_json::from_value::<RecordedTurn>(value).map_err(|e| e.to_string())?);
        } else if value["type"] == "result" {
            if let Some(recorded) = value.get("game_mode") {
                mode =
                    serde_json::from_value(recorded.clone()).map_err(|error| error.to_string())?;
            }
            if let Some(recorded) = value.get("max_turns") {
                max_turns =
                    serde_json::from_value(recorded.clone()).map_err(|error| error.to_string())?;
            }
        }
    }
    if expected_mode.is_some_and(|expected| expected != mode) {
        return Err(format!(
            "{}: expected {expected_mode:?} rules, found {mode:?}",
            name.display()
        ));
    }
    rows.sort_by_key(|row| (row.turn, row.seat));
    let mut game = crate::seeding::seed_game_with_rules(entry, max_turns, MapSize::Tiny, mode);
    let mut encoder = Encoder::new(false);
    let mut result = Vec::new();
    let selected: BTreeSet<_> = (0..per_game)
        .map(|i| (i + 1) * rows.len() / (per_game + 1))
        .collect();
    let mut bots: [Strategist; 2] = std::array::from_fn(|_| Strategist::new());
    for (number, row) in rows.into_iter().enumerate() {
        let pov = game.current_player_id();
        if game.turn() != row.turn || pov != row.seat {
            return Err(format!(
                "saved turns diverged at {}:{}:{}",
                entry.seed, row.turn, row.seat
            ));
        }
        let turn_id = format!("{}:{}:{pov}", entry.seed, row.turn);
        let selected = requested_roots
            .map_or_else(|| selected.contains(&number), |ids| ids.contains(&turn_id));
        let eligible: Vec<_> = row
            .moves
            .iter()
            .enumerate()
            .filter_map(|(i, mv)| (i > 0 && mv.legal.len() > 1).then_some(i))
            .collect();
        let late = eligible.last().copied();
        let middle = (eligible.len() > 1).then(|| eligible[(eligible.len() - 1) / 2]);
        let mut turn_start = None;
        let mut assigned = Vec::new();
        let mut contract = None;
        let mut trials = Vec::new();
        for (ply, factual) in row.moves.iter().enumerate() {
            let view = observation(&game, pov);
            let legal = legal_at_ply(&game, &view, ply);
            if legal
                .iter()
                .map(|mv| move_code(mv.as_ref(), 11))
                .ne(factual.legal.iter().copied())
            {
                return Err(format!(
                    "saved legal list diverged at {}:{}:{pov}:{ply}",
                    entry.seed, row.turn
                ));
            }
            let stage = if ply == 0 {
                Some(Position::First)
            } else if Some(ply) == late {
                Some(Position::Late)
            } else if Some(ply) == middle || position == Position::Every {
                Some(Position::Middle)
            } else {
                None
            };
            let sampling = selected
                && legal.len() > 1
                && stage.is_some_and(|stage| {
                    matches!(position, Position::All | Position::Every) || position == stage
                });
            if ply == 0 || sampling {
                let observed = packed(&mut encoder, &game, &view, pov)?;
                if observed != factual.before || (ply == 0 && observed != row.start) {
                    return Err(format!("saved observation diverged at {turn_id}:{ply}"));
                }
                if ply == 0 && selected && legal.len() > 1 {
                    if !planner_roots {
                        assigned = assignments(&view, &legal, &mut bots[(pov - 1) as usize]);
                    }
                    turn_start = Some(Arc::new(game.clone()));
                }
                if (sampling || (goal_contract && ply == 0))
                    && (!assigned.is_empty() || planner_roots)
                {
                    let mut trial = Trial {
                        id: if ply == 0 {
                            turn_id.clone()
                        } else {
                            format!("{turn_id}:{ply}")
                        },
                        turn_id: turn_id.clone(),
                        seed: entry.seed,
                        position: stage.unwrap(),
                        prefix_len: ply,
                        turn_start: Arc::clone(turn_start.as_ref().unwrap()),
                        root: game.clone(),
                        game: game.clone(),
                        pov,
                        orders: assigned.clone(),
                        bot: bots[(pov - 1) as usize].fork(),
                        actual: factual.chosen,
                        trace: row.moves[ply..]
                            .iter()
                            .map(|mv| mv.legal[mv.chosen])
                            .collect(),
                        factual: Grade::default(),
                        factual_intent: Grade::default(),
                        factual_contract: None,
                        packed: observed,
                        ply: 0,
                        done: false,
                        contract: contract.clone(),
                    };
                    if goal_contract && ply == 0 {
                        contract = Some(trial.certify_contract(trace_contract)?);
                        trial.contract.clone_from(&contract);
                    }
                    if sampling {
                        trials.push(trial);
                    }
                }
            }
            let mv = legal
                .get(factual.chosen)
                .ok_or("archived chosen index out of bounds")?;
            if mv.move_type() == MoveType::EndTurn {
                for trial in &mut trials {
                    trial.factual = trial.grade(&game);
                    trial.factual_intent = trial.label_grade(&game, true);
                    trial.factual_contract = contract
                        .as_ref()
                        .map(|plan| trial.contract_grade(&game, &plan.evidence));
                }
            }
            drop(commit(&mut game, mv.as_ref())?);
            if let Some(contract) = &mut contract {
                contract.evidence.record(mv.as_ref(), &game, pov);
            }
            if mv.move_type() != MoveType::EndTurn && is_game_over(&game.state) {
                for trial in &mut trials {
                    trial.factual = trial.grade(&game);
                    trial.factual_intent = trial.label_grade(&game, true);
                    trial.factual_contract = contract
                        .as_ref()
                        .map(|plan| trial.contract_grade(&game, &plan.evidence));
                }
            }
        }
        result.extend(trials);
    }
    Ok(result)
}

fn legal_at_ply(game: &Game, view: &Game, ply: usize) -> Vec<Box<dyn Move>> {
    let mut legal = legal_in_view(game, view);
    if ply + 1 >= MAX_PLIES {
        legal.retain(|mv| mv.move_type() == MoveType::EndTurn);
    }
    legal
}

impl Trial {
    pub(super) fn planner_board(self) -> Result<(Board, Value), String> {
        if self.prefix_len != 0 {
            return Err("a planner fork must start at the beginning of a turn".into());
        }
        let mut board = Board::from_game(
            self.root,
            self.seed,
            None,
            FixedPolicy::Strategist,
            false,
            false,
        );
        board.teacher_goals = true;
        board.planner_id = Some(self.id);
        let root = board.state()?;
        if root["packed"].as_str() != Some(self.packed.as_str()) {
            return Err("planner root no longer matches the archived observation".into());
        }
        Ok((board, root))
    }

    fn active(&self, state: &Game) -> Vec<bool> {
        self.orders
            .iter()
            .enumerate()
            .map(|(i, &order)| match &self.contract {
                Some(contract) => {
                    contract.eligible(i)
                        && (order.0 == DEFEND || !self.intended_completion(order, state))
                }
                None => order.0 == DEFEND || !self.goal(order, state).0,
            })
            .collect()
    }

    fn goal(&self, order @ Order(kind, _, target): Order, state: &Game) -> (bool, i32) {
        let tribe = &state.state.tribes[&self.pov];
        let target = target as i32;
        let distance = tribe
            .units
            .iter()
            .map(|unit| get_chebyshev_distance(unit.coords.idx, target, 11))
            .min()
            .unwrap_or(11);
        let owns = tribe.cities.iter().any(|city| city.idx == target);
        let occupied = distance == 0;
        let movement = -distance.min(8);
        match kind {
            EXPLORE => {
                let revealed = state
                    .state
                    .tiles
                    .keys()
                    .filter(|&&tile| {
                        get_chebyshev_distance(tile, target, 11) <= 1
                            && !is_tile_explored(&self.turn_start.state, tile, self.pov)
                            && is_tile_explored(&state.state, tile, self.pov)
                    })
                    .count() as i32;
                (revealed > 0, if revealed > 0 { revealed } else { movement })
            }
            ATTACK => {
                let damage = |game: &Game| {
                    get_unit_at(&game.state, target)
                        .filter(|unit| unit.owner != self.pov)
                        .map_or(0, |unit| unit.health.round() as i32)
                };
                let cleared = damage(&self.turn_start) - damage(state);
                (
                    owns || occupied,
                    if owns {
                        16
                    } else {
                        movement + cleared.clamp(-8, 8)
                    },
                )
            }
            DEFEND => (owns && occupied, if owns { movement } else { -16 }),
            orders::CAPTURE => (owns, if owns { 0 } else { movement }),
            orders::SAVE_FOR_TECH => {
                orders::funding(order, state, self.pov).map_or((false, -20), |budget| {
                    (
                        budget.remaining_steps == 0,
                        -(budget.remaining_steps as i32 * 8 + budget.gap.min(8)),
                    )
                })
            }
            _ => (occupied, movement),
        }
    }

    fn grade(&self, state: &Game) -> Grade {
        self.orders
            .iter()
            .fold(Grade::default(), |mut grade, &order| {
                let (done, progress) = self.goal(order, state);
                grade.completed += usize::from(done);
                grade.progress += progress;
                grade
            })
    }

    fn intended_completion(
        &self,
        order @ Order(kind, source, target): Order,
        state: &Game,
    ) -> bool {
        if kind == EXPLORE {
            return orders::undiscovered(&self.turn_start, self.pov, source, target)
                .any(|tile| is_tile_explored(&state.state, tile, self.pov));
        }
        self.goal(order, state).0
    }

    fn intent(&self, order @ Order(kind, _, target): Order, state: &Game) -> IntentOutcome {
        let initially_met = self.intended_completion(order, &self.root);
        let completed = self.intended_completion(order, state);
        let advanced = if completed || initially_met {
            false
        } else if kind == ATTACK {
            let target = target as i32;
            let readiness = |game: &Game| {
                game.state.tribes[&self.pov]
                    .units
                    .iter()
                    .filter_map(|unit| {
                        let weapon = get_unit_setting(unit.unit_type);
                        (weapon.attack > 0.0).then(|| {
                            (get_chebyshev_distance(unit.coords.idx, target, 11) - weapon.range)
                                .max(0)
                        })
                    })
                    .min()
                    .unwrap_or(11)
            };
            let defender = |game: &Game| {
                get_unit_at(&game.state, target)
                    .filter(|unit| unit.owner != self.pov)
                    .map_or(0.0, |unit| unit.health)
            };
            readiness(state) < readiness(&self.root) || defender(state) < defender(&self.root)
        } else if kind == orders::SAVE_FOR_TECH {
            match (
                orders::funding(order, &self.root, self.pov),
                orders::funding(order, state, self.pov),
            ) {
                (Some(before), Some(after)) => {
                    (after.remaining_steps, after.gap) < (before.remaining_steps, before.gap)
                }
                _ => false,
            }
        } else {
            self.goal(order, state).1 > self.goal(order, &self.root).1
        };
        IntentOutcome {
            kind,
            initially_met,
            completed,
            advanced,
        }
    }

    fn label_grade(&self, state: &Game, intent: bool) -> Grade {
        if !intent {
            return self.grade(state);
        }
        self.orders
            .iter()
            .fold(Grade::default(), |mut grade, &order| {
                let result = self.intent(order, state);
                grade.held +=
                    usize::from(result.kind == DEFEND && result.initially_met && result.completed);
                grade.completed += usize::from(!result.initially_met && result.completed);
                grade.progress += i32::from(result.advanced);
                grade
            })
    }

    fn must_compare(&self, action: &dyn Move) -> bool {
        self.orders
            .iter()
            .any(|&order @ Order(kind, _, target)| match kind {
                ATTACK => {
                    action.move_type() == MoveType::Attack && action.target_idx() == Ok(target)
                }
                DEFEND => {
                    self.goal(order, &self.root).0
                        && action.source_idx() == Ok(target)
                        && matches!(
                            action.move_type(),
                            MoveType::Step | MoveType::Attack | MoveType::Ability
                        )
                }
                _ => orders::ready(order, &self.root, action),
            })
    }

    fn advance(game: &mut Game, mv: &dyn Move) -> Result<bool, String> {
        if mv.move_type() == MoveType::EndTurn {
            return Ok(true);
        }
        drop(commit(game, mv)?);
        Ok(is_game_over(&game.state))
    }

    fn directive(&self, game: &Game, assigned: &[Order], intent: bool) -> MacroGoal {
        let mut directive = assigned
            .iter()
            .find_map(|order| order.technology())
            .map_or_else(MacroGoal::default, MacroGoal::save_for_technology);
        directive.orders = assigned
            .iter()
            .filter_map(|&order @ Order(kind, _, target)| {
                let kind = match kind {
                    DEFEND => OrderKind::Defend,
                    ATTACK => OrderKind::Attack,
                    EXPLORE => OrderKind::Reach,
                    orders::CAPTURE | 1 => OrderKind::Expand,
                    _ => return None,
                };
                let met = if intent {
                    self.intended_completion(order, game)
                } else {
                    self.goal(order, game).0
                };
                (kind == OrderKind::Defend || !met).then_some((kind, target as i32))
            })
            .collect();
        directive
    }

    fn local_ranks(
        &self,
        game: &Game,
        legal: &[Box<dyn Move>],
        intent: bool,
    ) -> Result<Vec<(Grade, usize)>, String> {
        let mut ranked = Vec::with_capacity(legal.len());
        for (i, mv) in legal.iter().enumerate() {
            let mut next = game.clone();
            Self::advance(&mut next, mv.as_ref())?;
            ranked.push((self.label_grade(&next, intent), i));
        }
        ranked.sort_by(|(left, i), (right, j)| right.cmp(left).then(i.cmp(j)));
        Ok(ranked)
    }

    fn finish_state(
        &self,
        mut game: Game,
        mut bot: Strategist,
        used: usize,
        assigned: &[Order],
        intent: bool,
    ) -> Result<Game, String> {
        for ply in self.prefix_len + used..MAX_PLIES {
            let view = observation(&game, self.pov);
            let legal = legal_at_ply(&game, &view, ply);
            let chosen = bot
                .choose_with_goal(
                    &view,
                    &legal,
                    Some(&self.directive(&game, assigned, intent)),
                )
                .ok_or("goal suffix has no legal choice")?;
            if Self::advance(&mut game, legal[chosen].as_ref())? {
                break;
            }
        }
        Ok(game)
    }

    fn finish(
        &self,
        game: Game,
        bot: Strategist,
        used: usize,
        intent: bool,
    ) -> Result<Grade, String> {
        self.finish_state(game, bot, used, &self.orders, intent)
            .map(|game| self.label_grade(&game, intent))
    }

    fn branch(
        &self,
        first: &dyn Move,
        next: Option<[usize; 4]>,
        expand: bool,
        intent: bool,
    ) -> Result<Option<Grade>, String> {
        let mut game = self.root.clone();
        if Self::advance(&mut game, first)? {
            return Ok(next.is_none().then(|| self.label_grade(&game, intent)));
        }
        let view = observation(&game, self.pov);
        let legal = legal_at_ply(&game, &view, self.prefix_len + 1);
        if let Some(code) = next {
            let mut matching = legal.iter().filter(|mv| move_code(mv.as_ref(), 11) == code);
            let Some(mv) = matching.next() else {
                return Ok(None);
            };
            if matching.next().is_some() {
                return Ok(None);
            }
            if Self::advance(&mut game, mv.as_ref())? {
                return Ok(Some(self.label_grade(&game, intent)));
            }
            return self.finish(game, self.bot.fork(), 2, intent).map(Some);
        }
        let bot = self.bot.fork();
        let mut best = self.finish(game.clone(), bot, 1, intent)?;
        if expand {
            for (_, child) in self.local_ranks(&game, &legal, intent)?.into_iter().take(2) {
                let mut next = game.clone();
                let score = if Self::advance(&mut next, legal[child].as_ref())? {
                    self.label_grade(&next, intent)
                } else {
                    self.finish(next, self.bot.fork(), 2, intent)?
                };
                best = best.max(score);
            }
        }
        Ok(Some(best))
    }

    pub(super) fn labels(
        &self,
        method: Method,
        edit: Option<&Edit>,
        cards: bool,
    ) -> Result<Value, String> {
        if method == Method::Contract {
            return self.contract_labels();
        }
        let view = observation(&self.root, self.pov);
        let legal = legal_at_ply(&self.root, &view, self.prefix_len);
        let intent = method == Method::Intent;
        let start = self.label_grade(&self.root, intent);
        let mut judged = Vec::new();
        let mut controls = None;
        let mut proposal = None;
        let mut work = 0;
        match method {
            Method::Progress => {
                let ranks = self.local_ranks(&self.root, &legal, false)?;
                let best = ranks[0].0;
                work = ranks.len();
                if best > start {
                    for (result, idx) in ranks {
                        if result > start
                            || result < start
                            || legal[idx].move_type() == MoveType::EndTurn
                        {
                            judged.push((idx, result));
                        }
                    }
                }
            }
            Method::Search | Method::Intent => {
                let mut shortlist: Vec<_> = self
                    .local_ranks(&self.root, &legal, intent)?
                    .into_iter()
                    .take(SEARCH_WIDTH)
                    .map(|(_, i)| i)
                    .collect();
                shortlist.push(self.actual);
                if intent {
                    shortlist.extend(
                        legal.iter().enumerate().filter_map(|(i, move_)| {
                            self.must_compare(move_.as_ref()).then_some(i)
                        }),
                    );
                }
                shortlist.extend(
                    legal
                        .iter()
                        .position(|mv| mv.move_type() == MoveType::EndTurn),
                );
                shortlist.sort_unstable();
                shortlist.dedup();
                work = shortlist.len();
                for idx in shortlist {
                    if let Some(grade) = self.branch(legal[idx].as_ref(), None, true, intent)? {
                        judged.push((idx, grade));
                    }
                }
            }
            Method::Review => {
                if let Some(edit) = edit {
                    let fallback = self
                        .branch(legal[self.actual].as_ref(), None, false, false)?
                        .unwrap();
                    controls = Some(fallback);
                    work = 2;
                    if let Some(mv) = legal.get(edit.first)
                        && let Some(result) = self.branch(mv.as_ref(), edit.next, false, false)?
                    {
                        proposal = Some(result);
                        if result > fallback && edit.first != self.actual {
                            judged.push((edit.first, result));
                            judged.push((self.actual, fallback));
                        }
                    }
                }
            }
            Method::Contract => unreachable!(),
        }
        let best = judged.iter().map(|(_, grade)| *grade).max();
        let positive: Vec<_> = judged
            .iter()
            .filter(|(_, grade)| Some(*grade) == best)
            .map(|(i, _)| *i)
            .collect();
        let negative: Vec<_> = judged
            .iter()
            .filter(|(_, grade)| {
                best.is_some_and(|best| {
                    if intent {
                        *grade < best
                    } else {
                        grade.completed < best.completed || grade.progress + 1 < best.progress
                    }
                })
            })
            .filter(|(i, _)| !positive.contains(i))
            .map(|(i, _)| *i)
            .collect();
        let mut row = json!({
            "id":self.id,"turn_id":self.turn_id,"seed":self.seed,"position":self.position,
            "prefix_len":self.prefix_len,"packed":self.packed,"orders":self.orders,
            "active":self.active(&self.root),
            "tech_codes":technology_codes(&self.orders,&view,&legal),
            "legal": legal.iter().map(|mv| move_code(mv.as_ref(),11)).collect::<Vec<_>>(),
            "initial":start,"factual":if intent { self.factual_intent } else { self.factual },"results":judged,
            "positive":positive,"negative":negative,"work":work,"actual":self.actual,
            "review_control":controls,"review_result":proposal,"review_reason":edit.map(|e| &e.reason),
        });
        if cards {
            let units: Vec<_> = view
                .state
                .tribes
                .values()
                .flat_map(|tribe| {
                    tribe.units.iter().map(|unit| {
                        json!([
                            unit.owner,
                            unit.coords.idx,
                            format!("{:?}", unit.unit_type),
                            unit.health
                        ])
                    })
                })
                .collect();
            let cities: Vec<_> = view
                .state
                .tribes
                .values()
                .flat_map(|tribe| tribe.cities.iter().map(|city| [tribe.id, city.idx]))
                .collect();
            let targets: Vec<_> = self
                .orders
                .iter()
                .map(|&order @ Order(kind, source, target)| {
                    if let Some(tech) = order.technology() {
                        json!([
                            kind,
                            format!("{tech:?}"),
                            orders::funding(order, &view, self.pov)
                        ])
                    } else {
                        json!([kind, source, target])
                    }
                })
                .collect();
            row["card"] = json!({"orders":targets,"seat":self.pov,
                "stars":view.state.tribes[&self.pov].stars,"units":units,"cities":cities,
                "observed_tiles":view.state.tiles.values().filter(|tile|
                    !matches!(tile.terrain_type,TerrainType::Fog|TerrainType::None)).count(),
                "legal":legal.iter().enumerate().map(|(i, mv)|json!([i,mv.describe(&view.state)])).collect::<Vec<_>>(),
                "trace":self.trace});
        }
        Ok(row)
    }

    pub(super) fn state(&self) -> Result<Value, String> {
        if self.done {
            let end = self.grade(&self.game);
            let outcomes: Vec<_> = self
                .orders
                .iter()
                .map(|&order| {
                    [
                        self.goal(order, &self.root).0,
                        self.goal(order, &self.game).0,
                    ]
                })
                .collect();
            let intent: Vec<_> = self
                .orders
                .iter()
                .map(|&order| self.intent(order, &self.game))
                .collect();
            let mut row = json!({"terminal":true,"id":self.id,"seed":self.seed,"actions":self.ply,
                "position":self.position,"prefix_len":self.prefix_len,
                "grade":end,"factual":self.factual,"kinds":self.orders.iter().map(|o| o.0).collect::<Vec<_>>(),
                "outcomes":outcomes,"intent":intent,
                "contract":self.contract_report(&self.game, self.contract.as_ref())?});
            if let Some(witness) = self
                .contract
                .as_ref()
                .and_then(|contract| contract.witness.as_deref())
            {
                row["joint_witness"] = json!(witness);
                row["orders"] = json!(self.orders);
            }
            return Ok(row);
        }
        let view = observation(&self.game, self.pov);
        let legal = legal_at_ply(&self.game, &view, self.prefix_len + self.ply);
        let frame = if self.ply == 0 {
            self.packed.clone()
        } else {
            packed(&mut Encoder::new(false), &self.game, &view, self.pov)?
        };
        let mut row = json!({"terminal":false,"id":self.id, "packed":frame,"orders":self.orders,
            "tech_codes":technology_codes(&self.orders,&view,&legal),
            "active":self.active(&self.game),
            "legal":legal.iter().map(|mv|move_code(mv.as_ref(),11)).collect::<Vec<_>>()});
        if self
            .contract
            .as_ref()
            .is_some_and(|plan| plan.witness.is_some())
        {
            row["contract_context"] = self.contract_context(&view, &legal);
        }
        Ok(row)
    }

    pub(super) fn step(&mut self, chosen: Option<usize>) -> Result<Value, String> {
        if self.done {
            if chosen.is_some() {
                return Err("terminal trial received a move".into());
            }
            return self.state();
        }
        let view = observation(&self.game, self.pov);
        let legal = legal_at_ply(&self.game, &view, self.prefix_len + self.ply);
        let chosen = chosen
            .and_then(|i| legal.get(i))
            .ok_or("missing or illegal trial move")?;
        self.ply += 1;
        self.done = Self::advance(&mut self.game, chosen.as_ref())?
            || self.prefix_len + self.ply >= MAX_PLIES;
        if let Some(contract) = &mut self.contract {
            contract
                .evidence
                .record(chosen.as_ref(), &self.game, self.pov);
        }
        self.state()
    }

    pub(super) fn correction(
        &self,
        chosen: Option<usize>,
        preserve_reachable: bool,
    ) -> Result<Vec<Value>, String> {
        let Some(chosen) = chosen else {
            return Ok(Vec::new());
        };
        if self.done || !self.active(&self.game).into_iter().any(|active| active) {
            return Ok(Vec::new());
        }
        let view = observation(&self.game, self.pov);
        let prefix_len = self.prefix_len + self.ply;
        let legal = legal_at_ply(&self.game, &view, prefix_len);
        let chosen_move = legal
            .get(chosen)
            .ok_or("correction action index is illegal")?;
        if legal.len() <= 1 {
            return Ok(Vec::new());
        }
        let position = if prefix_len == 0 {
            Position::First
        } else if chosen_move.move_type() == MoveType::EndTurn {
            Position::Late
        } else {
            Position::Middle
        };
        let trial = Self {
            id: format!("{}:learner:{prefix_len}", self.turn_id),
            turn_id: self.turn_id.clone(),
            seed: self.seed,
            position,
            prefix_len,
            turn_start: Arc::clone(&self.turn_start),
            root: self.game.clone(),
            game: self.game.clone(),
            pov: self.pov,
            orders: self.orders.clone(),
            bot: self.bot.fork(),
            actual: chosen,
            trace: Vec::new(),
            factual: Grade::default(),
            factual_intent: Grade::default(),
            factual_contract: None,
            packed: packed(&mut Encoder::new(false), &self.game, &view, self.pov)?,
            ply: 0,
            done: false,
            contract: self.contract.clone(),
        };
        if preserve_reachable {
            return trial.preservation_labels(&view, &legal);
        }
        let method = if trial.contract.is_some() {
            Method::Contract
        } else {
            Method::Intent
        };
        trial.labels(method, None, false).map(|row| vec![row])
    }

    pub(super) fn teacher(&self) -> Result<Value, String> {
        let mut game = self.root.clone();
        let mut contract = self.contract.clone();
        let assigned = self.contract_orders(contract.as_ref());
        let mut bot = self.bot.fork();
        let budget = MAX_PLIES - self.prefix_len;
        for ply in 1..=budget {
            let view = observation(&game, self.pov);
            let legal = legal_at_ply(&game, &view, self.prefix_len + ply - 1);
            let chosen = bot
                .choose_with_goal(
                    &view,
                    &legal,
                    Some(&self.directive(&game, &assigned, contract.is_some())),
                )
                .ok_or("teacher has no trial move")?;
            let finished = Self::advance(&mut game, legal[chosen].as_ref())?;
            if let Some(contract) = &mut contract {
                contract
                    .evidence
                    .record(legal[chosen].as_ref(), &game, self.pov);
            }
            if finished || ply == budget {
                let outcomes: Vec<_> = self
                    .orders
                    .iter()
                    .map(|&order| [self.goal(order, &self.root).0, self.goal(order, &game).0])
                    .collect();
                let intent: Vec<_> = self
                    .orders
                    .iter()
                    .map(|&order| self.intent(order, &game))
                    .collect();
                return Ok(
                    json!({"terminal":true,"id":self.id,"seed":self.seed,"actions":ply,
                    "position":self.position,"prefix_len":self.prefix_len,
                    "grade":self.grade(&game),"factual":self.factual,
                    "kinds":self.orders.iter().map(|o|o.0).collect::<Vec<_>>(),"outcomes":outcomes,"intent":intent,
                    "contract":self.contract_report(&game, contract.as_ref())?}),
                );
            }
        }
        unreachable!()
    }

    pub(super) fn witnesses(&self) -> Result<Value, String> {
        let view = observation(&self.root, self.pov);
        let legal = legal_at_ply(&self.root, &view, self.prefix_len);
        let mut joint = Vec::new();
        let mut focus = Vec::new();
        let outcome = |end: &Game| {
            let legacy: Vec<_> = self
                .orders
                .iter()
                .map(|&order| self.goal(order, end).0)
                .collect();
            let intent: Vec<_> = self
                .orders
                .iter()
                .map(|&order| self.intent(order, end))
                .collect();
            (legacy, intent)
        };
        for (i, first) in legal.iter().enumerate() {
            let mut end = self.root.clone();
            if !Self::advance(&mut end, first.as_ref())? {
                end = self.finish_state(end, self.bot.fork(), 1, &self.orders, true)?;
            }
            joint.push((i, outcome(&end)));
        }
        for (i, order) in self.orders.iter().enumerate() {
            let nonempty = std::slice::from_ref(order);
            let end = self.finish_state(self.root.clone(), self.bot.fork(), 0, nonempty, true)?;
            focus.push((i, outcome(&end)));
        }
        Ok(json!({"id":self.id,"seed":self.seed,"orders":self.orders,
            "initial_legacy":self.orders.iter().map(|&order|self.goal(order,&self.root).0).collect::<Vec<_>>(),
            "initial_intent":self.orders.iter().map(|&order|self.intent(order,&self.root)).collect::<Vec<_>>(),
            "joint":joint,"focus":focus}))
    }
}

pub(super) fn edits(edits: Vec<Edit>) -> Result<BTreeMap<String, Edit>, String> {
    let mut indexed = BTreeMap::new();
    for edit in edits {
        if indexed.insert(edit.root.clone(), edit).is_some() {
            return Err("duplicate reviewed root".into());
        }
    }
    Ok(indexed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exploration_credits_the_mountain_reveal_radius() {
        let mut game = crate::seeding::seed_game(
            SeedEntry {
                seed: 96572500,
                tribes: None,
            },
            30,
        );
        let pov = game.current_player_id();
        for tile in game.state.tiles.values_mut() {
            tile.explorers.insert(pov);
        }
        game.state.tiles.get_mut(&60).unwrap().terrain_type = TerrainType::Mountain;
        game.state
            .tiles
            .get_mut(&62)
            .unwrap()
            .explorers
            .remove(&pov);
        let order = Order(EXPLORE, 59, 60);
        let trial = Trial {
            id: "mountain".into(),
            turn_id: "mountain".into(),
            seed: 0,
            position: Position::First,
            prefix_len: 0,
            turn_start: Arc::new(game.clone()),
            root: game.clone(),
            game: game.clone(),
            pov,
            orders: vec![order],
            bot: Strategist::new(),
            actual: 0,
            trace: Vec::new(),
            factual: Grade::default(),
            factual_intent: Grade::default(),
            factual_contract: None,
            packed: String::new(),
            ply: 0,
            done: false,
            contract: None,
        };
        assert!(!trial.intended_completion(order, &game));
        game.state.tiles.get_mut(&62).unwrap().explorers.insert(pov);
        assert!(!trial.goal(order, &game).0);
        assert!(trial.intended_completion(order, &game));
    }
}
