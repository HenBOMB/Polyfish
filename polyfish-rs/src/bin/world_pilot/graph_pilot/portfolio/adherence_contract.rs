//! Audit witnessed same-turn orders offline using exact game forks.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Opportunity {
    Eligible,
    AlreadyMet,
    Unverified,
    NoJointWitness,
}

#[derive(Clone, Default)]
pub(super) struct Evidence {
    attacked: BTreeSet<usize>,
    staffed: BTreeSet<usize>,
    witness_moves: Option<Vec<Value>>,
}

impl Evidence {
    pub(super) fn record(&mut self, action: &dyn Move, after: &Game, pov: i32) {
        if let Some(moves) = &mut self.witness_moves {
            moves.push(action.serialize());
        }
        if action.move_type() == MoveType::Attack
            && let Ok(target) = action.target_idx()
        {
            self.attacked.insert(target);
        }
        if matches!(
            action.move_type(),
            MoveType::Step | MoveType::Summon | MoveType::Attack
        ) {
            if let Some(tile) = action
                .target_idx()
                .ok()
                .or_else(|| action.source_idx().ok())
                && garrisoned(after, pov, tile)
            {
                self.staffed.insert(tile);
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Contract {
    opportunities: Vec<Opportunity>,
    pub(super) evidence: Evidence,
    pub(super) witness: Option<Arc<Vec<Value>>>,
}

impl Contract {
    pub(super) fn eligible(&self, index: usize) -> bool {
        self.opportunities[index] == Opportunity::Eligible
    }
}

#[derive(Clone, Copy, Serialize)]
struct Execution {
    attempted: bool,
    fulfilled: bool,
    completed: bool,
}

#[derive(Clone, Copy)]
struct PreservationLine {
    first: usize,
    followup: Option<usize>,
}

fn hits_city(mv: &dyn Move, tile: usize) -> bool {
    mv.target_idx() == Ok(tile) && matches!(mv.move_type(), MoveType::Attack | MoveType::Step)
}

fn owns(game: &Game, pov: i32, tile: usize) -> bool {
    game.state.tribes[&pov]
        .cities
        .iter()
        .any(|city| city.idx as usize == tile)
}

fn garrisoned(game: &Game, pov: i32, tile: usize) -> bool {
    owns(game, pov, tile)
        && get_unit_at(&game.state, tile as i32).is_some_and(|unit| unit.owner == pov)
}

impl Trial {
    fn attack_lines(
        &self,
        game: &Game,
        legal: &[Box<dyn Move>],
        tile: usize,
        ply: usize,
        source: Option<usize>,
    ) -> Result<Vec<PreservationLine>, String> {
        let mut lines = Vec::new();
        for (first, mv) in legal.iter().enumerate() {
            if source.is_some_and(|source| mv.source_idx() != Ok(source)) {
                continue;
            }
            if hits_city(mv.as_ref(), tile) {
                lines.push(PreservationLine {
                    first,
                    followup: None,
                });
            } else if mv.move_type() == MoveType::Step
                && let Ok(landing) = mv.target_idx()
            {
                let mut next = game.clone();
                if Self::advance(&mut next, mv.as_ref())? {
                    continue;
                }
                let view = observation(&next, self.pov);
                let second = legal_at_ply(&next, &view, ply + 1);
                if let Some(followup) = second.iter().position(|attack| {
                    attack.move_type() == MoveType::Attack
                        && attack.source_idx() == Ok(landing)
                        && attack.target_idx() == Ok(tile)
                }) {
                    lines.push(PreservationLine {
                        first,
                        followup: Some(followup),
                    });
                }
            }
        }
        Ok(lines)
    }

    fn preservation_endpoint(
        &self,
        legal: &[Box<dyn Move>],
        contract: &Contract,
        assigned: &[Order],
        line: PreservationLine,
    ) -> Result<(u16, u16, Vec<Value>), String> {
        let mut end = self.root.clone();
        let mut evidence = contract.evidence.clone();
        let first = legal[line.first].as_ref();
        let mut prefix = vec![first.serialize()];
        let mut finished = Self::advance(&mut end, first)?;
        evidence.record(first, &end, self.pov);
        if !finished && let Some(i) = line.followup {
            let view = observation(&end, self.pov);
            let legal = legal_at_ply(&end, &view, self.prefix_len + 1);
            let second = legal
                .get(i)
                .ok_or("attack setup lost its verified follow-up")?
                .as_ref();
            prefix.push(second.serialize());
            finished = Self::advance(&mut end, second)?;
            evidence.record(second, &end, self.pov);
        }
        if !finished {
            (end, evidence) = self.contract_finish(end, evidence, prefix.len(), assigned)?;
        }
        let mut fulfilled = 0;
        let mut held = 0;
        for (i, &order @ Order(kind, _, tile)) in self.orders.iter().enumerate() {
            if contract.eligible(i) && self.execution(order, &end, &evidence).fulfilled {
                fulfilled |= 1 << i;
            }
            if kind == DEFEND
                && garrisoned(&self.root, self.pov, tile)
                && garrisoned(&end, self.pov, tile)
            {
                held |= 1 << i;
            }
        }
        Ok((fulfilled, held, prefix))
    }

    pub(super) fn preservation_labels(
        &self,
        view: &Game,
        legal: &[Box<dyn Move>],
    ) -> Result<Vec<Value>, String> {
        let contract = self
            .contract
            .as_ref()
            .ok_or("preservation labels need certified orders")?;
        let assigned = self.contract_orders(Some(contract));
        if !assigned
            .iter()
            .any(|order| matches!(order.0, ATTACK | orders::SAVE_FOR_TECH))
        {
            return Ok(Vec::new());
        }
        let actual = legal[self.actual].as_ref();
        let pass = actual.move_type() == MoveType::EndTurn;
        let mut next = self.root.clone();
        let finished = Self::advance(&mut next, actual)?;
        let mut next_evidence = contract.evidence.clone();
        next_evidence.record(actual, &next, self.pov);
        let legal_codes: Vec<_> = legal.iter().map(|mv| move_code(mv.as_ref(), 11)).collect();
        let mut rows = Vec::new();
        let mut factual = None;
        for (i, &order @ Order(kind, _, target)) in self.orders.iter().enumerate() {
            if !contract.eligible(i)
                || self
                    .execution(order, &self.root, &contract.evidence)
                    .fulfilled
                || self.execution(order, &next, &next_evidence).fulfilled
            {
                continue;
            }
            let alternatives = match kind {
                orders::SAVE_FOR_TECH => {
                    // This label concerns an immediately affordable purchase and checks the chosen turn for recovery.
                    let Some(budget) = orders::funding(order, view, self.pov) else {
                        continue;
                    };
                    if budget.remaining_steps != 1
                        || budget.gap != 0
                        || (!finished
                            && !orders::funding(order, &next, self.pov)
                                .is_some_and(|after| after.gap > 0))
                    {
                        continue;
                    }
                    legal
                        .iter()
                        .enumerate()
                        .filter_map(|(first, mv)| {
                            orders::ready(order, view, mv.as_ref()).then_some(PreservationLine {
                                first,
                                followup: None,
                            })
                        })
                        .collect()
                }
                ATTACK => {
                    if !pass
                        && !matches!(
                            actual.move_type(),
                            MoveType::Step | MoveType::Attack | MoveType::Ability
                        )
                    {
                        continue;
                    }
                    let source = if pass {
                        None
                    } else if let Ok(source) = actual.source_idx() {
                        Some(source)
                    } else {
                        continue;
                    };
                    let lines =
                        self.attack_lines(&self.root, legal, target, self.prefix_len, source)?;
                    if lines.is_empty() {
                        continue;
                    }
                    if !finished {
                        // Keep the choice unjudged if another unit still has a direct or step-and-attack route.
                        let next_view = observation(&next, self.pov);
                        let next_legal = legal_at_ply(&next, &next_view, self.prefix_len + 1);
                        if !self
                            .attack_lines(&next, &next_legal, target, self.prefix_len + 1, None)?
                            .is_empty()
                        {
                            continue;
                        }
                    }
                    lines
                }
                _ => continue,
            };
            if alternatives.is_empty() {
                continue;
            }
            if factual.is_none() {
                factual = Some(self.preservation_endpoint(
                    legal,
                    contract,
                    &assigned,
                    PreservationLine {
                        first: self.actual,
                        followup: None,
                    },
                )?);
            }
            let (fulfilled, held, _) = factual.as_ref().unwrap();
            let bit = 1 << i;
            if fulfilled & bit != 0 {
                continue;
            }
            let mut positive = Vec::new();
            let mut prefixes = Vec::new();
            for line in alternatives {
                if legal_codes[line.first] == legal_codes[self.actual] {
                    continue;
                }
                let (kept, garrisons, prefix) =
                    self.preservation_endpoint(legal, contract, &assigned, line)?;
                if kept & bit != 0 && kept & fulfilled == *fulfilled && garrisons & held == *held {
                    positive.push(line.first);
                    prefixes.push(prefix);
                }
            }
            if positive.is_empty() {
                continue;
            }
            rows.push(
                json!({"id":format!("{}:preserve:{i}",self.id),"turn_id":self.turn_id,
                "seed":self.seed,"position":self.position,"prefix_len":self.prefix_len,
                "packed":self.packed,"orders":self.orders,"active":self.active(&self.root),
                "tech_codes":technology_codes(&self.orders,view,legal),"legal":legal_codes,
                "positive":positive,"negative":[self.actual],"actual":self.actual,
                "focus":if kind == ATTACK { "attack" } else { "technology" }, "order_slot":i,
                "witness_prefixes":prefixes,"discarding_move":actual.serialize()}),
            );
        }
        Ok(rows)
    }

    fn execution(
        &self,
        order @ Order(kind, _, tile): Order,
        state: &Game,
        evidence: &Evidence,
    ) -> Execution {
        let completed = self.intended_completion(order, state);
        let attacked = evidence.attacked.contains(&tile);
        let (attempted, fulfilled) = match kind {
            ATTACK => (attacked || completed, attacked || completed),
            // A legal counterattack is an intervention even if the siege remains.
            DEFEND => (
                attacked || evidence.staffed.contains(&tile),
                attacked || completed,
            ),
            _ => (completed || self.intent(order, state).advanced, completed),
        };
        Execution {
            attempted,
            fulfilled,
            completed,
        }
    }

    pub(super) fn contract_orders(&self, contract: Option<&Contract>) -> Vec<Order> {
        self.orders
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(i, order)| {
                contract
                    .is_none_or(|plan| plan.eligible(i))
                    .then_some(order)
            })
            .collect()
    }

    fn contract_finish(
        &self,
        mut game: Game,
        mut evidence: Evidence,
        used: usize,
        assigned: &[Order],
    ) -> Result<(Game, Evidence), String> {
        let mut bot = self.bot.fork();
        for ply in self.prefix_len + used..MAX_PLIES {
            if is_game_over(&game.state) {
                break;
            }
            let view = observation(&game, self.pov);
            let legal = legal_at_ply(&game, &view, ply);
            let directive = self.directive(&game, assigned, true);
            let chosen = bot
                .choose_with_goal(&view, &legal, Some(&directive))
                .ok_or("contract continuation has no legal choice")?;
            let mv = legal[chosen].as_ref();
            let done = Self::advance(&mut game, mv)?;
            evidence.record(mv, &game, self.pov);
            if done {
                break;
            }
        }
        Ok((game, evidence))
    }

    pub(super) fn certify_contract(&self, trace: bool) -> Result<Contract, String> {
        let view = observation(&self.root, self.pov);
        let legal = legal_at_ply(&self.root, &view, self.prefix_len);
        let mut required = 0u16;
        let mut held = 0u16;
        for (i, &order @ Order(kind, _, tile)) in self.orders.iter().enumerate() {
            let bit = 1 << i;
            if kind == DEFEND && self.intended_completion(order, &self.root) {
                held |= bit;
                if legal
                    .iter()
                    .any(|mv| mv.source_idx() == Ok(tile) && mv.move_type() == MoveType::Step)
                {
                    required |= bit;
                }
            } else if !self.intended_completion(order, &self.root) {
                required |= bit;
            }
        }
        let mut best = 0u16;
        let mut individual = 0u16;
        let mut witness = None;
        let empty_evidence = || Evidence {
            witness_moves: trace.then(Vec::new),
            ..Evidence::default()
        };
        let mut consider = |game: &Game, evidence: &Evidence| {
            let mut fulfilled = 0u16;
            for (i, &order @ Order(_, _, tile)) in self.orders.iter().enumerate() {
                let bit = 1 << i;
                if held & bit != 0 && !garrisoned(game, self.pov, tile) {
                    return;
                }
                if required & bit != 0 && self.execution(order, game, evidence).fulfilled {
                    fulfilled |= bit;
                }
            }
            individual |= fulfilled;
            let priority = |mask: u16| (mask.count_ones(), mask.reverse_bits());
            if priority(fulfilled) > priority(best) || (trace && witness.is_none()) {
                best = fulfilled;
                witness.clone_from(&evidence.witness_moves);
            }
        };
        for first in &legal {
            let mut game = self.root.clone();
            let mut evidence = empty_evidence();
            let done = Self::advance(&mut game, first.as_ref())?;
            evidence.record(first.as_ref(), &game, self.pov);
            if !done {
                // Include one explicit legal follow-up into an attack target after a setup move.
                let view = observation(&game, self.pov);
                for attack in legal_at_ply(&game, &view, self.prefix_len + 1)
                    .into_iter()
                    .filter(|mv| {
                        mv.move_type() == MoveType::Attack
                            && self.orders.iter().any(|&Order(kind, _, target)| {
                                matches!(kind, ATTACK | DEFEND) && mv.target_idx() == Ok(target)
                            })
                    })
                {
                    let mut branch = game.clone();
                    let mut trace = evidence.clone();
                    let done = Self::advance(&mut branch, attack.as_ref())?;
                    trace.record(attack.as_ref(), &branch, self.pov);
                    if !done {
                        (branch, trace) = self.contract_finish(branch, trace, 2, &self.orders)?;
                    }
                    consider(&branch, &trace);
                }
                (game, evidence) = self.contract_finish(game, evidence, 1, &self.orders)?;
            }
            consider(&game, &evidence);
        }
        for order in &self.orders {
            let (game, evidence) = self.contract_finish(
                self.root.clone(),
                empty_evidence(),
                0,
                std::slice::from_ref(order),
            )?;
            consider(&game, &evidence);
        }
        let opportunities = (0..self.orders.len())
            .map(|i| {
                let bit = 1 << i;
                if required & bit == 0 {
                    Opportunity::AlreadyMet
                } else if best & bit != 0 {
                    Opportunity::Eligible
                } else if individual & bit != 0 {
                    Opportunity::NoJointWitness
                } else {
                    Opportunity::Unverified
                }
            })
            .collect();
        Ok(Contract {
            opportunities,
            evidence: Evidence::default(),
            witness: witness
                .map(|moves| self.verify_witness(moves, best))
                .transpose()?
                .map(Arc::new),
        })
    }

    fn verify_witness(&self, moves: Vec<Value>, eligible: u16) -> Result<Vec<Value>, String> {
        let mut game = self.root.clone();
        let mut evidence = Evidence::default();
        let mut replay = Vec::new();
        for (ply, action) in moves.into_iter().enumerate() {
            let view = observation(&game, self.pov);
            let legal = legal_at_ply(&game, &view, self.prefix_len + ply);
            let i = legal
                .iter()
                .position(|mv| mv.serialize() == action)
                .ok_or("the recorded goal witness is no longer legal")?;
            let mut details = self.contract_context(&view, &legal);
            details["chosen"] = json!(i);
            details["action"] = action;
            replay.push(details);
            let done = Self::advance(&mut game, legal[i].as_ref())?;
            evidence.record(legal[i].as_ref(), &game, self.pov);
            if done {
                break;
            }
        }
        if self.orders.iter().enumerate().any(|(i, &order)| {
            eligible & (1 << i) != 0 && !self.execution(order, &game, &evidence).fulfilled
        }) {
            return Err("the recorded witness did not fulfill its joint orders".into());
        }
        Ok(replay)
    }

    pub(super) fn contract_context(&self, view: &Game, legal: &[Box<dyn Move>]) -> Value {
        let orders: Vec<_> = self.orders.iter().map(|&order @ Order(kind, source, tile)| {
            let ready: Vec<_> = legal.iter().enumerate().filter_map(|(i, mv)| {
                let ready = if matches!(kind, ATTACK | DEFEND) && mv.move_type() == MoveType::Attack {
                    mv.target_idx() == Ok(tile)
                } else if kind == ATTACK && mv.move_type() == MoveType::Step {
                    mv.target_idx() == Ok(tile)
                } else {
                    orders::ready(order, view, mv.as_ref())
                };
                ready.then_some(i)
            }).collect();
            let unit = get_unit_at(&view.state, source as i32)
                .filter(|unit| unit.owner == self.pov);
            json!({"ready": ready, "unit_at_source": unit.map(|unit| json!({
                    "type": unit.unit_type, "hp": unit.health, "moved": unit.moved, "attacked": unit.attacked
                })), "garrisoned":kind == DEFEND && garrisoned(view,self.pov,tile),
                "funding": orders::funding(order,view,self.pov)})
        }).collect();
        json!({"orders":orders,"stars": view.state.tribes[&self.pov].stars,
               "legal":legal.iter().map(|mv| mv.serialize()).collect::<Vec<_>>()})
    }

    pub(super) fn contract_report(
        &self,
        end: &Game,
        contract: Option<&Contract>,
    ) -> Result<Option<Value>, String> {
        let Some(contract) = contract else {
            return Ok(None);
        };
        let mut reply = end.clone();
        if !is_game_over(&reply.state) {
            let view = observation(&reply, self.pov);
            let pass = legal_in_view(&reply, &view)
                .into_iter()
                .find(|mv| mv.move_type() == MoveType::EndTurn)
                .ok_or("contract endpoint has no EndTurn")?;
            drop(commit(&mut reply, pass.as_ref())?);
            if !is_game_over(&reply.state) && reply.current_player_id() != self.pov {
                fork_panel::fixed_turn(
                    &mut reply,
                    &mut TerminalEvents::default(),
                    FixedPolicy::Strategist,
                    &mut std::array::from_fn(|_| Strategist::new()),
                )?;
            }
        }
        let rows: Vec<_> = self.orders.iter().enumerate().map(|(i, &order @ Order(kind, _, tile))| {
            let protected = |game: &Game| owns(game, self.pov, tile)
                && get_unit_at(&game.state, tile as i32).is_none_or(|unit| unit.owner == self.pov);
            json!({"kind":kind,"opportunity":contract.opportunities[i],
                "execution":self.execution(order, end, &contract.evidence),
                "attacked_target":matches!(kind, ATTACK | DEFEND) && contract.evidence.attacked.contains(&tile),
                "maintained_garrison":kind == DEFEND && garrisoned(&self.root,self.pov,tile) && garrisoned(end,self.pov,tile),
                "city_owned_at_end":(kind == ATTACK).then(|| owns(end,self.pov,tile)),
                "city_owned_or_occupied_after_reply":(kind == ATTACK).then(|| self.intended_completion(order,&reply)),
                "city_secure_after_reply":(kind == DEFEND).then(|| protected(&reply))})
        }).collect();
        Ok(Some(json!(rows)))
    }

    pub(super) fn contract_grade(&self, game: &Game, evidence: &Evidence) -> Grade {
        let contract = self
            .contract
            .as_ref()
            .expect("grade requires a certified trial");
        self.orders
            .iter()
            .copied()
            .enumerate()
            .filter(|(i, _)| contract.eligible(*i))
            .fold(
                Grade::default(),
                |mut grade, (_, order @ Order(kind, _, tile))| {
                    let end = self.execution(order, game, evidence);
                    let start = self.execution(order, &self.root, &contract.evidence);
                    grade.held += usize::from(kind == DEFEND && start.completed && end.completed);
                    grade.completed += usize::from(end.fulfilled);
                    grade.progress +=
                        i32::from(end.completed) * 2 + i32::from(end.attempted || end.completed);
                    if kind == ATTACK && owns(game, self.pov, tile) {
                        grade.progress += 1;
                    }
                    grade
                },
            )
    }

    pub(super) fn contract_labels(&self) -> Result<Value, String> {
        let contract = self
            .contract
            .as_ref()
            .ok_or("contract labels need a certified panel")?;
        let view = observation(&self.root, self.pov);
        let legal = legal_at_ply(&self.root, &view, self.prefix_len);
        let assigned = self.contract_orders(Some(contract));
        let mut ranks = Vec::new();
        for (i, mv) in legal.iter().enumerate() {
            let mut next = self.root.clone();
            Self::advance(&mut next, mv.as_ref())?;
            let mut evidence = contract.evidence.clone();
            evidence.record(mv.as_ref(), &next, self.pov);
            ranks.push((self.contract_grade(&next, &evidence), i, next, evidence));
        }
        ranks.sort_by_key(|(score, i, _, _)| (std::cmp::Reverse(*score), *i));
        let mut judged = Vec::new();
        if !assigned.is_empty() {
            for (rank, (_, i, next, evidence)) in ranks.into_iter().enumerate() {
                let mv = legal[i].as_ref();
                if rank >= SEARCH_WIDTH
                    && i != self.actual
                    && mv.move_type() != MoveType::EndTurn
                    && !self.must_compare(mv)
                {
                    continue;
                }
                let (next, evidence) =
                    if mv.move_type() == MoveType::EndTurn || is_game_over(&next.state) {
                        (next, evidence)
                    } else {
                        self.contract_finish(next, evidence, 1, &assigned)?
                    };
                judged.push((i, self.contract_grade(&next, &evidence)));
            }
        }
        let best = judged.iter().map(|&(_, grade)| grade).max();
        let positive: Vec<_> = judged
            .iter()
            .filter_map(|&(i, grade)| (Some(grade) == best).then_some(i))
            .collect();
        let negative: Vec<_> = judged
            .iter()
            .filter_map(|&(i, grade)| (Some(grade) < best).then_some(i))
            .collect();
        let initial = self.contract_grade(&self.root, &contract.evidence);
        let factual = self
            .factual_contract
            .or_else(|| {
                judged
                    .iter()
                    .find_map(|&(i, grade)| (i == self.actual).then_some(grade))
            })
            .unwrap_or(initial);
        Ok(
            json!({"id":self.id,"turn_id":self.turn_id,"seed":self.seed,"position":self.position,
            "prefix_len":self.prefix_len,"packed":self.packed,"orders":self.orders,
            "active":self.active(&self.root),"tech_codes":technology_codes(&self.orders,&view,&legal),
            "legal":legal.iter().map(|mv| move_code(mv.as_ref(),11)).collect::<Vec<_>>(),
            "initial":initial,"factual":factual,
            "results":judged,"positive":positive,"negative":negative,"work":judged.len(),"actual":self.actual,
            "review_control":null,"review_result":null}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::coords::Coords;
    use polyfish::functions::get_adjacent_indices;
    use polyfish::types::UnitType;

    #[test]
    fn legal_nonlethal_city_attack_fulfills_the_order_before_a_siege() {
        let mut game = crate::seeding::seed_game(
            SeedEntry {
                seed: 96572500,
                tribes: None,
            },
            30,
        );
        let pov = game.current_player_id();
        let target = game.state.tribes[&(3 - pov)].cities[0].idx;
        let source = get_adjacent_indices(&game.state, target, 1)
            .into_iter()
            .find(|idx| *idx != target && game.state.tiles.contains_key(idx))
            .unwrap();
        let own = game.state.tribes.get_mut(&pov).unwrap();
        let unit = &mut own.units[0];
        unit.unit_type = UnitType::Warrior;
        unit.health = 10.0;
        unit.coords = Coords::from_index(source, 11);
        unit.prev_coords = unit.coords.clone();
        for tile in game.state.tiles.values_mut() {
            tile._unit_owner_id = None;
            tile.explorers.insert(pov);
        }
        game.post_load();
        let order = Order(ATTACK, source as usize, target as usize);
        let mut trial = Trial {
            id: "attack".into(),
            turn_id: "attack".into(),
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
        let view = observation(&game, pov);
        let legal = legal_in_view(&game, &view);
        let attack_index = legal
            .iter()
            .position(|action| {
                action.move_type() == MoveType::Attack
                    && action.source_idx() == Ok(source as usize)
                    && action.target_idx() == Ok(target as usize)
            })
            .expect("fixture has a legal attack on the occupied city");
        let attack = legal[attack_index].as_ref();
        let mut evidence = Evidence::default();
        assert!(!trial.execution(order, &game, &evidence).fulfilled);
        Trial::advance(&mut game, attack).unwrap();
        evidence.record(attack, &game, pov);
        let after = trial.execution(order, &game, &evidence);
        assert!(after.attempted && after.fulfilled);
        assert!(!after.completed);
        let proof = trial.certify_contract(true).unwrap();
        assert!(proof.eligible(0));
        assert!(!proof.witness.as_ref().unwrap().is_empty());
        trial.contract = Some(proof);
        trial.actual = legal
            .iter()
            .position(|mv| mv.move_type() == MoveType::EndTurn)
            .unwrap();
        let labels = trial.preservation_labels(&view, &legal).unwrap();
        assert_eq!(labels.len(), 1);
        assert!(
            labels[0]["positive"]
                .as_array()
                .unwrap()
                .contains(&json!(attack_index))
        );
        assert_eq!(labels[0]["negative"], json!([trial.actual]));
        trial.contract.as_mut().unwrap().evidence = evidence;
        assert!(trial.preservation_labels(&view, &legal).unwrap().is_empty());
    }
}
