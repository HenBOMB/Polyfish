use super::*;
use adaptive::{Gates, Ranking};
use catalog::{Code, Input};

#[derive(Default)]
struct Log {
    plans: [usize; 11],
    attempts: [usize; 10],
    accepted: [usize; 10],
    kinds: [usize; 11],
    unlocked: [usize; 11],
    traces: Vec<Value>,
    goal_root: Option<Box<Board>>,
    goal_decisions: Vec<Value>,
    mixed: usize,
    revealed: usize,
    tree: mcts::Metrics,
    adaptive: adaptive::Stats,
}

struct Match {
    b: Board,
    log: Log,
    ready: Option<Input>,
    advanced: bool,
}

impl Match {
    fn active(&self) -> bool {
        !is_game_over(&self.b.game.state)
    }
}

fn select_goals(
    live: &mut [&mut Match],
    pool: &rayon::ThreadPool,
    bridge: &mut Bridge,
) -> Result<(), String> {
    let proposals = pool.install(|| {
        live.par_iter_mut()
            .map(|m| downstream::goal_options(&m.b))
            .collect::<Result<Vec<_>, _>>()
    })?;
    let (rows, plans): (Vec<_>, Vec<_>) = proposals.into_iter().unzip();
    let picks = bridge.decide(&rows)?;
    for (((m, options), row), pick) in live.iter_mut().zip(plans).zip(rows).zip(picks) {
        if m.b.ply != 0 {
            continue;
        }
        let Ranking::Compact(index) = pick else {
            return Err("expected one goal index".into());
        };
        if index > 0 {
            let plan = options.get(index - 1).ok_or("invalid goal index")?;
            let candidates = m.b.portfolio.as_ref().unwrap().candidates.clone();
            m.b.assign(candidates, plan)?;
        }
        let forced = json!(m.b.portfolio.as_ref().unwrap().orders);
        let orders = if options.is_empty() {
            &forced
        } else {
            &row["choices"][index]
        };
        let control = if options.is_empty() {
            &forced
        } else {
            &row["choices"][0]
        };
        m.log.goal_decisions.push(json!({
            "turn":m.b.game.turn(), "pick":index, "options":options.len() + 1,
            "orders":orders, "control":control
        }));
    }
    Ok(())
}

fn next_input(m: &mut Match, cfg: &Config) -> Result<Input, String> {
    if let Some(input) = m.ready.take() {
        return Ok(input);
    }
    if m.b.decision.is_none() {
        m.b.prepare()?;
    }
    catalog::input(&m.b, cfg)
}

fn visible(b: &Board) -> usize {
    let seat = b.seat.unwrap();
    b.game
        .state
        .tiles
        .values()
        .filter(|v| v.explorers.contains(&seat))
        .count()
}

fn execute(
    m: &mut Match,
    plan: &[Code],
    first: usize,
    cfg: &Config,
    gates: Option<&Gates>,
) -> Result<(), String> {
    let Match { b, log, .. } = m;
    let turn = b.game.turn();
    let seat = b.seat.unwrap();
    let root = &b.decision.as_ref().unwrap().legal;
    let mut novel = [false; 10];
    for (j, &code) in plan.iter().enumerate().take(cfg.burst).skip(1) {
        novel[j] = !root.iter().any(|a| move_code(a.as_ref(), 11) == code);
    }
    let known = visible(b);
    log.plans[plan.len()] += 1;
    log.mixed += usize::from(plan.iter().any(|c| c[0] != 10 && c[0] != plan[0][0]));
    let mut count = 0usize;
    for (j, &code) in plan.iter().enumerate().take(cfg.burst) {
        if b.game.current_player_id() != seat || b.game.turn() != turn {
            return Err("crossed own turn".into());
        }
        if j > 0
            && let Some(gates) = gates
            && !log.adaptive.allow(gates[j], cfg.energy_margin)
        {
            break;
        }
        if b.decision.is_none() {
            b.prepare()?;
        }
        let legal = &b.decision.as_ref().unwrap().legal;
        log.attempts[j] += 1;
        let index = if j == 0 {
            if move_code(legal[first].as_ref(), 11) != code {
                return Err("root move mismatch".into());
            }
            first
        } else {
            let mut ids = legal
                .iter()
                .enumerate()
                .filter(|(_, a)| move_code(a.as_ref(), 11) == code);
            let Some((i, _)) = ids.next() else { break };
            if ids.next().is_some() {
                break;
            }
            i
        };
        b.step(index)?;
        log.accepted[j] += 1;
        count += 1;
        log.kinds[code[0]] += 1;
        log.unlocked[code[0]] += usize::from(novel[j]);
        if code[0] == 10 || is_game_over(&b.game.state) {
            break;
        }
        if visible(b) > known {
            log.revealed += 1;
            break;
        }
    }
    if cfg.audit {
        log.traces
            .push(json!({"turn":turn,"plan":plan,"used":count}));
    }
    Ok(())
}

pub(super) fn play(
    boards: Vec<Board>,
    pool: &rayon::ThreadPool,
    cfg: &Config,
    mut bridge: Bridge,
) -> Result<Value, String> {
    let modes =
        usize::from(cfg.panel.is_some()) + usize::from(cfg.rerank) + usize::from(cfg.reference);
    if modes > 1 || (modes > 0 && (cfg.kind != "metal" || cfg.blind)) {
        return Err("diagnostic replay and live scoring must be separate".into());
    }
    let mut history = cfg
        .follow
        .as_deref()
        .map(panel::History::load)
        .transpose()?;
    let mut out = cfg
        .panel
        .as_ref()
        .map(fs::File::create_new)
        .transpose()
        .map_err(|e| e.to_string())?
        .map(std::io::BufWriter::new);
    let mut matches: Vec<_> = boards
        .into_iter()
        .map(|b| Match {
            b,
            log: Log::default(),
            ready: None,
            advanced: false,
        })
        .collect();
    let w = if cfg.kind == "bound" {
        vec![]
    } else {
        native::weights(&cfg.directory)?
    };
    let mut gpu = if matches!(cfg.kind.as_str(), "policy" | "metal") {
        Some(native::Metal::configured(&w, cfg.pruning)?)
    } else {
        None
    };
    if let Some(path) = &cfg.generator {
        gpu.as_mut().ok_or("missing Metal")?.load_generator(path)?;
    }
    let mut teacher = cfg
        .teach
        .as_ref()
        .map(fs::File::create_new)
        .transpose()
        .map_err(|e| e.to_string())?
        .map(std::io::BufWriter::new);
    let start = Instant::now();
    let mut prepare_s = 0.;
    let mut search_s = 0.;
    let mut apply_s = 0.;
    let mut batches = 0;
    let mut roots = 0;
    let mut rows = 0;
    let mut fights = 0;
    let mut changed = 0usize;
    let (mut expanded, mut appended, mut refresh_s) = (0usize, 0usize, 0.);
    let shadow = cfg.envelope
        || cfg.combat_vacancies
        || cfg.refresh > 0
        || cfg.diverse > 0
        || cfg.open_margin;
    let mut original = cfg.clone();
    original.pruning = None;
    original.envelope = false;
    original.transitions = false;
    original.reach = false;
    original.generator = None;
    original.teach = None;
    original.refresh = 0;
    original.diverse = 0;
    original.open_margin = false;
    loop {
        let mut live: Vec<_> = matches.iter_mut().filter(|m| m.active()).collect();
        if live.is_empty() {
            break;
        }
        roots += live.len();
        batches += 1;
        let stamp = Instant::now();
        let metal = gpu.is_some();
        let mut inputs = pool.install(|| {
            live.par_iter_mut()
                .map(|m| {
                    if metal {
                        return next_input(m, cfg);
                    }
                    if m.b.decision.is_none() {
                        m.b.prepare()?;
                    }
                    Ok(Input::default())
                })
                .collect::<Result<Vec<_>, String>>()
        })?;
        prepare_s += stamp.elapsed().as_secs_f64();
        let stamp = Instant::now();
        if cfg.select_goals {
            select_goals(&mut live, pool, &mut bridge)?;
        }
        let plans = if let Some(gpu) = &mut gpu {
            rows += inputs.iter().map(|a| a.rows.len()).sum::<usize>();
            fights += inputs.iter().map(|a| a.fights.len()).sum::<usize>();
            // In a diagnostic panel the original policy drives both arms through identical roots.
            let control = if shadow && out.is_some() && history.is_none() {
                if cfg.envelope {
                    let baseline = pool.install(|| {
                        live.par_iter()
                            .map(|m| catalog::input(&m.b, &original))
                            .collect::<Result<Vec<_>, String>>()
                    })?;
                    Some(gpu.finalists(&baseline, &original)?)
                } else {
                    Some(gpu.finalists(&inputs, &original)?)
                }
            } else {
                None
            };
            if cfg.combat_vacancies {
                for input in &mut inputs {
                    input.allow_combat_vacancies();
                }
            }
            if cfg.refresh > 0 {
                let start = Instant::now();
                let mut cache: Vec<_> = (0..inputs.len()).map(|_| Vec::new()).collect();
                let mut probe = cfg.clone();
                probe.panel = None;
                probe.rerank = true;
                for depth in 1..=cfg.refresh {
                    probe.depth = depth;
                    let prefix = gpu.run_layers(&inputs, &probe, depth - 1)?;
                    pool.install(|| {
                        live.par_iter_mut()
                            .zip(&mut inputs)
                            .zip(&prefix)
                            .zip(&mut cache)
                            .try_for_each(|(((m, input), lines), states)| {
                                refresh::expand(&m.b, input, lines, states, cfg)
                            })
                    })?;
                    if let Some(writer) = teacher.as_mut() {
                        generator::record(writer, &inputs, &gpu.observations, depth)?;
                    }
                }
                expanded += inputs.iter().map(|a| a.branches.expanded).sum::<usize>();
                appended += inputs.iter().map(|a| a.branches.added()).sum::<usize>();
                refresh_s += start.elapsed().as_secs_f64();
            }
            // Panels replay all layers once with tracing enabled.
            let results = if cfg.refresh == 0 || out.is_some() {
                gpu.finalists(&inputs, cfg)?
            } else {
                gpu.run_layers(&inputs, cfg, cfg.refresh)?
            };
            let mut picks: Vec<_> = results.iter().map(|_| Ranking::Compact(0)).collect();
            if cfg.reference {
                picks = pool.install(|| {
                    live.par_iter_mut()
                        .zip(&inputs)
                        .zip(&results)
                        .map(|((m, input), lines)| panel::reference(&m.b, input, lines, &w, cfg))
                        .map(Ranking::Compact)
                        .collect()
                });
            } else if cfg.rerank && cfg.binary {
                let rows = pool.install(|| {
                    live.par_iter_mut()
                        .zip(&inputs)
                        .zip(&results)
                        .map(|((m, input), lines)| panel::binary_row(&m.b, input, lines, cfg))
                        .collect::<Result<Vec<_>, String>>()
                })?;
                picks = bridge.binary(&rows, || {
                    if !cfg.overlap {
                        return Ok(());
                    }
                    // Only advance boards whose plan is independent of every pending ranking.
                    pool.install(|| {
                        live.par_iter_mut()
                            .zip(&inputs)
                            .zip(&results)
                            .zip(&rows)
                            .try_for_each(|(((m, input), lines), request)| {
                                if !request.is_empty() {
                                    return Ok(());
                                }
                                let line = &lines[0];
                                let plan: Vec<_> =
                                    line.ids.iter().map(|&i| input.code(i)).collect();
                                let gates = cfg
                                    .adaptive
                                    .map(|_| {
                                        adaptive::gates(
                                            input,
                                            lines,
                                            &Ranking::Compact(0),
                                            &plan,
                                            cfg,
                                        )
                                    })
                                    .transpose()?;
                                execute(m, &plan, line.ids[0], cfg, gates.as_ref())?;
                                m.advanced = true;
                                if m.active() {
                                    m.ready = Some(next_input(m, cfg)?);
                                }
                                Ok(())
                            })
                    })
                })?;
            } else if cfg.rerank || out.is_some() {
                let layers = &gpu.layers;
                let rows = pool.install(|| {
                    live.par_iter_mut()
                        .zip(&inputs)
                        .zip(&results)
                        .enumerate()
                        .map(|(i, ((m, input), lines))| {
                            panel::row(
                                &m.b,
                                input,
                                lines,
                                &w,
                                cfg,
                                layers.get(i).map(Vec::as_slice),
                            )
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                if let Some(writer) = out.as_mut() {
                    if let Some(record) = history.as_mut() {
                        for (pick, row) in picks.iter_mut().zip(&rows) {
                            *pick = Ranking::Compact(record.take(row)?);
                        }
                    }
                    let mut rows = rows;
                    if cfg.downstream {
                        pool.install(|| {
                            live.par_iter_mut().zip(&mut rows).zip(&picks).try_for_each(
                                |((m, row), pick)| downstream::label(&m.b, row, pick.index(), &w),
                            )
                        })?;
                    }
                    for row in rows {
                        serde_json::to_writer(&mut *writer, &row).map_err(|e| e.to_string())?;
                        writeln!(writer).map_err(|e| e.to_string())?;
                    }
                } else {
                    picks = bridge.decide(&rows)?;
                }
            }
            changed += picks.iter().filter(|r| r.index() > 0).count();
            control
                .as_ref()
                .unwrap_or(&results)
                .iter()
                .zip(&inputs)
                .zip(picks)
                .zip(&live)
                .map(|(((lines, input), pick), m)| {
                    let line = lines
                        .get(pick.index())
                        .ok_or("spatial choice out of range")?;
                    if line.key != lines[0].key {
                        return Err("spatial scorer changed goal priority".to_string());
                    }
                    let plan: Vec<_> = line.ids.iter().map(|&i| input.code(i)).collect();
                    let gates = if cfg.adaptive.is_some() && !m.advanced {
                        Some(adaptive::gates(input, lines, &pick, &plan, cfg)?)
                    } else {
                        None
                    };
                    Ok((line.ids[0], plan, gates))
                })
                .collect::<Result<Vec<_>, String>>()?
        } else {
            pool.install(|| {
                live.par_iter_mut()
                    .map(|m| {
                        let b = &mut m.b;
                        let view = observation(&b.game, b.game.current_player_id());
                        if cfg.kind == "bound" {
                            if cfg.goal_forks > 0 && b.ply == 0 && m.log.goal_root.is_none() {
                                m.log.goal_root = downstream::goal_root(b);
                            }
                            let i = b.expert(&view)?;
                            return Ok((
                                i,
                                vec![move_code(
                                    b.decision.as_ref().unwrap().legal[i].as_ref(),
                                    11,
                                )],
                                None,
                            ));
                        }
                        let (i, plan) = if cfg.kind == "mcts" {
                            mcts::search(b, view, &w, cfg, &mut m.log.tree)?
                        } else {
                            exact::search(b, view, &w, cfg)?
                        };
                        Ok((i, plan, None))
                    })
                    .collect::<Result<Vec<_>, String>>()
            })?
        };
        search_s += stamp.elapsed().as_secs_f64();
        let stamp = Instant::now();
        pool.install(|| {
            live.par_iter_mut()
                .zip(plans.par_iter())
                .try_for_each(|(m, (i, plan, gates))| {
                    if std::mem::take(&mut m.advanced) {
                        return Ok(());
                    }
                    execute(m, plan, *i, cfg, gates.as_ref())
                })
        })?;
        apply_s += stamp.elapsed().as_secs_f64();
    }
    if let Some(record) = history {
        record.finish()?;
    }
    if let Some(writer) = teacher.as_mut() {
        writer.flush().map_err(|e| e.to_string())?;
    }
    if let Some(writer) = out.as_mut() {
        writer.flush().map_err(|e| e.to_string())?;
    }
    // Complete long continuations together so a single fork cannot stall a live batch.
    let forks = pool.install(|| {
        matches
            .par_iter_mut()
            .map(|m| {
                m.log
                    .goal_root
                    .take()
                    .map(|b| downstream::goal_fork(&b, cfg.goal_forks))
                    .transpose()
            })
            .collect::<Result<Vec<_>, String>>()
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let mut total = Log::default();
    let games = matches
        .into_iter()
        .zip(forks)
        .map(|(m, fork)| {
            let mut summary = m.b.summary_with_details();
            if cfg.select_goals {
                summary["goal_decisions"] = json!(m.log.goal_decisions);
            }
            if let Some(fork) = fork {
                summary["goal_fork"] = fork;
            }
            if cfg.audit {
                summary["traces"] = json!(m.log.traces);
                if cfg.kind == "mcts" {
                    summary["mcts"] = json!(m.log.tree);
                }
            }
            for i in 0..11 {
                total.plans[i] += m.log.plans[i];
                total.kinds[i] += m.log.kinds[i];
                total.unlocked[i] += m.log.unlocked[i];
                if i < 10 {
                    total.attempts[i] += m.log.attempts[i];
                    total.accepted[i] += m.log.accepted[i];
                }
            }
            total.mixed += m.log.mixed;
            total.revealed += m.log.revealed;
            if cfg.adaptive.is_some() {
                total.adaptive.merge(&m.log.adaptive);
            }
            summary
        })
        .collect::<Vec<_>>();
    let mut result = json!({"games":games,"elapsed":elapsed,"performance":{
        "device":gpu.as_ref().map(|g|g.name()),"batches":batches,"reranked":changed,"roots":roots,"rows":rows,"fights":fights,
        "prepare":prepare_s,"search":search_s,"apply":apply_s,"plans":total.plans,
        "actions":total.kinds,"unlocked":total.unlocked,"attempts":total.attempts,"accepted":total.accepted,
        "mixed":total.mixed,"revealed":total.revealed,
        "expanded":expanded,"appended":appended,"refresh_seconds":refresh_s
    }});
    if cfg.reveal_budget > 0 {
        result["performance"]["reveal"] = gpu.as_ref().unwrap().reveal_stats();
    }
    if cfg.adaptive.is_some() {
        result["performance"]["adaptive"] = json!(total.adaptive);
    }
    Ok(result)
}
