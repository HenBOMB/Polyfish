use super::*;

impl MetalPilot {
    pub(super) fn pack(
        &self,
        plans: Vec<PlanInput>,
        actors: Vec<ActorInput>,
    ) -> Result<Packed, String> {
        if plans.is_empty() && actors.is_empty() {
            return Err("empty Metal pilot dispatch".into());
        }
        if self.structured {
            return self.pack_structured(plans, actors);
        }
        let actor_states = if actors.is_empty() {
            0
        } else {
            actors.len().next_power_of_two()
        };
        let plan_states = if plans.is_empty() {
            0
        } else {
            plans.len().next_power_of_two()
        };
        let mut actor_board_owner = Vec::with_capacity(actors.len());
        let mut first_by_group = HashMap::<u64, usize>::new();
        let mut unique_actors: Vec<usize> = Vec::new();
        for (index, input) in actors.iter().enumerate() {
            let board = input
                .shared_board
                .and_then(|key| first_by_group.get(&key).copied());
            let board = match board {
                Some(board) if actors[unique_actors[board]].obs == input.obs => board,
                _ => {
                    let board = unique_actors.len();
                    unique_actors.push(index);
                    if let Some(key) = input.shared_board {
                        first_by_group.insert(key, board);
                    }
                    board
                }
            };
            actor_board_owner.push(board);
        }
        let plan_offset = if self.compact_states {
            unique_actors.len()
        } else {
            actor_states
        };
        let goal_count: usize = plans.iter().map(|p| p.goals.len()).sum();
        let move_count: usize = actors.iter().map(|a| a.legal.len()).sum();
        let spatial_reuse =
            self.dedup_spatial || (self.fork_spatial && unique_actors.len() < actors.len());
        let shared_boards = unique_actors.len() < actors.len();
        let mut spatial_keys = Vec::new();
        let mut spatial_inverse = Vec::new();
        if spatial_reuse {
            let mut seen = HashMap::new();
            for (owner, input) in actors.iter().enumerate() {
                for code in &input.legal {
                    let key = (actor_board_owner[owner], code[1].min(121), code[2].min(121));
                    let row = *seen.entry(key).or_insert_with(|| {
                        let row = spatial_keys.len() as i32;
                        spatial_keys.push(key);
                        row
                    });
                    spatial_inverse.push(row);
                }
            }
        }
        let spatial_count = spatial_keys.len();
        if (!plans.is_empty() && goal_count == 0) || (!actors.is_empty() && move_count == 0) {
            return Err("Metal pilot request has no candidates".into());
        }
        let shape = Shape {
            graph_nodes: 0,
            sequence_width: 0,
            sequence_paths: 0,
            sequence_depth: 0,
            sampled_roots: false,
            states: (plan_offset
                + if self.compact_states {
                    plans.len()
                } else {
                    plan_states
                })
            .next_power_of_two(),
            goals: if goal_count == 0 {
                0
            } else {
                goal_count.next_power_of_two()
            },
            actor_states,
            moves: if move_count == 0 {
                0
            } else if let Some(bucket) = self.move_bucket.filter(|bucket| move_count > *bucket) {
                move_count.div_ceil(bucket) * bucket
            } else {
                move_count.next_power_of_two()
            },
            spatial_moves: if spatial_count == 0 {
                0
            } else if let Some(bucket) = self.move_bucket.filter(|bucket| spatial_count > *bucket) {
                spatial_count.div_ceil(bucket) * bucket
            } else {
                spatial_count.next_power_of_two()
            },
            shared_boards,
        };
        let mut observation = if self.gpu_resident_embeddings {
            Vec::new()
        } else {
            vec![0.0; shape.states * self.obs_dim]
        };
        let mut goal_offsets = vec![0];
        let mut move_offsets = vec![0];
        for (index, input) in unique_actors
            .iter()
            .map(|&index| &actors[index])
            .enumerate()
        {
            if input.obs.len() != self.obs_dim
                || input.target.len() != LATENT
                || input.legal.is_empty()
            {
                return Err("invalid Metal actor input".into());
            }
            if !self.gpu_resident_embeddings {
                observation[index * self.obs_dim..(index + 1) * self.obs_dim]
                    .copy_from_slice(&input.obs);
            }
        }
        for (index, input) in plans.iter().enumerate() {
            if input.obs.len() != self.obs_dim || input.goals.is_empty() {
                return Err("invalid Metal planner input".into());
            }
            if !self.gpu_resident_embeddings {
                let offset = (plan_offset + index) * self.obs_dim;
                observation[offset..offset + self.obs_dim].copy_from_slice(&input.obs);
            }
        }
        let mut feeds = vec![Feed::F32(observation)];
        if self.feed_embeddings {
            let supplied = self.test_embeddings.borrow().clone();
            let (h, z) = supplied.unwrap_or_else(|| {
                (
                    vec![0.0; shape.states * 32 * BOARD],
                    vec![0.0; shape.states * LATENT],
                )
            });
            assert_eq!(h.len(), shape.states * 32 * BOARD);
            assert_eq!(z.len(), shape.states * LATENT);
            feeds.extend([
                Feed::F32(if self.gpu_resident_embeddings {
                    Vec::new()
                } else {
                    h
                }),
                Feed::F32(if self.gpu_resident_embeddings {
                    Vec::new()
                } else {
                    z
                }),
            ]);
        }
        if shape.plan() {
            let mut codes = vec![2; shape.goals * 2];
            let mut reserve = vec![0.0; shape.goals];
            let mut owners = vec![plan_offset as i32; shape.goals];
            for (owner, input) in plans.iter().enumerate() {
                for (index, goal) in input.goals.iter().enumerate() {
                    let row = *goal_offsets.last().unwrap() + index;
                    codes[row * 2] = i32::from(goal.kind).clamp(0, 2);
                    codes[row * 2 + 1] = if goal.tile < 0 {
                        121
                    } else {
                        goal.tile.min(121)
                    };
                    reserve[row] = (goal.reserve as f32 / 30.0).clamp(0.0, 2.0);
                    owners[row] = (plan_offset + owner) as i32;
                }
                goal_offsets.push(goal_offsets.last().unwrap() + input.goals.len());
            }
            for row in goal_count..shape.goals {
                codes[row * 2 + 1] = 121;
            }
            feeds.extend([Feed::I32(codes), Feed::F32(reserve), Feed::I32(owners)]);
        }
        if shape.actor() {
            let mut board_owners = vec![0; actor_states];
            let mut codes = vec![0; actor_states * 2];
            let mut reserve = vec![0.0; actor_states];
            let mut targets = vec![0.0; actor_states * LATENT];
            let mut moves = vec![0; shape.moves * 4];
            let mut owners = vec![0; shape.moves];
            let mut geometry = vec![0.0; shape.moves * 4];
            for (owner, input) in actors.iter().enumerate() {
                board_owners[owner] = actor_board_owner[owner] as i32;
                codes[owner * 2] = i32::from(input.goal.kind).clamp(0, 2);
                let tile = if input.goal.tile < 0 {
                    121
                } else {
                    input.goal.tile.min(121)
                };
                codes[owner * 2 + 1] = tile;
                reserve[owner] = (input.goal.reserve as f32 / 30.0).clamp(0.0, 2.0);
                targets[owner * LATENT..(owner + 1) * LATENT].copy_from_slice(&input.target);
                for (index, code) in input.legal.iter().enumerate() {
                    let row = *move_offsets.last().unwrap() + index;
                    moves[row * 4] = code[0].min(11) as i32;
                    moves[row * 4 + 1] = code[1].min(121) as i32;
                    moves[row * 4 + 2] = code[2].min(121) as i32;
                    moves[row * 4 + 3] = code[3].min(192) as i32;
                    owners[row] = owner as i32;
                    let src = moves[row * 4 + 1];
                    let dst = moves[row * 4 + 2];
                    let valid = tile < BOARD as i32 && src < BOARD as i32 && dst < BOARD as i32;
                    if valid {
                        let distance =
                            |a: i32| (a % 11 - tile % 11).abs() + (a / 11 - tile / 11).abs();
                        geometry[row * 4] = (distance(src) - distance(dst)) as f32 / 10.0;
                        geometry[row * 4 + 1] = (dst == tile) as i32 as f32;
                        geometry[row * 4 + 2] = (src == tile) as i32 as f32;
                    }
                    geometry[row * 4 + 3] = (moves[row * 4] == 10) as i32 as f32;
                }
                move_offsets.push(move_offsets.last().unwrap() + input.legal.len());
            }
            for row in move_count..shape.moves {
                moves[row * 4] = 10;
                moves[row * 4 + 1] = 121;
                moves[row * 4 + 2] = 121;
                geometry[row * 4 + 3] = 1.0;
            }
            if shared_boards {
                feeds.push(Feed::I32(board_owners));
            }
            feeds.extend([
                Feed::I32(codes),
                Feed::F32(reserve),
                Feed::F32(targets),
                Feed::I32(moves),
                Feed::I32(owners),
                Feed::F32(geometry),
            ]);
            if spatial_reuse {
                let mut spatial_codes = vec![0; shape.spatial_moves * 4];
                let mut spatial_owners = vec![0; shape.spatial_moves];
                for (row, &(owner, source, target)) in spatial_keys.iter().enumerate() {
                    spatial_codes[row * 4 + 1] = source as i32;
                    spatial_codes[row * 4 + 2] = target as i32;
                    spatial_owners[row] = owner as i32;
                }
                spatial_inverse.resize(shape.moves, 0);
                feeds.extend([
                    Feed::I32(spatial_codes),
                    Feed::I32(spatial_owners),
                    Feed::I32(spatial_inverse),
                ]);
            }
        }
        Ok(Packed {
            shape,
            real_boards: unique_actors.len() + plans.len(),
            real_spatial_moves: spatial_count,
            feeds,
            plans,
            goal_offsets,
            move_offsets,
        })
    }

    fn new_set(&self, shape: Shape) -> Result<BufferSet, String> {
        let input = self
            .input_shapes(shape)
            .into_iter()
            .map(|(dims, _)| dims.iter().product::<usize>() * 4);
        let output = self
            .output_shapes(shape)
            .into_iter()
            .map(|dims| dims.iter().product::<usize>() * 4);
        let allocate = |bytes| {
            self.device
                .new_buffer(bytes, 0)
                .ok_or_else(|| format!("Metal pilot buffer allocation failed: {bytes} bytes"))
        };
        Ok(BufferSet {
            inputs: input
                .enumerate()
                .map(|(index, bytes)| {
                    let buffer = allocate(bytes)?;
                    if self.gpu_resident_embeddings && (index == 1 || index == 2) {
                        if buffer.write_bytes(&vec![0u8; bytes]) != bytes {
                            return Err("Metal pilot short embedding initialization".into());
                        }
                    }
                    Ok(buffer)
                })
                .collect::<Result<_, String>>()?,
            outputs: output.map(allocate).collect::<Result<_, _>>()?,
        })
    }

    pub(crate) fn submit(
        &self,
        plans: Vec<PlanInput>,
        actors: Vec<ActorInput>,
    ) -> Result<Pending, String> {
        let started = Instant::now();
        let packed = self.pack(plans, actors)?;
        self.submit_packed(packed, started)
    }

    pub(super) fn submit_packed(
        &self,
        packed: Packed,
        started: Instant,
    ) -> Result<Pending, String> {
        let shape = packed.shape;
        let set = self
            .pool
            .borrow_mut()
            .entry(shape)
            .or_default()
            .pop()
            .map(Ok)
            .unwrap_or_else(|| self.new_set(shape))?;
        let input_specs = self.input_shapes(shape);
        let output_specs = self.output_shapes(shape);
        for (index, (feed, buffer)) in packed.feeds.iter().zip(set.inputs.iter()).enumerate() {
            if self.gpu_resident_embeddings && index <= 2 {
                continue;
            }
            let bytes: &[u8] = match feed {
                Feed::F32(values) => unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                },
                Feed::I32(values) => unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                },
            };
            if buffer.write_bytes(bytes) != bytes.len() {
                return Err("Metal pilot short input buffer write".into());
            }
        }
        let inputs: Vec<TensorData> = set
            .inputs
            .iter()
            .zip(input_specs.iter())
            .map(|(buffer, (dims, dtype))| {
                TensorData::from_buffer(buffer, dims, *dtype)
                    .ok_or("Metal pilot input TensorData failed".to_string())
            })
            .collect::<Result<_, _>>()?;
        let outputs: Vec<TensorData> = set
            .outputs
            .iter()
            .zip(output_specs.iter())
            .enumerate()
            .map(|(index, (buffer, dims))| {
                let dtype = if shape.sequence_width > 0 {
                    sequence::output_dtype(index, self.sequence_models.as_ref())
                } else {
                    data_type::FLOAT32
                };
                TensorData::from_buffer(buffer, dims, dtype)
                    .ok_or("Metal pilot output TensorData failed".to_string())
            })
            .collect::<Result<_, _>>()?;
        let prep_ns = started.elapsed().as_nanos() as u64;
        self.prep_ns.set(self.prep_ns.get() + prep_ns);
        {
            let mut profiles = self.shape_profiles.borrow_mut();
            let profile = profiles.entry(shape).or_default();
            profile.dispatches += 1;
            profile.real_states += packed.real_boards as u64;
            profile.padded_states += shape.states as u64;
            profile.real_actor_states += (packed.move_offsets.len() - 1) as u64;
            profile.padded_actor_states += shape.actor_states as u64;
            profile.real_goals += *packed.goal_offsets.last().unwrap() as u64;
            profile.padded_goals += shape.goals as u64;
            profile.real_moves += *packed.move_offsets.last().unwrap() as u64;
            profile.padded_moves += shape.moves as u64;
            profile.real_spatial_moves += packed.real_spatial_moves as u64;
            profile.padded_spatial_moves += shape.spatial_moves as u64;
            profile.prep_ns += prep_ns;
        }
        let started = Instant::now();
        let mut cache = self.executable.borrow_mut();
        let executable = cache.entry(shape).or_insert_with(|| self.build(shape));
        let input_refs: Vec<&TensorData> = inputs.iter().collect();
        let output_refs: Vec<&TensorData> = outputs.iter().collect();
        let dispatch = self.dispatches.get();
        self.dispatches.set(dispatch + 1);
        let completion = match &self.gpu_marker {
            Some(marker) if dispatch.is_multiple_of(self.gpu_timing_stride) => Completion::Timed(
                GpuTimeline::submit(&self.queue, executable, &input_refs, &output_refs, marker)?,
            ),
            _ => {
                executable
                    .run_async_with_descriptor(
                        &self.queue,
                        &input_refs,
                        Some(&output_refs),
                        Some(&self.async_desc),
                    )
                    .map_err(|e| format!("Metal pilot submit: {e:?}"))?;
                let barrier = self
                    .queue
                    .new_command_buffer()
                    .ok_or("Metal pilot barrier unavailable")?;
                barrier.commit();
                Completion::Barrier(barrier)
            }
        };
        let submit_ns = started.elapsed().as_nanos() as u64;
        self.submit_ns.set(self.submit_ns.get() + submit_ns);
        self.shape_profiles
            .borrow_mut()
            .get_mut(&shape)
            .unwrap()
            .submit_ns += submit_ns;
        Ok(Pending {
            packed,
            set: Some(set),
            inputs,
            outputs,
            completion,
            pool: Rc::clone(&self.pool),
            wait_ns: Rc::clone(&self.wait_ns),
            readback_ns: Rc::clone(&self.readback_ns),
            shape_profiles: Rc::clone(&self.shape_profiles),
            encoder_only: self.encoder_only,
        })
    }
}

impl Pending {
    pub(super) fn wait(&self) {
        let started = Instant::now();
        match &self.completion {
            Completion::Barrier(barrier) => barrier.wait_until_completed(),
            Completion::Timed(timeline) => timeline.wait(),
        }
        let wait_ns = started.elapsed().as_nanos() as u64;
        self.wait_ns.set(self.wait_ns.get() + wait_ns);
        let mut profiles = self.shape_profiles.borrow_mut();
        let profile = profiles.get_mut(&self.packed.shape).unwrap();
        profile.wait_ns += wait_ns;
        if let Completion::Timed(timeline) = &self.completion {
            profile.gpu_timing.record(timeline);
        }
    }

    fn read_arrays(&self) -> Result<Vec<Vec<f32>>, String> {
        self.outputs
            .iter()
            .map(|tensor| {
                tensor
                    .read_f32()
                    .map_err(|e| format!("Metal pilot readback: {e:?}"))
            })
            .collect()
    }

    pub(super) fn release(&mut self, started: Instant) {
        let readback_ns = started.elapsed().as_nanos() as u64;
        self.readback_ns.set(self.readback_ns.get() + readback_ns);
        self.shape_profiles
            .borrow_mut()
            .get_mut(&self.packed.shape)
            .unwrap()
            .readback_ns += readback_ns;
        self.inputs.clear();
        self.outputs.clear();
        self.pool
            .borrow_mut()
            .entry(self.packed.shape)
            .or_default()
            .push(self.set.take().expect("Metal pilot pool set"));
    }

    pub(crate) fn finish_scores(mut self) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        self.wait();
        let started = Instant::now();
        let arrays = self.read_arrays()?;
        let variants = |array: &[f32], offsets: &[usize], width| {
            offsets
                .windows(2)
                .map(|r| array[r[0] * width..r[1] * width].to_vec())
                .collect()
        };
        let plans = if self.packed.shape.plan() {
            variants(&arrays[0], &self.packed.goal_offsets, LATENT + 3)
        } else {
            Vec::new()
        };
        let actors = if self.packed.shape.actor() {
            variants(arrays.last().unwrap(), &self.packed.move_offsets, 1)
        } else {
            Vec::new()
        };
        self.release(started);
        Ok((plans, actors))
    }

    pub(crate) fn finish(mut self) -> Result<(Vec<Value>, Vec<usize>), String> {
        self.wait();
        if self.encoder_only {
            self.inputs.clear();
            self.outputs.clear();
            self.pool
                .borrow_mut()
                .entry(self.packed.shape)
                .or_default()
                .push(self.set.take().expect("Metal pilot encoder pool set"));
            return Ok((Vec::new(), Vec::new()));
        }
        let started = Instant::now();
        let arrays = self.read_arrays()?;
        let mut cursor = 0;
        let mut plan_results = Vec::new();
        if self.packed.shape.plan() {
            let prior = &arrays[cursor];
            let direct = &arrays[cursor + 1];
            let values = &arrays[cursor + 2];
            let targets = &arrays[cursor + 3];
            let outcomes = &arrays[cursor + 4];
            cursor += 5;
            for (request_index, request) in self.packed.plans.iter().enumerate() {
                let start = self.packed.goal_offsets[request_index];
                let end = start + request.goals.len();
                let proposal = &prior[start..end];
                let direct = &direct[start..end];
                let goal_values = &values[start..end];
                if proposal.iter().chain(goal_values).any(|x| !x.is_finite()) {
                    return Err("nonfinite Metal plan scores".into());
                }
                let chosen = crate::choice::value_choice(goal_values, proposal)
                    .ok_or("Metal pilot empty goal catalog")?;
                let goal_targets: Vec<_> = targets[start * LATENT..end * LATENT]
                    .chunks_exact(LATENT)
                    .collect();
                let goal_outcomes: Vec<_> =
                    outcomes[start * 12..end * 12].chunks_exact(12).collect();
                let indices: Vec<_> = (0..request.goals.len()).collect();
                plan_results.push(json!({"proposal":proposal,"direct":direct,
                    "values":goal_values,"outcomes":goal_outcomes,"goals":request.goals,
                    "goal_values":goal_values,"targets":goal_targets,
                    "candidate_indices":indices,"chosen":chosen}));
            }
        }
        let mut choices = Vec::new();
        if self.packed.shape.actor() {
            let scores = &arrays[cursor];
            for range in self.packed.move_offsets.windows(2) {
                let start = range[0];
                let end = range[1];
                let mut best = start;
                for index in start + 1..end {
                    if scores[index].total_cmp(&scores[best]).is_gt() {
                        best = index;
                    }
                }
                choices.push(best - start);
            }
        }
        self.release(started);
        Ok((plan_results, choices))
    }
}
