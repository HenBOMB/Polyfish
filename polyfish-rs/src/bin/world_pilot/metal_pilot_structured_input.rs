use super::*;

impl MetalPilot {
    fn embedding_row(&self, name: &str, code: usize) -> &[f32] {
        let (shape, weights) = self.weight(name);
        &weights[code * shape[1]..(code + 1) * shape[1]]
    }

    fn goal_row(&self, rows: &mut Vec<f32>, goal: &crate::Goal) -> usize {
        let tile = if goal.tile < 0 {
            BOARD
        } else {
            goal.tile as usize
        };
        rows.extend_from_slice(self.embedding_row("goal_kind.weight", goal.kind as usize));
        rows.extend_from_slice(self.embedding_row("goal_tile.weight", tile));
        rows.push(goal.reserve as f32 / 30.0);
        tile
    }

    pub(in super::super) fn pack_structured(
        &self,
        plans: Vec<PlanInput>,
        actors: Vec<ActorInput>,
    ) -> Result<Packed, String> {
        self.pack_structured_with_sequence(plans, actors, 0, false)
    }

    pub(in super::super) fn pack_structured_with_sequence(
        &self,
        plans: Vec<PlanInput>,
        actors: Vec<ActorInput>,
        sequence_width: usize,
        sampled_roots: bool,
    ) -> Result<Packed, String> {
        let inputs: Vec<Input> = plans
            .iter()
            .map(|p| &p.obs)
            .chain(actors.iter().map(|a| &a.obs))
            .map(|obs| Input::unpack_compact(obs))
            .collect::<Result<_, _>>()?;
        let goal_offsets = offsets(plans.iter().map(|row| row.goals.len()));
        let move_offsets = offsets(actors.iter().map(|row| row.legal.len()));
        let goals = *goal_offsets.last().unwrap();
        let moves = *move_offsets.last().unwrap();
        let mut shape = Shape {
            states: inputs.len().next_power_of_two(),
            graph_nodes: (inputs
                .iter()
                .map(|row| row.nodes.len())
                .max()
                .ok_or("empty Metal graph batch")?)
            .div_ceil(32)
                * 32,
            goals: if goals == 0 {
                0
            } else {
                goals.next_power_of_two().max(32)
            },
            actor_states: if moves > 0 {
                inputs.len().next_power_of_two()
            } else {
                0
            },
            moves: if moves == 0 {
                0
            } else {
                self.move_bucket
                    .filter(|bucket| moves > *bucket)
                    .map_or_else(
                        || moves.next_power_of_two().max(128),
                        |bucket| moves.div_ceil(bucket) * bucket,
                    )
            },
            spatial_moves: 0,
            shared_boards: false,
            sequence_width,
            sequence_paths: 0,
            sequence_depth: 0,
            sampled_roots,
        };
        if sequence_width > 0 {
            shape.sequence_paths = self.sequence_paths;
            shape.sequence_depth = self.sequence_depth;
            let tight = super::sequence::tight_shapes();
            shape.states = shape.states.max(if tight { 4 } else { 8 });
            shape.actor_states = shape.states;
            shape.graph_nodes = if tight && shape.graph_nodes <= 96 {
                96
            } else {
                shape.graph_nodes.next_power_of_two().max(128)
            };
            shape.moves = moves
                .next_power_of_two()
                .max(shape.states * if tight { 16 } else { 32 });
            // Tight buckets reuse warm graphs without stepping up to more board rows.
            let max_states = if tight { shape.states } else { shape.states * 2 };
            let cached = self.executable.borrow();
            if let Some(warm) = cached
                .keys()
                .filter(|candidate| {
                    candidate.sequence_width == sequence_width
                        && candidate.sequence_paths == shape.sequence_paths
                        && candidate.sequence_depth == shape.sequence_depth
                        && candidate.sampled_roots == sampled_roots
                        && (shape.states..=max_states).contains(&candidate.states)
                        && (shape.graph_nodes..=shape.graph_nodes * 2)
                            .contains(&candidate.graph_nodes)
                        && (shape.moves..=shape.moves * 2).contains(&candidate.moves)
                })
                .min_by_key(|candidate| (candidate.states, candidate.moves, candidate.graph_nodes))
            {
                shape = *warm;
            }
        }
        let mut feeds = self.structured_boards(&inputs, shape);
        if shape.plan() {
            let mut goal_features = Vec::with_capacity(shape.goals * 49);
            let mut owners = vec![0; shape.goals];
            let mut tiles = vec![0; shape.goals];
            for (board, plan) in plans.iter().enumerate() {
                for (index, goal) in plan.goals.iter().enumerate() {
                    let pos = goal_offsets[board] + index;
                    let tile = self.goal_row(&mut goal_features, goal);
                    owners[pos] = board as i32;
                    tiles[pos] = (board * TILE_ROWS + tile) as i32;
                }
            }
            goal_features.resize(shape.goals * 49, 0.0);
            feeds.extend([
                Feed::F32(goal_features),
                Feed::I32(owners),
                Feed::I32(tiles),
            ]);
        }
        if shape.actor() {
            let mut goal_features = Vec::with_capacity(shape.actor_states * 49);
            let mut targets = Vec::with_capacity(shape.actor_states * LATENT);
            let mut move_features = Vec::with_capacity(shape.moves * 80);
            let mut actor_owners = vec![0; shape.moves];
            let mut board_owners = vec![0; shape.moves];
            let mut sources = vec![0; shape.moves];
            let mut destinations = vec![0; shape.moves];
            for (actor, input) in actors.iter().enumerate() {
                if input.target.len() != LATENT {
                    return Err("invalid Metal actor target width".into());
                }
                self.goal_row(&mut goal_features, &input.goal);
                targets.extend_from_slice(&input.target);
                let board = plans.len() + actor;
                for (index, code) in input.legal.iter().enumerate() {
                    let pos = move_offsets[actor] + index;
                    for (key, field) in [
                        "move_type.weight",
                        "move_source.weight",
                        "move_dest.weight",
                        "move_option.weight",
                    ]
                    .into_iter()
                    .zip(code)
                    {
                        move_features.extend_from_slice(self.embedding_row(key, *field));
                    }
                    actor_owners[pos] = actor as i32;
                    board_owners[pos] = board as i32;
                    sources[pos] = (board * TILE_ROWS + code[1]) as i32;
                    destinations[pos] = (board * TILE_ROWS + code[2]) as i32;
                }
            }
            goal_features.resize(shape.actor_states * 49, 0.0);
            targets.resize(shape.actor_states * LATENT, 0.0);
            move_features.resize(shape.moves * 80, 0.0);
            feeds.extend([
                Feed::F32(goal_features),
                Feed::F32(targets),
                Feed::F32(move_features),
                Feed::I32(actor_owners),
                Feed::I32(board_owners),
                Feed::I32(sources),
                Feed::I32(destinations),
            ]);
        }
        Ok(Packed {
            shape,
            real_boards: inputs.len(),
            real_spatial_moves: 0,
            feeds,
            plans: Vec::new(),
            goal_offsets,
            move_offsets,
        })
    }

    fn structured_boards(&self, inputs: &[Input], shape: Shape) -> Vec<Feed> {
        let n = shape.states * shape.graph_nodes;
        let mut map = vec![0.; shape.states * TILE_CHANNELS * BOARD];
        let mut summary = vec![0.; shape.states * SUMMARY_WIDTH];
        let mut node_id = vec![0.; n * 24];
        let mut node_attrs = vec![0.; n * 9];
        let mut node_tiles = vec![0; n];
        let mut active = vec![0.; n];
        let mut edges: Vec<i32> = (0..n * 3).map(|i| (i / 3) as i32).collect();
        let mut edge_mask = vec![0.; n * 3];
        let mut incoming_counts = vec![0.0f32; n];
        let mut node_counts = vec![1.0f32; shape.states];
        let mut units = vec![0; shape.states * BOARD];
        let mut has_units = vec![0.; shape.states * BOARD];
        for (board, input) in inputs.iter().enumerate() {
            let map_start = board * TILE_CHANNELS * BOARD;
            let planes = &mut map[map_start..map_start + TILE_CHANNELS * BOARD];
            let mut channel = 0;
            for (plane, (name, width)) in
                CATEGORY_NAMES.into_iter().zip(CATEGORY_WIDTHS).enumerate()
            {
                let key = format!("{name}.weight");
                for (tile, &code) in input.map[plane * BOARD..(plane + 1) * BOARD]
                    .iter()
                    .enumerate()
                {
                    let embedding = self.embedding_row(&key, code as usize);
                    for (i, value) in embedding.iter().enumerate() {
                        planes[(channel + i) * BOARD + tile] = *value;
                    }
                }
                channel += width;
            }
            planes[channel * BOARD..(TILE_CHANNELS - 1) * BOARD]
                .copy_from_slice(&input.map[4 * BOARD..input.map.len() - BOARD]);
            summary[board * SUMMARY_WIDTH..(board + 1) * SUMMARY_WIDTH]
                .copy_from_slice(&input.summary);
            let base = board * shape.graph_nodes;
            let enabled = |node: usize| {
                let kind = input.nodes[node][0] as usize;
                kind != 0 && kind != 4
            };
            let mut count = 0;
            for (i, row) in input.nodes.iter().enumerate() {
                let src = base + i;
                let kind = row[0] as usize;
                if enabled(i) {
                    count += 1;
                    active[src] = 1.0;
                    let id = &mut node_id[src * 24..(src + 1) * 24];
                    id[..8].copy_from_slice(self.embedding_row("kind.weight", kind));
                    if kind == 3 {
                        id[8..].copy_from_slice(self.embedding_row("tech.weight", row[3] as usize));
                    } else if kind == 5 {
                        id[8..16].copy_from_slice(
                            self.embedding_row("unit_category.weight", row[3] as usize),
                        );
                    }
                    let attrs = &mut node_attrs[src * 9..(src + 1) * 9];
                    attrs[..8].copy_from_slice(&row[4..12]);
                    attrs[8] = row[1];
                    let tile = if matches!(kind, 2 | 5) {
                        row[2] as usize
                    } else {
                        BOARD
                    };
                    node_tiles[src] = (board * TILE_ROWS + tile) as i32;
                }
                for (slot, &link) in input.edges[i].iter().enumerate() {
                    let edge = src * 3 + slot;
                    edges[edge] = src as i32;
                    if enabled(i)
                        && link >= 0
                        && (link as usize) < input.nodes.len()
                        && enabled(link as usize)
                    {
                        let dst = base + link as usize;
                        edges[edge] = dst as i32;
                        edge_mask[edge] = 1.0;
                        incoming_counts[dst] += 1.0;
                    }
                }
            }
            node_counts[board] = count.max(1) as f32;
            for (tile, &index) in input.unit_indices.as_ref().unwrap().iter().enumerate() {
                if index >= 0 {
                    units[board * BOARD + tile] = (base + index as usize) as i32;
                    has_units[board * BOARD + tile] = 1.0;
                }
            }
        }
        for value in &mut incoming_counts {
            *value = value.max(1.0);
        }
        vec![
            Feed::F32(map),
            Feed::F32(summary),
            Feed::F32(node_id),
            Feed::F32(node_attrs),
            Feed::I32(node_tiles),
            Feed::F32(active),
            Feed::I32(edges),
            Feed::F32(edge_mask),
            Feed::F32(incoming_counts),
            Feed::F32(node_counts),
            Feed::I32(units),
            Feed::F32(has_units),
        ]
    }
}

fn offsets(counts: impl Iterator<Item = usize>) -> Vec<usize> {
    std::iter::once(0)
        .chain(counts.scan(0, |total, count| {
            *total += count;
            Some(*total)
        }))
        .collect()
}
