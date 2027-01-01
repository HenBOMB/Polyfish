use super::*;

impl MetalPilot {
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
            inputs: input.map(allocate).collect::<Result<_, _>>()?,
            outputs: output.map(allocate).collect::<Result<_, _>>()?,
        })
    }

    pub(crate) fn submit(
        &self,
        plans: Vec<PlanInput>,
        actors: Vec<ActorInput>,
    ) -> Result<Pending, String> {
        let started = Instant::now();
        if plans.is_empty() && actors.is_empty() {
            return Err("empty Metal batch".into());
        }
        if plans.iter().any(|plan| plan.goals.is_empty())
            || actors.iter().any(|actor| actor.legal.is_empty())
        {
            return Err("empty Metal pilot catalog".into());
        }
        let packed = self.pack_structured(plans, actors)?;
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
        for (feed, buffer) in packed.feeds.iter().zip(set.inputs.iter()) {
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
            .map(|(buffer, dims)| {
                TensorData::from_buffer(buffer, dims, data_type::FLOAT32)
                    .ok_or("Metal pilot output TensorData failed".to_string())
            })
            .collect::<Result<_, _>>()?;
        let prep_ns = started.elapsed().as_nanos() as u64;
        self.prep_ns.set(self.prep_ns.get() + prep_ns);
        let started = Instant::now();
        let mut cache = self.executable.borrow_mut();
        let executable = cache.entry(shape).or_insert_with(|| self.build(shape));
        let input_refs: Vec<&TensorData> = inputs.iter().collect();
        let output_refs: Vec<&TensorData> = outputs.iter().collect();
        executable
            .run_async_with_descriptor(
                &self.queue,
                &input_refs,
                Some(&output_refs),
                Some(&self.async_desc),
            )
            .map_err(|e| format!("Metal pilot submit: {e:?}"))?;
        let completion = self
            .queue
            .new_command_buffer()
            .ok_or("Metal pilot barrier unavailable")?;
        completion.commit();
        let submit_ns = started.elapsed().as_nanos() as u64;
        self.submit_ns.set(self.submit_ns.get() + submit_ns);
        Ok(Pending {
            packed,
            set: Some(set),
            inputs,
            outputs,
            completion,
            pool: Rc::clone(&self.pool),
            wait_ns: Rc::clone(&self.wait_ns),
            readback_ns: Rc::clone(&self.readback_ns),
        })
    }
}

impl Pending {
    pub(super) fn wait(&self) {
        let started = Instant::now();
        self.completion.wait_until_completed();
        let wait_ns = started.elapsed().as_nanos() as u64;
        self.wait_ns.set(self.wait_ns.get() + wait_ns);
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
}
