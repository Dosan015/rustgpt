// A3.2 draft (2026-12-10, not compiled): the `Ops` methods for kernels/moe.cu, to be pasted into
// src/ops.rs on the GPU machine, with a `MoeRouting` struct (chosen, weights, sorted, pos: DeviceBuffer<u32>/<f32>,
// counts_dev/offsets_dev: DeviceBuffer<i32>, host counts, routed flag) and the 8 kernels added to `Compiled`
// (moe.cu is compiled after ops.cu in the ops module). Then GpuModel: see SPEC §5e A3.2.

    // ------------------------------------------------------------------ mixture of experts

    /// Buffers for routing `n` tokens to `top_k` of `experts` experts ([`Ops::moe_route`]).
    ///
    /// # Errors
    /// `Error::Config` for zero sizes or `top_k > experts`; `Error::Driver` if an allocation fails.
    pub fn moe_routing(&self, n: usize, experts: usize, top_k: usize) -> Result<MoeRouting> {
        if n == 0 || experts == 0 || top_k == 0 || top_k > experts {
            return Err(Error::Config(format!("MoE routing: {n} tokens, {top_k} of {experts} experts")));
        }
        let nk = n * top_k;
        if nk > i32::MAX as usize || n * experts > i32::MAX as usize {
            return Err(Error::Config(format!("MoE routing: {n} tokens are too many")));
        }
        let dev = &self.device;
        Ok(MoeRouting {
            n,
            experts,
            top_k,
            chosen: dev.alloc(nk)?,
            weights: dev.alloc(nk)?,
            sorted: dev.alloc(nk)?,
            pos: dev.alloc(nk)?,
            counts_dev: dev.alloc(experts)?,
            offsets_dev: dev.alloc(experts)?,
            counts: vec![0; experts],
            routed: false,
        })
    }

    /// Routes the tokens: `probs` (the router logits `[n, experts]`) becomes their softmax in
    /// place; each token's `top_k` largest probabilities (ties: the lower expert) give its
    /// experts and weights `p / Σ p`; the slots are counted per expert (copied to the host,
    /// so this waits for the device) and sorted by (expert, token).
    ///
    /// # Errors
    /// `Error::Config` if `probs` is not `[n, experts]` of `routing` or on another device;
    /// `Error::Driver` if a launch or copy fails.
    pub fn moe_route(&self, probs: &mut DeviceBuffer<f32>, routing: &mut MoeRouting) -> Result<()> {
        let MoeRouting { n, experts, top_k, .. } = *routing;
        same_len("moe_route", n * experts, probs.len())?;
        self.on_device(&[&*probs])?;
        let i = |v: usize| KernelArg::I32(v as i32);
        routing.routed = false;
        let per_token = LaunchConfig { grid: [u32_of("token blocks", n.div_ceil(THREADS as usize))?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        self.k.moe_route.launch(per_token, &[probs.arg(), i(n), i(experts), i(top_k), routing.chosen.arg(), routing.weights.arg()])?;
        let per_expert = LaunchConfig { grid: [u32_of("experts", experts)?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        self.k.moe_count.launch(per_expert, &[routing.chosen.arg(), i(n * top_k), routing.counts_dev.arg()])?;
        let counts = routing.counts_dev.download()?;
        let mut offsets = Vec::with_capacity(experts);
        let mut at = 0i32;
        for &c in &counts {
            offsets.push(at);
            at += c;
        }
        if at as usize != n * top_k || counts.iter().any(|&c| c < 0) {
            return Err(Error::Config(format!("MoE routing counted {at} slots for {}", n * top_k)));
        }
        routing.offsets_dev.copy_from_host(&offsets)?;
        routing.counts = counts.iter().map(|&c| c as usize).collect();
        self.k.moe_order.launch(per_expert, &[routing.chosen.arg(), i(n * top_k), routing.offsets_dev.arg(), routing.sorted.arg(), routing.pos.arg()])?;
        routing.routed = true;
        Ok(())
    }

    fn check_routed(&self, what: &str, routing: &MoeRouting) -> Result<()> {
        if !routing.routed {
            return Err(Error::Config(format!("{what}: the routing has not been computed (Ops::moe_route)")));
        }
        if !routing.chosen.is_on(&self.device) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        Ok(())
    }

    /// `xg[p] = x[token of slot p]`: the experts' input rows `[n·top_k, d]`, grouped by expert
    /// (rows `offsets[e]..offsets[e] + counts[e]` for expert `e`, see [`MoeRouting::blocks`]).
    ///
    /// # Errors
    /// `Error::Config` if the routing is not computed, `x` is not `[n, d]`, `xg` not
    /// `[n·top_k, d]`, or a buffer is on another device; `Error::Driver` if the launch fails.
    pub fn moe_gather(&self, x: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, xg: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_gather", routing)?;
        let nk = routing.n * routing.top_k;
        same_len("moe_gather input", routing.n * d, x.len())?;
        same_len("moe_gather output", nk * d, xg.len())?;
        self.on_device(&[x, &*xg])?;
        let args = [x.arg(), routing.sorted.arg(), KernelArg::U64(nk as u64), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), xg.arg()];
        self.k.moe_gather.launch(self.elementwise(nk * d), &args)
    }

    /// `out[r] = Σ w·yg[slot]` over token `r`'s experts in ascending expert order, from the
    /// experts' outputs `yg` (`[n·top_k, d]`, grouped as [`Ops::moe_gather`]).
    ///
    /// # Errors
    /// As [`Ops::moe_gather`].
    pub fn moe_combine(&self, yg: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, out: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_combine", routing)?;
        let n = routing.n;
        same_len("moe_combine input", n * routing.top_k * d, yg.len())?;
        same_len("moe_combine output", n * d, out.len())?;
        self.on_device(&[yg, &*out])?;
        let args = [yg.arg(), routing.chosen.arg(), routing.weights.arg(), routing.pos.arg(), KernelArg::U64(n as u64), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), out.arg()];
        self.k.moe_combine.launch(self.elementwise(n * d), &args)
    }

    /// The backward pass of [`Ops::moe_combine`] for the output gradient `dout` (`[n, d]`):
    /// `dyg[p] = w·dout[token]` (`[n·top_k, d]`) and the weights' gradients
    /// `dw[slot] = dout[token]·yg[p]` (`[n·top_k]`).
    ///
    /// # Errors
    /// As [`Ops::moe_gather`], for every buffer's length.
    pub fn moe_combine_backward(&self, dout: &DeviceBuffer<f32>, yg: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, dyg: &mut DeviceBuffer<f32>, dw: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_combine_backward", routing)?;
        let (n, nk) = (routing.n, routing.n * routing.top_k);
        same_len("moe_combine_backward dout", n * d, dout.len())?;
        for (what, len) in [("yg", yg.len()), ("dyg", dyg.len())] {
            same_len(&format!("moe_combine_backward {what}"), nk * d, len)?;
        }
        same_len("moe_combine_backward dw", nk, dw.len())?;
        self.on_device(&[dout, yg, &*dyg, &*dw])?;
        let config = LaunchConfig { grid: [u32_of("slots", nk)?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let args = [dout.arg(), yg.arg(), routing.weights.arg(), routing.sorted.arg(), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), dyg.arg(), dw.arg()];
        self.k.moe_combine_backward.launch(config, &args)
    }

    /// The gradient of the router logits (`[n, experts]`) from the weights' gradients `dw`,
    /// plus `aux[e]` added to the gradient of every probability of expert `e` (the
    /// load-balancing loss), through the softmax kept in `probs` by [`Ops::moe_route`].
    ///
    /// # Errors
    /// As [`Ops::moe_gather`], for every buffer's length.
    pub fn moe_router_backward(&self, probs: &DeviceBuffer<f32>, routing: &MoeRouting, dw: &DeviceBuffer<f32>, aux: &DeviceBuffer<f32>, dlogits: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_router_backward", routing)?;
        let MoeRouting { n, experts, top_k, .. } = *routing;
        same_len("moe_router_backward probs", n * experts, probs.len())?;
        same_len("moe_router_backward dlogits", n * experts, dlogits.len())?;
        same_len("moe_router_backward dw", n * top_k, dw.len())?;
        same_len("moe_router_backward aux", experts, aux.len())?;
        self.on_device(&[probs, dw, aux, &*dlogits])?;
        let i = |v: usize| KernelArg::I32(v as i32);
        let config = LaunchConfig { grid: [u32_of("token blocks", n.div_ceil(THREADS as usize))?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let args = [probs.arg(), routing.chosen.arg(), routing.weights.arg(), dw.arg(), aux.arg(), i(n), i(experts), i(top_k), dlogits.arg()];
        self.k.moe_router_backward.launch(config, &args)
    }

    /// `dx[r] (+)= Σ dxg[slot]` over token `r`'s experts in ascending expert order (the
    /// backward pass of [`Ops::moe_gather`]); `accumulate` adds to `dx`.
    ///
    /// # Errors
    /// As [`Ops::moe_gather`].
    pub fn moe_scatter(&self, dxg: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, dx: &mut DeviceBuffer<f32>, accumulate: bool) -> Result<()> {
        self.check_routed("moe_scatter", routing)?;
        let n = routing.n;
        same_len("moe_scatter input", n * routing.top_k * d, dxg.len())?;
        same_len("moe_scatter output", n * d, dx.len())?;
        self.on_device(&[dxg, &*dx])?;
        let args = [dxg.arg(), routing.chosen.arg(), routing.pos.arg(), KernelArg::U64(n as u64), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), dx.arg(), KernelArg::I32(i32::from(accumulate))];
        self.k.moe_scatter.launch(self.elementwise(n * d), &args)
    }
