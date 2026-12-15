use std::cell::RefCell;

use rust_grad::nn::{Dropout, Linear, Module};
use rust_grad::Var;
use rust_math::{Float, Rng, Tensor};

use crate::model::{GptConfig, MoeConfig, INIT_STD};
use crate::{Error, Result};

/// One SwiGLU expert: `proj(silu(gate(x)) ⊙ up(x))`, without biases.
#[derive(Debug)]
pub(crate) struct Expert<T: Float> {
    pub(crate) gate: Linear<T>,
    pub(crate) up: Linear<T>,
    pub(crate) proj: Linear<T>,
}

impl<T: Float> Expert<T> {
    fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        let h = self.gate.forward(x)?.silu().mul(&self.up.forward(x)?)?;
        Ok(self.proj.forward(&h)?)
    }
}

/// The indices of the `k` largest entries of `probs`, largest first (ties: the lower index
/// first). The routing of [`MixtureOfExperts`] and of the decoder.
pub fn top_k<T: Float>(probs: &[T], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    order.truncate(k);
    order
}

/// The routing choice with per-expert biases: [`top_k`] of `p_e + bias_e` (computed in `T`;
/// the biases are `f32`, as the GPU keeps them). Zero biases give [`top_k`] of `probs`.
pub fn top_k_biased<T: Float>(probs: &[T], bias: &[f32], k: usize) -> Vec<usize> {
    if bias.iter().all(|&b| b == 0.0) {
        return top_k(probs, k);
    }
    let scores: Vec<T> = probs.iter().zip(bias).map(|(&p, &b)| p + T::from_f64(f64::from(b))).collect();
    top_k(&scores, k)
}

/// One step of the auxiliary-loss-free balancing (DeepSeek-V3): `bias_e += rate` if expert
/// `e` got fewer than the mean of the routing slots `load` (summed over a training step),
/// `−= rate` if more, unchanged at the mean (compared exactly: `Σ load` vs
/// `experts · load_e`). In `f32`, the same on the CPU and the GPU.
pub fn update_bias(bias: &mut [f32], load: &[usize], rate: f64) {
    let total: u128 = load.iter().map(|&l| l as u128).sum();
    let experts = load.len() as u128;
    let rate = rate as f32;
    for (b, &l) in bias.iter_mut().zip(load) {
        match total.cmp(&(experts * l as u128)) {
            std::cmp::Ordering::Greater => *b += rate,
            std::cmp::Ordering::Less => *b -= rate,
            std::cmp::Ordering::Equal => {}
        }
    }
}

/// How uneven a load is: the largest expert's share times the number of experts (1 =
/// perfectly balanced, `experts` = one expert takes everything); 1 for no load.
pub fn imbalance(load: &[usize]) -> f64 {
    let total: usize = load.iter().sum();
    match load.iter().max() {
        Some(&max) if total > 0 => max as f64 * load.len() as f64 / total as f64,
        _ => 1.0,
    }
}

/// A mixture-of-experts MLP (stage A3, SPEC §5e), in place of [`super::FeedForward`] when
/// [`GptConfig::moe`] is set (Llama only):
///
/// ```text
/// p = softmax(x · W_router)                       [N, experts]
/// S = the top_k experts of each token (by p)
/// y = Σ_{e ∈ S} (p_e / Σ_{S} p) · expert_e(x)     → Dropout
/// ```
///
/// Each expert runs only on the tokens routed to it ([`Var::index_select`], then
/// [`Var::scatter_rows`] back), so a token costs `top_k` experts, not all of them. The
/// outputs of a token's experts are added in ascending expert order. In training mode the
/// layer also records the load-balancing loss `aux_weight · experts · Σₑ fₑ·Pₑ` (fₑ: the
/// share of the `N · top_k` routing slots that went to expert e, a constant; Pₑ: the mean
/// router probability of e), which [`crate::model::Gpt::aux_loss`] collects.
///
/// With [`MoeConfig::bias_rate`] the choice of S uses `p_e + bias_e` ([`top_k_biased`]); the
/// biases are not parameters (no gradient): the trainer moves them after every step with
/// [`update_bias`] from the load of the step's training-mode passes
/// ([`MixtureOfExperts::take_step_load`]).
#[derive(Debug)]
pub struct MixtureOfExperts<T: Float> {
    router: Linear<T>,
    experts: Vec<Expert<T>>,
    /// The shared expert (`MoeConfig::shared` > 0): every token, weight 1.
    shared: Option<Expert<T>>,
    config: MoeConfig,
    dropout: Dropout<T>,
    /// The load-balancing loss of the last training-mode forward pass.
    aux: RefCell<Option<Var<T>>>,
    /// Routing slots per expert in the last forward pass.
    load: RefCell<Vec<usize>>,
    /// Routing slots per expert of the training-mode passes since the last
    /// [`MixtureOfExperts::take_step_load`].
    step_load: RefCell<Vec<usize>>,
    /// The routing biases (zero unless trained with a bias rate).
    bias: RefCell<Vec<f32>>,
}

impl<T: Float> MixtureOfExperts<T> {
    /// Creates the layer for `config.moe` (router and expert weights from `N(0, 0.02²)`,
    /// the experts' down projections with the residual standard deviation, as the dense MLP).
    ///
    /// # Errors
    /// [`Error::Config`] for an invalid configuration or one without `moe`.
    pub fn new(config: &GptConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let Some(moe) = config.moe else { return Err(Error::Config("the configuration has no mixture of experts".into())) };
        let (d, h, std) = (config.n_embd, moe.hidden, T::from_f64(INIT_STD));
        let router = Linear::normal(d, moe.experts, false, std, rng)?;
        let experts = (0..moe.experts)
            .map(|_| {
                Ok(Expert {
                    gate: Linear::normal(d, h, false, std, rng)?,
                    up: Linear::normal(d, h, false, std, rng)?,
                    proj: Linear::normal(h, d, false, T::from_f64(config.residual_init_std()), rng)?,
                })
            })
            .collect::<Result<_>>()?;
        let shared = match moe.shared {
            0 => None,
            s => Some(Expert {
                gate: Linear::normal(d, s, false, std, rng)?,
                up: Linear::normal(d, s, false, std, rng)?,
                proj: Linear::normal(s, d, false, T::from_f64(config.residual_init_std()), rng)?,
            }),
        };
        Ok(Self {
            router,
            experts,
            shared,
            config: moe,
            dropout: Dropout::new(T::from_f64(config.dropout), rng.next_u64())?,
            aux: RefCell::new(None),
            load: RefCell::new(vec![0; moe.experts]),
            step_load: RefCell::new(vec![0; moe.experts]),
            bias: RefCell::new(vec![0.0; moe.experts]),
        })
    }

    /// Applies the layer to `x: [..., D]`.
    ///
    /// # Errors
    /// [`Error::Math`] if the last axis of `x` is not `D`.
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        let dims = x.shape().dims();
        let d = *dims.last().expect("rank >= 1");
        let n = x.value().len() / d;
        let (e, k) = (self.config.experts, self.config.top_k);
        let xf = x.reshape([n, d])?;
        let probs = self.router.forward(&xf)?.softmax(1)?;
        // routing: token-major slots r·k + j, and each expert's rows and slots
        let mut chosen = Vec::with_capacity(n * k);
        let mut routed: Vec<(Vec<usize>, Vec<usize>)> = vec![(Vec::new(), Vec::new()); e];
        {
            let p = probs.value();
            let bias = self.bias.borrow();
            for (r, row) in p.as_slice().chunks_exact(e).enumerate() {
                for (j, ex) in top_k_biased(row, &bias, k).into_iter().enumerate() {
                    chosen.push(r * e + ex);
                    routed[ex].0.push(r);
                    routed[ex].1.push(r * k + j);
                }
            }
        }
        let selected = probs.reshape([n * e, 1])?.index_select(&chosen)?.reshape([n, k])?;
        let weights = selected.div(&selected.sum_axis(1, true)?)?.reshape([n * k, 1])?;
        let mut out: Option<Var<T>> = None;
        for (expert, (rows, slots)) in self.experts.iter().zip(&routed) {
            if rows.is_empty() {
                continue;
            }
            let y = expert.forward(&xf.index_select(rows)?)?.mul(&weights.index_select(slots)?)?.scatter_rows(rows, n)?;
            out = Some(match out {
                None => y,
                Some(o) => o.add(&y)?,
            });
        }
        let mut out = out.expect("every token is routed to top_k ≥ 1 experts");
        if let Some(shared) = &self.shared {
            out = out.add(&shared.forward(&xf)?)?;
        }
        *self.load.borrow_mut() = routed.iter().map(|(rows, _)| rows.len()).collect();
        if self.dropout.is_training() {
            self.step_load.borrow_mut().iter_mut().zip(&routed).for_each(|(l, (rows, _))| *l += rows.len());
        }
        *self.aux.borrow_mut() = if self.dropout.is_training() && self.config.aux_weight > 0.0 {
            let share: Vec<T> = routed.iter().map(|(rows, _)| T::from_f64(rows.len() as f64 / (n * k) as f64)).collect();
            let mean = probs.mean_axis(0, false)?;
            let aux = mean.mul(&Var::constant(Tensor::new([e], share)?))?.sum()?;
            Some(aux.scale(T::from_f64(self.config.aux_weight * e as f64)))
        } else {
            None
        };
        Ok(self.dropout.forward(&out.reshape(dims)?)?)
    }

    /// Takes the load-balancing loss recorded by the last training-mode forward pass.
    pub fn take_aux(&self) -> Option<Var<T>> {
        self.aux.borrow_mut().take()
    }

    /// Routing slots per expert in the last forward pass (they sum to `tokens · top_k`).
    pub fn load(&self) -> Vec<usize> {
        self.load.borrow().clone()
    }

    /// Routing slots per expert summed over the training-mode passes since the last call,
    /// and resets them (a training step's load).
    pub fn take_step_load(&self) -> Vec<usize> {
        let e = self.config.experts;
        std::mem::replace(&mut *self.step_load.borrow_mut(), vec![0; e])
    }

    /// The routing biases.
    pub fn bias(&self) -> Vec<f32> {
        self.bias.borrow().clone()
    }

    /// Sets the routing biases.
    ///
    /// # Errors
    /// [`Error::Config`] unless there is one finite bias per expert.
    pub fn set_bias(&self, bias: &[f32]) -> Result<()> {
        if bias.len() != self.config.experts || !bias.iter().all(|b| b.is_finite()) {
            return Err(Error::Config(format!("{} finite routing biases expected, got {bias:?}", self.config.experts)));
        }
        self.bias.borrow_mut().copy_from_slice(bias);
        Ok(())
    }

    /// Switches dropout between training and evaluation mode.
    pub fn set_training(&self, training: bool) {
        self.dropout.set_training(training);
    }

    /// Returns `true` in training mode.
    pub fn is_training(&self) -> bool {
        self.dropout.is_training()
    }

    pub(crate) fn dropout(&self) -> &Dropout<T> {
        &self.dropout
    }

    /// Calls `f` with the routing biases (no copy, for the decoder).
    pub(crate) fn with_bias<R>(&self, f: impl FnOnce(&[f32]) -> R) -> R {
        f(&self.bias.borrow())
    }

    /// The router, the experts, the shared expert and the configuration (for the decoder).
    pub(crate) fn parts(&self) -> MoeParts<'_, T> {
        (&self.router, &self.experts, self.shared.as_ref(), self.config)
    }
}

/// What [`MixtureOfExperts::parts`] lends the decoder: the router, the routed experts, the
/// shared expert and the configuration.
pub(crate) type MoeParts<'a, T> = (&'a Linear<T>, &'a [Expert<T>], Option<&'a Expert<T>>, MoeConfig);

impl<T: Float> Module<T> for MixtureOfExperts<T> {
    /// The router's weight, then `gate`, `up`, `proj` of every expert, then of the shared expert.
    fn parameters(&self) -> Vec<Var<T>> {
        let mut p = self.router.parameters();
        for e in &self.experts {
            p.extend(e.gate.parameters());
            p.extend(e.up.parameters());
            p.extend(e.proj.parameters());
        }
        if let Some(s) = &self.shared {
            p.extend(s.gate.parameters());
            p.extend(s.up.parameters());
            p.extend(s.proj.parameters());
        }
        p
    }
}
