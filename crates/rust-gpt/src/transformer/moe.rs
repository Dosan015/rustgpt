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
#[derive(Debug)]
pub struct MixtureOfExperts<T: Float> {
    router: Linear<T>,
    experts: Vec<Expert<T>>,
    config: MoeConfig,
    dropout: Dropout<T>,
    /// The load-balancing loss of the last training-mode forward pass.
    aux: RefCell<Option<Var<T>>>,
    /// Routing slots per expert in the last forward pass.
    load: RefCell<Vec<usize>>,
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
        Ok(Self {
            router,
            experts,
            config: moe,
            dropout: Dropout::new(T::from_f64(config.dropout), rng.next_u64())?,
            aux: RefCell::new(None),
            load: RefCell::new(vec![0; moe.experts]),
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
            for (r, row) in p.as_slice().chunks_exact(e).enumerate() {
                for (j, ex) in top_k(row, k).into_iter().enumerate() {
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
        let out = out.expect("every token is routed to top_k ≥ 1 experts");
        *self.load.borrow_mut() = routed.iter().map(|(rows, _)| rows.len()).collect();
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

    /// The router, the experts and the configuration (for the decoder).
    pub(crate) fn parts(&self) -> (&Linear<T>, &[Expert<T>], MoeConfig) {
        (&self.router, &self.experts, self.config)
    }
}

impl<T: Float> Module<T> for MixtureOfExperts<T> {
    /// The router's weight, then `gate`, `up`, `proj` of every expert.
    fn parameters(&self) -> Vec<Var<T>> {
        let mut p = self.router.parameters();
        for e in &self.experts {
            p.extend(e.gate.parameters());
            p.extend(e.up.parameters());
            p.extend(e.proj.parameters());
        }
        p
    }
}
