//! The [`Var`] graph node and the backward pass.

use std::cell::{Ref, RefCell};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rust_math::{Float, MathError, Result, Shape, Tensor};

/// Computes the gradients of an operation's inputs.
///
/// Arguments: the gradient of the output, the input values, the output value.
/// Returns one gradient per input, each with that input's shape.
pub(crate) type BackwardFn<T> =
    Box<dyn Fn(&Tensor<T>, &[&Tensor<T>], &Tensor<T>) -> Result<Vec<Tensor<T>>>>;

struct Node<T: Float> {
    id: usize,
    value: RefCell<Tensor<T>>,
    grad: RefCell<Option<Tensor<T>>>,
    requires_grad: bool,
    parents: Vec<Var<T>>,
    backward: Option<BackwardFn<T>>,
}

/// Drops the graph iteratively. The default drop would recurse once per ancestor
/// (each `Rc` dropping its parents), overflowing the stack on long chains.
impl<T: Float> Drop for Node<T> {
    fn drop(&mut self) {
        let mut stack = std::mem::take(&mut self.parents);
        while let Some(Var(rc)) = stack.pop() {
            // Only the last owner tears a node down; take its parents first so the
            // node itself drops with an empty parent list.
            if let Ok(mut node) = Rc::try_unwrap(rc) {
                stack.append(&mut node.parents);
            }
        }
    }
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static GRAD_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Runs `f` without recording a graph: every operation inside returns a constant,
/// saving the memory and time of autograd bookkeeping (use it for inference). The
/// previous mode is restored afterwards, also if `f` panics. Per thread; nests.
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|g| g.set(self.0));
        }
    }
    let _restore = Restore(GRAD_ENABLED.with(|g| g.replace(false)));
    f()
}

/// Returns `false` inside [`no_grad`].
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|g| g.get())
}

/// A tensor that records the operations producing it, so gradients can flow back.
///
/// Cloning a `Var` is cheap and yields a handle to the **same** node.
#[derive(Clone)]
pub struct Var<T: Float>(Rc<Node<T>>);

impl<T: Float> Var<T> {
    /// Creates a leaf. Set `requires_grad` for trainable parameters.
    pub fn new(value: Tensor<T>, requires_grad: bool) -> Self {
        Self(Rc::new(Node {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            value: RefCell::new(value),
            grad: RefCell::new(None),
            requires_grad,
            parents: Vec::new(),
            backward: None,
        }))
    }

    /// Creates a trainable leaf (`requires_grad = true`).
    pub fn param(value: Tensor<T>) -> Self {
        Self::new(value, true)
    }

    /// Creates a constant leaf (`requires_grad = false`), e.g. input data.
    pub fn constant(value: Tensor<T>) -> Self {
        Self::new(value, false)
    }

    /// Creates the result of an operation. A graph edge is recorded only if some
    /// parent requires a gradient and we are not inside [`no_grad`]; otherwise the
    /// result is a constant leaf.
    pub(crate) fn from_op(
        value: Tensor<T>,
        parents: Vec<Var<T>>,
        backward: impl Fn(&Tensor<T>, &[&Tensor<T>], &Tensor<T>) -> Result<Vec<Tensor<T>>> + 'static,
    ) -> Self {
        if !is_grad_enabled() || !parents.iter().any(Var::requires_grad) {
            return Self::constant(value);
        }
        Self(Rc::new(Node {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            value: RefCell::new(value),
            grad: RefCell::new(None),
            requires_grad: true,
            parents,
            backward: Some(Box::new(backward)),
        }))
    }

    /// Creates the result of an operation defined outside this crate (e.g. a product with
    /// a frozen, quantised matrix). `value` is the forward result; `backward` receives the
    /// gradient of the output, the parents' values and the output value, and returns one
    /// gradient per parent, with that parent's shape. Without a parent that requires a
    /// gradient, or inside [`no_grad`], the result is a constant.
    ///
    /// `backward` must not capture a `Var` (that could make the graph cyclic); capture plain
    /// data and read the parents' values from its arguments.
    ///
    /// During the backward pass, [`MathError::DimensionMismatch`] is returned if `backward`
    /// yields the wrong number of gradients, and [`MathError::ShapeMismatch`] if one has the
    /// wrong shape.
    pub fn custom(
        value: Tensor<T>,
        parents: Vec<Var<T>>,
        backward: impl Fn(&Tensor<T>, &[&Tensor<T>], &Tensor<T>) -> Result<Vec<Tensor<T>>> + 'static,
    ) -> Self {
        Self::from_op(value, parents, move |grad, inputs, output| {
            let grads = backward(grad, inputs, output)?;
            if grads.len() != inputs.len() {
                return Err(MathError::DimensionMismatch { expected: inputs.len(), found: grads.len() });
            }
            for (g, x) in grads.iter().zip(inputs) {
                if g.shape() != x.shape() {
                    return Err(MathError::ShapeMismatch { expected: x.shape().clone(), found: g.shape().clone() });
                }
            }
            Ok(grads)
        })
    }

    fn id(&self) -> usize {
        self.0.id
    }

    /// Borrows the current value.
    pub fn value(&self) -> Ref<'_, Tensor<T>> {
        self.0.value.borrow()
    }

    /// Returns the shape of the value.
    pub fn shape(&self) -> Shape {
        self.value().shape().clone()
    }

    /// Returns the only element of a one-element value (typically a loss).
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`] (`expected: 1`) if the value has more elements.
    pub fn item(&self) -> Result<T> {
        let value = self.value();
        if value.len() != 1 {
            return Err(MathError::DimensionMismatch { expected: 1, found: value.len() });
        }
        Ok(value.as_slice()[0])
    }

    /// Returns `true` if gradients flow into or through this node.
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    /// Returns `true` if the node was not produced by a recorded operation.
    pub fn is_leaf(&self) -> bool {
        self.0.backward.is_none()
    }

    /// Returns the accumulated gradient of a leaf, or `None` if nothing has
    /// flowed into it yet (or it is not a leaf).
    pub fn grad(&self) -> Option<Tensor<T>> {
        self.0.grad.borrow().clone()
    }

    /// Clears the accumulated gradient.
    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }

    /// Replaces the accumulated gradient (e.g. after clipping). `None` clears it.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`] if the gradient's shape differs from the value's.
    pub fn set_grad(&self, grad: Option<Tensor<T>>) -> Result<()> {
        if let Some(g) = &grad {
            let shape = self.shape();
            if g.shape() != &shape {
                return Err(MathError::ShapeMismatch { expected: shape, found: g.shape().clone() });
            }
        }
        *self.0.grad.borrow_mut() = grad;
        Ok(())
    }

    /// Replaces a leaf's value, e.g. for an optimiser update.
    ///
    /// # Errors
    /// * [`MathError::InvalidArgument`] if this is not a leaf.
    /// * [`MathError::ShapeMismatch`] if the shape changes.
    pub fn set_value(&self, value: Tensor<T>) -> Result<()> {
        if !self.is_leaf() {
            return Err(MathError::InvalidArgument {
                reason: "set_value: only leaves can be updated".into(),
            });
        }
        let current = self.shape();
        if value.shape() != &current {
            return Err(MathError::ShapeMismatch { expected: current, found: value.shape().clone() });
        }
        *self.0.value.borrow_mut() = value;
        Ok(())
    }

    /// Returns a constant leaf with a copy of the value, cut off from the graph.
    pub fn detach(&self) -> Self {
        Self::constant(self.value().clone())
    }

    /// Back-propagates from a one-element result (a loss), seeding `∂self/∂self = 1`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`] if the value has more than one element
    ///   (use [`Var::backward_with`]).
    /// * [`MathError::InvalidArgument`] if `self` does not require a gradient.
    pub fn backward(&self) -> Result<()> {
        let len = self.value().len();
        if len != 1 {
            return Err(MathError::DimensionMismatch { expected: 1, found: len });
        }
        self.backward_with(Tensor::ones(self.shape())?)
    }

    /// Back-propagates with an explicit output gradient `seed` (same shape as the value).
    ///
    /// # Errors
    /// * [`MathError::ShapeMismatch`] if `seed` has a different shape.
    /// * [`MathError::InvalidArgument`] if `self` does not require a gradient.
    /// * [`MathError::DimensionMismatch`] if an operation's backward rule does not return
    ///   exactly one gradient per input.
    /// * Any error raised by an operation's backward rule.
    pub fn backward_with(&self, seed: Tensor<T>) -> Result<()> {
        let shape = self.shape();
        if seed.shape() != &shape {
            return Err(MathError::ShapeMismatch { expected: shape, found: seed.shape().clone() });
        }
        if !self.requires_grad() {
            return Err(MathError::InvalidArgument {
                reason: "backward: value does not require a gradient".into(),
            });
        }
        let mut pending: HashMap<usize, Tensor<T>> = HashMap::from([(self.id(), seed)]);
        for var in self.topological_order() {
            let Some(grad) = pending.remove(&var.id()) else { continue };
            let Some(backward) = &var.0.backward else {
                var.accumulate(grad)?;
                continue;
            };
            let parent_values: Vec<Ref<'_, Tensor<T>>> = var.0.parents.iter().map(Var::value).collect();
            let inputs: Vec<&Tensor<T>> = parent_values.iter().map(|r| &**r).collect();
            let input_grads = backward(&grad, &inputs, &var.value())?;
            // `zip` below would silently drop the surplus of the longer side.
            if input_grads.len() != inputs.len() {
                return Err(MathError::DimensionMismatch { expected: inputs.len(), found: input_grads.len() });
            }
            for (parent, g) in var.0.parents.iter().zip(input_grads) {
                if !parent.requires_grad() {
                    continue;
                }
                match pending.entry(parent.id()) {
                    Entry::Occupied(mut e) => {
                        let sum = e.get().add(&g)?;
                        e.insert(sum);
                    }
                    Entry::Vacant(e) => {
                        e.insert(g);
                    }
                }
            }
        }
        Ok(())
    }

    fn accumulate(&self, grad: Tensor<T>) -> Result<()> {
        let mut slot = self.0.grad.borrow_mut();
        let total = match slot.as_ref() {
            Some(old) => old.add(&grad)?,
            None => grad,
        };
        *slot = Some(total);
        Ok(())
    }

    /// Nodes that require a gradient, outputs before inputs (iterative DFS, so
    /// deep graphs cannot overflow the stack).
    fn topological_order(&self) -> Vec<Var<T>> {
        let mut visited = HashSet::new();
        let mut post_order = Vec::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((var, expanded)) = stack.pop() {
            if expanded {
                post_order.push(var);
                continue;
            }
            if !visited.insert(var.id()) {
                continue;
            }
            stack.push((var.clone(), true));
            for parent in &var.0.parents {
                if parent.requires_grad() && !visited.contains(&parent.id()) {
                    stack.push((parent.clone(), false));
                }
            }
        }
        post_order.reverse();
        post_order
    }
}

impl<T: Float> fmt::Debug for Var<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var")
            .field("id", &self.id())
            .field("shape", &self.shape())
            .field("requires_grad", &self.requires_grad())
            .field("is_leaf", &self.is_leaf())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(values: &[f64]) -> Tensor<f64> {
        Tensor::new([values.len()], values.to_vec()).unwrap()
    }

    /// An operation with two inputs whose backward rule returns `grads`, whatever their number.
    fn two_input_op(grads: Vec<Tensor<f64>>) -> (Var<f64>, Var<f64>, Var<f64>) {
        let a = Var::param(vector(&[1.0, 2.0]));
        let b = Var::param(vector(&[3.0, 4.0]));
        let value = a.value().add(&b.value()).unwrap();
        let out = Var::from_op(value, vec![a.clone(), b.clone()], move |_, _, _| Ok(grads.clone()));
        (a, b, out)
    }

    #[test]
    fn too_few_gradients_are_an_error() {
        let (a, b, out) = two_input_op(vec![vector(&[5.0, 6.0])]);
        let result = out.backward_with(vector(&[1.0, 1.0]));
        assert_eq!(result, Err(MathError::DimensionMismatch { expected: 2, found: 1 }));
        assert_eq!(a.grad(), None);
        assert_eq!(b.grad(), None);
    }

    #[test]
    fn too_many_gradients_are_an_error() {
        let (a, b, out) = two_input_op(vec![vector(&[5.0, 6.0]), vector(&[7.0, 8.0]), vector(&[9.0, 10.0])]);
        let result = out.backward_with(vector(&[1.0, 1.0]));
        assert_eq!(result, Err(MathError::DimensionMismatch { expected: 2, found: 3 }));
        assert_eq!(a.grad(), None);
        assert_eq!(b.grad(), None);
    }

    #[test]
    fn one_gradient_per_input_reaches_every_input() {
        let (a, b, out) = two_input_op(vec![vector(&[5.0, 6.0]), vector(&[7.0, 8.0])]);
        assert_eq!(out.backward_with(vector(&[1.0, 1.0])), Ok(()));
        assert_eq!(a.grad(), Some(vector(&[5.0, 6.0])));
        assert_eq!(b.grad(), Some(vector(&[7.0, 8.0])));
    }
}
