//! Data-parallel training on several GPUs (stage G6).
//!
//! Every device holds a whole replica of the model ([`GpuModel`]). The micro-batches of a
//! step are dealt out round-robin (micro-batch `j` to replica `j % n`), each replica adds up
//! its own gradients, and then the replicas' gradients are summed so that every replica holds
//! the same sum, bit for bit. The optimiser then runs on every replica with the same inputs,
//! so the weights stay identical without being copied.
//!
//! The sum overlaps with the backward pass. As soon as the backward pass has finished the
//! gradients of a group of parameters (the output layer, one block, the embedding), a
//! separate stream copies them into page-locked host memory; a second stream on every other
//! device copies them from there into its own scratch buffers and adds them. Host memory is
//! the meeting point because GPUs behind a PCIe host bridge (as on the cloud machines this
//! was written on) often cannot reach each other directly.
//!
//! The sums have a fixed order, `((g₀ + g₁) + g₂) + …` by replica index, on every device, so
//! a run is reproducible bit for bit on the same devices. It is not bit-identical to a run
//! on one GPU (that one adds the micro-batches in another order), only equal to rounding.

use std::ops::Range;

use rust_gpt::model::Gpt;

use crate::driver::{Event, PinnedHost, Stream};
use crate::{Device, DeviceBuffer, Error, GpuModel, Result};

type Buf = DeviceBuffer<f32>;

/// One micro-batch: `batch` sequences of `ids` with their `targets`, and the dropout seed.
#[derive(Debug, Clone, Copy)]
pub struct MicroBatch<'a> {
    /// Input token ids, `batch` sequences of equal length.
    pub ids: &'a [usize],
    /// Target token ids, as many as `ids`.
    pub targets: &'a [usize],
    /// The number of sequences.
    pub batch: usize,
    /// The dropout seed (see [`GpuModel::forward_backward`]).
    pub seed: u64,
}

/// Replicas of one model on several devices, trained on shares of each step's micro-batches.
pub struct DataParallel {
    replicas: Vec<GpuModel>,
    comm: Option<AllReduce>,
}

impl DataParallel {
    /// Copies `gpt` to every device of `devices` (a device may appear more than once; each
    /// entry is a replica).
    ///
    /// # Errors
    /// `Error::Config` if `devices` is empty or `gpt` is not a pre-norm Llama; the errors of
    /// [`GpuModel::new`] and of allocations.
    pub fn new(devices: &[Device], gpt: &Gpt<f32>) -> Result<Self> {
        if devices.is_empty() {
            return Err(Error::Config("data parallelism needs at least one device".into()));
        }
        let replicas = devices.iter().map(|d| GpuModel::new(d, gpt)).collect::<Result<Vec<_>>>()?;
        let comm = if replicas.len() > 1 { Some(AllReduce::new(&replicas)?) } else { None };
        Ok(Self { replicas, comm })
    }

    /// The number of replicas.
    pub fn len(&self) -> usize {
        self.replicas.len()
    }

    /// Always `false`: there is at least one replica.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The replicas, in device order. After [`DataParallel::forward_backward`] they hold the
    /// same gradients; the first one is used for checkpoints and evaluation.
    pub fn replicas(&self) -> &[GpuModel] {
        &self.replicas
    }

    /// The replicas, mutably (e.g. to evaluate on the first one).
    pub fn replicas_mut(&mut self) -> &mut [GpuModel] {
        &mut self.replicas
    }

    /// [`GpuModel::set_bf16`] on every replica.
    ///
    /// # Errors
    /// `Error::Config` if a device is older than compute capability 8.0.
    pub fn set_bf16(&mut self, on: bool) -> Result<()> {
        self.replicas.iter_mut().try_for_each(|r| r.set_bf16(on))
    }

    /// [`GpuModel::set_training`] on every replica.
    pub fn set_training(&mut self, training: bool) {
        self.replicas.iter_mut().for_each(|r| r.set_training(training));
    }

    /// [`GpuModel::zero_grad`] on every replica.
    ///
    /// # Errors
    /// `Error::Driver` if a memset fails.
    pub fn zero_grad(&mut self) -> Result<()> {
        self.replicas.iter_mut().try_for_each(GpuModel::zero_grad)
    }

    /// Runs `batches` (micro-batch `j` on replica `j % n`), adding the gradients times
    /// `grad_scale` (as [`GpuModel::forward_backward`]) to every replica's gradients, then sums
    /// the replicas' gradients: afterwards every replica holds the gradient sum of all
    /// `batches`. Returns each micro-batch's mean loss, in order.
    ///
    /// # Errors
    /// `Error::Config` if the number of micro-batches is not a positive multiple of the
    /// number of replicas, and the errors of [`GpuModel::forward_backward`].
    pub fn forward_backward(&mut self, batches: &[MicroBatch<'_>], grad_scale: f32) -> Result<Vec<f64>> {
        step(&mut self.replicas, self.comm.as_mut(), batches, grad_scale)
    }

    pub(crate) fn parts(&mut self) -> (&mut [GpuModel], Option<&mut AllReduce>) {
        (&mut self.replicas, self.comm.as_mut())
    }
}

impl std::fmt::Debug for DataParallel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let devices: Vec<_> = self.replicas.iter().map(|r| r.ops().device().info().ordinal).collect();
        f.debug_struct("DataParallel").field("devices", &devices).finish()
    }
}

/// [`DataParallel::forward_backward`] on borrowed replicas (one replica needs no `comm`).
pub(crate) fn step(replicas: &mut [GpuModel], mut comm: Option<&mut AllReduce>, batches: &[MicroBatch<'_>], grad_scale: f32) -> Result<Vec<f64>> {
    let n = replicas.len();
    if batches.is_empty() || !batches.len().is_multiple_of(n) {
        return Err(Error::Config(format!("{} micro-batches cannot be shared equally by {n} replicas", batches.len())));
    }
    if n > 1 && comm.is_none() {
        return Err(Error::Config("several replicas need an all-reduce".into()));
    }
    let rounds = batches.len() / n;
    if let Some(c) = comm.as_deref_mut() {
        c.begin()?;
    }
    let mut losses = vec![0.0; batches.len()];
    // the micro-batch whose loss each replica has yet to report
    let mut pending: Vec<Option<usize>> = vec![None; n];
    for (j, mb) in batches.iter().enumerate() {
        let k = j % n;
        // reading the previous loss waits for that replica only; the others keep working
        if let Some(prev) = pending[k].take() {
            losses[prev] = replicas[k].take_loss()?;
        }
        match comm.as_deref_mut() {
            Some(c) if j / n + 1 == rounds => {
                replicas[k].queue_forward_backward(mb.ids, mb.targets, mb.batch, grad_scale, mb.seed, &mut |b, grads| c.send(k, b, grads))?
            }
            _ => replicas[k].queue_forward_backward(mb.ids, mb.targets, mb.batch, grad_scale, mb.seed, &mut |_, _| Ok(()))?,
        }
        pending[k] = Some(j);
    }
    if let Some(c) = comm {
        c.reduce(replicas)?;
    }
    for (k, j) in pending.into_iter().enumerate() {
        if let Some(j) = j {
            losses[j] = replicas[k].take_loss()?;
        }
    }
    Ok(losses)
}

/// The gradient sum across replicas, staged through page-locked host memory.
pub(crate) struct AllReduce {
    /// Parameter groups in the order the backward pass finishes them.
    buckets: Vec<Range<usize>>,
    /// Element offset of every parameter in a staging buffer, and its length.
    offsets: Vec<usize>,
    lens: Vec<usize>,
    /// Per replica: the stream that copies its gradients out, and the one that copies the
    /// others' in and adds them.
    send: Vec<Stream>,
    recv: Vec<Stream>,
    /// Per replica: all its gradients, in host memory.
    staging: Vec<PinnedHost>,
    /// `scratch[k][d][p]`: replica `d`'s gradient of parameter `p` on replica `k`'s device
    /// (empty for `d == k`).
    scratch: Vec<Vec<Vec<Buf>>>,
    /// `ready[k][b]`: replica `k` has queued the gradients of bucket `b` (default stream).
    ready: Vec<Vec<Event>>,
    /// `sent[k][b]`: bucket `b` of replica `k` is in host memory.
    sent: Vec<Vec<Event>>,
    /// `done[k]`: replica `k` holds the sums.
    done: Vec<Event>,
}

impl AllReduce {
    fn new(replicas: &[GpuModel]) -> Result<Self> {
        let first = &replicas[0];
        let lens: Vec<usize> = first.parameters().iter().map(|p| p.len()).collect();
        if replicas.iter().any(|r| r.parameters().iter().map(|p| p.len()).ne(lens.iter().copied())) {
            return Err(Error::Config("the replicas have different parameters".into()));
        }
        let offsets: Vec<usize> = lens.iter().scan(0, |acc, &l| Some(std::mem::replace(acc, *acc + l))).collect();
        let total = lens.iter().sum::<usize>();
        let bytes = total.checked_mul(size_of::<f32>()).ok_or_else(|| Error::Config("the model is too large".into()))?;
        let buckets = first.gradient_buckets();
        let n = replicas.len();
        let ctx = |k: usize| replicas[k].ops().device().context();
        let events = |k: usize| buckets.iter().map(|_| Event::new_marker(ctx(k))).collect::<Result<Vec<_>>>();
        let mut scratch = Vec::with_capacity(n);
        for (k, r) in replicas.iter().enumerate() {
            let dev = r.ops().device();
            let per = (0..n)
                .map(|d| if d == k { Ok(Vec::new()) } else { lens.iter().map(|&l| dev.alloc::<f32>(l)).collect() })
                .collect::<Result<Vec<_>>>()?;
            scratch.push(per);
        }
        Ok(Self {
            offsets,
            lens,
            send: (0..n).map(|k| Stream::new(ctx(k))).collect::<Result<_>>()?,
            recv: (0..n).map(|k| Stream::new(ctx(k))).collect::<Result<_>>()?,
            staging: (0..n).map(|k| PinnedHost::new(ctx(k), bytes)).collect::<Result<_>>()?,
            scratch,
            ready: (0..n).map(events).collect::<Result<_>>()?,
            sent: (0..n).map(events).collect::<Result<_>>()?,
            done: (0..n).map(|k| Event::new_marker(ctx(k))).collect::<Result<_>>()?,
            buckets,
        })
    }

    /// Before a new sum: the staging buffers may be overwritten only once every replica has
    /// read them in the previous one.
    fn begin(&mut self) -> Result<()> {
        for s in &self.send {
            self.done.iter().try_for_each(|e| s.wait(e))?;
        }
        Ok(())
    }

    /// Called by replica `k`'s backward pass when bucket `b`'s gradients are queued: copies
    /// them to host memory once they are computed.
    fn send(&mut self, k: usize, b: usize, grads: &[Buf]) -> Result<()> {
        let bucket = self.buckets.get(b).ok_or_else(|| Error::Config(format!("gradient bucket {b} does not exist")))?.clone();
        let (ready, sent, stream) = (&self.ready[k][b], &self.sent[k][b], &self.send[k]);
        ready.record()?;
        stream.wait(ready)?;
        for p in bucket {
            let f = size_of::<f32>();
            grads[p].mem().read_async(0, &self.staging[k], self.offsets[p] * f, self.lens[p] * f, stream)?;
        }
        sent.record_on(Some(stream))
    }

    /// Queues, on every replica, the copies of the other replicas' gradients and the ordered
    /// sums, bucket by bucket as they arrive. The replicas' default streams wait for them.
    fn reduce(&mut self, replicas: &mut [GpuModel]) -> Result<()> {
        let n = replicas.len();
        let f = size_of::<f32>();
        for (k, replica) in replicas.iter_mut().enumerate() {
            let stream = &self.recv[k];
            let (ops, grads) = replica.ops_and_gradients();
            for (b, bucket) in self.buckets.iter().enumerate() {
                for d in (0..n).filter(|&d| d != k) {
                    stream.wait(&self.sent[d][b])?;
                    for p in bucket.clone() {
                        self.scratch[k][d][p].mem().write_async(0, &self.staging[d], self.offsets[p] * f, self.lens[p] * f, stream)?;
                    }
                }
                // the own gradients change only after they have been copied out
                stream.wait(&self.sent[k][b])?;
                let (first, rest) = self.scratch[k].split_first_mut().expect("at least two replicas");
                for p in bucket.clone() {
                    let own = &mut grads[p];
                    if k == 0 {
                        for other in &rest[..] {
                            ops.sum_into_on(stream, own, &other[p], false)?; // own = own + g_d
                        }
                        continue;
                    }
                    // the running sum stays in replica 0's scratch until the own term is added
                    let acc = &mut first[p];
                    for (d, other) in (1..n).zip(&rest[..]) {
                        match d.cmp(&k) {
                            std::cmp::Ordering::Less => ops.sum_into_on(stream, acc, &other[p], false)?,
                            std::cmp::Ordering::Equal => ops.sum_into_on(stream, own, acc, true)?,
                            std::cmp::Ordering::Greater => ops.sum_into_on(stream, own, &other[p], false)?,
                        }
                    }
                }
            }
            self.done[k].record_on(Some(stream))?;
            ops.device().context().default_stream_wait(&self.done[k])?;
        }
        Ok(())
    }
}
