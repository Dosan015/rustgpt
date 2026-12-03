//! Byte-pair encoding of one pre-token, with merges applied in rank order.
//!
//! Like Hugging Face, the lowest-ranked adjacent pair is merged first, and among equal
//! ranks the leftmost. A heap and a linked list make this O(n log n), so a pre-token of
//! thousands of characters (a long line of `=`, say) costs no more than its length.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Merge table: `(left, right)` → `(rank, merged)`.
pub(crate) type Merges = HashMap<(u32, u32), (u32, u32)>;

/// Merges `symbols` in place.
pub(crate) fn merge(symbols: &mut Vec<u32>, merges: &Merges) {
    let n = symbols.len();
    if n < 2 {
        return;
    }
    let mut next: Vec<usize> = (1..=n).collect(); // n = none
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect(); // usize::MAX = none
    let mut alive = vec![true; n];
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<_>, symbols: &[u32], a: usize, b: usize| {
        if let Some(&(rank, _)) = merges.get(&(symbols[a], symbols[b])) {
            heap.push(Reverse((rank, a, symbols[a], symbols[b])));
        }
    };
    for i in 0..n - 1 {
        push(&mut heap, symbols, i, i + 1);
    }
    while let Some(Reverse((_, a, left, right))) = heap.pop() {
        let b = next[a];
        // Skip entries made stale by an earlier merge.
        if !alive[a] || b >= n || symbols[a] != left || symbols[b] != right {
            continue;
        }
        symbols[a] = merges[&(left, right)].1;
        alive[b] = false;
        next[a] = next[b];
        if next[b] < n {
            prev[next[b]] = a;
        }
        if prev[a] != usize::MAX {
            push(&mut heap, symbols, prev[a], a);
        }
        if next[a] < n {
            push(&mut heap, symbols, a, next[a]);
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        out.push(symbols[i]);
        i = next[i];
    }
    *symbols = out;
}
