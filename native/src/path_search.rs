//! Exact terminal values for disjoint paths with a fixed global mine count.
//! A revealed zero can be flooded by successive free safe clicks. Thus a safe
//! click need only reveal the sum of its still-variable adjacent mine bits.
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

const LIMIT: usize = 26;
const CUT: u8 = 0;
const ADJ: u8 = 1;
const OPP: u8 = 2; // an opened clue between these two unknowns fixed their sum to one
#[derive(Clone, Copy)]
struct Position {
    n: usize,
    mines: i32,
    adjacent: u32,
    opposite: u32,
    safe: u32,
    pinned: u32,
}

fn compress(bits: u32, keep: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("bmi2") {
        // PEXT preserves the order of the surviving vertices.
        return unsafe { std::arch::x86_64::_pext_u32(bits, keep) };
    }
    let mut result = 0;
    let (mut mask, mut digit) = (keep, 1);
    while mask != 0 {
        let low = mask & mask.wrapping_neg();
        if bits & low != 0 {
            result |= digit;
        }
        digit <<= 1;
        mask ^= low;
    }
    result
}

impl Position {
    fn edge(&self, i: usize) -> u8 {
        if self.adjacent & (1 << i) != 0 {
            ADJ
        } else if self.opposite & (1 << i) != 0 {
            OPP
        } else {
            CUT
        }
    }
    fn neighbours(edges: u32, set: u32) -> u32 {
        ((set >> 1) & edges) | ((set & edges) << 1)
    }
    fn clicked(&self, i: usize, d: usize) -> Option<Self> {
        let bit = 1 << i;
        let observe = Self::neighbours(self.adjacent, bit);
        let degree = observe.count_ones() as usize;
        if d > degree {
            return None;
        }
        let mut child = *self;
        child.pinned |= Self::neighbours(self.opposite, bit);
        let retained_edges = !(bit | (bit >> 1));
        child.adjacent &= retained_edges;
        child.opposite &= retained_edges;
        if degree == 2 && d == 1 {
            child.opposite |= bit >> 1;
        } else if d == 0 {
            child.safe |= observe;
        } else {
            child.pinned |= observe;
        }
        if child.safe & child.pinned != 0 {
            return None;
        }
        let erase = |v: u32| (v & (bit - 1)) | ((v >> 1) & !(bit - 1));
        child.safe = erase(child.safe);
        child.pinned = erase(child.pinned);
        child.adjacent = erase(child.adjacent);
        child.opposite = erase(child.opposite);
        child.n -= 1;
        Some(child)
    }
    fn normalize(&mut self) -> Option<u64> {
        loop {
            let mut all = (1u32 << self.n) - 1;
            loop {
                let mines = self.pinned | Self::neighbours(self.opposite, self.safe);
                let safe = self.safe | Self::neighbours(self.opposite, self.pinned);
                if mines & safe != 0 {
                    return None;
                }
                if (mines, safe) == (self.pinned, self.safe) {
                    break;
                }
                self.pinned = mines;
                self.safe = safe;
            }
            let free = all & !(self.pinned | self.safe);
            let discard = self.pinned | (self.safe & !Self::neighbours(self.adjacent, free));
            if discard != 0 {
                let keep = all & !discard;
                let edges = keep & (keep >> 1);
                self.mines -= self.pinned.count_ones() as i32;
                self.safe = compress(self.safe, keep);
                self.pinned = 0;
                self.adjacent = compress(self.adjacent & edges, keep);
                self.opposite = compress(self.opposite & edges, keep);
                self.n -= discard.count_ones() as usize;
                all = (1u32 << self.n) - 1;
            }
            let free = all & !self.safe;
            // A contains the first, third, ... vertex of every free opposite chain.
            let mut a = free & !(self.opposite << 1);
            let mut links = self.opposite & (self.opposite >> 1);
            let mut step = 2;
            while links != 0 {
                a |= (a & links) << step;
                links &= links >> step;
                step *= 2;
            }
            let b = free & !a;
            let odd_ends = a & !self.opposite;
            let odd = odd_ends.count_ones() as i32;
            let even_ends = b & !self.opposite;
            let even = even_ends.count_ones();
            let extra = self.mines - b.count_ones() as i32;
            if extra < 0 || extra > odd {
                return None;
            }
            // An isolated even opposite chain has two orientations of equal
            // mine count and no observation to separate them. Any policy can
            // win exactly one of the two for each winning outside layout.
            let mut ends = even_ends & !self.adjacent;
            let mut dead = 0;
            while ends != 0 {
                let end = ends.trailing_zeros();
                ends &= ends - 1;
                let below = (1 << end) - 1;
                let start = 32 - ((!self.opposite) & below).leading_zeros();
                if start == 0 || self.adjacent & (1 << (start - 1)) == 0 {
                    dead |= ((2u32 << end) - 1) ^ ((1 << start) - 1);
                }
            }
            if dead != 0 {
                let keep = all & !dead;
                self.adjacent = compress(self.adjacent, keep);
                self.opposite = compress(self.opposite, keep);
                self.safe = compress(self.safe, keep);
                self.n -= dead.count_ones() as usize;
                self.mines -= (dead.count_ones() / 2) as i32;
                continue;
            }
            if even == 0 && (extra == 0 || extra == odd) {
                return Some(1);
            }
            if odd > 0 && (extra == 0 || extra == odd) {
                let mut block = odd_ends;
                let mut links = self.opposite;
                let mut step = 1;
                while links != 0 {
                    block |= (block >> step) & links;
                    links &= links >> step;
                    step *= 2;
                }
                let mines = if extra == odd { a & block } else { b & block };
                self.pinned |= mines;
                self.safe |= block & !mines;
                continue;
            }
            return Some(binomial(odd as usize, extra as usize) << even);
        }
    }
    fn informative(&self, i: usize) -> bool {
        Self::neighbours(self.adjacent, 1 << i) & !self.safe != 0
    }
    fn key(&self) -> ((u128, i32), u32) {
        let mut chains = [0u128; LIMIT];
        let mut candidates = 0u32;
        let (mut start, mut k) = (0, 0);
        for end in 0..self.n {
            if self.edge(end) != CUT {
                continue;
            }
            let (mut a, mut b) = (1u128, 1u128);
            for j in start..=end {
                let rev = end - (j - start);
                a = (a << 3) | u128::from(self.edge(j) * 2 + ((self.safe >> j) & 1) as u8);
                let e = if rev == start {
                    CUT
                } else {
                    self.edge(rev - 1)
                };
                b = (b << 3) | u128::from(e * 2 + ((self.safe >> rev) & 1) as u8);
            }
            chains[k] = a.min(b);
            if !chains[..k].contains(&chains[k]) {
                let last = if a == b {
                    start + (end - start) / 2
                } else {
                    end
                };
                for j in start..=last {
                    if self.informative(j) {
                        candidates |= 1 << j;
                    }
                }
            }
            k += 1;
            start = end + 1;
        }
        chains[..k].sort_unstable();
        let mut hash = 1u128;
        for &chain in &chains[..k] {
            let bits = 127 - chain.leading_zeros();
            hash = (hash << bits) | (chain ^ (1u128 << bits));
        }
        ((hash, self.mines), candidates)
    }
}
fn binomial(n: usize, k: usize) -> u64 {
    let k = k.min(n - k);
    (0..k).fold(1, |v, i| v * (n - i) as u64 / (i + 1) as u64)
}
struct Solver {
    memo: HashMap<(u128, i32), u64>,
    work: i64,
}
impl Solver {
    fn click(&mut self, s: &Position, i: usize, minimum: u64, may_defer: bool) -> Result<u64, ()> {
        let degree = Position::neighbours(s.adjacent, 1 << i).count_ones() as usize;
        let mut branches = [None; 3];
        let (mut upper, mut count) = (0, 0);
        for d in 0..=degree {
            if let Some(mut child) = s.clicked(i, d) {
                if let Some(worlds) = child.normalize() {
                    upper += worlds;
                    branches[count] = Some((child, worlds));
                    count += 1;
                }
            }
        }
        if upper < minimum || may_defer && count < 2 {
            return Ok(0);
        }
        let mut wins = 0;
        for (child, size) in branches.into_iter().flatten() {
            let score = self.value(child, size)?;
            wins += score;
            upper -= size - score;
            if upper < minimum {
                return Ok(0);
            }
        }
        Ok(wins)
    }
    fn value(&mut self, s: Position, worlds: u64) -> Result<u64, ()> {
        if worlds <= 1 {
            return Ok(worlds);
        }
        let (key, mut candidates) = s.key();
        if let Some(&v) = self.memo.get(&key) {
            return Ok(v);
        }
        self.work -= 1;
        if self.work < 0 {
            return Err(());
        }
        let wins = if s.safe != 0 {
            let i = s.safe.trailing_zeros() as usize;
            self.click(&s, i, 1, false)?
        } else {
            let mut best = 1;
            while candidates != 0 {
                let i = candidates.trailing_zeros() as usize;
                candidates &= candidates - 1;
                best = best.max(self.click(&s, i, best + 1, true)?);
            }
            best
        };
        self.memo.insert(key, wins);
        Ok(wins)
    }
}

#[pyclass]
pub struct PathSearch {
    root: Position,
    index: Vec<usize>,
}
#[pyfunction]
pub fn path_search(masks: Vec<u64>, worlds: Vec<u64>) -> Option<PathSearch> {
    let n = masks.len();
    if n == 0 || n > LIMIT || worlds.is_empty() {
        return None;
    }
    let k = worlds[0].count_ones() as usize;
    if k > n || worlds.len() as u64 != binomial(n, k) {
        return None;
    }
    // Completeness is required, including for callers passing their own layout lists.
    let mut seen = HashSet::with_capacity(worlds.len());
    if worlds
        .iter()
        .any(|&w| w >> n != 0 || w.count_ones() as usize != k || !seen.insert(w))
    {
        return None;
    }
    for (i, &m) in masks.iter().enumerate() {
        if m >> n != 0 || m & (1 << i) != 0 || m.count_ones() > 2 {
            return None;
        }
        for (j, &other) in masks.iter().enumerate() {
            if (m >> j) & 1 != (other >> i) & 1 {
                return None;
            }
        }
    }
    let mut root = Position {
        n,
        mines: k as i32,
        safe: 0,
        pinned: 0,
        adjacent: 0,
        opposite: 0,
    };
    let mut index = vec![usize::MAX; n];
    let mut next = 0;
    for start in 0..n {
        if masks[start].count_ones() > 1 || index[start] != usize::MAX {
            continue;
        }
        let mut i = start;
        loop {
            index[i] = next;
            next += 1;
            let Some(j) = (0..n).find(|&j| masks[i] & (1 << j) != 0 && index[j] == usize::MAX)
            else {
                break;
            };
            root.adjacent |= 1 << (next - 1);
            i = j;
        }
    }
    (next == n).then_some(PathSearch { root, index })
}
#[pymethods]
impl PathSearch {
    fn compare(
        &self,
        first: usize,
        order: Vec<usize>,
        work: i64,
    ) -> Option<(usize, u64, u64, bool, i64)> {
        if first >= self.index.len() || order.iter().any(|&v| v >= self.index.len()) {
            return None;
        }
        let mut solver = Solver {
            memo: HashMap::new(),
            work,
        };
        let original = solver.click(&self.root, self.index[first], 1, false).ok()?;
        let (mut best, mut wins) = (first, original);
        for c in order {
            if c == first {
                continue;
            }
            let Ok(v) = solver.click(&self.root, self.index[c], wins + 1, false) else {
                return Some((best, original, wins, false, solver.work));
            };
            if v > wins {
                best = c;
                wins = v;
            }
        }
        Some((best, original, wins, true, solver.work))
    }
}
