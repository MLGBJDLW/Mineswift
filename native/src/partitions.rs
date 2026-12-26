use num_bigint::BigUint;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasher, DefaultHasher, Hash, Hasher};

type Plan = (usize, u64);
pub(crate) type Comparison = Option<(usize, u64, u64, bool)>;

#[derive(Clone, Default)]
struct KeyBuilder {
    zobrist: bool,
}
struct KeyHash {
    standard: DefaultHasher,
    zobrist: bool,
    key: u64,
    position: u64,
}
impl BuildHasher for KeyBuilder {
    type Hasher = KeyHash;
    fn build_hasher(&self) -> KeyHash {
        KeyHash {
            standard: DefaultHasher::new(),
            zobrist: self.zobrist,
            key: 0,
            position: 0,
        }
    }
}
impl Hasher for KeyHash {
    fn write(&mut self, bytes: &[u8]) {
        if !self.zobrist {
            self.standard.write(bytes);
            return;
        }
        for &v in bytes {
            self.position = self.position.wrapping_add(0x9e3779b97f4a7c15);
            if v == 0 {
                continue;
            }
            let mut x = self.position ^ u64::from(v);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            self.key ^= x ^ (x >> 31);
        }
    }
    fn finish(&self) -> u64 {
        if self.zobrist {
            self.key
        } else {
            self.standard.finish()
        }
    }
}

trait State: Eq + Hash + Clone + Send {
    fn from_words(words: &[u64]) -> Self;
    fn words(&self) -> Vec<u64>;
    fn count(&self) -> u64;
    fn overlap(&self, dense: &[u64]) -> u64;
    fn intersect(&self, dense: &[u64]) -> Self;
    fn included(&self, subset: &[u64], superset: &[u64]) -> bool;
}
impl<const W: usize> State for [u64; W] {
    fn from_words(words: &[u64]) -> Self {
        let mut result = [0; W];
        result[..words.len()].copy_from_slice(words);
        result
    }
    fn words(&self) -> Vec<u64> {
        self.to_vec()
    }
    fn count(&self) -> u64 {
        self.iter().map(|x| u64::from(x.count_ones())).sum()
    }
    fn overlap(&self, d: &[u64]) -> u64 {
        self.iter()
            .zip(d)
            .map(|(a, b)| u64::from((a & b).count_ones()))
            .sum()
    }
    fn intersect(&self, d: &[u64]) -> Self {
        let mut r = [0; W];
        for ((out, a), b) in r.iter_mut().zip(self).zip(d) {
            *out = a & b;
        }
        r
    }
    fn included(&self, subset: &[u64], superset: &[u64]) -> bool {
        self.iter()
            .zip(subset)
            .zip(superset)
            .all(|((&active, &a), &b)| active & a & !b == 0)
    }
}

// Small descendants of a large position retain only their occupied word indices.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Sparse(Vec<(usize, u64)>);
impl State for Sparse {
    fn from_words(w: &[u64]) -> Self {
        Self(
            w.iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v != 0)
                .collect(),
        )
    }
    fn words(&self) -> Vec<u64> {
        let mut words = vec![0; self.0.last().map_or(0, |v| v.0 + 1)];
        for &(i, v) in &self.0 {
            words[i] = v;
        }
        words
    }
    fn count(&self) -> u64 {
        self.0.iter().map(|&(_, v)| u64::from(v.count_ones())).sum()
    }
    fn overlap(&self, d: &[u64]) -> u64 {
        self.0
            .iter()
            .map(|&(i, v)| u64::from((v & d[i]).count_ones()))
            .sum()
    }
    fn intersect(&self, d: &[u64]) -> Self {
        Self(
            self.0
                .iter()
                .filter_map(|&(i, v)| {
                    let a = v & d[i];
                    (a != 0).then_some((i, a))
                })
                .collect(),
        )
    }
    fn included(&self, subset: &[u64], superset: &[u64]) -> bool {
        self.0
            .iter()
            .all(|&(i, active)| active & subset[i] & !superset[i] == 0)
    }
}

enum Bound {
    Exact(u64),
    Upper(u64),
}
struct Entry {
    plan: Option<Plan>,
    actions: Vec<(usize, Bound)>,
}
trait Backend: Send + Sync {
    fn enable_dominance(&mut self);
    fn compare(&mut self, first: usize, order: &[usize], words: &[u64], work: i64) -> Comparison;
    fn plans(&self) -> HashMap<BigUint, Plan>;
    fn lookup(&self, words: &[u64]) -> Option<Plan>;
    fn remaining(&self) -> i64;
}
struct Search<S> {
    stride: usize,
    // All safe and observation masks share one contiguous word arena.
    masks: Vec<u64>,
    groups: Vec<std::ops::Range<usize>>,
    entries: HashMap<S, Entry, KeyBuilder>,
    work: i64,
    dominance: bool,
}
impl<S: State> Search<S> {
    fn mask(&self, i: usize) -> &[u64] {
        &self.masks[i * self.stride..(i + 1) * self.stride]
    }
    fn spend(&mut self, n: usize) -> Result<(), ()> {
        self.work -= n as i64;
        if self.work < 0 {
            Err(())
        } else {
            Ok(())
        }
    }
    fn entry(&mut self, s: &S) -> &mut Entry {
        self.entries.entry(s.clone()).or_insert_with(|| Entry {
            plan: None,
            actions: Vec::new(),
        })
    }
    fn remember(&mut self, s: &S, cell: usize, bound: Bound) {
        let actions = &mut self.entry(s).actions;
        if let Some((_, v)) = actions.iter_mut().find(|(i, _)| *i == cell) {
            *v = bound;
        } else {
            actions.push((cell, bound));
        }
    }
    fn click(&mut self, cell: usize, s: &S, min: u64) -> Result<u64, ()> {
        if let Some((_, b)) = self
            .entries
            .get(s)
            .and_then(|e| e.actions.iter().find(|(i, _)| *i == cell))
        {
            match b {
                Bound::Exact(v) => return Ok(if *v >= min { *v } else { 0 }),
                Bound::Upper(v) if *v < min => return Ok(0),
                _ => (),
            }
        }
        let groups = self.groups[cell].clone();
        self.spend(groups.len())?;
        let mut upper = s.overlap(self.mask(cell));
        if upper < min {
            return Ok(0);
        }
        let mut children = Vec::new();
        for idx in groups {
            let child = s.intersect(self.mask(idx));
            let n = child.count();
            if n > 0 {
                children.push((n, child));
            }
        }
        children.sort_by_key(|(n, _)| *n);
        let mut wins = 0;
        for (size, child) in children {
            let v = self.value(&child, size)?;
            wins += v;
            upper -= size - v;
            if upper < min {
                self.remember(s, cell, Bound::Upper(upper));
                return Ok(0);
            }
        }
        self.remember(s, cell, Bound::Exact(wins));
        Ok(wins)
    }
    fn value(&mut self, s: &S, n: u64) -> Result<u64, ()> {
        if n <= 1 {
            return Ok(n);
        }
        if let Some((_, v)) = self.entries.get(s).and_then(|e| e.plan) {
            return Ok(v);
        }
        self.spend(self.groups.len())?;
        let mut chosen = None;
        let mut options = Vec::new();
        for cell in 0..self.groups.len() {
            let upper = s.overlap(self.mask(cell));
            if upper == 0 {
                continue;
            }
            if upper < n && chosen.is_none() {
                chosen = Some(cell);
            }
            let g = self.groups[cell].clone();
            if g.len() < 2 {
                continue;
            }
            self.spend(g.len())?;
            if g.map(|i| s.overlap(self.mask(i))).find(|&a| a > 0) == Some(upper) {
                continue;
            }
            if upper == n {
                let wins = self.click(cell, s, 1)?;
                self.entry(s).plan = Some((cell, wins));
                return Ok(wins);
            }
            options.push((upper, cell));
        }
        options.sort_unstable_by(|a, b| b.cmp(a));
        let mut wins = 1;
        for (k, &(upper, cell)) in options.iter().enumerate() {
            if upper <= wins {
                break;
            }
            if self.dominance
                && options[..k]
                    .iter()
                    .any(|&(_, other)| s.included(self.mask(cell), self.mask(other)))
            {
                continue;
            }
            let v = self.click(cell, s, wins + 1)?;
            if v > wins {
                wins = v;
                chosen = Some(cell);
            }
        }
        if let Some(c) = chosen {
            self.entry(s).plan = Some((c, wins));
        }
        Ok(wins)
    }
}
impl<S: State + Sync> Backend for Search<S> {
    fn enable_dominance(&mut self) {
        self.dominance = true;
    }
    fn compare(&mut self, first: usize, order: &[usize], words: &[u64], work: i64) -> Comparison {
        self.work = work;
        let s = S::from_words(words);
        let original = self.click(first, &s, 1).ok()?;
        let (mut best, mut wins) = (first, original);
        for (k, &c) in order.iter().enumerate() {
            if c == first || s.overlap(self.mask(c)) <= wins {
                continue;
            }
            if self.dominance
                && (s.included(self.mask(c), self.mask(first))
                    || order[..k]
                        .iter()
                        .any(|&other| s.included(self.mask(c), self.mask(other))))
            {
                continue;
            }
            let Ok(v) = self.click(c, &s, wins + 1) else {
                return Some((best, original, wins, false));
            };
            if v > wins {
                best = c;
                wins = v;
            }
        }
        Some((best, original, wins, true))
    }
    fn plans(&self) -> HashMap<BigUint, Plan> {
        self.entries
            .iter()
            .filter_map(|(s, e)| {
                e.plan.map(|p| {
                    let bytes: Vec<u8> = s.words().into_iter().flat_map(u64::to_le_bytes).collect();
                    (BigUint::from_bytes_le(&bytes), p)
                })
            })
            .collect()
    }
    fn lookup(&self, words: &[u64]) -> Option<Plan> {
        self.entries.get(&S::from_words(words)).and_then(|e| e.plan)
    }
    fn remaining(&self) -> i64 {
        self.work
    }
}

#[pyclass]
pub struct Partitions {
    backend: Box<dyn Backend>,
    cells: usize,
    stride: usize,
}
impl Partitions {
    /// A common leaf of a simulation fits in one machine word. Bypass
    /// arbitrary-precision integers and the generic Python constructors.
    pub(crate) fn solve_tiny(
        masks: &[u64],
        marked: &[u8],
        layouts: &[u64],
        degree: usize,
        first: usize,
        order: &[usize],
        work: i64,
    ) -> PyResult<Comparison> {
        let mut safe = vec![0u64; masks.len()];
        let mut groups = vec![Vec::new(); masks.len()];
        crate::visit_partitions(masks, marked, layouts, degree, |i, world, _, idx| {
            let bit = 1u64 << world;
            safe[i] |= bit;
            if groups[i].len() == idx {
                groups[i].push(0u64);
            }
            groups[i][idx] |= bit;
        })?;
        let mut ranges = Vec::with_capacity(masks.len());
        safe.reserve(groups.iter().map(Vec::len).sum());
        for group in groups {
            ranges.push(safe.len()..safe.len() + group.len());
            safe.extend(group);
        }
        let mut tree = Search::<[u64; 1]> {
            stride: 1,
            masks: safe,
            groups: ranges,
            entries: HashMap::with_hasher(KeyBuilder { zobrist: false }),
            work: 0,
            dominance: true,
        };
        let all = u64::MAX >> (64 - layouts.len());
        Ok(tree.compare(first, order, &[all], work))
    }

    pub(crate) fn solve_all(
        &mut self,
        first: usize,
        order: &[usize],
        worlds: usize,
        work: i64,
    ) -> Comparison {
        self.backend.enable_dominance();
        let mut words = vec![u64::MAX; worlds.div_ceil(64)];
        if worlds % 64 != 0 {
            *words.last_mut()? = (1 << (worlds % 64)) - 1;
        }
        self.backend.compare(first, order, &words, work)
    }
}

#[pymethods]
impl Partitions {
    #[new]
    #[pyo3(signature=(safe, groups, zobrist=false))]
    pub fn new(safe: Vec<BigUint>, groups: Vec<Vec<BigUint>>, zobrist: bool) -> PyResult<Self> {
        let cells = safe.len();
        if groups.len() != cells {
            return Err(PyValueError::new_err("inconsistent partitions"));
        }
        let stride = safe
            .iter()
            .map(|v| v.bits().div_ceil(64) as usize)
            .max()
            .unwrap_or(0)
            .max(1);
        let count = cells + groups.iter().map(Vec::len).sum::<usize>();
        let mut masks = Vec::with_capacity(count * stride);
        let mut append = |v: BigUint| {
            let start = masks.len();
            masks.extend(v.iter_u64_digits());
            masks.resize(start + stride, 0);
        };
        for s in safe {
            append(s);
        }
        let mut pos = cells;
        let mut ranges = Vec::new();
        for group in groups {
            ranges.push(pos..pos + group.len());
            pos += group.len();
            for g in group {
                if g.bits() > 64 * stride as u64 {
                    return Err(PyValueError::new_err("group outside universe"));
                }
                append(g);
            }
        }
        macro_rules! backend {
            ($s:ty) => {
                Box::new(Search::<$s> {
                    stride,
                    masks,
                    groups: ranges,
                    entries: HashMap::with_hasher(KeyBuilder { zobrist }),
                    work: 0,
                    dominance: false,
                })
            };
        }
        let backend: Box<dyn Backend> = match stride {
            1 => backend!([u64; 1]),
            2..=8 => backend!([u64; 8]),
            9..=32 => backend!([u64; 32]),
            _ => backend!(Sparse),
        };
        Ok(Self {
            cells,
            stride,
            backend,
        })
    }
    fn compare(
        &mut self,
        first: usize,
        order: Vec<usize>,
        f: BigUint,
        work: i64,
    ) -> PyResult<Comparison> {
        if first >= self.cells
            || order.iter().any(|&c| c >= self.cells)
            || f.bits() > 64 * self.stride as u64
        {
            return Err(PyValueError::new_err("invalid candidate or feasible set"));
        }
        Ok(self
            .backend
            .compare(first, &order, &f.to_u64_digits(), work))
    }
    fn plans(&self) -> HashMap<BigUint, Plan> {
        self.backend.plans()
    }
    fn lookup(&self, f: BigUint) -> Option<Plan> {
        if f.bits() > 64 * self.stride as u64 {
            return None;
        }
        self.backend.lookup(&f.to_u64_digits())
    }
    fn remaining(&self) -> i64 {
        self.backend.remaining()
    }
}
