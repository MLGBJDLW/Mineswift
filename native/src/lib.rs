use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap};

type Hist = BTreeMap<usize, BigUint>;
type Key = Vec<i32>;
type Edge = (usize, Key);
type Observation = (u64, (u64, u64, u64, u64));

#[pyfunction]
fn linear_pins(cells: Vec<Vec<usize>>, needs: Vec<i32>) -> PyResult<BTreeMap<usize, u8>> {
    if cells.len() != needs.len() {
        return Err(PyValueError::new_err("mismatched equations"));
    }
    let mut rows: Vec<(BTreeMap<usize, BigInt>, BigInt)> = cells
        .iter()
        .zip(needs)
        .map(|(s, k)| {
            (
                s.iter().map(|i| (*i, BigInt::one())).collect(),
                BigInt::from(k),
            )
        })
        .collect();
    let columns: std::collections::BTreeSet<_> = cells.into_iter().flatten().collect();
    let mut pivot = 0;
    for col in columns {
        let Some(next) = (pivot..rows.len()).find(|&j| rows[j].0.contains_key(&col)) else {
            continue;
        };
        rows.swap(pivot, next);
        let (base, b) = rows[pivot].clone();
        let scale = &base[&col];
        for (j, (row, rhs)) in rows.iter_mut().enumerate() {
            if j == pivot {
                continue;
            }
            let Some(factor) = row.get(&col).cloned() else {
                continue;
            };
            for v in row.values_mut() {
                *v *= scale;
            }
            for (i, v) in &base {
                *row.entry(*i).or_default() -= &factor * v;
            }
            row.retain(|_, v| !v.is_zero());
            *rhs = &*rhs * scale - &factor * &b;
            let gcd = row.values().fold(rhs.abs(), |g, v| g.gcd(v));
            if gcd > BigInt::one() {
                for v in row.values_mut() {
                    *v /= &gcd;
                }
                *rhs /= gcd;
            }
        }
        pivot += 1;
        if pivot == rows.len() {
            break;
        }
    }
    let mut pins = BTreeMap::new();
    for (row, rhs) in rows {
        let low: BigInt = row.values().filter(|v| v.is_negative()).sum();
        let high: BigInt = row.values().filter(|v| v.is_positive()).sum();
        let divisor = row.values().fold(BigInt::zero(), |g, v| g.gcd(v));
        if rhs < low || rhs > high || (!divisor.is_zero() && !rhs.is_multiple_of(&divisor)) {
            return Err(PyValueError::new_err("inconsistent binary linear system"));
        }
        if rhs == low || rhs == high {
            for (i, v) in row {
                let value = u8::from(v.is_positive() == (rhs == high));
                if pins.insert(i, value).is_some_and(|prior| prior != value) {
                    return Err(PyValueError::new_err("conflicting binary pins"));
                }
            }
        }
    }
    Ok(pins)
}

#[pyfunction]
fn components(cells: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    fn root(parent: &mut [usize], mut n: usize) -> usize {
        while parent[n] != n {
            parent[n] = parent[parent[n]];
            n = parent[n];
        }
        n
    }
    let mut parent: Vec<_> = (0..cells.len()).collect();
    let mut seen = HashMap::new();
    for (j, row) in cells.iter().enumerate() {
        for &cell in row {
            if let Some(&other) = seen.get(&cell) {
                let a = root(&mut parent, j);
                let b = root(&mut parent, other);
                parent[a] = b;
            } else {
                seen.insert(cell, j);
            }
        }
    }
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for j in 0..cells.len() {
        groups.entry(root(&mut parent, j)).or_default().push(j);
    }
    let mut result: Vec<_> = groups.into_values().collect();
    result.sort_by_key(|g| g[0]);
    result
}

#[pyclass]
struct Contour {
    order: Vec<usize>,
    root: Key,
    suffix: Vec<HashMap<Key, Hist>>,
    edges: Vec<HashMap<Key, Vec<Edge>>>,
    states: usize,
}

#[pymethods]
impl Contour {
    #[new]
    fn new(
        order: Vec<usize>,
        touches: Vec<Vec<(usize, i32)>>,
        needs: Key,
        limit: usize,
    ) -> PyResult<Self> {
        let n = order.len();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        if sorted != (0..n).collect::<Vec<_>>()
            || touches.len() != n
            || touches.iter().flatten().any(|(j, _)| *j >= needs.len())
        {
            return Err(PyValueError::new_err("invalid contour ordering"));
        }
        let mut live = vec![needs.clone()];
        let mut edges = Vec::with_capacity(n);
        let mut states = 0;
        for touched in touches {
            states += live.len();
            if states > limit {
                return Err(PyRuntimeError::new_err("contour budget"));
            }
            let mut next = std::collections::HashSet::new();
            let mut layer = HashMap::new();
            for key in live {
                let mut branch = Vec::new();
                for bit in 0..=1 {
                    if touched
                        .iter()
                        .any(|&(j, left)| !(0..=left).contains(&(key[j] - bit)))
                    {
                        continue;
                    }
                    let mut child = key.clone();
                    for &(j, _) in &touched {
                        child[j] -= bit;
                    }
                    next.insert(child.clone());
                    branch.push((bit as usize, child));
                }
                layer.insert(key, branch);
            }
            live = next.into_iter().collect();
            edges.push(layer);
        }
        let mut suffix = vec![HashMap::new(); n + 1];
        suffix[n].insert(vec![0; needs.len()], Hist::from([(0, BigUint::one())]));
        for i in (0..n).rev() {
            for (key, branch) in &edges[i] {
                let mut h = Hist::new();
                for (bit, child) in branch {
                    if let Some(tail) = suffix[i + 1].get(child) {
                        for (k, v) in tail {
                            *h.entry(k + bit).or_default() += v;
                        }
                    }
                }
                if !h.is_empty() {
                    suffix[i].insert(key.clone(), h);
                }
            }
        }
        if !suffix[0].contains_key(&needs) {
            return Err(PyValueError::new_err("no feasible layout"));
        }
        Ok(Self {
            order,
            root: needs,
            suffix,
            edges,
            states,
        })
    }
    fn histogram(&self) -> Hist {
        self.suffix[0][&self.root].clone()
    }
    fn marginals(&self) -> (Vec<Hist>, usize) {
        let mut hits = vec![Hist::new(); self.order.len()];
        let mut prefix = HashMap::from([(self.root.clone(), Hist::from([(0, BigUint::one())]))]);
        for (j, &i) in self.order.iter().enumerate() {
            let mut next = HashMap::<Key, Hist>::new();
            for (key, h) in prefix {
                for (bit, child) in &self.edges[j][&key] {
                    if let Some(tail) = self.suffix[j + 1].get(child) {
                        let target = next.entry(child.clone()).or_default();
                        for (k, v) in &h {
                            *target.entry(k + bit).or_default() += v;
                            if *bit == 1 {
                                for (s, w) in tail {
                                    *hits[i].entry(k + 1 + s).or_default() += v * w;
                                }
                            }
                        }
                    }
                }
            }
            prefix = next;
        }
        (hits, self.states)
    }
    fn unrank(&self, mut mines: usize, mut ticket: BigUint) -> PyResult<BigUint> {
        if !self.suffix[0][&self.root]
            .get(&mines)
            .is_some_and(|count| ticket < *count)
        {
            return Err(PyValueError::new_err("ticket outside mine-count bucket"));
        }
        let mut key = &self.root;
        let mut mask = BigUint::zero();
        for (j, &i) in self.order.iter().enumerate() {
            for (bit, child) in &self.edges[j][key] {
                if *bit > mines {
                    continue;
                }
                if let Some(n) = self.suffix[j + 1]
                    .get(child)
                    .and_then(|h| h.get(&(mines - bit)))
                {
                    if ticket < *n {
                        if *bit == 1 {
                            mask.set_bit(i as u64, true);
                        }
                        mines -= bit;
                        key = child;
                        break;
                    }
                    ticket -= n;
                }
            }
        }
        Ok(mask)
    }
}

#[pyfunction]
fn observations(
    masks: Vec<u64>,
    marked: Vec<u8>,
    worlds: Vec<u64>,
) -> PyResult<Vec<Vec<Observation>>> {
    let n = masks.len();
    let allowed = if n == 64 {
        u64::MAX
    } else if n < 64 {
        (1u64 << n) - 1
    } else {
        0
    };
    if n > 64 || n != marked.len() || masks.iter().chain(&worlds).any(|m| m & !allowed != 0) {
        return Err(PyValueError::new_err("invalid bitboard geometry"));
    }
    Ok(worlds
        .into_iter()
        .map(|mines| {
            let mut planes = [0u64; 4];
            let mut zeros = 0u64;
            for (i, (&mask, &flags)) in masks.iter().zip(&marked).enumerate() {
                let d = (mask & mines).count_ones() + flags as u32;
                if d == 0 {
                    zeros |= 1 << i;
                }
                for (b, p) in planes.iter_mut().enumerate() {
                    if d & (1 << b) != 0 {
                        *p |= 1 << i;
                    }
                }
            }
            (0..n)
                .map(|i| {
                    let mut flood = 1u64 << i;
                    let mut pending = flood & zeros & !mines;
                    while pending != 0 {
                        let j = pending.trailing_zeros() as usize;
                        pending &= pending - 1;
                        let new = masks[j] & !flood;
                        flood |= new;
                        pending |= new & zeros;
                    }
                    (
                        flood,
                        (
                            planes[0] & flood,
                            planes[1] & flood,
                            planes[2] & flood,
                            planes[3] & flood,
                        ),
                    )
                })
                .collect()
        })
        .collect())
}

type Plan = (usize, u64);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn colliding_world_sets_retain_their_exact_plans() {
        let mut table = Zobrist::new(16);
        table.table.fill([0; 16]);
        let a = BigUint::from(9u8);
        let b = BigUint::from(11u8);
        table.insert(&a, (2, 1));
        table.insert(&b, (3, 2));
        assert_eq!(table.get(&a), Some((2, 1)));
        assert_eq!(table.get(&b), Some((3, 2)));
        assert_eq!(table.get(&BigUint::from(10u8)), None);
    }
}

struct Zobrist {
    table: Vec<[u64; 16]>,
    entries: HashMap<u64, Vec<(BigUint, Plan)>>,
}
impl Zobrist {
    fn basis(index: usize) -> u64 {
        let mut x = (index as u64).wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn new(worlds: usize) -> Self {
        let table = (0..worlds.div_ceil(4))
            .map(|j| {
                let mut row = [0u64; 16];
                for b in 1usize..16 {
                    row[b] = row[b & (b - 1)] ^ Self::basis(4 * j + b.trailing_zeros() as usize);
                }
                row
            })
            .collect();
        Self {
            table,
            entries: HashMap::new(),
        }
    }
    fn signature(&self, key: &BigUint) -> u64 {
        let mut hash = 0;
        for (word, mut bits) in key.iter_u64_digits().enumerate() {
            let mut j = 16 * word;
            while bits != 0 {
                let part = (bits & 15) as usize;
                if let Some(row) = self.table.get(j) {
                    hash ^= row[part];
                } else {
                    for b in 0..4 {
                        if part & (1 << b) != 0 {
                            hash ^= Self::basis(4 * j + b);
                        }
                    }
                }
                bits >>= 4;
                j += 1;
            }
        }
        hash
    }
    fn get(&self, key: &BigUint) -> Option<Plan> {
        self.entries
            .get(&self.signature(key))?
            .iter()
            .find(|(worlds, _)| worlds == key)
            .map(|(_, p)| *p)
    }
    fn insert(&mut self, key: &BigUint, plan: Plan) {
        let signature = self.signature(key);
        self.entries
            .entry(signature)
            .or_default()
            .push((key.clone(), plan));
    }
}

#[pyclass]
struct Partitions {
    safe: Vec<BigUint>,
    groups: Vec<Vec<BigUint>>,
    memo: HashMap<BigUint, (usize, u64)>,
    zobrist: Option<Zobrist>,
    work: i64,
}
impl Partitions {
    fn remember(&mut self, key: &BigUint, plan: Plan) {
        if let Some(z) = &mut self.zobrist {
            z.insert(key, plan);
        } else {
            self.memo.insert(key.clone(), plan);
        }
    }
    fn spend(&mut self, n: usize) -> Result<(), ()> {
        self.work -= n as i64;
        if self.work < 0 {
            Err(())
        } else {
            Ok(())
        }
    }
    fn click(&mut self, cell: usize, f: &BigUint, minimum: u64) -> Result<u64, ()> {
        self.spend(self.groups[cell].len())?;
        let upper = (&self.safe[cell] & f).count_ones();
        if upper < minimum {
            return Ok(0);
        }
        let mut allowance = upper - minimum;
        let mut children: Vec<_> = self.groups[cell]
            .iter()
            .map(|g| g & f)
            .filter(|g| !g.is_zero())
            .collect();
        children.sort_by_key(BigUint::count_ones);
        let mut wins = 0;
        for child in children {
            let size = child.count_ones();
            let score = self.value(&child)?;
            if size - score > allowance {
                return Ok(0);
            }
            allowance -= size - score;
            wins += score;
        }
        Ok(wins)
    }
    fn value(&mut self, f: &BigUint) -> Result<u64, ()> {
        if f.count_ones() <= 1 {
            return Ok(f.count_ones());
        }
        let cached = match &self.zobrist {
            Some(z) => z.get(f),
            None => self.memo.get(f).copied(),
        };
        if let Some((_, w)) = cached {
            return Ok(w);
        }
        self.spend(self.safe.len())?;
        let mut choices = Vec::new();
        let mut action = None;
        let mut wins = 1;
        for c in 0..self.safe.len() {
            let s = &self.safe[c] & f;
            if s.is_zero() {
                continue;
            }
            if s != *f && action.is_none() {
                action = Some(c);
            }
            if self.groups[c].len() < 2 {
                continue;
            }
            self.spend(self.groups[c].len())?;
            if self.groups[c].iter().map(|g| g & f).find(|g| !g.is_zero()) == Some(s.clone()) {
                continue;
            }
            if s == *f {
                wins = self.click(c, f, 1)?;
                self.remember(f, (c, wins));
                return Ok(wins);
            }
            choices.push((s.count_ones(), c));
        }
        choices.sort_unstable_by(|a, b| b.cmp(a));
        for (upper, c) in choices {
            if upper <= wins {
                break;
            }
            let score = self.click(c, f, wins + 1)?;
            if score > wins {
                action = Some(c);
                wins = score;
            }
        }
        if let Some(c) = action {
            self.remember(f, (c, wins));
        }
        Ok(wins)
    }
}
#[pymethods]
impl Partitions {
    #[new]
    #[pyo3(signature=(safe, groups, zobrist=false))]
    fn new(safe: Vec<BigUint>, groups: Vec<Vec<BigUint>>, zobrist: bool) -> PyResult<Self> {
        if safe.len() != groups.len() {
            return Err(PyValueError::new_err("inconsistent partitions"));
        }
        let table = zobrist
            .then(|| Zobrist::new(safe.iter().map(|m| m.bits() as usize).max().unwrap_or(0)));
        Ok(Self {
            safe,
            groups,
            memo: HashMap::new(),
            zobrist: table,
            work: 0,
        })
    }
    fn compare(
        &mut self,
        first: usize,
        order: Vec<usize>,
        f: BigUint,
        work: i64,
    ) -> PyResult<Option<(usize, u64, u64, bool)>> {
        if first >= self.safe.len() || order.iter().any(|&c| c >= self.safe.len()) {
            return Err(PyValueError::new_err("bad candidate"));
        }
        self.work = work;
        let Ok(original) = self.click(first, &f, 1) else {
            return Ok(None);
        };
        let mut best = first;
        let mut wins = original;
        for c in order {
            if c == first || (&self.safe[c] & &f).count_ones() <= wins {
                continue;
            }
            let Ok(score) = self.click(c, &f, wins + 1) else {
                return Ok(Some((best, original, wins, false)));
            };
            if score > wins {
                best = c;
                wins = score;
            }
        }
        Ok(Some((best, original, wins, true)))
    }
    fn plans(&self) -> HashMap<BigUint, (usize, u64)> {
        match &self.zobrist {
            Some(z) => z.entries.values().flatten().cloned().collect(),
            None => self.memo.clone(),
        }
    }
    fn remaining(&self) -> i64 {
        self.work
    }
}

#[pyfunction]
fn raw_clues(
    data: &[u8],
    rows: usize,
    cols: usize,
    offsets: Vec<(isize, isize)>,
    strict: bool,
) -> PyResult<(Vec<(Vec<usize>, i32)>, Vec<usize>, Vec<usize>)> {
    if rows.checked_mul(cols) != Some(data.len()) {
        return Err(PyValueError::new_err("invalid board shape"));
    }
    let values: Vec<_> = data.iter().map(|&v| v as i8).collect();
    if strict
        && values
            .iter()
            .any(|&v| v < -3 || i32::from(v) > offsets.len() as i32)
    {
        return Err(PyValueError::new_err(
            "unreadable cell or digit outside the selected rules",
        ));
    }
    let mut touched = vec![false; data.len()];
    let mut pins = vec![-1; data.len()];
    let mut clues = Vec::new();
    for (i, &v) in values.iter().enumerate() {
        if v < 0 {
            continue;
        }
        let mut cells = Vec::new();
        let mut need = i32::from(v);
        for &(dr, dc) in &offsets {
            let r = (i / cols) as isize + dr;
            let c = (i % cols) as isize + dc;
            if r < 0 || c < 0 || r >= rows as isize || c >= cols as isize {
                continue;
            }
            let j = r as usize * cols + c as usize;
            match values[j] {
                -2 => need -= 1,
                -1 | -3 => {
                    cells.push(j);
                    touched[j] = true;
                }
                _ => (),
            }
        }
        if strict {
            if need < 0 || need > cells.len() as i32 {
                return Err(PyValueError::new_err(format!(
                    "clue at ({}, {}) needs {} mines among {} cells",
                    i / cols,
                    i % cols,
                    need,
                    cells.len()
                )));
            }
            if need == 0 || need == cells.len() as i32 {
                let bit = i8::from(need != 0);
                for &j in &cells {
                    if pins[j] >= 0 && pins[j] != bit {
                        return Err(PyValueError::new_err(
                            "two clues force opposite values on a cell",
                        ));
                    }
                    pins[j] = bit;
                }
            }
        }
        if !cells.is_empty() {
            clues.push((cells, need));
        }
    }
    let frontier = (0..data.len()).filter(|&i| touched[i]).collect();
    let outside = (0..data.len())
        .filter(|&i| !touched[i] && matches!(values[i], -1 | -3))
        .collect();
    Ok((clues, frontier, outside))
}

#[pyfunction]
fn make_parts(
    masks: Vec<u64>,
    marked: Vec<u8>,
    worlds: Vec<u64>,
) -> PyResult<(Vec<BigUint>, Vec<Vec<BigUint>>, Vec<Vec<BigUint>>)> {
    let n = masks.len();
    let mut safe = vec![BigUint::zero(); n];
    let mut digits = vec![vec![BigUint::zero(); 9]; n];
    let mut groups = vec![Vec::<BigUint>::new(); n];
    let mut indices = vec![HashMap::<Observation, usize>::new(); n];
    for (start, batch) in worlds.chunks(128).enumerate() {
        let rows = observations(masks.clone(), marked.clone(), batch.to_vec())?;
        for (j, row) in rows.into_iter().enumerate() {
            let w = (start * 128 + j) as u64;
            for (i, key) in row.into_iter().enumerate() {
                if batch[j] & (1 << i) != 0 {
                    continue;
                }
                safe[i].set_bit(w, true);
                let (a, b, c, d) = key.1;
                let value = (((a >> i) & 1)
                    | (((b >> i) & 1) << 1)
                    | (((c >> i) & 1) << 2)
                    | (((d >> i) & 1) << 3)) as usize;
                if value >= 9 {
                    return Err(PyValueError::new_err("digit outside supported range"));
                }
                digits[i][value].set_bit(w, true);
                let idx = indices[i].entry(key).or_insert_with(|| {
                    groups[i].push(BigUint::zero());
                    groups[i].len() - 1
                });
                groups[i][*idx].set_bit(w, true);
            }
        }
    }
    Ok((safe, groups, digits))
}

#[pymodule]
fn _mineswift_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(raw_clues, m)?)?;
    m.add_function(wrap_pyfunction!(make_parts, m)?)?;
    m.add_function(wrap_pyfunction!(linear_pins, m)?)?;
    m.add_function(wrap_pyfunction!(components, m)?)?;
    m.add_function(wrap_pyfunction!(observations, m)?)?;
    m.add_class::<Contour>()?;
    m.add_class::<Partitions>()?;
    Ok(())
}
