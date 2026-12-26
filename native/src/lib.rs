use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap};
mod continuations;
mod frontier;
mod partitions;
mod path_search;
use partitions::Partitions;

type Hist = BTreeMap<usize, BigUint>;
type Key = Vec<i32>;
type Edge = (usize, Key);
type Observation = (u64, (u64, u64, u64, u64));
type RawConstraints = (Vec<(Vec<usize>, i32)>, Vec<usize>, Vec<usize>);
type PartitionMasks = (Vec<BigUint>, Vec<Vec<BigUint>>, Vec<Vec<BigUint>>);
type PartitionResult = (
    Partitions,
    Vec<BigUint>,
    Vec<Vec<BigUint>>,
    Vec<Vec<BigUint>>,
);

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

#[pyfunction]
fn raw_clues(
    data: &[u8],
    rows: usize,
    cols: usize,
    offsets: Vec<(isize, isize)>,
    strict: bool,
) -> PyResult<RawConstraints> {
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
fn fixed_worlds(cells: usize, mines: usize, expected: usize) -> PyResult<Vec<u64>> {
    if cells > 64 || mines > cells || expected > 1_000_000 {
        return Err(PyValueError::new_err("invalid fixed-cardinality family"));
    }
    let mut worlds = Vec::with_capacity(expected);
    let mut mask = (1u128 << mines) - 1;
    while mask < 1u128 << cells {
        if worlds.len() == expected {
            return Err(PyValueError::new_err("count mismatch"));
        }
        worlds.push(mask as u64);
        if mask == 0 {
            break;
        }
        let low = mask & mask.wrapping_neg();
        let next = low + mask;
        mask = next | ((next ^ mask) >> (low.trailing_zeros() + 2));
    }
    if worlds.len() != expected {
        return Err(PyValueError::new_err("count mismatch"));
    }
    Ok(worlds)
}

#[pyfunction]
fn make_parts(masks: Vec<u64>, marked: Vec<u8>, worlds: Vec<u64>) -> PyResult<PartitionMasks> {
    partition_clues(masks, marked, worlds, 8)
}

fn partition_clues(
    masks: Vec<u64>,
    marked: Vec<u8>,
    worlds: Vec<u64>,
    degree: usize,
) -> PyResult<PartitionMasks> {
    let n = masks.len();
    let words = worlds.len().div_ceil(32);
    if degree > 12 || n > 64 {
        return Err(PyValueError::new_err("invalid bitboard geometry"));
    }
    let mut safe = vec![vec![0u32; words]; n];
    let mut digits = vec![vec![vec![0u32; words]; degree + 1]; n];
    let mut groups = vec![Vec::<Vec<u32>>::new(); n];
    visit_partitions(&masks, &marked, &worlds, degree, |i, world, d, idx| {
        let word = world / 32;
        let bit = 1u32 << (world % 32);
        safe[i][word] |= bit;
        digits[i][d][word] |= bit;
        if idx == groups[i].len() {
            groups[i].push(vec![0u32; words]);
        }
        groups[i][idx][word] |= bit;
    })?;
    let convert = |rows: Vec<Vec<Vec<u32>>>| {
        rows.into_iter()
            .map(|row| row.into_iter().map(BigUint::new).collect())
            .collect()
    };
    Ok((
        safe.into_iter().map(BigUint::new).collect(),
        convert(groups),
        convert(digits),
    ))
}

/// Visit safe observation classes in order of first appearance. The small
/// search backend and Python both use the same zero-flood partition.
fn visit_partitions(
    masks: &[u64],
    marked: &[u8],
    worlds: &[u64],
    degree: usize,
    mut visit: impl FnMut(usize, usize, usize, usize),
) -> PyResult<()> {
    let n = masks.len();
    if n > 64
        || degree > 12
        || marked.len() != n
        || (n < 64 && masks.iter().chain(worlds).any(|v| v >> n != 0))
    {
        return Err(PyValueError::new_err("invalid bitboard geometry"));
    }
    let mut next = [0; 64];
    let mut indices = vec![None::<HashMap<Observation, usize>>; n];
    let mut direct = vec![[usize::MAX; 13]; n];
    for (world, &mines) in worlds.iter().enumerate() {
        let mut values = [0usize; 64];
        let mut planes = [0u64; 4];
        let mut zeros = 0;
        for i in 0..n {
            if mines & (1 << i) != 0 {
                continue;
            }
            let d = (masks[i] & mines).count_ones() as usize + marked[i] as usize;
            if d > degree {
                return Err(PyValueError::new_err("digit outside supported range"));
            }
            values[i] = d;
            if d == 0 {
                zeros |= 1 << i;
            }
            for (j, plane) in planes.iter_mut().enumerate() {
                *plane |= (((d >> j) & 1) as u64) << i;
            }
        }
        for i in 0..n {
            if mines & (1 << i) != 0 {
                continue;
            }
            let d = values[i];
            let idx = if d != 0 {
                if direct[i][d] == usize::MAX {
                    direct[i][d] = next[i];
                    next[i] += 1;
                }
                direct[i][d]
            } else {
                let mut flood = 1u64 << i;
                let mut pending = flood;
                while pending != 0 {
                    let j = pending.trailing_zeros() as usize;
                    pending &= pending - 1;
                    let new = masks[j] & !flood;
                    flood |= new;
                    pending |= new & zeros;
                }
                let key = (
                    flood,
                    (
                        planes[0] & flood,
                        planes[1] & flood,
                        planes[2] & flood,
                        planes[3] & flood,
                    ),
                );
                *indices[i]
                    .get_or_insert_with(HashMap::new)
                    .entry(key)
                    .or_insert_with(|| {
                        let g = next[i];
                        next[i] += 1;
                        g
                    })
            };
            visit(i, world, d, idx);
        }
    }
    Ok(())
}

#[pymodule]
fn _mineswift_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    frontier::register(m)?;
    m.add_function(wrap_pyfunction!(continuations::terminal_labels, m)?)?;
    m.add_function(wrap_pyfunction!(raw_clues, m)?)?;
    m.add_function(wrap_pyfunction!(make_parts, m)?)?;
    m.add_function(wrap_pyfunction!(build_partitions, m)?)?;
    m.add_function(wrap_pyfunction!(path_search::path_search, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_worlds, m)?)?;
    m.add_function(wrap_pyfunction!(linear_pins, m)?)?;
    m.add_function(wrap_pyfunction!(components, m)?)?;
    m.add_function(wrap_pyfunction!(observations, m)?)?;
    m.add_class::<Contour>()?;
    m.add_class::<Partitions>()?;
    Ok(())
}

#[pyfunction]
fn build_partitions(
    masks: Vec<u64>,
    marked: Vec<u8>,
    worlds: Vec<u64>,
    zobrist: bool,
) -> PyResult<PartitionResult> {
    let (safe, groups, digits) = make_parts(masks, marked, worlds)?;
    let tree = Partitions::new(safe.clone(), groups.clone(), zobrist)?;
    Ok((tree, safe, groups, digits))
}
