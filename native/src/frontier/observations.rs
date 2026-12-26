//! Exact safe-digit events and post-reveal marginals, before a zero flood.
//! A zero's immediate neighbors are all certified safe. Their further flood
//! is evaluated by the search/continuation, not assumed in these statistics.
use super::count::{Posterior, FREE};
use super::grid::{bits, Cell, Grid, Public, FLAG, MAX};

const CLUES: usize = super::grid::DEGREE + 1;
pub(super) type Mass = [f64; CLUES];
pub(super) struct Outcomes {
    pub digit: Mass,
    pub hits: Vec<(Cell, Mass)>,
    pub outside: usize,
    pub outside_hits: Mass,
}

struct Bucket {
    used: usize,
    digit: usize,
    n: f64,
    hits: Vec<u32>,
}

type Terms = Vec<(usize, usize, f64)>;

fn product(terms: &Terms, next: &[Bucket], budget: usize) -> Terms {
    let mut result: Terms = Vec::with_capacity(terms.len() + next.len());
    for &(k, d, n) in terms {
        for b in next {
            let (mines, digit, ways) = (k + b.used, d + b.digit, n * b.n);
            if mines > budget {
                continue;
            }
            if let Some((_, _, total)) = result.iter_mut().find(|v| (v.0, v.1) == (mines, digit)) {
                *total += ways;
            } else {
                result.push((mines, digit, ways));
            }
        }
    }
    result
}

impl Posterior {
    pub fn outcomes(&self, grid: &Grid, board: &Public, center: Cell) -> Outcomes {
        let mut free_adjacent = Vec::with_capacity(8);
        let mut flags = 0;
        let mut neighbors = vec![0u64; self.components.len()];
        for &c in grid.neighbors(center) {
            if board.cells[c] == FLAG {
                flags += 1;
            } else if board.unknown(c) {
                if self.owner[c] == FREE {
                    free_adjacent.push(c);
                } else {
                    neighbors[self.owner[c]] |= 1 << self.local[c];
                }
            }
        }
        let close = free_adjacent.len();
        let outside = self.free.len() - close - usize::from(self.owner[center] == FREE);
        let mut factors = Vec::with_capacity(self.components.len());
        for (i, comp) in self.components.iter().enumerate() {
            let forbid = if i == self.owner[center] {
                1 << self.local[center]
            } else {
                0
            };
            let adj = neighbors[i];
            let mut buckets = Vec::new();
            for g in &comp.groups {
                if g.outside.is_none() {
                    continue;
                }
                if forbid | adj == 0 {
                    buckets.push(Bucket {
                        used: g.mines,
                        digit: 0,
                        n: g.masks.len() as f64,
                        hits: g.hits.clone(),
                    });
                    continue;
                }
                let mut indices = [usize::MAX; CLUES];
                for &m in &g.masks {
                    if m & forbid != 0 {
                        continue;
                    }
                    let d = (m & adj).count_ones() as usize;
                    if indices[d] == usize::MAX {
                        indices[d] = buckets.len();
                        buckets.push(Bucket {
                            used: g.mines,
                            digit: d,
                            n: 0.,
                            hits: vec![0; comp.cells.len()],
                        });
                    }
                    let b = &mut buckets[indices[d]];
                    b.n += 1.;
                    for j in bits(m) {
                        b.hits[j] += 1;
                    }
                }
            }
            factors.push(buckets);
        }
        let mut prefix = Vec::with_capacity(factors.len() + 1);
        prefix.push(vec![(0, flags, 1.)]);
        for factor in &factors {
            prefix.push(product(prefix.last().unwrap(), factor, board.left));
        }
        let mut digit = [0.; CLUES];
        let mut near_hits = [0.; CLUES];
        let mut outside_hits = [0.; CLUES];
        for &(k, d, n) in prefix.last().unwrap() {
            for x in 0..=close.min(board.left - k) {
                let y = board.left - k - x;
                let mass = n * grid.ways(close, x) * grid.ways(outside, y);
                digit[d + x] += mass;
                if close != 0 {
                    near_hits[d + x] += mass * x as f64 / close as f64;
                }
                if outside != 0 {
                    outside_hits[d + x] += if grid.n > 960 {
                        mass * (y as f64 / outside as f64)
                    } else {
                        mass * y as f64 / outside as f64
                    };
                }
            }
        }
        let mut hits = Vec::with_capacity(self.unknown.len() - outside);
        hits.extend(free_adjacent.iter().map(|&c| (c, near_hits)));
        for (i, comp) in self.components.iter().enumerate() {
            let mut rest = prefix[i].clone();
            for factor in &factors[i + 1..] {
                rest = product(&rest, factor, board.left);
            }
            let base = hits.len();
            hits.extend(comp.cells.iter().map(|&c| (c, [0.; CLUES])));
            for bucket in &factors[i] {
                let mut completion = [0.; CLUES];
                for &(k, d, n) in &rest {
                    if k + bucket.used > board.left {
                        continue;
                    }
                    let rem = board.left - k - bucket.used;
                    for x in 0..=close.min(rem) {
                        completion[d + bucket.digit + x] +=
                            n * grid.ways(close, x) * grid.ways(outside, rem - x);
                    }
                }
                for (j, &count) in bucket.hits.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    for (total, &mass) in hits[base + j].1.iter_mut().zip(&completion) {
                        *total += mass * f64::from(count);
                    }
                }
            }
        }
        hits.retain(|&(c, _)| c != center);
        Outcomes {
            digit,
            hits,
            outside,
            outside_hits,
        }
    }

    /// Probability of a conjunction of distinct hidden literals under the
    /// visible posterior. Used for ambiguity patterns, never for safe moves.
    pub fn probability(&self, grid: &Grid, left: usize, mines: &[Cell], safe: &[Cell]) -> f64 {
        let mut used = 0;
        let mut free = self.free.len();
        for &c in mines {
            if self.owner[c] == FREE {
                free -= 1;
                used += 1;
            }
        }
        for &c in safe {
            if self.owner[c] == FREE {
                free -= 1;
            }
        }
        if used > left {
            return 0.;
        }
        let mut ways = vec![(used, 1.)];
        for (i, comp) in self.components.iter().enumerate() {
            let mask = |cells: &[Cell]| {
                cells
                    .iter()
                    .filter(|&&c| self.owner[c] == i)
                    .fold(0u64, |m, &c| m | 1 << self.local[c])
            };
            let (on, off) = (mask(mines), mask(safe));
            let mut next = Vec::with_capacity(ways.len() + comp.groups.len());
            for g in &comp.groups {
                if g.outside.is_none() {
                    continue;
                }
                let count = if on | off == 0 {
                    g.masks.len()
                } else {
                    g.masks.iter().filter(|&&m| (m & (on | off)) == on).count()
                };
                if count == 0 {
                    continue;
                }
                for &(k, n) in &ways {
                    if k + g.mines > left {
                        continue;
                    }
                    if let Some((_, value)) = next.iter_mut().find(|(t, _)| *t == k + g.mines) {
                        *value += n * count as f64;
                    } else {
                        next.push((k + g.mines, n * count as f64));
                    }
                }
            }
            if next.is_empty() {
                return 0.;
            }
            ways = next;
        }
        super::count::completions(grid, &ways, free, left) / self.worlds
    }
}

/// Count the two orientations of a swap only when all clues outside the
/// swapped cells are identical. An outside cell able to distinguish the
/// orientations must itself be a mine. Ignore intersecting patterns when
/// accumulating scores: take the largest single witness, never sum risks.
pub(super) struct Ambiguity {
    pub paired: [f64; MAX],
    pub shield: [f64; MAX],
}

impl Ambiguity {
    pub fn find(grid: &Grid, board: &Public, post: &Posterior) -> Self {
        let mut out = Self {
            paired: [0.; MAX],
            shield: [0.; MAX],
        };
        let cols = grid.cols;
        for &i in &post.unknown {
            let (r, c) = (i / cols, i % cols);
            for &j in grid.neighbors(i) {
                if i >= j || !board.unknown(j) {
                    continue;
                }
                if post.owner[i] == FREE
                    && post.owner[j] == FREE
                    && grid.neighbors(i).len() == 8
                    && grid.neighbors(j).len() == 8
                    && !grid
                        .neighbors(i)
                        .iter()
                        .chain(grid.neighbors(j))
                        .any(|&n| board.cells[n] == FLAG)
                {
                    continue;
                }
                out.witness(grid, board, post, &[i], &[j]);
            }
            if r + 1 < grid.rows
                && c + 1 < cols
                && board.unknown(i + 1)
                && board.unknown(i + cols)
                && board.unknown(i + cols + 1)
            {
                let square = [i, i + 1, i + cols, i + cols + 1];
                if square.iter().any(|&j| post.owner[j] != FREE) {
                    out.witness(grid, board, post, &[i, i + cols + 1], &[i + 1, i + cols]);
                }
            }
        }
        out
    }

    fn witness(&mut self, grid: &Grid, board: &Public, post: &Posterior, a: &[Cell], b: &[Cell]) {
        let mut required = Vec::with_capacity(12);
        required.extend_from_slice(a);
        for &i in a.iter().chain(b) {
            for &j in grid.neighbors(i) {
                if board.cells[j] == FLAG || required.contains(&j) || b.contains(&j) {
                    continue;
                }
                let adjacent =
                    |x: &[Cell]| x.iter().filter(|k| grid.neighbors(j).contains(k)).count();
                if adjacent(a) != adjacent(b) {
                    if !board.unknown(j) {
                        return;
                    }
                    required.push(j);
                }
            }
        }
        // Skip remote, low-value patterns with many unconstrained blockers.
        if required[a.len()..]
            .iter()
            .filter(|&&c| post.owner[c] == FREE)
            .count()
            > 3
        {
            return;
        }
        let p = post.probability(grid, board.left, &required, b);
        if p > 0. {
            for &j in a.iter().chain(b) {
                self.paired[j] = self.paired[j].max(p);
            }
            for &j in &required[a.len()..] {
                self.shield[j] = self.shield[j].max(p);
            }
        }
    }
}
