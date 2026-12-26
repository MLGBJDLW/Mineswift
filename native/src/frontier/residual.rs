//! Exact endgames represented by residual mine placements, not screenshot histories.
//! Every remaining layout has weight one. A cut-off never supplies a score.
use super::count::Posterior;
use super::grid::bits;
use super::grid::{Cell, Grid, Public, Result, MAX};
use std::collections::HashMap;

/// Cell, baseline wins, improved wins, work spent and global optimality.
pub(super) type Review = (Cell, usize, usize, usize, bool);

struct Search<'a> {
    adjacency: &'a [u64],
    solved: HashMap<Box<[u64]>, (usize, bool)>,
    work: usize,
    // A fully compared alternative survives a later budget stop. A
    // partial subtree on either side can never seed this record.
    improvement: Option<(usize, usize, usize)>,
}

fn live_mask(n: usize) -> u64 {
    u64::MAX >> (64 - n)
}

impl Search<'_> {
    #[inline]
    fn spend(&mut self, n: usize) -> Option<()> {
        self.work = self.work.checked_sub(n)?;
        Some(())
    }

    /// Expose all the guaranteed safe cells before a new guess. A known
    /// mine adds a constant to each touching clue, so removing it cannot
    /// change the partition into different observations. Guaranteed cells
    /// include every cell in the zero flood. New guarantees are processed
    /// within each child until the state is closed.
    fn reveal(&mut self, active: u64, layouts: &[u64], minimum: usize) -> Option<usize> {
        let n = layouts.len();
        if n < minimum {
            return Some(0);
        }
        if n < 2 {
            return Some(n);
        }
        self.spend(n)?;
        let mut any = 0;
        let mut common = active;
        for &row in layouts {
            any |= row;
            common &= row;
        }
        let mut safe = active & !any;
        let live = any & !common;
        debug_assert!(live != 0);
        while safe != 0 {
            let i = safe.trailing_zeros() as usize;
            safe &= safe - 1;
            let adj = self.adjacency[i] & live;
            if adj == 0 || adj == live {
                continue;
            }
            let first = (layouts[0] & adj).count_ones();
            if layouts[1..]
                .iter()
                .all(|&m| (m & adj).count_ones() == first)
            {
                continue;
            }
            if n == 2 {
                return Some(2);
            }
            self.spend(n)?;
            let mut buckets: [Vec<u64>; 13] = std::array::from_fn(|_| Vec::new());
            for &m in layouts {
                buckets[(m & adj).count_ones() as usize].push(m & live);
            }
            let mut wins = 0;
            let mut ceiling = n;
            for child in buckets.iter().filter(|v| !v.is_empty()) {
                let need = minimum.saturating_sub(ceiling - child.len());
                let value = self.reveal(live | safe, child, need)?;
                wins += value;
                ceiling -= child.len() - value;
                if ceiling < minimum {
                    return Some(0);
                }
            }
            return Some(wins);
        }
        if n == 2 {
            return Some(1);
        }
        if common != 0 {
            let clean: Vec<_> = layouts.iter().map(|&r| r & live).collect();
            self.value(live, &clean, minimum)
        } else {
            self.value(live, layouts, minimum)
        }
    }

    /// Factoring is legal only after the numerical Cartesian-product
    /// identity has been proved, and only without cross-factor adjacency.
    fn factor(&mut self, live: u64, rows: &[u64], minimum: usize) -> Option<Option<usize>> {
        let n = rows.len();
        if n < 8 || live.count_ones() < 5 {
            return Some(None);
        }
        let mut unseen = live;
        while unseen != 0 {
            let mut component = 0;
            let mut todo = unseen.isolate_lowest_one();
            while todo != 0 {
                let bit = todo.isolate_lowest_one();
                let i = bit.trailing_zeros() as usize;
                component |= bit;
                unseen &= !bit;
                todo = (todo | self.adjacency[i]) & unseen;
            }
            if component == live {
                break;
            }
            self.spend(n)?;
            let projection = |bits: u64| {
                let mut v: Vec<_> = rows.iter().map(|&r| r & bits).collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            let other = live ^ component;
            let left = projection(component);
            if left.len() < 2 || left.len() >= n || !n.is_multiple_of(left.len()) {
                continue;
            }
            let right = projection(other);
            if left.len() * right.len() == n {
                let a = self.value(component, &left, minimum.div_ceil(right.len()))?;
                if a == 0 || a * right.len() < minimum {
                    return Some(Some(0));
                }
                let b = self.value(other, &right, minimum.div_ceil(a))?;
                return Some(Some(a * b));
            }
        }
        Some(None)
    }

    fn value(&mut self, live: u64, rows: &[u64], minimum: usize) -> Option<usize> {
        if rows.len() <= 2 {
            return Some(1);
        }
        if minimum >= rows.len() {
            return Some(0);
        }
        if let Some(&(v, exact)) = self.solved.get(rows) {
            if exact {
                return Some(v);
            }
            if v < minimum {
                return Some(0);
            }
        }
        let required = minimum.max(1);
        let best = if let Some(product) = self.factor(live, rows, required)? {
            product
        } else {
            self.choose(live, rows, None, required)?.1
        };
        self.spend(rows.len() + 4)?;
        if best >= required {
            self.solved.insert(rows.into(), (best, true));
            Some(best)
        } else {
            self.solved.insert(rows.into(), (required - 1, false));
            Some(0)
        }
    }

    fn click(&mut self, live: u64, rows: &[u64], i: usize, min: usize) -> Option<usize> {
        let bit = 1 << i;
        let adj = self.adjacency[i] & live;
        let mut branches: [Vec<u64>; 13] = std::array::from_fn(|_| Vec::new());
        let mut bound = 0;
        for &m in rows {
            if m & bit == 0 {
                branches[(m & adj).count_ones() as usize].push(m);
                bound += 1;
            }
        }
        if bound < min {
            return Some(0);
        }
        let mut wins = 0;
        // A mine under this click loses immediately. For every surviving
        // number the center is now a known safe witness, already exposed.
        for group in branches.iter().filter(|b| !b.is_empty()) {
            let needed = min.saturating_sub(bound - group.len());
            let value = self.reveal(live & !bit, group, needed)?;
            wins += value;
            bound -= group.len() - value;
            if bound < min {
                return Some(0);
            }
        }
        Some(wins)
    }

    fn choose(
        &mut self,
        live: u64,
        rows: &[u64],
        preferred: Option<usize>,
        required: usize,
    ) -> Option<(usize, usize, usize)> {
        self.spend(rows.len() * (1 + rows[0].count_ones() as usize))?;
        let mut chosen = preferred.unwrap_or(live.trailing_zeros() as usize);
        let original = if preferred.is_some() {
            self.click(live, rows, chosen, 1)?
        } else {
            1
        };
        let mut best = original.max(required.saturating_sub(1));
        if best + 1 >= rows.len() {
            return Some((chosen, best, original));
        }
        let mut hits = [0usize; 64];
        for &m in rows {
            for i in bits(m) {
                hits[i] += 1;
            }
        }
        let mut options = Vec::new();
        for i in bits(live) {
            if Some(i) == preferred {
                continue;
            }
            let upper = rows.len() - hits[i];
            if upper <= best {
                continue;
            }
            self.spend(rows.len())?;
            let bit = 1u64 << i;
            let adj = self.adjacency[i] & live;
            let mut digits = 0u16;
            let mut possible = 0;
            for &m in rows {
                if m & bit == 0 {
                    possible |= m;
                    digits |= 1 << (m & adj).count_ones();
                }
            }
            // An uninformative click can be postponed. If another cell
            // survives on every one of these layouts, it can go first.
            if digits.count_ones() < 2 {
                continue;
            }
            options.push((upper, digits.count_ones(), i, live & !possible));
        }
        options.sort_unstable_by(|a, b| b.cmp(a));
        let mut considered = preferred.map_or(0, |i| 1u64 << i);
        for (upper, _, i, implied) in options {
            if upper <= best {
                break;
            }
            if implied & considered != 0 {
                continue;
            }
            considered |= 1 << i;
            let score = self.click(live, rows, i, best + 1)?;
            if score > best {
                best = score;
                chosen = i;
                if preferred.is_some() {
                    self.improvement = Some((chosen, original, best));
                }
            }
        }
        Some((chosen, best, original))
    }
}

pub(super) fn solve(
    adjacency: &[u64],
    mut layouts: Vec<u64>,
    preferred: usize,
    work: usize,
) -> Option<Review> {
    if layouts.is_empty()
        || adjacency.is_empty()
        || adjacency.len() > 64
        || preferred >= adjacency.len()
    {
        return None;
    }
    let active = live_mask(adjacency.len());
    let mut possible = 0;
    let mut fixed = active;
    let count = layouts[0].count_ones();
    for &row in &layouts {
        possible |= row;
        fixed &= row;
        if row.count_ones() != count {
            return None;
        }
    }
    if possible != active
        || fixed != 0
        || adjacency
            .iter()
            .any(|v| v.count_ones() > 12 || v & !active != 0)
    {
        return None;
    }
    layouts.sort_unstable();
    if layouts.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    let mut solver = Search {
        adjacency,
        solved: HashMap::new(),
        work,
        improvement: None,
    };
    if let Some((best, wins, original)) = solver.choose(active, &layouts, Some(preferred), 1) {
        Some((best, original, wins, work - solver.work, true))
    } else {
        let (best, original, wins) = solver.improvement?;
        Some((best, original, wins, work - solver.work, false))
    }
}

pub(super) fn review(
    grid: &Grid,
    board: &Public,
    post: &Posterior,
    preferred: Cell,
    work: usize,
) -> Result<Option<Review>> {
    let layouts = post.layouts(board, 250_000)?;
    let mut ids = [0u64; MAX];
    for (i, &c) in post.unknown.iter().enumerate() {
        ids[c] = 1 << i;
    }
    let masks: Vec<u64> = post
        .unknown
        .iter()
        .map(|&i| grid.neighbors(i).iter().map(|&j| ids[j]).sum())
        .collect();
    let first = post
        .unknown
        .iter()
        .position(|&c| c == preferred)
        .ok_or(super::Error::Invalid)?;
    Ok(solve(&masks, layouts, first, work)
        .map(|(c, b, a, n, complete)| (post.unknown[c], b, a, n, complete)))
}
