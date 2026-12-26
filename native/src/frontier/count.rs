//! Factorized posterior. Enumerate once per connected boundary and convolve
//! mine-count histograms with the shared budget. A limit discards the entire
//! result. No approximate count is ever used as a certainty certificate.
use super::grid::{
    bits, Cell, Cells, Clue, Error, Grid, Public, Result, Stream, Witnesses, FLAG, MAX,
};

#[derive(Default)]
pub(super) struct Moves {
    pub opens: Vec<Cell>,
    pub flags: Vec<Cell>,
}

impl Moves {
    pub fn empty(&self) -> bool {
        self.opens.is_empty() && self.flags.is_empty()
    }
}

#[derive(Clone, Copy)]
struct Equation {
    mask: u64,
    need: u32,
}

pub(super) struct Stratum {
    pub mines: usize,
    pub masks: Vec<u64>,
    pub hits: Vec<u32>,
    pub outside: Option<f64>,
}

pub(super) struct Component {
    pub cells: Vec<Cell>,
    pub groups: Vec<Stratum>,
}

impl Component {
    fn new(cells: Vec<Cell>, mut equations: Vec<Equation>, limit: &mut usize) -> Result<Self> {
        // Assign the fewest fresh cells first. Fully determined equations
        // are checked immediately, well before the end of the search.
        let mut seen = 0u64;
        for i in 0..equations.len() {
            let j = (i..equations.len())
                .min_by_key(|&j| {
                    let eq = &equations[j];
                    ((eq.mask & !seen).count_ones(), eq.mask.count_ones())
                })
                .unwrap();
            equations.swap(i, j);
            seen |= equations[i].mask;
        }
        let mut result = Self {
            cells,
            groups: Vec::new(),
        };
        result.visit(&equations, 0, 0, limit)?;
        if result.groups.is_empty() {
            return Err(Error::Invalid);
        }
        result.groups.sort_by_key(|g| g.mines);
        Ok(result)
    }

    fn visit(
        &mut self,
        eqs: &[Equation],
        assigned: u64,
        mines: u64,
        limit: &mut usize,
    ) -> Result<()> {
        *limit = limit.checked_sub(1).ok_or(Error::Limit)?;
        for (i, eq) in eqs.iter().enumerate() {
            let unknown = eq.mask & !assigned;
            let need = eq.need.wrapping_sub((mines & eq.mask).count_ones());
            if need > unknown.count_ones() {
                return Ok(());
            }
            if unknown == 0 {
                continue;
            }
            let next = assigned | unknown;
            if need == 0 || need == unknown.count_ones() {
                return self.visit(
                    &eqs[i + 1..],
                    next,
                    if need == 0 { mines } else { mines | unknown },
                    limit,
                );
            }
            let mut mask = unknown;
            while mask != 0 {
                mask = (mask - 1) & unknown;
                if mask.count_ones() == need {
                    self.visit(&eqs[i + 1..], next, mines | mask, limit)?;
                }
            }
            return Ok(());
        }
        let k = mines.count_ones() as usize;
        let pos = self
            .groups
            .iter()
            .position(|g| g.mines == k)
            .unwrap_or_else(|| {
                self.groups.push(Stratum {
                    mines: k,
                    masks: Vec::new(),
                    hits: vec![0; self.cells.len()],
                    outside: None,
                });
                self.groups.len() - 1
            });
        let group = &mut self.groups[pos];
        group.masks.push(mines);
        for j in bits(mines) {
            group.hits[j] += 1;
        }
        Ok(())
    }
}

pub(super) type Histogram = Vec<(usize, f64)>;

pub(super) fn convolve(a: &Histogram, b: &Component, left: usize) -> Histogram {
    let mut out = Vec::with_capacity(a.len() + b.groups.len());
    for &(k, n) in a {
        for g in &b.groups {
            if k + g.mines <= left {
                add(&mut out, k + g.mines, n * g.masks.len() as f64);
            }
        }
    }
    out.sort_unstable_by_key(|v| v.0);
    out
}

fn add(out: &mut Histogram, k: usize, n: f64) {
    match out.iter_mut().find(|(i, _)| *i == k) {
        Some((_, v)) => *v += n,
        None => out.push((k, n)),
    }
}

pub(super) fn completions(grid: &Grid, hist: &Histogram, free: usize, left: usize) -> f64 {
    hist.iter()
        .map(|&(k, n)| n * grid.ways(free, left.wrapping_sub(k)))
        .sum()
}

pub(super) struct Posterior {
    pub components: Vec<Component>,
    pub unknown: Vec<Cell>,
    pub free: Vec<Cell>,
    pub owner: Vec<usize>,
    pub local: Vec<usize>,
    pub risk: Vec<f64>,
    pub worlds: f64,
    pub moves: Moves,
    pub suffix: Vec<Histogram>,
    pub active: Witnesses,
}

pub(super) const FREE: usize = usize::MAX;

// A subset A of B can be retained while replacing the B equation by
// B minus A. The sum of the arities strictly decreases, and the set of
// complete assignments is unchanged. Split the graph again afterwards.
fn reduced_components(
    grid: &Grid,
    board: &Public,
    owner: &mut [usize],
    local: &mut [usize],
    limit: &mut usize,
) -> Result<Vec<Component>> {
    let mut raw: Vec<Clue> = Vec::new();
    for c in 0..grid.n {
        if board.cells[c] < 0 {
            continue;
        }
        let eq = board.clue(grid, c)?;
        if eq.n != 0 {
            raw.push(eq);
        }
    }
    loop {
        let mut changed = false;
        raw.sort_by_key(|a| a.n);
        for i in 0..raw.len() {
            let (prev, rest) = raw.split_at_mut(i);
            let b = &mut rest[0];
            for a in prev {
                if a.n == 0 || a.n > b.n || !a.members().iter().all(|c| b.members().contains(c)) {
                    continue;
                }
                let mut n = 0;
                for j in 0..b.n {
                    if !a.members().contains(&b.cells[j]) {
                        b.cells[n] = b.cells[j];
                        n += 1;
                    }
                }
                b.need = b
                    .need
                    .checked_sub(a.need)
                    .filter(|&v| v as usize <= n)
                    .ok_or(Error::Invalid)?;
                b.n = n;
                changed = true;
            }
        }
        raw.retain(|a| a.n != 0);
        if !changed {
            break;
        }
    }
    let mut touch = vec![Vec::new(); grid.n];
    for (i, eq) in raw.iter().enumerate() {
        for &c in eq.members() {
            touch[c].push(i);
        }
    }
    let mut components = Vec::new();
    let mut seen = vec![false; raw.len()];
    for seed in 0..raw.len() {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        let mut pending = vec![seed];
        let mut cells = Vec::new();
        let mut equations = Vec::new();
        while let Some(i) = pending.pop() {
            let mut mask = 0;
            for &c in raw[i].members() {
                if owner[c] == FREE {
                    if cells.len() == 64 {
                        return Err(Error::Limit);
                    }
                    owner[c] = components.len();
                    local[c] = cells.len();
                    cells.push(c);
                    for &j in &touch[c] {
                        if !seen[j] {
                            seen[j] = true;
                            pending.push(j);
                        }
                    }
                }
                mask |= 1 << local[c];
            }
            equations.push(Equation {
                mask,
                need: raw[i].need,
            });
        }
        components.push(Component::new(cells, equations, limit)?);
    }
    Ok(components)
}

impl Posterior {
    pub fn count(grid: &Grid, board: &Public, limit: usize) -> Result<Self> {
        Self::with_frontier(grid, board, limit, &Witnesses::all())
    }

    pub fn with_frontier(
        grid: &Grid,
        board: &Public,
        mut limit: usize,
        witnesses: &Witnesses,
    ) -> Result<Self> {
        // These arrays pass through several Result values per continuation.
        // Keep the payload in place and only move the vector descriptors.
        let mut owner = vec![FREE; grid.n];
        let mut local = vec![FREE; grid.n];
        let mut seen = [false; MAX];
        let mut components = Vec::new();
        let mut unknown = Vec::with_capacity(grid.n);
        unknown.extend((0..grid.n).filter(|&i| board.unknown(i)));
        let mut stack = Vec::new();
        let mut active = Witnesses::empty();
        'all: for seed in witnesses.iter().take_while(|&i| i < grid.n) {
            if board.cells[seed] < 0 || seen[seed] {
                continue;
            }
            seen[seed] = true;
            let first = board.clue(grid, seed)?;
            if first.n == 0 {
                continue;
            }
            active.update(seed, true);
            let mut equations = Vec::new();
            let mut cells = Vec::new();
            stack.push(first);
            while let Some(clue) = stack.pop() {
                let mut mask = 0u64;
                for &i in clue.members() {
                    if owner[i] == FREE {
                        if cells.len() >= 24 {
                            owner.fill(FREE);
                            local.fill(FREE);
                            components = reduced_components(
                                grid, board, &mut owner, &mut local, &mut limit,
                            )?;
                            active = *witnesses;
                            break 'all;
                        }
                        owner[i] = components.len();
                        local[i] = cells.len();
                        cells.push(i);
                        for &j in grid.neighbors(i) {
                            if !seen[j] && board.cells[j] >= 0 {
                                seen[j] = true;
                                active.update(j, true);
                                stack.push(board.clue(grid, j)?);
                            }
                        }
                    }
                    mask |= 1u64 << local[i];
                }
                equations.push(Equation {
                    mask,
                    need: clue.need,
                });
            }
            components.push(Component::new(cells, equations, &mut limit)?);
        }

        let free: Vec<_> = unknown
            .iter()
            .copied()
            .filter(|&c| owner[c] == FREE)
            .collect();
        let nf = free.len();
        let left = board.left;
        if left > unknown.len() {
            return Err(Error::Invalid);
        }
        let mut suffix = Vec::with_capacity(components.len() + 1);
        suffix.push(vec![(0, 1.0)]);
        for comp in components.iter().rev() {
            suffix.push(convolve(suffix.last().unwrap(), comp, left));
        }
        suffix.reverse();
        let worlds = completions(grid, &suffix[0], nf, left);
        // Each histogram entry has positive support. Test budget feasibility
        // using integer mine counts, independently of the numeric weights.
        if !suffix[0].iter().any(|&(k, _)| left - k <= nf) {
            return Err(Error::Invalid);
        }

        let mut risk = vec![0.; grid.n];
        let mut moves = Moves::default();
        if nf > 0 {
            let mut mine = false;
            let mut safe = false;
            let mut mass = 0.;
            for &(k, n) in &suffix[0] {
                let remaining = left - k;
                if remaining <= nf {
                    mine |= remaining > 0;
                    safe |= remaining < nf;
                    // On boards approaching 1024 cells even multiplying
                    // the denominator by the number of free cells can
                    // overflow. Count assignments with this cell occupied.
                    if grid.n > 960 {
                        mass += n * grid.ways(nf - 1, remaining.wrapping_sub(1));
                    } else {
                        mass += n * grid.ways(nf, remaining) * remaining as f64;
                    }
                }
            }
            let p = if grid.n > 960 {
                mass / worlds
            } else {
                mass / (nf as f64 * worlds)
            };
            for &c in &free {
                risk[c] = p;
                if !mine {
                    moves.opens.push(c);
                }
                if !safe {
                    moves.flags.push(c);
                }
            }
        }
        let mut prefix = vec![(0, 1.0)];
        let count = components.len();
        for (i, comp) in components.iter_mut().enumerate() {
            let mut mine = 0u64;
            let mut safe = 0u64;
            for g in &mut comp.groups {
                let mut mass = 0.0;
                let mut viable = false;
                for &(a, na) in &prefix {
                    for &(b, nb) in &suffix[i + 1] {
                        let f = left.wrapping_sub(a + b + g.mines);
                        if f <= nf {
                            viable = true;
                            mass += na * nb * grid.ways(nf, f);
                        }
                    }
                }
                if !viable {
                    continue;
                }
                g.outside = Some(mass);
                for (j, &c) in comp.cells.iter().enumerate() {
                    let hits = g.hits[j] as usize;
                    if hits > 0 {
                        mine |= 1 << j;
                    }
                    if hits < g.masks.len() {
                        safe |= 1 << j;
                    }
                    risk[c] += hits as f64 * mass;
                }
            }
            for (j, &c) in comp.cells.iter().enumerate() {
                risk[c] /= worlds;
                if mine >> j & 1 == 0 {
                    moves.opens.push(c);
                }
                if safe >> j & 1 == 0 {
                    moves.flags.push(c);
                }
            }
            if i + 1 < count {
                prefix = convolve(&prefix, comp, left);
            }
        }
        Ok(Self {
            components,
            unknown,
            free,
            owner,
            local,
            risk,
            moves,
            worlds,
            suffix,
            active,
        })
    }

    /// Choose component totals jointly, then a uniform assignment at each total.
    /// Sampling a mine total independently for each component would bias the draws.
    pub fn sample(
        &self,
        grid: &Grid,
        board: &Public,
        rng: &mut Stream,
        free: &mut [Cell],
    ) -> Cells {
        let mut cells = board.cells;
        let mut left = board.left;
        for (i, comp) in self.components.iter().enumerate() {
            let group = if comp.groups.len() == 1 {
                &comp.groups[0]
            } else {
                let total = completions(grid, &self.suffix[i], free.len(), left);
                let mut ticket = total * rng.unit();
                let mut selected = None;
                for g in &comp.groups {
                    if g.mines > left {
                        continue;
                    }
                    let mass = g.masks.len() as f64
                        * completions(grid, &self.suffix[i + 1], free.len(), left - g.mines);
                    if mass > 0. {
                        selected = Some(g);
                        ticket -= mass;
                        if ticket < 0. {
                            break;
                        }
                    }
                }
                selected.expect("a sampled prefix always admits a completion")
            };
            let mask = group.masks[rng.index(group.masks.len())];
            left -= group.mines;
            for j in bits(mask) {
                cells[comp.cells[j]] = FLAG;
            }
        }
        for i in 0..left {
            let j = i + rng.index(free.len() - i);
            free.swap(i, j);
            cells[free[i]] = FLAG;
        }
        cells
    }

    /// Exact, unweighted full masks in the row-major order of unknown cells.
    pub fn layouts(&self, board: &Public, cap: usize) -> Result<Vec<u64>> {
        if self.unknown.len() > 64 || self.worlds > cap as f64 {
            return Err(Error::Limit);
        }
        let mut ids = [0u64; MAX];
        for (i, &c) in self.unknown.iter().enumerate() {
            ids[c] = 1 << i;
        }
        let mut layer = vec![(0, board.left)];
        for (i, comp) in self.components.iter().enumerate() {
            let mut next = Vec::new();
            for g in &comp.groups {
                if g.outside.is_none() {
                    continue;
                }
                let converted: Vec<u64> = g
                    .masks
                    .iter()
                    .map(|&m| bits(m).map(|j| ids[comp.cells[j]]).sum())
                    .collect();
                for &(mask, left) in &layer {
                    if g.mines > left {
                        continue;
                    }
                    let r = left - g.mines;
                    if self.suffix[i + 1]
                        .iter()
                        .any(|&(k, _)| k <= r && r - k <= self.free.len())
                    {
                        next.extend(converted.iter().map(|&part| (mask | part, r)));
                    }
                }
            }
            layer = next;
        }
        let empty: u64 = self.free.iter().map(|&c| ids[c]).sum();
        let mut out = Vec::with_capacity(self.worlds as usize);
        for (mask, remaining) in layer {
            fill_free(mask, empty, remaining, &mut out);
        }
        if out.len() != self.worlds as usize {
            return Err(Error::Invalid);
        }
        Ok(out)
    }
}

fn fill_free(mask: u64, choices: u64, k: usize, out: &mut Vec<u64>) {
    if k == 0 {
        out.push(mask);
        return;
    }
    if k == choices.count_ones() as usize {
        out.push(mask | choices);
        return;
    }
    let remaining = choices & (choices - 1);
    fill_free(mask | (choices ^ remaining), remaining, k - 1, out);
    fill_free(mask, remaining, k, out);
}
