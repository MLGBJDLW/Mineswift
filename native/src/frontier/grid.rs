//! Public board geometry. Neither the counter nor the policy receives a mine layout.
pub(super) const MAX: usize = 1024;
pub(super) const DEGREE: usize = 12;
pub(super) const HIDDEN: i8 = -1;
pub(super) const FLAG: i8 = -2;
pub(super) type Cell = usize;
pub(super) type Cells = [i8; MAX];

/// A search continuation changes only a small fraction of the board. Keep
/// the set of witnesses with hidden neighbors in stable row-major order.
#[derive(Clone, Copy)]
pub(super) struct Witnesses([u64; MAX / 64]);
impl Witnesses {
    pub fn empty() -> Self {
        Self([0; MAX / 64])
    }
    pub fn all() -> Self {
        Self([u64::MAX; MAX / 64])
    }
    pub fn update(&mut self, i: Cell, live: bool) {
        let bit = 1 << (i % 64);
        if live {
            self.0[i / 64] |= bit;
        } else {
            self.0[i / 64] &= !bit;
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = Cell> + '_ {
        self.0
            .iter()
            .enumerate()
            .flat_map(|(i, &w)| bits(w).map(move |c| 64 * i + c))
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Error {
    Invalid,
    Limit,
}
pub(super) type Result<T> = std::result::Result<T, Error>;

pub(super) struct Grid {
    pub rows: usize,
    pub cols: usize,
    pub n: usize,
    pub classic: bool,
    pub degree: usize,
    nb: Vec<Vec<Cell>>,
    binomial: Vec<Vec<f64>>,
}

impl Grid {
    pub fn new(rows: usize, cols: usize) -> Result<Self> {
        let n = rows
            .checked_mul(cols)
            .filter(|&n| (1..=MAX).contains(&n))
            .ok_or(Error::Invalid)?;
        let mut nb = Vec::with_capacity(n);
        for i in 0..n {
            let (r, c) = (i / cols, i % cols);
            let mut adjacent = Vec::with_capacity(8);
            for y in r.saturating_sub(1)..=(r + 1).min(rows - 1) {
                for x in c.saturating_sub(1)..=(c + 1).min(cols - 1) {
                    if y * cols + x != i {
                        adjacent.push(y * cols + x);
                    }
                }
            }
            nb.push(adjacent);
        }
        // The largest fixed-budget count is choose(1024,512) < 4.5e306.
        // These weights represent probabilities. Only integer support proves moves.
        let mut binomial = Vec::with_capacity(n + 1);
        binomial.push(vec![1.0]);
        for i in 1..=n {
            let mut row = vec![1.0; i + 1];
            for (j, v) in row.iter_mut().enumerate().take(i).skip(1) {
                *v = binomial[i - 1][j - 1] + binomial[i - 1][j];
            }
            binomial.push(row);
        }
        Ok(Self {
            rows,
            cols,
            n,
            nb,
            binomial,
            classic: true,
            degree: 8,
        })
    }

    pub fn with_neighbors(mut self, graph: Vec<Vec<Cell>>) -> Result<Self> {
        if graph.len() != self.n {
            return Err(Error::Invalid);
        }
        for (i, row) in graph.iter().enumerate() {
            if row.len() > DEGREE
                || row.iter().enumerate().any(|(k, &j)| {
                    j >= self.n || j == i || row[..k].contains(&j) || !graph[j].contains(&i)
                })
            {
                return Err(Error::Invalid);
            }
        }
        self.degree = graph.iter().map(Vec::len).max().unwrap_or(0);
        if self.degree == 0 {
            return Err(Error::Invalid);
        }
        self.classic = false;
        self.nb = graph;
        Ok(self)
    }

    #[inline]
    pub fn neighbors(&self, i: Cell) -> &[Cell] {
        &self.nb[i]
    }

    #[inline]
    pub fn ways(&self, n: usize, k: usize) -> f64 {
        self.binomial[n].get(k).copied().unwrap_or(0.0)
    }

    pub fn parse(&self, cells: &[u8], left: usize) -> Result<Public> {
        if cells.len() != self.n {
            return Err(Error::Invalid);
        }
        let mut public = Public::empty(left);
        let mut hidden = 0;
        for (i, &token) in cells.iter().enumerate() {
            let v = token as i8;
            public.cells[i] = match v {
                -3 | HIDDEN => {
                    hidden += 1;
                    HIDDEN
                }
                FLAG => v,
                0..=12 if v as usize <= self.neighbors(i).len() => v,
                _ => return Err(Error::Invalid),
            };
        }
        if hidden < left {
            return Err(Error::Invalid);
        }
        Ok(public)
    }
}

#[derive(Clone)]
pub(super) struct Public {
    pub cells: Cells,
    pub left: usize,
}

impl Public {
    pub fn empty(left: usize) -> Self {
        Self {
            cells: [HIDDEN; MAX],
            left,
        }
    }

    #[inline]
    pub fn unknown(&self, cell: Cell) -> bool {
        self.cells[cell] == HIDDEN
    }

    /// One exact residual equation. Used by both full counts and fast cascades.
    #[inline]
    pub fn clue(&self, grid: &Grid, i: Cell) -> Result<Clue> {
        let mut need = self.cells[i];
        let mut cells = [0; DEGREE];
        let mut n = 0;
        for &j in grid.neighbors(i) {
            match self.cells[j] {
                HIDDEN => {
                    cells[n] = j;
                    n += 1;
                }
                FLAG => need -= 1,
                _ => (),
            }
        }
        if need < 0 || need as usize > n {
            return Err(Error::Invalid);
        }
        Ok(Clue {
            cells,
            n,
            need: need as u32,
        })
    }
}

pub(super) struct Clue {
    pub cells: [Cell; DEGREE],
    pub n: usize,
    pub need: u32,
}

impl Clue {
    pub fn members(&self) -> &[Cell] {
        &self.cells[..self.n]
    }
}

/// SplitMix64, used only to sample continuations. No game RNG or deal seed enters a decision.
pub(super) struct Stream(pub u64);
impl Stream {
    #[inline]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn index(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        let mut m = u128::from(self.next()) * n as u128;
        if (m as u64) < n as u64 {
            let threshold = (n as u64).wrapping_neg() % n as u64;
            while (m as u64) < threshold {
                m = u128::from(self.next()) * n as u128;
            }
        }
        (m >> 64) as usize
    }

    pub fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / (1_u64 << 53) as f64)
    }
}

pub(super) fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}
