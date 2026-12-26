//! Isolated simulator for training and bulk evaluation. The only interface
//! the decision code gets is a Public position, never a Field or game seed.
use super::count::{Moves, Posterior};
use super::grid::{Cell, Cells, Error, Grid, Public, Result, Witnesses, FLAG, HIDDEN, MAX};

pub(super) struct Field {
    clues: Cells,
}

impl Field {
    pub fn from_indices(grid: &Grid, mines: &[Cell]) -> Result<Self> {
        let mut clues = [0; MAX];
        for &i in mines {
            if i >= grid.n || clues[i] == FLAG {
                return Err(Error::Invalid);
            }
            clues[i] = FLAG;
        }
        for &i in mines {
            for &j in grid.neighbors(i) {
                if clues[j] != FLAG {
                    clues[j] += 1;
                }
            }
        }
        Ok(Self { clues })
    }

    pub fn sampled(grid: &Grid, mut cells: Cells) -> Self {
        // Revealed numbers are already known and posterior samples satisfy them.
        for i in 0..grid.n {
            if cells[i] == HIDDEN {
                cells[i] = grid
                    .neighbors(i)
                    .iter()
                    .filter(|&&j| cells[j] == FLAG)
                    .count() as i8;
            }
        }
        Self { clues: cells }
    }

    pub fn mine(&self, i: Cell) -> bool {
        self.clues[i] == FLAG
    }
}

pub(super) struct Game<'a> {
    grid: &'a Grid,
    field: &'a Field,
    pub board: Public,
    remaining: usize,
    queue: Vec<Cell>,
    pending: [bool; MAX],
    pub active: Witnesses,
}

impl<'a> Game<'a> {
    /// Precondition for a continuation is a position with no trivial moves.
    pub fn new(grid: &'a Grid, field: &'a Field, board: Public, remaining: usize) -> Self {
        Self {
            grid,
            field,
            board,
            remaining,
            queue: Vec::with_capacity(64),
            pending: [false; MAX],
            active: Witnesses::empty(),
        }
    }

    pub fn won(&self) -> bool {
        self.remaining == 0
    }

    #[inline]
    fn enqueue(&mut self, i: Cell) {
        if !self.pending[i] {
            self.queue.push(i);
            self.pending[i] = true;
        }
    }

    fn apply(&mut self, i: Cell, flag: bool) -> Result<()> {
        if !self.board.unknown(i) || self.field.mine(i) != flag {
            return Err(Error::Invalid);
        }
        if flag {
            self.board.cells[i] = FLAG;
            self.board.left = self.board.left.checked_sub(1).ok_or(Error::Invalid)?;
        } else {
            self.board.cells[i] = self.field.clues[i];
            self.remaining = self.remaining.checked_sub(1).ok_or(Error::Invalid)?;
            self.enqueue(i);
        }
        for &j in self.grid.neighbors(i) {
            if self.board.cells[j] >= 0 {
                self.enqueue(j);
            }
        }
        Ok(())
    }

    /// Opening zeros and taking direct clue implications commute. Both are
    /// exhausted before presenting the public board to the next policy.
    fn cascade(&mut self) -> Result<()> {
        while let Some(i) = self.queue.pop() {
            self.pending[i] = false;
            let clue = self.board.clue(self.grid, i)?;
            self.active.update(i, clue.n != 0);
            if clue.need == 0 || clue.need as usize == clue.n {
                for &j in clue.members() {
                    self.apply(j, clue.need != 0)?;
                }
            }
        }
        Ok(())
    }

    pub fn click(&mut self, i: Cell) -> Result<bool> {
        if i >= self.grid.n || !self.board.unknown(i) {
            return Err(Error::Invalid);
        }
        if self.field.mine(i) {
            return Ok(false);
        }
        self.apply(i, false)?;
        self.cascade()?;
        Ok(true)
    }

    pub fn prove(&mut self, moves: &Moves) -> Result<()> {
        for &j in &moves.flags {
            self.apply(j, true)?;
        }
        for &j in &moves.opens {
            self.apply(j, false)?;
        }
        self.cascade()
    }

    // Cheap pairwise bounds often break a large frontier into small pieces.
    // Only the integer equality cases of the overlap bounds can force cells.
    fn overlap(&mut self) -> Result<bool> {
        let mut changed = false;
        let cols = self.grid.cols;
        for i in 0..self.grid.n {
            if self.board.cells[i] <= 0 {
                continue;
            }
            let a = self.board.clue(self.grid, i)?;
            if a.n < 2 {
                continue;
            }
            let (r, c) = (i / cols, i % cols);
            'pair: for y in r..=(r + 2).min(self.grid.rows - 1) {
                for x in c.saturating_sub(2)..=(c + 2).min(cols - 1) {
                    let j = y * cols + x;
                    if j <= i || self.board.cells[j] <= 0 {
                        continue;
                    }
                    let b = self.board.clue(self.grid, j)?;
                    if b.n < 2 {
                        continue;
                    }
                    let (hi, lo) = if a.need >= b.need { (&a, &b) } else { (&b, &a) };
                    let common = hi
                        .members()
                        .iter()
                        .filter(|p| lo.members().contains(p))
                        .count();
                    let diff = (hi.need - lo.need) as usize;
                    if common == 0 || common == a.n && common == b.n {
                        continue;
                    }
                    if hi.n - common == diff {
                        for &p in hi.members() {
                            if !lo.members().contains(&p) {
                                self.apply(p, true)?;
                            }
                        }
                        for &p in lo.members() {
                            if !hi.members().contains(&p) {
                                self.apply(p, false)?;
                            }
                        }
                        changed = true;
                        break 'pair;
                    }
                }
            }
        }
        if changed {
            self.cascade()?;
        }
        Ok(changed)
    }

    pub fn checkpoint(&mut self, limit: usize) -> Result<Option<Posterior>> {
        while !self.won() {
            if self.board.left == 0 {
                for j in 0..self.grid.n {
                    if self.board.unknown(j) {
                        self.apply(j, false)?;
                    }
                }
                break;
            }
            let post = match Posterior::with_frontier(self.grid, &self.board, limit, &self.active) {
                Err(Error::Limit) if self.overlap()? => continue,
                other => other?,
            };
            return Ok(Some(post));
        }
        Ok(None)
    }

    pub fn next(&mut self, limit: usize) -> Result<Option<Posterior>> {
        while let Some(post) = self.checkpoint(limit)? {
            if post.moves.empty() {
                return Ok(Some(post));
            }
            self.prove(&post.moves)?;
        }
        Ok(None)
    }
}
