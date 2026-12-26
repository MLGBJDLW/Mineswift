type Improvement = (usize, usize, usize, Cell, Cell, f64);
type Revision = (i8, Vec<Cell>, usize, Vec<Improvement>);

impl Frontier {
    // The preceding policy's guess sequence can accelerate replay only
    // until the first changed action. After that, calculate every decision
    // independently from the current public observation.
    fn revisit_experiment(
        &self,
        first: Cell,
        mines: &[Cell],
        previous: &[Cell],
        baseline: i8,
        mode: usize,
        full: bool,
    ) -> Result<Revision> {
        let grid = &self.grid;
        let field = Field::from_indices(grid, mines)?;
        let mut game = Game::new(
            grid,
            &field,
            Public::empty(mines.len()),
            grid.n - mines.len(),
        );
        if !game.click(first)? {
            return Err(Error::Invalid);
        }
        let mut choices = Vec::new();
        let mut solved = 0;
        let mut changes = Vec::new();
        while let Some(post) = game.next(COUNT_LIMIT)? {
            let step = choices.len();
            let preferred = if full || !changes.is_empty() {
                let choice = self.baseline(&game.board, &post)?;
                solved += usize::from(choice.wins.is_some());
                choice.cell
            } else {
                *previous.get(step).ok_or(Error::Invalid)?
            };
            if preferred >= grid.n || !game.board.unknown(preferred) {
                return Err(Error::Invalid);
            }
            if changes.is_empty() && baseline >= 0 && previous.get(step) != Some(&preferred) {
                return Err(Error::Invalid);
            }
            let new = revision_policy::proposal(self, &game.board, &post, preferred, mode)?;
            let pick = if let Some((c, kind, size, gap)) = new {
                if c != preferred {
                    changes.push((step, kind, size, preferred, c, gap));
                }
                c
            } else {
                preferred
            };
            choices.push(pick);
            if !game.click(pick)? {
                break;
            }
        }
        let won = i8::from(game.won());
        if changes.is_empty() && baseline >= 0 && (won != baseline || choices != previous) {
            return Err(Error::Invalid);
        }
        Ok((won, choices, solved, changes))
    }
}
