fn revise(
    &self,
    py: Python<'_>,
    deals: Vec<(Cell, Vec<Cell>, Vec<Cell>, i8)>,
    mode: usize,
    full: bool,
) -> PyResult<Vec<Revision>> {
    py.detach(|| {
        deals
            .iter()
            .map(|(first, mines, old, prior)| {
                match self.revisit_experiment(*first, mines, old, *prior, mode, full) {
                    Err(Error::Limit) => Ok((-1, Vec::new(), 0, Vec::new())),
                    other => other.map_err(PyErr::from),
                }
            })
            .collect()
    })
}
fn end_states(
    &self,
    py: Python<'_>,
    first: Cell,
    mines: Vec<Cell>,
    previous: Vec<Cell>,
    cap: usize,
) -> PyResult<Vec<(Vec<u8>, usize, usize, usize, u64, f64, usize, usize)>> {
    py.detach(|| {
        let grid = &self.grid;
        let field = Field::from_indices(grid, &mines)?;
        let mut game = Game::new(
            grid,
            &field,
            Public::empty(mines.len()),
            grid.n - mines.len(),
        );
        if !game.click(first)? {
            return Err(Error::Invalid.into());
        }
        let mut rows = Vec::new();
        for (turn, &c) in previous.iter().enumerate() {
            let post = game.next(COUNT_LIMIT)?.ok_or(Error::Invalid)?;
            let state = &game.board;
            if c >= grid.n || !state.unknown(c) {
                return Err(Error::Invalid.into());
            }
            if post.worlds > 32. && post.worlds <= cap as f64 && post.unknown.len() <= 64 {
                let best = quick_choice(grid, state, &post);
                let wins = match exact(grid, state, &post, best, self.worlds, self.work)? {
                    Some((_, v, true)) => v as usize,
                    _ => 0,
                };
                let cells = state.cells[..grid.n].iter().map(|&x| x as u8).collect();
                rows.push((
                    cells,
                    turn,
                    state.left,
                    c,
                    post.worlds as u64,
                    post.risk[c],
                    post.unknown.len(),
                    wins,
                ));
            }
            if !game.click(c)? {
                break;
            }
        }
        Ok(rows)
    })
}
