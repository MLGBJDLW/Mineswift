// Only compiled by the offline diagnosis tool. Play out two pre-recorded
// traces until the first unmatched move after deterministic closure.
fn first_difference(
    &self,
    py: Python<'_>,
    first: usize,
    mines: Vec<usize>,
    choices: Vec<usize>,
    clicks: Vec<usize>,
) -> PyResult<Option<(Vec<u8>, Vec<usize>, Vec<f64>, Vec<Vec<f32>>)>> {
    py.detach(|| {
        let grid = &self.grid;
        if clicks.first() != Some(&first)
            || clicks.iter().any(|&x| x >= grid.n)
            || choices.iter().any(|&x| x >= grid.n)
        {
            return Err(Error::Invalid.into());
        }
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
        let mut j = 1;
        for (turn, &a) in choices.iter().enumerate() {
            let post = game.next(COUNT_LIMIT)?.ok_or(Error::Invalid)?;
            if !game.board.unknown(a) {
                return Err(Error::Invalid.into());
            }
            while j < clicks.len() && game.board.cells[clicks[j]] >= 0 {
                j += 1;
            }
            if j == clicks.len() {
                return Ok(None);
            }
            let b = clicks[j];
            if game.board.cells[b] == FLAG {
                return Err(Error::Invalid.into());
            }
            if a == b {
                j += 1;
                if !game.click(a)? {
                    return Ok(None);
                }
                continue;
            }
            let board = &game.board;
            let ordered = rank::rank(grid, board, &post);
            let options: Vec<_> = ordered.into_iter().filter(|v| !v.dominated).collect();
            let selected = teacher::slate(&options, 6);
            let mut ids = vec![
                turn,
                board.left,
                a,
                b,
                j,
                post.unknown.len(),
                post.free.len(),
                post.components.len(),
            ];
            let mut scores = vec![
                post.worlds,
                post.risk[a],
                post.risk[b],
                post.unknown
                    .iter()
                    .map(|&x| post.risk[x])
                    .fold(1.0, f64::min),
            ];
            let mut values = Vec::new();
            for c in [a, b] {
                let index = options.iter().position(|o| o.cell == c);
                ids.push(index.map_or(0, |q| q + 1));
                ids.push(
                    index
                        .and_then(|q| selected.iter().position(|&k| k == q))
                        .map_or(0, |q| q + 1),
                );
                if let Some(idx) = index {
                    let x = &options[idx].features;
                    scores.push(self.network.as_ref().map_or(0., |m| m.predict(x)));
                    values.push(x.to_vec());
                } else {
                    scores.push(0.);
                    values.push(vec![0.; rank::FEATURES.len()]);
                }
            }
            let public = board.cells[..grid.n].iter().map(|&z| z as u8).collect();
            return Ok(Some((public, ids, scores, values)));
        }
        Ok(None)
    })
}
