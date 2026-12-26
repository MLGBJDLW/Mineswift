//! Offline replay of a fixed policy with an additional review layer.
//! Both branches use the very same public review function. A cached
//! prediction is valid only on the identical prefix of the previous game.
use super::{Cell, Error, Field, Frontier, Game, Public, Result, COUNT_LIMIT};

pub(super) type Deal = (Cell, Vec<Cell>, Vec<Cell>, i8);
pub(super) type Revision = (i8, Vec<Cell>, Vec<(usize, &'static str, usize, Cell, Cell)>);

impl Frontier {
    pub(super) fn revisit(
        &self,
        first: Cell,
        mines: &[Cell],
        prior: &[Cell],
        outcome: i8,
        full: bool,
    ) -> Result<Revision> {
        let grid = &self.grid;
        if !(-1..=1).contains(&outcome) || (outcome < 0 && !full) {
            return Err(Error::Invalid);
        }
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
        let mut guesses = Vec::new();
        let mut changes = Vec::new();
        while let Some(post) = game.next(COUNT_LIMIT)? {
            let turn = guesses.len();
            let (c, detail) = if full || !changes.is_empty() {
                let (choice, info) = self.evaluate(&game.board, &post)?;
                (choice.cell, info)
            } else {
                let old = *prior.get(turn).ok_or(Error::Invalid)?;
                if old >= grid.n || !game.board.unknown(old) {
                    return Err(Error::Invalid);
                }
                match self.refine(&game.board, &post, old)? {
                    Some((choice, info)) => (choice.cell, Some(info)),
                    None => (old, None),
                }
            };
            let original = detail.map_or(c, |d| d.0);
            if changes.is_empty() && outcome >= 0 && prior.get(turn) != Some(&original) {
                return Err(Error::Invalid);
            }
            if let Some((old, why, size, _, _, _)) = detail {
                changes.push((turn, why, size, old, c));
            }
            guesses.push(c);
            if !game.click(c)? {
                break;
            }
        }
        let won = i8::from(game.won());
        if changes.is_empty() && outcome >= 0 && (won != outcome || guesses != prior) {
            return Err(Error::Invalid);
        }
        Ok((won, guesses, changes))
    }
}
