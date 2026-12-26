//! Refine the learned choice only at a genuine guess. Every input is derived
//! from the visible cells, remaining budget and a fixed model checkpoint.
use super::{
    exchange, matching, residual, teacher, Cell, Choice, Frontier, Posterior, Public, Result,
    Stream,
};

pub(super) struct Settings {
    pub worlds: usize,
    pub work: usize,
    pub orientation_draws: usize,
    pub match_draws: usize,
}

// Original candidate, intervention, size, estimated advantage, old and new
// exact counts. Never interpret a sample difference as a win certificate.
pub(super) type Detail = (Cell, &'static str, usize, f64, usize, usize);

impl Frontier {
    pub(super) fn choose(&self, board: &Public, post: &Posterior) -> Result<Choice> {
        Ok(self.evaluate(board, post)?.0)
    }

    pub(super) fn evaluate(
        &self,
        board: &Public,
        post: &Posterior,
    ) -> Result<(Choice, Option<Detail>)> {
        let initial = self.baseline(board, post)?;
        if initial.wins.is_none() {
            if let Some((new, detail)) = self.refine(board, post, initial.cell)? {
                return Ok((new, Some(detail)));
            }
        }
        Ok((initial, None))
    }

    pub(super) fn refine(
        &self,
        board: &Public,
        post: &Posterior,
        preferred: Cell,
    ) -> Result<Option<(Choice, Detail)>> {
        let Some(cfg) = self.refinement.as_ref() else {
            return Ok(None);
        };
        let grid = &self.grid;
        if !grid.classic {
            return Ok(None);
        }
        if post.worlds > 128. && post.worlds <= cfg.worlds as f64 && post.unknown.len() <= 64 {
            if let Some((c, prior, wins, _, optimal)) =
                residual::review(grid, board, post, preferred, cfg.work)?
            {
                if wins <= prior {
                    return Ok(None);
                }
                let chance = wins as f64 / post.worlds;
                let pick = Choice {
                    cell: c,
                    wins: optimal.then_some(wins as u64),
                    estimate: Some(chance),
                    samples: 0,
                    pocket: None,
                };
                let reason = if optimal {
                    "endgame_optimal"
                } else {
                    "endgame_pair"
                };
                let gain = (wins - prior) as f64 / post.worlds;
                return Ok(Some((
                    pick,
                    (preferred, reason, post.worlds as usize, gain, prior, wins),
                )));
            }
        }
        if post.worlds <= self.worlds as f64 {
            return Ok(None);
        }
        let exchanges = exchange::all(grid, board, post);
        if exchanges.is_empty() && post.worlds > 8192. && post.unknown.len() + 10 <= grid.n {
            let paired = matching::review(self, board, post, preferred, cfg.match_draws)?;
            return Ok(paired.map(|(cell, prior, q)| {
                let pick = Choice {
                    cell,
                    wins: None,
                    estimate: Some(q),
                    samples: cfg.match_draws,
                    pocket: None,
                };
                (
                    pick,
                    (
                        preferred,
                        "matched_layouts",
                        cfg.match_draws,
                        q - prior,
                        0,
                        0,
                    ),
                )
            }));
        }
        let mut selected = None;
        let mut largest = 0;
        for group in exchanges {
            if group.sides.iter().any(|side| side.contains(&preferred)) {
                return Ok(None);
            }
            let count = group.links[0].len() + group.links[1].len();
            if count > largest {
                largest = count;
                selected = Some(group);
            }
        }
        let Some(group) = selected else {
            return Ok(None);
        };
        let a = group.representative(grid, board, 0);
        let size = group.sides[0].len() * 2;
        let mut pick = Choice {
            cell: a,
            wins: None,
            estimate: None,
            samples: 0,
            pocket: None,
        };
        if group.kind() != 3 {
            return Ok(Some((pick, (preferred, "exchange", size, 0., 0, 0))));
        }
        // For this class, the two orientations expose different exterior
        // clue equations. Compare them on paired, equally likely exteriors.
        let b = group.representative(grid, board, 1);
        let mut key = board.left as u64;
        for &v in &board.cells[..grid.n] {
            key = key.rotate_left(9).wrapping_mul(0xd1342543de82ef95) ^ u64::from(v as u8);
        }
        let draws = cfg.orientation_draws;
        let mut sampler = teacher::Sampler::new(self, board, post, 3, draws * 2);
        let Some(gap) = sampler.orientations([a, b], &group.sides, &mut Stream(key), draws)? else {
            return Ok(None);
        };
        pick.samples = draws;
        if gap < 0. {
            pick.cell = b;
        }
        Ok(Some((
            pick,
            (preferred, "exchange_review", size, gap.abs(), 0, 0),
        )))
    }
}
