//! Common-random-number teacher. Each arm sees the same posterior completion,
//! but all continuation choices depend only on the newly revealed Public.
use super::count::{Moves, Posterior};
use super::game::{Field, Game};
use super::grid::{Cell, Error, Grid, Public, Result, Stream};
use super::model::{Model, INPUT};
use super::rank::{rank, OptionValue};
use super::{exact, quick_choice, Frontier, COUNT_LIMIT};

pub(super) const METRICS: [&str; 14] = [
    "safe",
    "return",
    "return_squared",
    "logic_win",
    "more_safe",
    "opened_8",
    "opened_40",
    "log_opened",
    "fraction_opened",
    "next_risk",
    "log_reduction",
    "next_small",
    "next_even",
    "continuation_guesses",
];
pub(super) type Outcome = [f64; METRICS.len()];

#[derive(Clone, Copy)]
enum Continuation {
    Value(f64),
    Play(Cell, f64, f64),
}

#[derive(Clone, Copy)]
struct Plan {
    facts: [f64; 10],
    continuation: Continuation,
}

enum Action {
    Proved(Moves),
    Review(Plan),
}

/// Every arm and every draw here has the same initial budget, weights
/// and topology. Once the full visible state repeats, all facts and
/// continuation choices are identical. Never cache a rollout's result:
/// a new hidden completion may have a mine under the very same move.
struct Simulation<'a> {
    grid: &'a Grid,
    post: &'a Posterior,
    safe: usize,
    strength: usize,
    prior: Option<&'a Model<INPUT>>,
    plans: std::collections::HashMap<Vec<i8>, Action>,
    limit: usize,
}

impl Simulation<'_> {
    fn plan(&self, board: &Public, p: &Posterior) -> Result<Plan> {
        let opened = self.safe - (p.unknown.len() - board.left);
        let min = p.unknown.iter().fold(1.0f64, |acc, &j| acc.min(p.risk[j]));
        let facts = [
            0.,
            f64::from(opened > 1),
            f64::from(opened >= 8),
            f64::from(opened >= 40),
            (opened as f64).log2(),
            opened as f64 / self.safe as f64,
            min,
            self.post.worlds.log2() - p.worlds.log2(),
            f64::from(p.worlds <= 128.),
            f64::from(min >= 0.4999999),
        ];
        Ok(Plan {
            facts,
            continuation: self.continuation(board, p)?,
        })
    }

    fn continuation(&self, board: &Public, p: &Posterior) -> Result<Continuation> {
        if p.worlds == 2. {
            return Ok(Continuation::Value(0.5));
        }
        let grid = self.grid;
        let adjusted = matches!(self.strength, 6 | 7);
        let strength = if adjusted { 1 } else { self.strength };
        let mut chosen = quick_choice(grid, board, p);
        let (cap, work) = match strength {
            0 => (12, 8_000),
            1 => (64, 36_000),
            _ => (256, 100_000),
        };
        let mut conditional = if adjusted {
            let fraction = p.unknown.len() as f64 / grid.n as f64;
            (0.75 - 0.26 * fraction.sqrt()).clamp(0.4, 0.75)
        } else {
            0.55
        };
        if let Some((c, wins, complete)) = exact(grid, board, p, chosen, cap, work)? {
            if complete {
                return Ok(Continuation::Value(wins as f64 / p.worlds));
            }
            chosen = c;
        } else if strength >= 2 || strength == 1 && p.unknown.len() <= 80 {
            let options = rank(grid, board, p);
            if strength >= 3 {
                let (i, q) = self.prior.ok_or(Error::Invalid)?.best(&options);
                chosen = options[i].cell;
                conditional = (q / (1. - p.risk[chosen]).max(1e-12)).clamp(0., 1.);
            } else {
                chosen = options[0].cell;
            }
        }
        Ok(Continuation::Play(chosen, 1. - p.risk[chosen], conditional))
    }

    fn next(&mut self, game: &mut Game<'_>) -> Result<Option<Plan>> {
        let n = self.grid.n;
        while !game.won() {
            match self.plans.get(&game.board.cells[..n]) {
                Some(Action::Review(plan)) => return Ok(Some(*plan)),
                Some(Action::Proved(moves)) => {
                    game.prove(moves)?;
                    continue;
                }
                None => {}
            }
            let Some(p) = game.checkpoint(COUNT_LIMIT)? else {
                return Ok(None);
            };
            let key = &game.board.cells[..n];
            if !p.moves.empty() {
                // Only the inferred coordinates are reusable. The same
                // safe click can reveal a different number in each world.
                let remember = (self.plans.len() < self.limit).then(|| key.to_vec());
                game.prove(&p.moves)?;
                if let Some(k) = remember {
                    self.plans.insert(k, Action::Proved(p.moves));
                }
                continue;
            }
            let plan = self.plan(&game.board, &p)?;
            if self.plans.len() < self.limit {
                self.plans.insert(key.to_vec(), Action::Review(plan));
            }
            return Ok(Some(plan));
        }
        Ok(None)
    }

    fn finish(&mut self, board: &Public, field: &Field, start: Cell) -> Result<Outcome> {
        let mut values = [0.; METRICS.len()];
        if field.mine(start) {
            return Ok(values);
        }
        let mut game = Game::new(self.grid, field, board.clone(), self.safe);
        game.active = self.post.active;
        game.click(start)?;
        values[0] = 1.;
        let mut initial = true;
        let mut control = 0.;
        let score = loop {
            let Some(plan) = self.next(&mut game)? else {
                if initial {
                    values[3..13].copy_from_slice(&[
                        1.,
                        f64::from(self.safe > 1),
                        f64::from(self.safe >= 8),
                        f64::from(self.safe >= 40),
                        (self.safe as f64).log2(),
                        1.,
                        0.,
                        self.post.worlds.log2(),
                        1.,
                        0.,
                    ]);
                }
                break 1.;
            };
            if initial {
                values[3..13].copy_from_slice(&plan.facts);
                initial = false;
            }
            match plan.continuation {
                Continuation::Value(q) => break q,
                Continuation::Play(cell, p, coefficient) => {
                    values[13] += 1.;
                    let survived = game.click(cell)?;
                    if matches!(self.strength, 3 | 6 | 7) {
                        // This conditional expectation correction is fixed
                        // before the click. It never changes raw game outcomes.
                        control += coefficient * (p - f64::from(survived));
                    }
                    if !survived {
                        break 0.;
                    }
                }
            }
        };
        values[1] = score + control;
        values[2] = if self.strength == 7 {
            score * score
        } else {
            values[1] * values[1]
        };
        Ok(values)
    }
}

pub(super) fn evaluate(
    player: &Frontier,
    board: &Public,
    post: &Posterior,
    arms: &[Cell],
    rng: &mut Stream,
    draws: usize,
    strength: usize,
) -> Result<(Vec<Outcome>, usize)> {
    let mut sampler = Sampler::new(player, board, post, strength, draws * arms.len());
    sampler.draw(arms, rng, draws)
}

pub(super) struct Sampler<'a> {
    simulation: Simulation<'a>,
    board: &'a Public,
    free: Vec<Cell>,
}

impl<'a> Sampler<'a> {
    pub fn new(
        player: &'a Frontier,
        board: &'a Public,
        post: &'a Posterior,
        strength: usize,
        budget: usize,
    ) -> Self {
        let simulation = Simulation {
            grid: &player.grid,
            post,
            safe: post.unknown.len() - board.left,
            strength,
            prior: player.network.as_ref(),
            plans: std::collections::HashMap::new(),
            limit: (budget * 2).min(1536),
        };
        Self {
            simulation,
            board,
            free: post.free.clone(),
        }
    }

    /// Move forward on the same stream even after low-value actions drop out.
    pub fn draw(
        &mut self,
        arms: &[Cell],
        rng: &mut Stream,
        draws: usize,
    ) -> Result<(Vec<Outcome>, usize)> {
        let grid = self.simulation.grid;
        let mut sums = vec![[0.; METRICS.len()]; arms.len()];
        let mut dropped = 0;
        let mut values = Vec::with_capacity(arms.len());
        'sample: for _ in 0..draws {
            let layout = self
                .simulation
                .post
                .sample(grid, self.board, rng, &mut self.free);
            let field = Field::sampled(grid, layout);
            values.clear();
            for &c in arms {
                match self.simulation.finish(self.board, &field, c) {
                    Err(Error::Limit) => {
                        dropped += 1;
                        continue 'sample;
                    }
                    other => values.push(other?),
                }
            }
            for (sum, value) in sums.iter_mut().zip(&values) {
                for (s, v) in sum.iter_mut().zip(value) {
                    *s += v;
                }
            }
        }
        Ok((sums, dropped))
    }
}

pub(super) fn slate(options: &[OptionValue], max_arms: usize) -> Vec<usize> {
    let mut keep = Vec::with_capacity(max_arms);
    // Do not spend a whole slate on multiple copies of the same local pattern.
    for (i, v) in options.iter().enumerate() {
        if keep.len() == max_arms.min(4) {
            break;
        }
        if keep
            .iter()
            .all(|&j: &usize| options[j].features != v.features)
        {
            keep.push(i);
        }
    }
    for channel in [0, 1, 4, 9, 10, 11] {
        if keep.len() == max_arms {
            break;
        }
        let best = (0..options.len())
            .filter(|&i| options[i].score >= options[0].score - 0.15)
            .max_by(|&i, &j| {
                let ord = options[i].features[channel].total_cmp(&options[j].features[channel]);
                if channel < 2 {
                    ord.reverse()
                } else {
                    ord
                }
            })
            .unwrap();
        if keep
            .iter()
            .all(|&i| options[i].features != options[best].features)
        {
            keep.push(best);
        }
    }
    for i in 0..options.len() {
        if keep.len() == max_arms {
            break;
        }
        if keep
            .iter()
            .all(|&j| options[j].features != options[i].features)
        {
            keep.push(i);
        }
    }
    keep
}

pub(super) type Example = (
    Vec<u8>,
    usize,
    Vec<Cell>,
    Vec<Vec<f32>>,
    Vec<Vec<f64>>,
    usize,
);

impl Frontier {
    /// Reservoir-sample at most one public decision per deal. The target
    /// simulator below starts from independently sampled posterior layouts.
    pub(super) fn example(
        &self,
        first: Cell,
        mines: &[Cell],
        stream: u64,
        draws: usize,
        max_arms: usize,
        strength: usize,
    ) -> Result<Option<Example>> {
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
        let mut rng = Stream(stream);
        let mut selected = None;
        let mut positions = 0;
        while let Some(p) = game.next(COUNT_LIMIT)? {
            if p.worlds <= 64. {
                break;
            }
            let options = rank(grid, &game.board, &p);
            let keep = slate(&options, max_arms);
            let first = if strength >= 3 {
                options[self
                    .network
                    .as_ref()
                    .ok_or(Error::Invalid)?
                    .best(&options)
                    .0]
                    .cell
            } else {
                options[0].cell
            };
            if keep.len() >= 2
                && options[0].score - options[keep[1]].score < 0.15
                && p.unknown.len() + 4 < grid.n
            {
                positions += 1;
                if rng.index(positions) == 0 {
                    let arms: Vec<_> = keep.iter().map(|&j| options[j].cell).collect();
                    let features: Vec<_> =
                        keep.iter().map(|&j| options[j].features.to_vec()).collect();
                    selected = Some((game.board.clone(), p, arms, features));
                }
            }
            if !game.click(first)? {
                break;
            }
        }
        let Some((board, post, arms, features)) = selected else {
            return Ok(None);
        };
        // Independent stream for the position sampler and the counterfactuals.
        let mut rollout = Stream(stream ^ 0x93db_a571_0952_6c27);
        // Mode 5 trains a cheap online review on a stronger, separately
        // sampled target. The halves have different roles, never swap them.
        let (observed, target, first) = if strength == 5 {
            (1, 3, draws / 3)
        } else {
            (strength, strength, draws / 2)
        };
        let (a, drop_a) = evaluate(self, &board, &post, &arms, &mut rollout, first, observed)?;
        let (b, drop_b) = evaluate(
            self,
            &board,
            &post,
            &arms,
            &mut rollout,
            draws - first,
            target,
        )?;
        let labels = a
            .into_iter()
            .zip(b)
            .map(|(x, y)| {
                let mut v = vec![(first - drop_a) as f64];
                v.extend(x);
                v.push((draws - first - drop_b) as f64);
                v.extend(y);
                v
            })
            .collect();
        let public = board.cells[..grid.n].iter().map(|&v| v as u8).collect();
        Ok(Some((
            public,
            board.left,
            arms,
            features,
            labels,
            drop_a + drop_b,
        )))
    }
}

impl Sampler<'_> {
    /// Antithetic evaluation for a certified exchange. Each side sees
    /// a uniform draw conditioned on surviving its representative click.
    pub(super) fn orientations(
        &mut self,
        choices: [Cell; 2],
        sides: &[Vec<Cell>; 2],
        rng: &mut Stream,
        draws: usize,
    ) -> Result<Option<f64>> {
        let grid = self.simulation.grid;
        let mut gap = 0.;
        for _ in 0..draws {
            let mut field = self
                .simulation
                .post
                .sample(grid, self.board, rng, &mut self.free);
            for (orientation, &choice) in choices.iter().enumerate() {
                for (idx, side) in sides.iter().enumerate() {
                    for &i in side {
                        field[i] = if idx == orientation {
                            super::grid::HIDDEN
                        } else {
                            super::grid::FLAG
                        };
                    }
                }
                let layout = Field::sampled(grid, field);
                match self.simulation.finish(self.board, &layout, choice) {
                    Err(Error::Limit) => return Ok(None),
                    Ok(values) => {
                        gap += if orientation == 0 {
                            values[1]
                        } else {
                            -values[1]
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(Some(gap / draws as f64))
    }
}
