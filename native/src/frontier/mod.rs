//! Shared public-board search for classic Minesweeper and offline policy improvement.
mod count;
mod exchange;
mod game;
mod grid;
mod matching;
mod model;
mod observations;
mod rank;
mod refinement;
mod replay;
mod residual;
mod teacher;

#[cfg(test)]
mod tests;

use count::{Posterior, FREE};
use game::{Field, Game};
use grid::{Cell, Error, Grid, Public, Result, Stream, FLAG};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::HashMap;
use std::sync::Mutex;

const COUNT_LIMIT: usize = 300_000;

impl From<Error> for PyErr {
    fn from(e: Error) -> Self {
        match e {
            Error::Invalid => PyValueError::new_err("invalid frontier or inconsistent mine budget"),
            Error::Limit => PyRuntimeError::new_err("frontier enumeration budget"),
        }
    }
}

fn quick_score(grid: &Grid, board: &Public, post: &Posterior, c: Cell) -> f64 {
    let mut n = 0;
    let mut zero = 1.;
    let mut all = 1.;
    let mut rim = 0;
    for &j in grid.neighbors(c) {
        if board.unknown(j) {
            n += 1;
            zero *= 1. - post.risk[j];
            all *= post.risk[j];
            rim += usize::from(post.owner[j] != FREE);
        } else if board.cells[j] == FLAG {
            zero = 0.;
        }
    }
    let edge = if grid.neighbors(c).len() == 3 {
        0.018
    } else {
        0.
    };
    let bonus = if n == 0 {
        -0.15
    } else {
        0.045 * zero + 0.018 * all + 0.005 * rim.min(4) as f64 + edge
    };
    (1. - post.risk[c]) * (1. + bonus)
}

fn quick_choice(grid: &Grid, board: &Public, post: &Posterior) -> Cell {
    let mut pick = post.unknown[0];
    let mut score = 0.;
    let mut min = 1.0_f64;
    for &c in &post.unknown {
        min = min.min(post.risk[c]);
    }
    for &c in &post.unknown {
        if post.risk[c] > min + 0.08 {
            continue;
        }
        let s = quick_score(grid, board, post, c);
        if s > score {
            score = s;
            pick = c;
        }
    }
    pick
}

fn exact(
    grid: &Grid,
    board: &Public,
    post: &Posterior,
    first: Cell,
    cap: usize,
    work: i64,
) -> Result<Option<(Cell, u64, bool)>> {
    if post.worlds > cap as f64 || post.unknown.len() > 64 {
        return Ok(None);
    }
    let layouts = post.layouts(board, cap)?;
    solve_region(grid, board, post, &post.unknown, layouts, first, work)
}

fn solve_region(
    grid: &Grid,
    board: &Public,
    post: &Posterior,
    hidden: &[Cell],
    layouts: Vec<u64>,
    first: Cell,
    work: i64,
) -> Result<Option<(Cell, u64, bool)>> {
    let mut ids = [0u64; grid::MAX];
    for (i, &c) in hidden.iter().enumerate() {
        ids[c] = 1 << i;
    }
    let mut masks = Vec::with_capacity(hidden.len());
    let mut marked = Vec::with_capacity(hidden.len());
    for &i in hidden {
        masks.push(grid.neighbors(i).iter().map(|&j| ids[j]).sum());
        marked.push(
            grid.neighbors(i)
                .iter()
                .filter(|&&j| board.cells[j] == FLAG)
                .count() as u8,
        );
    }
    let worlds = layouts.len();
    let mut order: Vec<_> = (0..hidden.len()).collect();
    order.sort_by(|&a, &b| post.risk[hidden[a]].total_cmp(&post.risk[hidden[b]]));
    let start = ids[first].trailing_zeros() as usize;
    if worlds == 0 || start >= hidden.len() {
        return Err(Error::Invalid);
    }
    let result = if worlds <= 64 {
        crate::Partitions::solve_tiny(&masks, &marked, &layouts, grid.degree, start, &order, work)
            .map_err(|_| Error::Invalid)?
    } else {
        let (safe, groups, _) = crate::partition_clues(masks, marked, layouts, grid.degree)
            .map_err(|_| Error::Invalid)?;
        let mut tree = crate::Partitions::new(safe, groups, false).map_err(|_| Error::Invalid)?;
        tree.solve_all(start, &order, worlds, work)
    };
    Ok(result.map(|(best, _, wins, complete)| (hidden[best], wins, complete)))
}

/// With a fixed mine count and no covered neighbors outside this factor,
/// future public observations elsewhere cannot improve its optimal value.
/// A pocket score is never reported as a whole-board win probability.
fn closed_factor(
    grid: &Grid,
    board: &Public,
    post: &Posterior,
    preferred: Cell,
    work: i64,
) -> Result<Option<(Cell, u64, u64)>> {
    for (i, part) in post.components.iter().enumerate() {
        if part.cells.len() == post.unknown.len() {
            continue;
        }
        let mut viable = part.groups.iter().filter(|g| g.outside.is_some());
        let Some(group) = viable.next() else {
            continue;
        };
        let worlds = group.masks.len() as u64;
        if viable.next().is_some() || !(2..=1024).contains(&worlds) {
            continue;
        }
        if part.cells.iter().any(|&p| {
            grid.neighbors(p)
                .iter()
                .any(|&j| board.unknown(j) && post.owner[j] != i)
        }) {
            continue;
        }
        let first = if post.owner[preferred] == i {
            preferred
        } else {
            *part
                .cells
                .iter()
                .min_by(|&&a, &&b| post.risk[a].total_cmp(&post.risk[b]).then(a.cmp(&b)))
                .unwrap()
        };
        if worlds == 2 {
            return Ok(Some((first, 1, worlds)));
        }
        if let Some((cell, wins, true)) = solve_region(
            grid,
            board,
            post,
            &part.cells,
            group.masks.clone(),
            first,
            work,
        )? {
            return Ok(Some((cell, wins, worlds)));
        }
    }
    Ok(None)
}

#[derive(Clone, Copy)]
struct Choice {
    cell: Cell,
    wins: Option<u64>,
    estimate: Option<f64>,
    samples: usize,
    pocket: Option<(u64, u64)>,
}

impl Choice {
    fn proved(cell: Cell, wins: u64) -> Self {
        Self {
            cell,
            wins: Some(wins),
            estimate: None,
            samples: 0,
            pocket: None,
        }
    }
}

struct Head {
    model: model::Model<{ model::SEARCH }>,
    context: Option<model::Slate>,
}

struct Review {
    normal: Head,
    first: Option<Head>,
    draws: usize,
    arms: usize,
    strength: usize,
    width: f64,
    edge: f64,
    blend: f64,
    direct: f64,
    block: usize,
    retain: usize,
    gap: f64,
    conditional: bool,
}

#[pyclass]
struct Frontier {
    grid: Grid,
    worlds: usize,
    work: i64,
    lookahead: bool,
    network: Option<model::Model<{ model::INPUT }>>,
    review: Option<Review>,
    refinement: Option<refinement::Settings>,
    spatial: Option<model::Spatial>,
    dominance: bool,
    pockets: bool,
    blend: f64,
    margin: f64,
    openings: Mutex<HashMap<(usize, Vec<i8>), Choice>>,
}

type Record = (i8, Vec<Cell>, usize);
type LinkedGroup = (Vec<Cell>, Vec<Cell>, usize);
type Audit = (Record, f64, usize);
type Measurement = (f64, Vec<f64>, Vec<Cell>, Vec<Cell>);
type Analysis = (
    Cell,
    f64,
    f64,
    Option<u64>,
    Option<f64>,
    usize,
    Option<(u64, u64)>,
);

impl Frontier {
    fn baseline(&self, board: &Public, post: &Posterior) -> Result<Choice> {
        if self.review.is_none() || self.grid.n < 64 || post.unknown.len() + 10 < self.grid.n {
            return self.search(board, post);
        }
        // Several successive numbered corners are particularly common
        // under single-cell protection. Reuse a decision only on identical
        // public bytes and budget within this exact engine configuration.
        let key = (board.left, board.cells[..self.grid.n].to_vec());
        if let Ok(cache) = self.openings.lock() {
            if let Some(choice) = cache.get(&key) {
                return Ok(*choice);
            }
        }
        let answer = self.search(board, post)?;
        if let Ok(mut cache) = self.openings.lock() {
            if cache.len() < 8192 {
                cache.insert(key, answer);
            }
        }
        Ok(answer)
    }

    fn clear_openings(&mut self) {
        if let Ok(cache) = self.openings.get_mut() {
            cache.clear();
        }
    }

    fn search(&self, board: &Public, post: &Posterior) -> Result<Choice> {
        let mut c = quick_choice(&self.grid, board, post);
        if post.worlds <= 2.0 {
            return Ok(Choice::proved(c, 1));
        }
        if let Some((best, wins, done)) = exact(&self.grid, board, post, c, self.worlds, self.work)?
        {
            c = best;
            if done {
                return Ok(Choice::proved(c, wins));
            }
        }
        if self.pockets {
            if let Some((cell, wins, count)) = closed_factor(&self.grid, board, post, c, self.work)?
            {
                return Ok(Choice {
                    cell,
                    wins: None,
                    estimate: None,
                    samples: 0,
                    pocket: Some((wins, count)),
                });
            }
        }
        if !self.lookahead {
            return Ok(Choice {
                cell: c,
                wins: None,
                estimate: None,
                samples: 0,
                pocket: None,
            });
        }
        let mut options = rank::rank(&self.grid, board, post);
        if self.dominance {
            // If every layout safe at B is also safe at A, we can play A,
            // then B and follow any B-first policy on all its winning paths.
            // Drop only strict subsets. At least one minimum-risk cell stays.
            options.retain(|v| !v.dominated);
        }
        let Some(model) = &self.network else {
            return Ok(Choice {
                cell: options[0].cell,
                wins: None,
                estimate: None,
                samples: 0,
                pocket: None,
            });
        };
        let spatial = self
            .spatial
            .as_ref()
            .map(|net| (net, net.encode(&self.grid, board, post)));
        let mut candidates: Vec<_> = teacher::slate(&options, 6)
            .into_iter()
            .map(|i| {
                let mut prior = model.predict(&options[i].features);
                if let Some((net, encoding)) = &spatial {
                    let q = net.predict(encoding, options[i].cell, &options[i].features);
                    prior += net.blend * (q - prior);
                }
                let bias = if i == 0 { self.margin } else { 0. };
                let score = prior * self.blend + options[i].score * (1. - self.blend) + bias;
                (i, prior, score)
            })
            .collect();
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
        let (index, value, score) = candidates[0];
        let mut pick = Choice {
            cell: options[index].cell,
            wins: None,
            estimate: Some(value),
            samples: 0,
            pocket: None,
        };
        let Some(review) = &self.review else {
            return Ok(pick);
        };
        // Only one corner is open. All four orientations select a fresh
        // corner in the opening study, so avoid sampling an identical
        // decision again and again on expert boards.
        if self.grid.classic
            && self.grid.n == 480
            && self.grid.cols == 30
            && board.left == 99
            && post.unknown.len() == 479
            && self.grid.neighbors(pick.cell).len() == 3
            && [0, 29, 450, 479]
                .iter()
                .any(|&i| matches!(board.cells[i], 1 | 2))
        {
            return Ok(pick);
        }
        candidates.truncate(review.arms);
        candidates.retain(|v| v.2 + review.width >= score);
        if candidates.len() < 2 {
            return Ok(pick);
        }

        // The stream is a pure function of geometry and visible tokens. The
        // actual game seed, hidden board, and any previous calls are irrelevant.
        let mut seed = (self.grid.rows * 1024 + self.grid.cols) as u64;
        for &v in &board.cells[..self.grid.n] {
            seed = seed.rotate_left(11).wrapping_mul(0x9e3779b97f4a7c15) ^ u64::from(v as u8);
        }
        let mut rng = Stream(seed ^ board.left as u64);
        let mut sampler = teacher::Sampler::new(
            self,
            board,
            post,
            review.strength,
            review.draws * candidates.len(),
        );
        let mut totals = vec![[0.; teacher::METRICS.len()]; candidates.len()];
        let mut live: Vec<_> = (0..candidates.len()).collect();
        let mut scores = vec![0.; candidates.len()];
        for round in 1..=review.draws / review.block {
            let arms: Vec<_> = live
                .iter()
                .map(|&j| options[candidates[j].0].cell)
                .collect();
            let (observations, dropped) = sampler.draw(&arms, &mut rng, review.block)?;
            // Keep the last complete comparison. Never mix arms evaluated
            // on different subsets of the sampled layouts.
            if dropped != 0 {
                break;
            }
            let draws = round * review.block;
            let mut best = f64::NEG_INFINITY;
            let features: Vec<_> = live
                .iter()
                .zip(observations)
                .map(|(&j, row)| {
                    for (sum, value) in totals[j].iter_mut().zip(row) {
                        *sum += value;
                    }
                    model::search_input(&options[candidates[j].0], &totals[j], draws)
                })
                .collect();
            let head = if round == 1 && review.block < review.draws {
                review.first.as_ref().unwrap_or(&review.normal)
            } else {
                &review.normal
            };
            let joint = head
                .context
                .as_ref()
                .map(|model| (model.blend, model.predict(&features)));
            for (k, &j) in live.iter().enumerate() {
                let (i, prior, _) = candidates[j];
                let mut estimate = head.model.predict(&features[k]);
                if let Some((mix, values)) = &joint {
                    estimate += mix * (values[k] - estimate);
                }
                let calibrated = prior * (1. - review.blend) + estimate * review.blend;
                let safe = (1. - post.risk[options[i].cell]).clamp(0., 1.);
                // The public prior predates the random draws. Conditioning
                // it on immediate survival provides a second zero-mean control.
                let control = if review.conditional {
                    (prior / safe.max(1e-12)).clamp(0., 1.)
                } else {
                    0.55
                };
                let direct =
                    (totals[j][1] - control * totals[j][0]) / draws as f64 + control * safe;
                let amount = if round == 1 && review.block < review.draws {
                    0.
                } else {
                    review.direct
                };
                let blended = calibrated + amount * (direct - calibrated);
                scores[j] = blended + if j == 0 { review.edge } else { 0. };
                if scores[j] > best {
                    best = scores[j];
                    pick.cell = options[i].cell;
                    pick.estimate = Some(blended.clamp(0., safe));
                }
            }
            pick.samples = draws;
            if draws == review.draws {
                break;
            }
            // Only close alternatives receive another shared block.
            let band = review.gap / (round as f64).sqrt();
            live.retain(|&j| scores[j] + band >= best);
            live.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            live.truncate(review.retain);
            if live.len() < 2 {
                break;
            }
        }
        Ok(pick)
    }

    fn game(&self, first: Cell, mines: &[Cell]) -> Result<Audit> {
        let g = &self.grid;
        let field = Field::from_indices(g, mines)?;
        let mut game = Game::new(g, &field, Public::empty(mines.len()), g.n - mines.len());
        if !game.click(first)? {
            return Err(Error::Invalid);
        }
        let mut guesses = Vec::new();
        let mut solved = 0;
        let mut control = 0.;
        let mut samples = 0;
        while let Some(post) = game.next(COUNT_LIMIT)? {
            let decision = self.choose(&game.board, &post)?;
            guesses.push(decision.cell);
            solved += usize::from(decision.wins.is_some());
            samples += decision.samples;
            let survival = 1. - post.risk[decision.cell];
            let estimate = decision
                .estimate
                .or_else(|| decision.wins.map(|w| w as f64 / post.worlds));
            let expected = estimate.map_or(0.55, |q| (q / survival.max(1e-12)).clamp(0., 1.));
            let survived = game.click(decision.cell)?;
            // Optional low-variance diagnostics. Raw outcomes always come
            // from the simulator. The correction never feeds any decision.
            control += expected * (survival - f64::from(survived));
            if !survived {
                return Ok(((0, guesses, solved), control, samples));
            }
        }
        Ok(((1, guesses, solved), 1. + control, samples))
    }
}

#[pymethods]
impl Frontier {
    #[new]
    #[pyo3(signature=(rows, cols, worlds=1024, work=250000, lookahead=true, dominance=true, pockets=false, adjacency=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        rows: usize,
        cols: usize,
        worlds: usize,
        work: i64,
        lookahead: bool,
        dominance: bool,
        pockets: bool,
        adjacency: Option<Vec<Vec<Cell>>>,
    ) -> PyResult<Self> {
        if worlds > 50000 || work < 0 {
            return Err(Error::Invalid.into());
        }
        let mut grid = Grid::new(rows, cols)?;
        if let Some(graph) = adjacency {
            grid = grid.with_neighbors(graph)?;
        }
        Ok(Self {
            grid,
            worlds,
            work,
            lookahead,
            dominance,
            pockets,
            network: None,
            review: None,
            refinement: None,
            spatial: None,
            blend: 1.,
            margin: 0.,
            openings: Mutex::new(HashMap::new()),
        })
    }

    #[pyo3(signature=(mean, std, nets, blend=1.0, margin=0.0))]
    fn set_model(
        &mut self,
        mean: Vec<f32>,
        std: Vec<f32>,
        nets: Vec<Vec<f32>>,
        blend: f64,
        margin: f64,
    ) -> PyResult<()> {
        if !(0.0..=1.0).contains(&blend) || !(0.0..=1.0).contains(&margin) {
            return Err(Error::Invalid.into());
        }
        self.network = Some(model::Model::new(mean, std, nets)?);
        self.blend = blend;
        self.margin = margin;
        self.clear_openings();
        Ok(())
    }

    fn predict(&self, x: Vec<f32>) -> PyResult<f64> {
        let model = self.network.as_ref().ok_or(Error::Invalid)?;
        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::Invalid.into());
        }
        Ok(model.predict(&x.try_into().map_err(|_| Error::Invalid)?))
    }

    fn set_spatial(
        &mut self,
        mean: Vec<f32>,
        std: Vec<f32>,
        layers: Vec<Vec<f32>>,
        head: Vec<f32>,
        blend: f64,
    ) -> PyResult<()> {
        if self.network.is_none() {
            return Err(Error::Invalid.into());
        }
        self.spatial = Some(model::Spatial::new(mean, std, layers, head, blend)?);
        self.clear_openings();
        Ok(())
    }

    fn spatial_scores(&self, public: &[u8], left: usize) -> PyResult<Vec<(Cell, f64)>> {
        let net = self.spatial.as_ref().ok_or(Error::Invalid)?;
        let board = self.grid.parse(public, left)?;
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        if !post.moves.empty() || post.unknown.is_empty() {
            return Err(Error::Invalid.into());
        }
        let embedding = net.encode(&self.grid, &board, &post);
        Ok(rank::rank(&self.grid, &board, &post)
            .iter()
            .map(|v| (v.cell, net.predict(&embedding, v.cell, &v.features)))
            .collect())
    }

    #[pyo3(signature=(mean, std, nets, draws=32, arms=3, strength=1, width=0.035, edge=0.0, blend=1.0, direct=0.0, block=None, retain=3, gap=0.01,conditional=false))]
    #[allow(clippy::too_many_arguments)]
    fn set_review(
        &mut self,
        mean: Vec<f32>,
        std: Vec<f32>,
        nets: Vec<Vec<f32>>,
        draws: usize,
        arms: usize,
        strength: usize,
        width: f64,
        edge: f64,
        blend: f64,
        direct: f64,
        block: Option<usize>,
        retain: usize,
        gap: f64,
        conditional: bool,
    ) -> PyResult<()> {
        let block = block.unwrap_or(draws);
        if self.network.is_none()
            || !(1..=1024).contains(&draws)
            || !(2..=6).contains(&arms)
            || block == 0
            || !draws.is_multiple_of(block)
            || !(2..=6).contains(&retain)
            || !matches!(strength, 0..=4 | 6 | 7)
            || ![width, edge, blend, direct, gap]
                .iter()
                .all(|v| (0.0..=1.0).contains(v))
        {
            return Err(Error::Invalid.into());
        }
        let normal = Head {
            model: model::Model::new(mean, std, nets)?,
            context: None,
        };
        self.review = Some(Review {
            normal,
            first: None,
            conditional,
            draws,
            arms,
            strength,
            width,
            edge,
            blend,
            direct,
            block,
            retain,
            gap,
        });
        self.clear_openings();
        Ok(())
    }

    fn set_context(
        &mut self,
        mean: Vec<f32>,
        std: Vec<f32>,
        nets: Vec<Vec<f32>>,
        blend: f64,
    ) -> PyResult<()> {
        let review = self.review.as_mut().ok_or(Error::Invalid)?;
        review.normal.context = Some(model::Slate::new(mean, std, nets, blend)?);
        self.clear_openings();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn set_first_review(
        &mut self,
        mean: Vec<f32>,
        std: Vec<f32>,
        nets: Vec<Vec<f32>>,
        joint_mean: Vec<f32>,
        joint_std: Vec<f32>,
        joint_nets: Vec<Vec<f32>>,
        blend: f64,
    ) -> PyResult<()> {
        let review = self.review.as_mut().ok_or(Error::Invalid)?;
        if review.block >= review.draws {
            return Err(Error::Invalid.into());
        }
        review.first = Some(Head {
            model: model::Model::new(mean, std, nets)?,
            context: Some(model::Slate::new(joint_mean, joint_std, joint_nets, blend)?),
        });
        self.clear_openings();
        Ok(())
    }

    #[pyo3(signature=(rows,first=false))]
    fn context_scores(&self, rows: Vec<Vec<f32>>, first: bool) -> PyResult<Vec<f64>> {
        let head = self.review.as_ref().and_then(|r| {
            if first {
                r.first.as_ref()
            } else {
                Some(&r.normal)
            }
        });
        let context = head
            .and_then(|h| h.context.as_ref())
            .ok_or(Error::Invalid)?;
        if !(1..=6).contains(&rows.len()) || rows.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::Invalid.into());
        }
        let inputs = rows
            .into_iter()
            .map(|row| row.try_into().map_err(|_| Error::Invalid))
            .collect::<Result<Vec<_>>>()?;
        Ok(context.predict(&inputs))
    }

    fn measure(&self, public: &[u8], left: usize) -> PyResult<Measurement> {
        let board = self.grid.parse(public, left)?;
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        Ok((
            post.worlds,
            post.risk[..self.grid.n].to_vec(),
            post.moves.opens,
            post.moves.flags,
        ))
    }

    fn sample<'py>(
        &self,
        py: Python<'py>,
        public: &[u8],
        left: usize,
        seed: u64,
        draws: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if draws > 100_000 {
            return Err(Error::Invalid.into());
        }
        let board = self.grid.parse(public, left)?;
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        let mut rng = Stream(seed);
        let mut free = post.free.clone();
        let mut data = Vec::with_capacity(draws * self.grid.n);
        for _ in 0..draws {
            let cells = post.sample(&self.grid, &board, &mut rng, &mut free);
            data.extend(cells[..self.grid.n].iter().map(|&t| u8::from(t == FLAG)));
        }
        Ok(PyBytes::new(py, &data))
    }

    fn guess(&self, public: &[u8], left: usize) -> PyResult<(Cell, f64, f64, Option<u64>)> {
        let board = self.grid.parse(public, left)?;
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        if !post.moves.empty() || post.unknown.is_empty() {
            return Err(Error::Invalid.into());
        }
        let choice = self.choose(&board, &post)?;
        Ok((
            choice.cell,
            post.risk[choice.cell],
            post.worlds,
            choice.wins,
        ))
    }

    fn analyze(&self, py: Python<'_>, public: &[u8], left: usize) -> PyResult<Analysis> {
        self.analyze_detailed(py, public, left).map(|r| r.0)
    }

    fn set_refinement(
        &mut self,
        worlds: usize,
        work: usize,
        orientation_draws: usize,
        match_draws: usize,
    ) -> PyResult<()> {
        if self.network.is_none()
            || self.review.is_none()
            || !(4096..=65536).contains(&worlds)
            || !(1..=100_000_000).contains(&work)
            || !(1..=2048).contains(&orientation_draws)
            || !(1..=1024).contains(&match_draws)
        {
            return Err(Error::Invalid.into());
        }
        self.refinement = Some(refinement::Settings {
            worlds,
            work,
            orientation_draws,
            match_draws,
        });
        self.clear_openings();
        Ok(())
    }

    fn analyze_detailed(
        &self,
        py: Python<'_>,
        public: &[u8],
        left: usize,
    ) -> PyResult<(Analysis, Option<refinement::Detail>)> {
        let board = self.grid.parse(public, left)?;
        py.detach(|| {
            let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
            if !post.moves.empty() || post.unknown.is_empty() {
                return Err(Error::Invalid.into());
            }
            let (choice, detail) = self.evaluate(&board, &post)?;
            Ok((
                (
                    choice.cell,
                    post.risk[choice.cell],
                    post.worlds,
                    choice.wins,
                    choice.estimate,
                    choice.samples,
                    choice.pocket,
                ),
                detail,
            ))
        })
    }

    fn outcomes(
        &self,
        public: &[u8],
        left: usize,
        center: Cell,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>)> {
        let board = self.grid.parse(public, left)?;
        if center >= self.grid.n || !board.unknown(center) {
            return Err(Error::Invalid.into());
        }
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        let obs = post.outcomes(&self.grid, &board, center);
        let mut hits = vec![vec![0.; self.grid.n]; self.grid.degree + 1];
        for d in 0..=self.grid.degree {
            for &c in &post.free {
                if c != center {
                    hits[d][c] = obs.outside_hits[d];
                }
            }
            for (c, mass) in &obs.hits {
                hits[d][*c] = mass[d];
            }
        }
        Ok((obs.digit[..=self.grid.degree].to_vec(), hits))
    }

    fn ranking(&self, public: &[u8], left: usize) -> PyResult<Vec<(Cell, Vec<f32>)>> {
        let board = self.grid.parse(public, left)?;
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        if !post.moves.empty() || post.unknown.is_empty() {
            return Err(Error::Invalid.into());
        }
        Ok(rank::rank(&self.grid, &board, &post)
            .iter()
            .filter(|v| !self.dominance || !v.dominated)
            .map(|v| (v.cell, v.features.to_vec()))
            .collect())
    }

    #[staticmethod]
    fn features() -> Vec<&'static str> {
        rank::FEATURES.to_vec()
    }

    #[staticmethod]
    fn maximum_cells() -> usize {
        grid::MAX
    }

    #[staticmethod]
    fn metrics() -> Vec<&'static str> {
        teacher::METRICS.to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_arms(
        &self,
        py: Python<'_>,
        public: &[u8],
        left: usize,
        arms: Vec<Cell>,
        seed: u64,
        draws: usize,
        strength: usize,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, usize)> {
        let board = self.grid.parse(public, left)?;
        if !(1..=4096).contains(&draws)
            || !(1..=16).contains(&arms.len())
            || !matches!(strength, 0..=4 | 6 | 7)
            || (matches!(strength, 3 | 4) && self.network.is_none())
            || arms
                .iter()
                .enumerate()
                .any(|(i, &c)| c >= self.grid.n || !board.unknown(c) || arms[..i].contains(&c))
        {
            return Err(Error::Invalid.into());
        }
        py.detach(|| {
            let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
            if !post.moves.empty() {
                return Err(Error::Invalid.into());
            }
            let (values, dropped) = teacher::evaluate(
                self,
                &board,
                &post,
                &arms,
                &mut Stream(seed),
                draws,
                strength,
            )?;
            Ok((
                arms.iter().map(|&c| post.risk[c]).collect(),
                values.into_iter().map(|s| s.to_vec()).collect(),
                dropped,
            ))
        })
    }

    fn collect(
        &self,
        py: Python<'_>,
        deals: Vec<(Cell, Vec<Cell>, u64)>,
        draws: usize,
        arms: usize,
        strength: usize,
    ) -> PyResult<Vec<Option<teacher::Example>>> {
        if !(2..=4096).contains(&draws)
            || !draws.is_multiple_of(2)
            || !(2..=16).contains(&arms)
            || strength > 5
            || strength == 5 && !draws.is_multiple_of(3)
            || strength >= 3 && self.network.is_none()
        {
            return Err(Error::Invalid.into());
        }
        py.detach(|| {
            deals
                .iter()
                .map(|(first, mines, seed)| {
                    match self.example(*first, mines, *seed, draws, arms, strength) {
                        Err(Error::Limit) => Ok(None),
                        other => other.map_err(PyErr::from),
                    }
                })
                .collect()
        })
    }

    #[staticmethod]
    fn end_masks(
        py: Python<'_>,
        masks: Vec<u64>,
        rows: Vec<u64>,
        first: usize,
        work: usize,
    ) -> Option<residual::Review> {
        py.detach(move || residual::solve(&masks, rows, first, work))
    }
    fn end_review(
        &self,
        py: Python<'_>,
        public: &[u8],
        left: usize,
        preferred: Cell,
        work: usize,
    ) -> PyResult<Option<residual::Review>> {
        let board = self.grid.parse(public, left)?;
        py.detach(|| {
            let g = &self.grid;
            let post = Posterior::count(g, &board, COUNT_LIMIT)?;
            Ok(residual::review(g, &board, &post, preferred, work)?)
        })
    }
    fn links(&self, public: &[u8], left: usize) -> PyResult<Vec<LinkedGroup>> {
        let board = self.grid.parse(public, left)?;
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        if !post.moves.empty() {
            return Err(Error::Invalid.into());
        }
        Ok(exchange::all(&self.grid, &board, &post)
            .into_iter()
            .map(|g| (g.sides[0].clone(), g.sides[1].clone(), g.kind()))
            .collect())
    }
    fn unavoidable(&self, public: &[u8], left: usize) -> PyResult<Vec<(Cell, f64)>> {
        let board = self.grid.parse(public, left)?;
        let post = Posterior::count(&self.grid, &board, COUNT_LIMIT)?;
        if !post.moves.empty() {
            return Err(Error::Invalid.into());
        }
        Ok(matching::locked(&self.grid, &board, &post)
            .iter()
            .map(|&c| (c, post.risk[c]))
            .collect())
    }

    // An offline trace comparison can reuse verified baseline guesses only
    // up to the first changed action. The normal player never receives them.
    fn replay_changes(
        &self,
        py: Python<'_>,
        deals: Vec<replay::Deal>,
        full: bool,
    ) -> PyResult<Vec<replay::Revision>> {
        if self.refinement.is_none() {
            return Err(Error::Invalid.into());
        }
        py.detach(|| {
            deals
                .iter()
                .map(|(first, mines, old, prior)| {
                    match self.revisit(*first, mines, old, *prior, full) {
                        Err(Error::Limit) => Ok((-1, Vec::new(), Vec::new())),
                        other => other.map_err(PyErr::from),
                    }
                })
                .collect()
        })
    }

    fn play(&self, py: Python<'_>, deals: Vec<(Cell, Vec<Cell>)>) -> PyResult<Vec<Record>> {
        py.detach(|| {
            deals
                .iter()
                .map(|(first, mines)| match self.game(*first, mines) {
                    Err(Error::Limit) => Ok((-1, Vec::new(), 0)),
                    other => other.map(|a| a.0).map_err(PyErr::from),
                })
                .collect()
        })
    }

    fn audit(&self, py: Python<'_>, deals: Vec<(Cell, Vec<Cell>)>) -> PyResult<Vec<Audit>> {
        py.detach(|| {
            deals
                .iter()
                .map(|(first, mines)| match self.game(*first, mines) {
                    Err(Error::Limit) => Ok(((-1, Vec::new(), 0), 0., 0)),
                    other => other.map_err(PyErr::from),
                })
                .collect()
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Frontier>()
}
