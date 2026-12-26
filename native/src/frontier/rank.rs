//! Evaluate a click across all its safe digits, including the global effect
//! of a newly determined local mine count on distant components.
use super::count::{Posterior, FREE};
use super::grid::{Cell, Grid, Public, FLAG};
use super::observations::Ambiguity;

pub(super) const FEATURES: [&str; 56] = [
    "risk",
    "avoidable",
    "swap",
    "blocker",
    "progress",
    "next_risk",
    "second_risk",
    "no_progress_risk",
    "dead",
    "entropy",
    "zero",
    "forced_opens",
    "forced_flags",
    "branches",
    "largest",
    "adjacent_unknown",
    "adjacent_flags",
    "orthogonal_unknown",
    "diagonal_unknown",
    "boundary_neighbors",
    "min_edge",
    "max_edge",
    "adjacent_risk",
    "adjacent_risk_sq",
    "adjacent_min",
    "adjacent_max",
    "outside",
    "component_size",
    "component_totals",
    "component_entropy",
    "hidden",
    "density",
    "free_density",
    "free_ratio",
    "log_worlds",
    "components",
    "best_risk",
    "best_adjusted",
    "equal_risk",
    "relative_risk",
    "revealed_ring2",
    "hidden_ring2",
    "flags_ring2",
    "frontier_ring2",
    "p_safe_0",
    "p_safe_1",
    "p_safe_2",
    "p_safe_3",
    "p_safe_4",
    "p_safe_5",
    "p_safe_6",
    "p_safe_7",
    "p_safe_8",
    "always_opens",
    "next_adjusted",
    "score",
];

pub(super) struct OptionValue {
    pub cell: Cell,
    pub features: [f32; FEATURES.len()],
    pub score: f64,
    pub dominated: bool,
}

fn entropy(p: f64) -> f64 {
    if p == 0. {
        0.
    } else {
        -p * p.log2()
    }
}

#[derive(Default)]
struct BestTwo {
    a: f64,
    b: f64,
}

impl BestTwo {
    fn worst() -> Self {
        Self { a: 1., b: 1. }
    }
    fn add(&mut self, p: f64) {
        if p < self.a {
            self.b = self.a;
            self.a = p;
        } else if p < self.b {
            self.b = p;
        }
    }
}

struct Position<'a> {
    grid: &'a Grid,
    board: &'a Public,
    post: &'a Posterior,
    ambiguity: Ambiguity,
    min: f64,
    best: f64,
    ties: usize,
}

impl Position<'_> {
    fn evaluate(&self, c: Cell) -> OptionValue {
        let (grid, post, board) = (self.grid, self.post, self.board);
        let outcomes = post.outcomes(grid, board, c);
        let risk = post.risk[c];
        let swap = self.ambiguity.paired[c];
        let blocker = self.ambiguity.shield[c];
        let effective = (risk - swap.max(blocker)).max(0.);
        let safe = outcomes.digit.iter().sum::<f64>();
        let mut features = [0.0f32; FEATURES.len()];
        let mut progress = 0.;
        let mut next = 0.;
        let mut next2 = 0.;
        let mut adjusted = 0.;
        let mut no_progress = 0.;
        let mut info = 0.;
        let mut forced = 0.;
        let mut flags = 0.;
        let mut branches = 0;
        let mut largest = 0.0_f64;
        let mut always = 0;
        let mut dominated = false;
        for (j, hits) in &outcomes.hits {
            if hits.iter().all(|&v| v == 0.) {
                always += 1;
                dominated |= post.risk[*j] + 1e-12 < risk;
            }
        }
        if outcomes.outside > 0 && outcomes.outside_hits.iter().all(|&v| v == 0.) {
            always += outcomes.outside;
            dominated |= post.risk[post.free[0]] + 1e-12 < risk;
        }
        for (d, &mass) in outcomes.digit.iter().enumerate() {
            if mass == 0. {
                continue;
            }
            let p = mass / safe;
            // Keep all thirteen events distinct for inference and entropy.
            // Only the fixed-width neural input pools the high tail.
            features[44 + d.min(8)] += p as f32;
            branches += 1;
            info += entropy(p);
            largest = largest.max(p);
            let mut best = BestTwo::worst();
            let mut opens = 0;
            let mut mines = 0;
            let mut discounted = 1.0_f64;
            for &(j, ref hits) in &outcomes.hits {
                let r = hits[d] / mass;
                best.add(r);
                if hits[d] == 0. {
                    opens += 1;
                }
                if r >= 1. - 1e-12 {
                    mines += 1;
                }
                discounted = discounted
                    .min((r - self.ambiguity.paired[j].max(self.ambiguity.shield[j])).max(0.));
            }
            if outcomes.outside > 0 {
                let r = outcomes.outside_hits[d] / mass;
                best.add(r);
                if outcomes.outside > 1 {
                    best.add(r);
                }
                if r == 0. {
                    opens += outcomes.outside;
                }
                if r >= 1. - 1e-12 {
                    mines += outcomes.outside;
                }
                discounted = discounted.min(r);
            }
            if opens > 0 {
                progress += p;
            } else {
                no_progress += p * best.a;
            }
            next += p * best.a;
            next2 += p * best.b;
            adjusted += p * discounted;
            forced += p * (1. + opens as f64).log2();
            flags += p * (1. + mines as f64).log2();
        }

        let dead = branches == 1 && always == 0;
        let zero = outcomes.digit[0] / safe;
        let (row, col) = (c / grid.cols, c % grid.cols);
        let dy = row.min(grid.rows - 1 - row);
        let dx = col.min(grid.cols - 1 - col);
        let mut hidden = 0;
        let mut marked = 0;
        let mut orth = 0;
        let mut frontier = 0;
        let (mut sum, mut square, mut low, mut high) = (0., 0., 1.0f64, 0.0f64);
        for &j in grid.neighbors(c) {
            if board.unknown(j) {
                hidden += 1;
                orth += usize::from(j / grid.cols == row || j % grid.cols == col);
                frontier += usize::from(post.owner[j] != FREE);
                sum += post.risk[j];
                square += post.risk[j].powi(2);
                low = low.min(post.risk[j]);
                high = high.max(post.risk[j]);
            } else if board.cells[j] == FLAG {
                marked += 1;
            }
        }
        let mut ring = [0.; 4];
        for r in row.saturating_sub(2)..=(row + 2).min(grid.rows - 1) {
            for x in col.saturating_sub(2)..=(col + 2).min(grid.cols - 1) {
                if r.abs_diff(row).max(x.abs_diff(col)) != 2 {
                    continue;
                }
                let j = r * grid.cols + x;
                if board.unknown(j) {
                    ring[1] += 1. / 16.;
                    if post.owner[j] != FREE {
                        ring[3] += 1. / 16.;
                    }
                } else if board.cells[j] == FLAG {
                    ring[2] += 1. / 16.;
                } else {
                    ring[0] += 1. / 16.;
                }
            }
        }
        let (mut size, mut totals, mut uncertainty) = (0., 0., 0.);
        if post.owner[c] != FREE {
            let comp = &post.components[post.owner[c]];
            size = comp.cells.len() as f64;
            for g in &comp.groups {
                if let Some(mass) = g.outside {
                    totals += 1.;
                    uncertainty += entropy(mass * g.masks.len() as f64 / post.worlds);
                }
            }
        }

        // Initial ordering for exact search and for generating training slates.
        let score = (1. - effective) * (1. - 0.76 * next - 0.12 * next2)
            + 0.012 * progress
            + 0.003 * forced
            + 0.003 * info
            + 0.005 * zero
            - if dead && effective > 0.00001 {
                0.08
            } else {
                0.
            };
        let n = post.unknown.len() as f64;
        let base = [
            risk,
            effective,
            swap,
            blocker,
            progress,
            next,
            next2,
            no_progress,
            f64::from(dead),
            info / 3.,
            zero,
            forced / 5.,
            flags / 5.,
            branches as f64 / 9.,
            largest,
            hidden as f64 / 8.,
            marked as f64 / 8.,
            orth as f64 / 4.,
            (hidden - orth) as f64 / 4.,
            frontier as f64 / 8.,
            dx.min(dy).min(4) as f64 / 4.,
            dx.max(dy).min(4) as f64 / 4.,
            sum / 8.,
            square / 8.,
            low,
            high,
            f64::from(post.owner[c] == FREE),
            size / 64.,
            totals / 8.,
            uncertainty / 3.,
            n / grid.n as f64,
            board.left as f64 / n,
            post.free.first().map_or(0., |&i| post.risk[i]),
            post.free.len() as f64 / n,
            post.worlds.log2() / grid.n as f64,
            post.components.len() as f64 / 16.,
            self.min,
            self.best,
            self.ties as f64 / n,
            risk - self.min,
            ring[0],
            ring[1],
            ring[2],
            ring[3],
        ];
        for (i, v) in base.iter().enumerate() {
            features[i] = *v as f32;
        }
        features[53] = (always as f32 + 1.).log2() / 5.;
        features[54] = adjusted as f32;
        features[55] = score as f32;
        OptionValue {
            cell: c,
            features,
            score,
            dominated,
        }
    }
}

pub(super) fn rank(grid: &Grid, board: &Public, post: &Posterior) -> Vec<OptionValue> {
    let ambiguity = Ambiguity::find(grid, board, post);
    let mut min = 1.0f64;
    let mut best = min;
    for &i in &post.unknown {
        min = min.min(post.risk[i]);
        best = best.min(post.risk[i] - ambiguity.paired[i].max(ambiguity.shield[i]));
    }
    let ties = post
        .unknown
        .iter()
        .filter(|&&i| post.risk[i] < min + 1e-9)
        .count();
    let position = Position {
        grid,
        board,
        post,
        ambiguity,
        min,
        best,
        ties,
    };
    let mut values = Vec::new();
    let mut templates = [false; 25];
    for &c in &post.unknown {
        if post.risk[c] - position.ambiguity.paired[c].max(position.ambiguity.shield[c])
            > min + 0.14
        {
            continue;
        }
        // Deep free regions share the same one-step distribution. Keep a
        // representative of each distance-to-edge class, plus every contact.
        if post.owner[c] == FREE
            && !grid
                .neighbors(c)
                .iter()
                .any(|&j| board.cells[j] == FLAG || post.owner[j] != FREE)
            && position.ambiguity.paired[c] == 0.
            && position.ambiguity.shield[c] == 0.
        {
            let (r, x) = (c / grid.cols, c % grid.cols);
            let a = r.min(grid.rows - 1 - r).min(4);
            let b = x.min(grid.cols - 1 - x).min(4);
            let template = a.min(b) * 5 + a.max(b);
            if templates[template] {
                continue;
            }
            templates[template] = true;
        }
        values.push(position.evaluate(c));
    }
    values.sort_by(|a, b| b.score.total_cmp(&a.score));
    values
}
