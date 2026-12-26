//! Portable inference for the grouped terminal-return regressor.
use super::count::{Posterior, FREE};
use super::grid::{Error, Grid, Public, Result, FLAG};
use super::rank::{OptionValue, FEATURES};

pub(super) const INPUT: usize = FEATURES.len();
pub(super) const SEARCH: usize = INPUT + 16;
const fn parameters(width: usize) -> usize {
    (width + 1) * 64 + 65 * 48 + 49 * 24 + 25
}

pub(super) struct Model<const WIDTH: usize> {
    mean: [f32; WIDTH],
    std: [f32; WIDTH],
    nets: Vec<Vec<f32>>,
}

fn dense<const IN: usize, const OUT: usize>(x: &[f32; IN], weights: &mut &[f32]) -> [f32; OUT] {
    let (w, next) = weights.split_at(IN * OUT);
    let (bias, rest) = next.split_at(OUT);
    *weights = rest;
    let mut values = [0.; OUT];
    for ((row, &b), z) in w
        .as_chunks::<IN>()
        .0
        .iter()
        .zip(bias)
        .zip(values.iter_mut())
    {
        // Multiple independent partial sums permit vectorization.
        let mut sums = [0.; 8];
        for j in 0..IN {
            sums[j % 8] += x[j] * row[j];
        }
        let y = sums.iter().sum::<f32>() + b;
        *z = if OUT == 1 { y } else { y.max(0.) };
    }
    values
}

impl<const WIDTH: usize> Model<WIDTH> {
    pub fn new(mean: Vec<f32>, std: Vec<f32>, nets: Vec<Vec<f32>>) -> Result<Self> {
        if nets.is_empty()
            || nets.len() > 16
            || nets.iter().any(|net| net.len() != parameters(WIDTH))
            || std.iter().any(|&s| !(0.001..=100.).contains(&s))
            || mean
                .iter()
                .chain(nets.iter().flatten())
                .any(|x| !x.is_finite() || x.abs() > 100.)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            mean: mean.try_into().map_err(|_| Error::Invalid)?,
            std: std.try_into().map_err(|_| Error::Invalid)?,
            nets,
        })
    }

    pub fn predict(&self, features: &[f32; WIDTH]) -> f64 {
        let mut x = [0.; WIDTH];
        for j in 0..WIDTH {
            x[j] = ((features[j] - self.mean[j]) / self.std[j]).clamp(-6., 6.);
        }
        self.evaluate_normalized(&x, 1. - f64::from(features[0]))
    }

    fn evaluate_normalized(&self, x: &[f32; WIDTH], survival: f64) -> f64 {
        let mut sum = 0.;
        for net in &self.nets {
            let mut w = net.as_slice();
            let l1 = dense::<WIDTH, 64>(x, &mut w);
            let l2 = dense::<64, 48>(&l1, &mut w);
            let l3 = dense::<48, 24>(&l2, &mut w);
            let [z] = dense::<24, 1>(&l3, &mut w);
            sum += 1. / (1. + f64::from(-z).exp());
        }
        survival * sum / self.nets.len() as f64
    }
}

type Channels = [f32; 16];

pub(super) struct Spatial {
    // All four axial neighbors share a matrix, as do the four diagonals.
    // Store the rows transposed, with a full contiguous output vector.
    kernels: Vec<Vec<Channels>>,
    head: Model<{ INPUT + 32 }>,
    pub blend: f64,
}

pub(super) struct Encoding {
    local: Vec<Channels>,
    global: Channels,
}

fn quantize(x: f32) -> f32 {
    // The training arrays promote to f64 when stacked with the digit
    // plane, before rounding. In f32, 0.3*255 can spuriously tie at 76.5.
    (255. * f64::from(x)).round_ties_even().clamp(0., 255.) as f32 / 255.
}

impl Spatial {
    pub fn new(
        mut mean: Vec<f32>,
        mut std: Vec<f32>,
        layers: Vec<Vec<f32>>,
        head: Vec<f32>,
        blend: f64,
    ) -> Result<Self> {
        if layers.len() != 3 || !(0.0..=1.0).contains(&blend) {
            return Err(Error::Invalid);
        }
        let mut kernels = Vec::new();
        for (w, n) in layers.iter().zip([8, 16, 16]) {
            if w.len() != 16 * (n * 3 + 1) || w.iter().any(|v| !v.is_finite() || v.abs() > 100.) {
                return Err(Error::Invalid);
            }
            let mut k = vec![[0.; 16]; n * 3 + 1];
            for out in 0..16 {
                for i in 0..n * 3 {
                    k[i][out] = w[out * n * 3 + i];
                }
                k[n * 3][out] = w[n * 3 * 16 + out];
            }
            kernels.push(k);
        }
        mean.extend([0.; 32]);
        std.extend([1.; 32]);
        Ok(Self {
            kernels,
            head: Model::new(mean, std, vec![head])?,
            blend,
        })
    }

    pub fn encode(&self, grid: &Grid, board: &Public, post: &Posterior) -> Encoding {
        let mut local = vec![[0.; 16]; grid.n];
        let mut target = local.clone();
        for (i, z) in local.iter_mut().enumerate() {
            let p = post.risk[i] as f32;
            let hidden = board.unknown(i);
            z[..8].copy_from_slice(&[
                1.,
                f32::from(hidden),
                f32::from(board.cells[i] == FLAG),
                quantize(f32::from(board.cells[i].max(0)) / 8.),
                quantize(p),
                quantize(4. * p * (1. - p)),
                f32::from(hidden && post.owner[i] != FREE),
                f32::from(hidden && post.owner[i] == FREE),
            ]);
        }
        for (kernel, n) in self.kernels.iter().zip([8, 16, 16]) {
            for (i, out) in target.iter_mut().enumerate() {
                let mut inputs = [0.; 48];
                inputs[..n].copy_from_slice(&local[i][..n]);
                for &j in grid.neighbors(i) {
                    let offset = if i / grid.cols == j / grid.cols || i % grid.cols == j % grid.cols
                    {
                        n
                    } else {
                        2 * n
                    };
                    for d in 0..n {
                        inputs[offset + d] += local[j][d] * 0.25;
                    }
                }
                *out = kernel[3 * n];
                for (k, &v) in kernel.iter().zip(&inputs[..3 * n]) {
                    if v != 0. {
                        for j in 0..16 {
                            out[j] += v * k[j];
                        }
                    }
                }
                for v in out {
                    *v = v.max(0.);
                }
            }
            std::mem::swap(&mut local, &mut target);
        }
        let mut global = [0.; 16];
        for v in &local {
            for j in 0..16 {
                global[j] += v[j];
            }
        }
        for v in &mut global {
            *v /= grid.n as f32;
        }
        Encoding { local, global }
    }

    pub fn predict(&self, encoding: &Encoding, cell: usize, values: &[f32; INPUT]) -> f64 {
        let mut features = [0.; INPUT + 32];
        for i in 0..INPUT {
            features[i] = ((values[i] - self.head.mean[i]) / self.head.std[i]).clamp(-6., 6.);
        }
        features[INPUT..INPUT + 16].copy_from_slice(&encoding.local[cell]);
        features[INPUT + 16..].copy_from_slice(&encoding.global);
        self.head
            .evaluate_normalized(&features, 1. - f64::from(values[0]))
    }
}

pub(super) fn search_input(
    choice: &OptionValue,
    sums: &super::teacher::Outcome,
    draws: usize,
) -> [f32; SEARCH] {
    let mut x = [0.; SEARCH];
    x[..INPUT].copy_from_slice(&choice.features);
    for (v, &s) in x[INPUT..].iter_mut().zip(sums) {
        *v = s as f32 / draws as f32;
    }
    x[INPUT + 14] = x[INPUT + 1] + 0.55 * (1. - x[0] - x[INPUT]);
    x[INPUT + 15] = x[INPUT + 2] - x[INPUT + 1].powi(2);
    x
}

/// Permutation-equivariant comparison of a variable number of alternatives.
/// Each candidate sees its own embedding, the common mean and channel maxima.
pub(super) struct Slate {
    mean: [f32; SEARCH],
    std: [f32; SEARCH],
    nets: Vec<Vec<f32>>,
    pub blend: f64,
}

impl Slate {
    pub fn new(mean: Vec<f32>, std: Vec<f32>, nets: Vec<Vec<f32>>, blend: f64) -> Result<Self> {
        let params = (SEARCH + 1) * 64 + 65 * 48 + 145 * 48 + 49 * 24 + 25;
        if !(0.0..=1.0).contains(&blend)
            || !(1..=16).contains(&nets.len())
            || nets.iter().any(|n| n.len() != params)
            || std.iter().any(|s| !(0.001..=100.).contains(s))
            || mean
                .iter()
                .chain(nets.iter().flatten())
                .any(|a| !a.is_finite() || a.abs() > 100.)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            mean: mean.try_into().map_err(|_| Error::Invalid)?,
            std: std.try_into().map_err(|_| Error::Invalid)?,
            nets,
            blend,
        })
    }

    pub fn predict(&self, rows: &[[f32; SEARCH]]) -> Vec<f64> {
        let mut scores = vec![0.; rows.len()];
        let mut inputs = rows.to_vec();
        for row in &mut inputs {
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((*v - self.mean[j]) / self.std[j]).clamp(-6., 6.);
            }
        }
        let mut local = vec![[0.; 48]; rows.len()];
        for net in &self.nets {
            let mut x = [0f32; 144];
            for (row, h) in inputs.iter().zip(&mut local) {
                let mut weights = net.as_slice();
                *h = dense::<64, 48>(&dense::<SEARCH, 64>(row, &mut weights), &mut weights);
                for j in 0..48 {
                    x[j + 48] += h[j];
                    x[j + 96] = x[j + 96].max(h[j]);
                }
            }
            for v in &mut x[48..96] {
                *v /= rows.len() as f32;
            }
            for (i, h) in local.iter().enumerate() {
                x[..48].copy_from_slice(h);
                let mut weights = &net[(SEARCH + 1) * 64 + 65 * 48..];
                let l = dense::<144, 48>(&x, &mut weights);
                let last = dense::<48, 24>(&l, &mut weights);
                let [z] = dense::<24, 1>(&last, &mut weights);
                scores[i] += 1. / (1. + f64::from(-z).exp());
            }
        }
        for (s, row) in scores.iter_mut().zip(rows) {
            *s *= (1. - f64::from(row[0])) / self.nets.len() as f64;
        }
        scores
    }
}

impl Model<INPUT> {
    pub fn best(&self, options: &[OptionValue]) -> (usize, f64) {
        let mut best = (0, -1.);
        for i in super::teacher::slate(options, 6) {
            let q = self.predict(&options[i].features);
            if q > best.1 {
                best = (i, q);
            }
        }
        best
    }
}
