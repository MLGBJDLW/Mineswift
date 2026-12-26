//! Terminal teacher for paired counterfactuals. Decisions receive only public cells.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

struct Grid {
    neighbours: Vec<Vec<usize>>,
    total: usize,
}

impl Grid {
    fn new(rows: usize, cols: usize, total: usize) -> Self {
        let neighbours = (0..rows * cols)
            .map(|i| {
                let (r, c) = (i / cols, i % cols);
                let mut adjacent = Vec::with_capacity(8);
                for y in r.saturating_sub(1)..=(r + 1).min(rows - 1) {
                    for x in c.saturating_sub(1)..=(c + 1).min(cols - 1) {
                        if y * cols + x != i {
                            adjacent.push(y * cols + x);
                        }
                    }
                }
                adjacent
            })
            .collect();
        Self { neighbours, total }
    }

    // Only the simulator sees this layout's clues. A flood never returns hidden digits.
    fn reveal(
        &self,
        cells: &mut [i8],
        clues: &[i8],
        start: usize,
        opened: &mut usize,
        work: &mut Vec<usize>,
        frontier: &mut Vec<usize>,
    ) -> bool {
        work.push(start);
        while let Some(i) = work.pop() {
            if cells[i] != -1 {
                continue;
            }
            if clues[i] < 0 {
                work.clear();
                return false;
            }
            cells[i] = clues[i];
            *opened += 1;
            if clues[i] == 0 {
                work.extend(&self.neighbours[i]);
            } else {
                frontier.push(i);
            }
        }
        true
    }

    fn finish(&self, public: &[i8], clues: &[i8], first: usize) -> Result<bool, ()> {
        let mut cells = public.to_vec();
        let mut opened = cells.iter().filter(|&&v| v >= 0).count();
        let mut flags = cells.iter().filter(|&&v| v == -2).count();
        let mut frontier: Vec<_> = (0..cells.len()).filter(|&i| cells[i] >= 0).collect();
        let mut pending = Vec::new();
        let mut action = first;
        let mut work = Vec::new();
        let mut risk = vec![0_u16; cells.len()];
        let mut information = vec![0_u8; cells.len()];
        loop {
            if !self.reveal(
                &mut cells,
                clues,
                action,
                &mut opened,
                &mut work,
                &mut frontier,
            ) {
                return Ok(false);
            }
            loop {
                if opened + self.total == cells.len() {
                    return Ok(true);
                }
                let mut progress = false;
                risk.fill(0);
                information.fill(0);
                let mut bad = false;
                frontier.retain(|&i| {
                    let nb = &self.neighbours[i];
                    let hidden = nb.iter().filter(|&&j| cells[j] == -1).count();
                    let need = cells[i] - nb.iter().filter(|&&j| cells[j] == -2).count() as i8;
                    if need < 0 || need as usize > hidden {
                        bad = true;
                        return false;
                    }
                    if hidden == 0 {
                        return false;
                    }
                    if need == 0 {
                        pending.extend(nb.iter().copied().filter(|&j| cells[j] == -1));
                    } else if need as usize == hidden {
                        for &j in nb {
                            if cells[j] == -1 {
                                cells[j] = -2;
                                flags += 1;
                                progress = true;
                            }
                        }
                    } else {
                        let p = (1024 * need as usize / hidden) as u16;
                        for &j in nb {
                            if cells[j] == -1 {
                                risk[j] = risk[j].max(p);
                                information[j] += 1;
                            }
                        }
                    }
                    true
                });
                if bad || flags > self.total {
                    return Err(());
                }
                if flags == self.total {
                    // All flags are inductively proved from public equations.
                    return Ok(true);
                }
                while let Some(i) = pending.pop() {
                    if cells[i] == -1 {
                        progress = true;
                        if !self.reveal(&mut cells, clues, i, &mut opened, &mut work, &mut frontier)
                        {
                            return Err(());
                        }
                    }
                }
                if !progress {
                    break;
                }
            }
            let outside = (1024 * (self.total - flags) / (cells.len() - opened - flags)) as u16;
            action = (0..cells.len())
                .filter(|&i| cells[i] == -1)
                .min_by_key(|&i| {
                    (
                        if information[i] > 0 { risk[i] } else { outside },
                        u8::MAX - information[i],
                        self.neighbours[i].len(),
                        i,
                    )
                })
                .ok_or(())?;
        }
    }
}

#[pyfunction]
pub fn terminal_labels(
    rows: usize,
    cols: usize,
    total: usize,
    public: &[u8],
    layouts: &[u8],
    choices: Vec<usize>,
) -> PyResult<(Vec<u32>, Vec<u32>)> {
    let invalid = || PyValueError::new_err("invalid public state or posterior layout");
    let n = rows
        .checked_mul(cols)
        .filter(|&n| n > 0 && n <= 10000)
        .ok_or_else(invalid)?;
    if public.len() != n || total >= n || layouts.is_empty() || layouts.len() % n != 0 {
        return Err(invalid());
    }
    let public: Vec<i8> = public
        .iter()
        .map(|&v| if v as i8 == -3 { -1 } else { v as i8 })
        .collect();
    if public.iter().any(|&v| !(-2..=8).contains(&v))
        || choices.iter().any(|&i| i >= n || public[i] != -1)
    {
        return Err(invalid());
    }
    let grid = Grid::new(rows, cols, total);
    let (mut wins, mut safe) = (vec![0; choices.len()], vec![0; choices.len()]);
    for mines in layouts.chunks_exact(n) {
        if mines.iter().any(|&v| v > 1) || mines.iter().filter(|&&v| v == 1).count() != total {
            return Err(invalid());
        }
        let clues: Vec<i8> = (0..n)
            .map(|i| {
                if mines[i] != 0 {
                    -1
                } else {
                    grid.neighbours[i].iter().map(|&j| mines[j] as i8).sum()
                }
            })
            .collect();
        if (0..n).any(|i| {
            (public[i] >= 0 && public[i] != clues[i]) || (public[i] == -2 && mines[i] == 0)
        }) {
            return Err(invalid());
        }
        for (j, &i) in choices.iter().enumerate() {
            if mines[i] == 0 {
                safe[j] += 1;
                wins[j] += u32::from(grid.finish(&public, &clues, i).map_err(|_| invalid())?);
            }
        }
    }
    Ok((wins, safe))
}
