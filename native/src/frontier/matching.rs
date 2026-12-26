//! Certified upper bounds from mutually indistinguishable alternatives.
//! For a candidate c, inject each placement with a mine at c into a
//! distinct safe placement. If there is no common safe observation that
//! differs, winning on both is impossible for any adaptive policy.
use super::count::{Component, Posterior};
use super::grid::{bits, Cell, Grid, Public, Result, Stream, MAX};
use super::{teacher, Frontier};

fn augment(i: usize, partners: &[u128], right: u128, seen: &mut u128, owner: &mut [usize]) -> bool {
    let mut possible = partners[i] & right & !*seen;
    while possible != 0 {
        let j = possible.trailing_zeros() as usize;
        *seen |= 1 << j;
        if owner[j] == usize::MAX || augment(owner[j], partners, right, seen, owner) {
            owner[j] = i;
            return true;
        }
        possible &= !*seen;
    }
    false
}

fn supported(masks: &[u64], links: &[u64], witnesses: &[u64], pending: u64) -> u64 {
    let n = masks.len();
    if n == 0 || n > 128 {
        return 0;
    }
    if n == 1 {
        return pending & !masks[0];
    }
    let mut fingerprints = Vec::with_capacity(n);
    let mut clues = Vec::with_capacity(n);
    for &m in masks {
        let visible: Vec<u8> = witnesses
            .iter()
            .map(|w| (w & m).count_ones() as u8)
            .collect();
        fingerprints.push(visible);
        let mut planes = [0u64; 4];
        for (j, &adjacent) in links.iter().enumerate() {
            let d = (m & adjacent).count_ones();
            for (k, plane) in planes.iter_mut().enumerate() {
                *plane |= u64::from((d >> k) & 1) << j;
            }
        }
        clues.push(planes);
    }
    let mut pairs = vec![0u128; n];
    for i in 0..n {
        for j in 0..i {
            if (masks[i] ^ masks[j]) & pending == 0 || fingerprints[i] != fingerprints[j] {
                continue;
            }
            let shared = !(masks[i] | masks[j]);
            if (0..4).all(|k| (clues[i][k] ^ clues[j][k]) & shared == 0) {
                pairs[i] |= 1 << j;
                pairs[j] |= 1 << i;
            }
        }
    }
    let mut out = 0;
    for c in bits(pending) {
        let mut right = 0;
        for (j, &m) in masks.iter().enumerate() {
            if m >> c & 1 == 0 {
                right |= 1u128 << j;
            }
        }
        let mut owners = [usize::MAX; 128];
        if (0..n).all(|i| right >> i & 1 != 0 || augment(i, &pairs, right, &mut 0, &mut owners)) {
            out |= 1 << c;
        }
    }
    out
}

fn component(grid: &Grid, board: &Public, part: &Component) -> u64 {
    let n = part.cells.len();
    if n < 2 {
        return 0;
    }
    let mut pending = u64::MAX >> (64 - n);
    for g in &part.groups {
        if g.outside.is_none() {
            continue;
        }
        if g.masks.len() > 128 {
            return 0;
        }
        for j in bits(pending) {
            if g.hits[j] as usize * 2 > g.masks.len() {
                pending &= !(1 << j);
            }
        }
    }
    if pending == 0 {
        return 0;
    }
    let mut ids = [0; MAX];
    for (j, &c) in part.cells.iter().enumerate() {
        ids[c] = 1u64 << j;
    }
    let mut links = Vec::with_capacity(n);
    let mut witnesses = Vec::with_capacity(n);
    for &c in &part.cells {
        links.push(grid.neighbors(c).iter().map(|&k| ids[k]).sum());
        for &k in grid.neighbors(c) {
            if ids[k] != 0 || !board.unknown(k) {
                continue;
            }
            let w: u64 = grid.neighbors(k).iter().map(|&j| ids[j]).sum();
            if w.count_ones() == 1 {
                pending &= !w;
            }
            if !witnesses.contains(&w) {
                witnesses.push(w);
            }
        }
    }
    if pending == 0 {
        return 0;
    }
    for g in &part.groups {
        if g.outside.is_none() {
            continue;
        }
        pending = supported(&g.masks, &links, &witnesses, pending);
        if pending == 0 {
            break;
        }
    }
    pending
}

pub(super) fn locked(grid: &Grid, board: &Public, post: &Posterior) -> Vec<Cell> {
    let mut cells = Vec::new();
    for part in &post.components {
        let query = component(grid, board, part);
        cells.extend(bits(query).map(|j| part.cells[j]));
    }
    cells
}

/// An injection bounds the value of the whole game. It does not by
/// itself prescribe a click. A plausible alternative still competes with
/// the preceding policy on exactly the same posterior completions.
pub(super) fn review(
    player: &Frontier,
    board: &Public,
    post: &Posterior,
    preferred: Cell,
    draws: usize,
) -> Result<Option<(Cell, f64, f64)>> {
    let grid = &player.grid;
    let mut arms = locked(grid, board, post);
    if arms.is_empty() || arms.contains(&preferred) {
        return Ok(None);
    }
    arms.sort_unstable_by(|&i, &j| post.risk[i].total_cmp(&post.risk[j]).then(i.cmp(&j)));
    arms.truncate(4);
    arms.insert(0, preferred);
    let mut key = board.left as u64;
    for &v in &board.cells[..grid.n] {
        key = key.rotate_left(13).wrapping_mul(0x9e3779b97f4a7c15) ^ u64::from(v as u8);
    }
    let (scores, missing) =
        teacher::evaluate(player, board, post, &arms, &mut Stream(key), draws, 6)?;
    if missing != 0 {
        return Ok(None);
    }
    let value = |i: usize| {
        let safe = 1. - post.risk[arms[i]];
        let sum = scores[i];
        let estimate = safe * sum[1] / sum[0].max(1.);
        estimate.clamp(0., safe)
    };
    let current = value(0);
    let mut best = current + 0.003;
    let mut selected = None;
    for (i, &c) in arms.iter().enumerate().skip(1) {
        let q = value(i);
        if q > best {
            best = q;
            selected = Some((c, current, q));
        }
    }
    Ok(selected)
}
