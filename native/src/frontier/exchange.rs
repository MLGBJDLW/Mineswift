//! Prove an unavoidable binary choice from full integer supports.
//! No simulated result or frequency can label a cell safe or mined.
use super::count::{Component, Posterior};
use super::grid::{bits, Cell, Grid, Public, FLAG, MAX};

#[derive(Clone, Debug)]
pub(super) struct Exchange {
    pub sides: [Vec<Cell>; 2],
    // External clues carried by the safe side, after removing the
    // known internal mines and previously proved flags.
    pub links: [Vec<Vec<Cell>>; 2],
}

impl Exchange {
    fn build(grid: &Grid, board: &Public, on: Vec<Cell>, off: Vec<Cell>) -> Option<Self> {
        if on.is_empty() || on.len() != off.len() {
            return None;
        }
        let sides = [on, off];
        let mut sign = [0i8; MAX];
        for (i, group) in sides.iter().enumerate() {
            for &c in group {
                sign[c] = if i == 0 { 1 } else { -1 };
            }
        }
        let mut change = [0i8; MAX];
        let mut outside = Vec::new();
        let mut links = [Vec::new(), Vec::new()];
        for (i, group) in sides.iter().enumerate() {
            for &c in group {
                let mut witness = Vec::new();
                for &k in grid.neighbors(c) {
                    if sign[k] != 0 || board.cells[k] == FLAG {
                        continue;
                    }
                    change[k] += sign[c];
                    outside.push(k);
                    if board.unknown(k) {
                        witness.push(k);
                    }
                }
                if !witness.is_empty() {
                    witness.sort_unstable();
                    if !links[i].contains(&witness) {
                        links[i].push(witness);
                    }
                }
            }
            links[i].sort_unstable();
        }
        // Swapping the two sides preserves the budget and every visible
        // clue. Even opening all exterior safe cells cannot distinguish them.
        if outside.iter().any(|&c| change[c] != 0) {
            return None;
        }
        Some(Self { sides, links })
    }

    pub fn representative(&self, grid: &Grid, board: &Public, k: usize) -> Cell {
        *self.sides[k]
            .iter()
            .max_by_key(|&&c| {
                (
                    grid.neighbors(c)
                        .iter()
                        .filter(|&&j| board.unknown(j))
                        .count(),
                    std::cmp::Reverse(c),
                )
            })
            .unwrap()
    }
    pub fn kind(&self) -> usize {
        if self.sides[0].len() == 1 {
            1
        } else if self.links[0] == self.links[1] {
            2
        } else {
            3
        }
    }
}

fn visit(grid: &Grid, board: &Public, component: &Component, mut see: impl FnMut(Exchange)) {
    let groups = &component.groups;
    let viable = || groups.iter().filter(|g| g.outside.is_some());
    let Some(first) = viable().next().and_then(|g| g.masks.first()).copied() else {
        return;
    };
    let mut eligible = 0;
    for i in 0..component.cells.len() {
        if viable().all(|g| 2 * g.hits[i] as usize == g.masks.len()) {
            eligible |= 1u64 << i;
        }
    }
    while eligible.count_ones() >= 2 {
        let pivot = 1u64 << eligible.trailing_zeros();
        let mut class = eligible;
        for &mask in viable().flat_map(|g| g.masks.iter()) {
            let flip = mask ^ first;
            class &= if flip & pivot == 0 { !flip } else { flip };
            if class == pivot {
                break;
            }
        }
        eligible &= !class;
        let on = class & first;
        let off = class & !first;
        if on.count_ones() != off.count_ones() {
            continue;
        }
        let members = |set| bits(set).map(|j| component.cells[j]).collect();
        if let Some(p) = Exchange::build(grid, board, members(on), members(off)) {
            see(p);
        }
    }
}

pub(super) fn all(grid: &Grid, board: &Public, post: &Posterior) -> Vec<Exchange> {
    let mut out = Vec::new();
    for component in &post.components {
        visit(grid, board, component, |link| out.push(link));
    }
    out
}
