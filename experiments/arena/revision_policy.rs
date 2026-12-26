//! Earlier interventions for reproducing the development ablations.
//! The production player has no path to this experimental module.
use super::{
    exchange, matching, residual, teacher, Cell, Error, Frontier, Posterior, Public, Result, Stream,
};

pub(super) fn proposal(
    player: &Frontier,
    board: &Public,
    post: &Posterior,
    preferred: Cell,
    mode: usize,
) -> Result<Option<(Cell, usize, usize, f64)>> {
    // Historical experiment IDs, kept for old command lines.
    let (cap, draws, strength, matching_enabled) = match mode {
        15 => (0., 96, 6, false),
        335 => (8192., 96, 6, false),
        5631 => (16384., 256, 3, true),
        _ => return Err(Error::Invalid),
    };
    let grid = &player.grid;
    if !grid.classic {
        return Ok(None);
    }
    if post.worlds > 128. && post.worlds <= cap && post.unknown.len() <= 64 {
        if let Some((c, old, new, _, complete)) =
            residual::review(grid, board, post, preferred, 32_000_000)?
        {
            return Ok((new > old).then_some((
                c,
                if complete { 4 } else { 5 },
                post.worlds as usize,
                (new - old) as f64 / post.worlds,
            )));
        }
    }
    if post.worlds <= player.worlds as f64 {
        return Ok(None);
    }
    let groups = exchange::all(grid, board, post);
    if groups.is_empty()
        && matching_enabled
        && post.worlds > 8192.
        && post.unknown.len() + 10 <= grid.n
    {
        return Ok(matching::review(player, board, post, preferred, 128)?
            .map(|(c, old, new)| (c, 6, 128, new - old)));
    }
    let mut largest = 0;
    let mut selected = None;
    for g in groups {
        if g.sides.iter().any(|group| group.contains(&preferred)) {
            return Ok(None);
        }
        let neighbors = g.links[0].len() + g.links[1].len();
        if neighbors > largest {
            largest = neighbors;
            selected = Some(g)
        }
    }
    let Some(group) = selected else {
        return Ok(None);
    };
    let size = 2 * group.sides[0].len();
    let a = group.representative(grid, board, 0);
    if group.kind() != 3 {
        return Ok(Some((a, group.kind(), size, 0.)));
    }
    let b = group.representative(grid, board, 1);
    let mut key = board.left as u64;
    for &v in &board.cells[..grid.n] {
        key = key.rotate_left(9).wrapping_mul(0xd1342543de82ef95) ^ u64::from(v as u8);
    }
    let mut sampler = teacher::Sampler::new(player, board, post, strength, draws * 2);
    Ok(sampler
        .orientations([a, b], &group.sides, &mut Stream(key), draws)?
        .map(|gap| (if gap < 0. { b } else { a }, 3, size, gap)))
}
