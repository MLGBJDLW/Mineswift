use super::grid::{Grid, Stream, FLAG};
use super::{Posterior, COUNT_LIMIT};

#[test]
fn exact_support_tracks_the_global_budget() {
    let grid = Grid::new(1, 5).unwrap();
    for (budget, mut safe, mut flags) in [(1, vec![0, 4], vec![2]), (2, vec![2], vec![0, 4])] {
        let public = grid.parse(&[255, 1, 253, 1, 255], budget).unwrap();
        let mut post = Posterior::count(&grid, &public, COUNT_LIMIT).unwrap();
        assert_eq!(post.worlds, 1.);
        safe.sort();
        flags.sort();
        post.moves.opens.sort();
        post.moves.flags.sort();
        assert_eq!(post.moves.opens, safe);
        assert_eq!(post.moves.flags, flags);
    }
}

#[test]
fn draws_obey_public_equations_even_with_free_cells() {
    let grid = Grid::new(1, 9).unwrap();
    let board = grid
        .parse(&[255, 1, 255, 1, 255, 255, 255, 1, 255], 3)
        .unwrap();
    let post = Posterior::count(&grid, &board, COUNT_LIMIT).unwrap();
    assert_eq!(post.worlds, 4.);
    let mut rng = Stream(109);
    let mut free = post.free.clone();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..256 {
        let sample = post.sample(&grid, &board, &mut rng, &mut free);
        assert_eq!(sample[..9].iter().filter(|&&v| v == FLAG).count(), 3);
        for i in [1, 3, 7] {
            assert_eq!(
                grid.neighbors(i)
                    .iter()
                    .filter(|&&j| sample[j] == FLAG)
                    .count(),
                1
            );
        }
        seen.insert(sample[..9].to_vec());
    }
    assert_eq!(seen.len(), 4);
}

#[test]
fn every_safe_digit_partitions_the_same_worlds() {
    let grid = Grid::new(3, 4).unwrap();
    let mut cells = [255; 12];
    cells[5] = 2;
    let board = grid.parse(&cells, 3).unwrap();
    let post = Posterior::count(&grid, &board, COUNT_LIMIT).unwrap();
    assert_eq!(post.worlds, 84.);
    for &c in &post.unknown {
        let outcome = post.outcomes(&grid, &board, c);
        assert!(
            (outcome.digit.iter().sum::<f64>() - (1. - post.risk[c]) * post.worlds).abs() < 1e-9
        );
    }
}

#[test]
fn reject_asymmetric_graphs_and_premature_certainty() {
    let grid = Grid::new(1, 2).unwrap();
    assert!(grid.with_neighbors(vec![vec![1], vec![]]).is_err());
    let grid = Grid::new(3, 3).unwrap();
    let mut cells = [255; 9];
    cells[4] = 7;
    let public = grid.parse(&cells, 7).unwrap();
    assert!(Posterior::count(&grid, &public, 1).is_err());
    let post = Posterior::count(&grid, &public, COUNT_LIMIT).unwrap();
    assert_eq!(post.worlds, 8.);
    assert!(post.moves.empty());
    for i in post.unknown {
        assert_eq!(post.risk[i], 0.875);
    }
}
