//! Charge that leaves its pixel in a CCD: blooming and smear.
//!
//! Terms: PH-28-005

use rayon::prelude::*;

/// Lets the electrons above `full_well` run over into the neighbours of the column, half up and half
/// down, until they find room or leave the sensor. `width` pixels per row, rows from the top.
///
/// The channel stops between the columns hold, so nothing runs sideways, as in a CCD without
/// anti-blooming drains.
///
/// Terms: PH-28-005
pub fn bloomed(electrons: &[f64], width: usize, full_well: f64) -> Vec<f64> {
    columns(electrons, width, |column| {
        let mut out = column.to_vec();
        // What runs down is caught on the way down, what runs up on the way up.
        let spill: Vec<f64> = column
            .iter()
            .map(|e| 0.5 * (e - full_well).max(0.0))
            .collect();
        for e in &mut out {
            *e = e.min(full_well);
        }
        let n = out.len();
        let mut run = 0.0;
        for i in 0..n {
            let room = (full_well - out[i]).min(run);
            out[i] += room;
            run += spill[i] - room;
        }
        run = 0.0;
        for i in (0..n).rev() {
            let room = (full_well - out[i]).min(run);
            out[i] += room;
            run += spill[i] - room;
        }
        out
    })
}

/// Adds the light that falls on the rows while the picture is shifted past them: `share` of the shutter
/// time is spent on the transfer over the whole column.
///
/// Terms: PH-28-005
pub fn smeared(electrons: &[f64], width: usize, share: f64) -> Vec<f64> {
    columns(electrons, width, |column| {
        let mean = column.iter().sum::<f64>() / column.len() as f64;
        column.iter().map(|e| e + share * mean).collect()
    })
}

fn columns(p: &[f64], width: usize, f: impl Fn(&[f64]) -> Vec<f64> + Sync) -> Vec<f64> {
    assert!(width > 0 && p.len() % width == 0, "whole rows");
    let height = p.len() / width;
    let done: Vec<Vec<f64>> = (0..width)
        .into_par_iter()
        .map(|x| {
            let column: Vec<f64> = (0..height).map(|y| p[y * width + x]).collect();
            f(&column)
        })
        .collect();
    (0..p.len()).map(|i| done[i % width][i / width]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No electron is lost as long as the column has room, and the trail is as long as the charge needs.
    #[test]
    fn the_charge_runs_along_the_column() {
        let (w, h) = (5, 101);
        let mut p = vec![0.0; w * h];
        p[50 * w + 2] = 21_000.0;
        let q = bloomed(&p, w, 1000.0);
        assert!((q.iter().sum::<f64>() - 21_000.0).abs() < 1e-6);
        assert!(q.iter().all(|&e| e <= 1000.0 + 1e-9));
        let trail: Vec<usize> = (0..h).filter(|y| q[y * w + 2] > 999.0).collect();
        assert_eq!((trail[0], trail[trail.len() - 1]), (40, 60));
        assert!((0..h).all(|y| q[y * w + 1] == 0.0));
        // Nothing happens below the full well.
        let dim = vec![10.0; w * h];
        assert_eq!(bloomed(&dim, w, 1000.0), dim);
    }

    #[test]
    fn the_smear_covers_the_whole_column() {
        let mut p = vec![0.0; 20];
        p[1] = 100.0;
        let q = smeared(&p, 4, 0.1);
        assert!((q[1] - 102.0).abs() < 1e-9 && (q[17] - 2.0).abs() < 1e-9);
        assert_eq!(q[2], 0.0);
    }
}
