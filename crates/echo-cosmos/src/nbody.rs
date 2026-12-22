//! N 体の数値積分（基準実装）。Kick-drift-kick の leapfrog（2 次のシンプレクティック法）。
//!
//! 重力は Newton の万有引力。質量は `m = GM / G` で与え、G は CODATA 2022 の値
//! （`params/core/constants.toml` の `const.G` と同じ 6.67430e-11 m³ kg⁻¹ s⁻²）。
//! 加速度は GM だけで書けるので、個々の質量は energy の計算にだけ使う。
//!
//! Terms: PH-18-002, PH-30-023

use echo_core::units::{Length, Time, Velocity};

use crate::GravitationalParameter;

/// Newton の万有引力定数 G（m³ kg⁻¹ s⁻²）。CODATA 2022、`params/core/constants.toml` と同じ。
pub const NEWTON_G: f64 = 6.674_30e-11;

/// 天体の状態。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    /// 質量パラメータ GM。
    pub gm: GravitationalParameter,
    /// 位置。
    pub position: [Length; 3],
    /// 速度。
    pub velocity: [Velocity; 3],
}

impl Body {
    /// 質量（kg）。`GM / G`。
    pub fn mass_kg(&self) -> f64 {
        self.gm.m3_per_s2() / NEWTON_G
    }
}

/// 全天体の加速度（m s⁻²）を計算する。
fn accelerations(bodies: &[Body]) -> Vec<[f64; 3]> {
    let pos: Vec<[f64; 3]> = bodies
        .iter()
        .map(|b| b.position.map(|c| c.value()))
        .collect();
    let mut acc = vec![[0.0; 3]; bodies.len()];
    for i in 0..bodies.len() {
        for j in 0..bodies.len() {
            if i == j {
                continue;
            }
            let d = [
                pos[j][0] - pos[i][0],
                pos[j][1] - pos[i][1],
                pos[j][2] - pos[i][2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let inv_r3 = 1.0 / (r2 * r2.sqrt());
            let g = bodies[j].gm.m3_per_s2() * inv_r3;
            for k in 0..3 {
                acc[i][k] += g * d[k];
            }
        }
    }
    acc
}

/// leapfrog（kick-drift-kick）で `steps` 歩、刻み `dt` だけ進める。
///
/// 1 歩の誤差は O(dt³)、全体の誤差は O(dt²)。エネルギーと角運動量は
/// 有界な振動にとどまり、ドリフトしない（シンプレクティック）。
///
/// Terms: PH-30-023
pub fn leapfrog(bodies: &mut [Body], dt: Time, steps: usize) {
    let h = dt.value();
    let mut acc = accelerations(bodies);
    for _ in 0..steps {
        kick(bodies, &acc, 0.5 * h);
        for b in bodies.iter_mut() {
            for (x, v) in b.position.iter_mut().zip(b.velocity.iter()) {
                *x = Length::new(x.value() + h * v.value());
            }
        }
        acc = accelerations(bodies);
        kick(bodies, &acc, 0.5 * h);
    }
}

/// 速度を `factor × 加速度` だけ更新する。
fn kick(bodies: &mut [Body], acc: &[[f64; 3]], factor: f64) {
    for (b, a) in bodies.iter_mut().zip(acc) {
        for (v, ak) in b.velocity.iter_mut().zip(a.iter()) {
            *v = Velocity::new(v.value() + factor * ak);
        }
    }
}

/// 全エネルギー（J）と全角運動量（kg m² s⁻¹）を返す。
///
/// Terms: PH-18-002
pub fn energy_and_angular_momentum(bodies: &[Body]) -> (f64, [f64; 3]) {
    let mut kinetic = 0.0;
    let mut potential = 0.0;
    let mut lx = [0.0; 3];
    for (i, b) in bodies.iter().enumerate() {
        let m = b.mass_kg();
        let r = b.position.map(|c| c.value());
        let v = b.velocity.map(|c| c.value());
        kinetic += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        let cross = [
            r[1] * v[2] - r[2] * v[1],
            r[2] * v[0] - r[0] * v[2],
            r[0] * v[1] - r[1] * v[0],
        ];
        for k in 0..3 {
            lx[k] += m * cross[k];
        }
        for c in bodies.iter().skip(i + 1) {
            let rc = c.position.map(|x| x.value());
            let d = [r[0] - rc[0], r[1] - rc[1], r[2] - rc[2]];
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            potential -= NEWTON_G * m * c.mass_kg() / dist;
        }
    }
    (kinetic + potential, lx)
}
