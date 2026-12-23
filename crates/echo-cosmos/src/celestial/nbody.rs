//! N 体の適応刻み leapfrog（基準実装）。
//!
//! 積分器の本体は `crate::nbody::leapfrog`（kick-drift-kick、2 次のシンプレクティック法）を使う。
//! ここでは近接の刻みを決める規則を加える。
//!
//! 刻みの規則：二体 (i, j) の距離 `r_ij` に対し `dt_ij = η r_ij^{3/2} / sqrt(GM_i + GM_j)`
//! （自由落下の時間尺度）の最小値を、各歩の始めの状態から取る。`η` は無次元の安全係数。
//! 近接では `r_ij` が小さくなり刻みが縮む。
//!
//! 注意：刻みを状態から毎歩決めるので、厳密には時間可逆でもシンプレクティックでもない。
//! そのためエネルギー誤差は有界にならず、`η` に対する減り方で確かめる（試験を参照）。
//!
//! 出典：自由落下の時間尺度の刻み規則は、N 体の標準的な数値法の教科書の記述による
//! （Aarseth, *Gravitational N-body Simulations* (2003)。版と式の番号は未確認）。
//!
//! Terms: PH-18-037

use echo_core::units::Time;

use super::CelestialError;
use crate::nbody::{Body, leapfrog};

/// 現在の状態から決まる刻み（秒、無次元単位のときは単位なし）を返す。
///
/// # Errors
/// 天体が 2 つ未満のとき、または `eta` が `(0, 1]` の外にあるとき。
///
/// Terms: PH-18-037
pub fn adaptive_step(bodies: &[Body], eta: f64) -> Result<Time, CelestialError> {
    if bodies.len() < 2 {
        return Err(CelestialError::InvalidParameter("need at least two bodies"));
    }
    if !(eta > 0.0 && eta <= 1.0) {
        return Err(CelestialError::InvalidParameter("eta must be in (0, 1]"));
    }
    let mut dt = f64::INFINITY;
    for (i, bi) in bodies.iter().enumerate() {
        for bj in bodies.iter().skip(i + 1) {
            let d = [
                bi.position[0].value() - bj.position[0].value(),
                bi.position[1].value() - bj.position[1].value(),
                bi.position[2].value() - bj.position[2].value(),
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let gm_sum = bi.gm.m3_per_s2() + bj.gm.m3_per_s2();
            let dt_ij = eta * r.powf(1.5) / gm_sum.sqrt();
            dt = dt.min(dt_ij);
        }
    }
    Ok(Time::new(dt))
}

/// 時刻 `t_end` まで、刻みを `adaptive_step` で毎歩決めて進める。戻り値は歩数。
///
/// 終端では残りの時間に合わせて刻みを短くする。
///
/// # Errors
/// `t_end` が正でないとき、または `adaptive_step` の条件を満たさないとき。
///
/// Terms: PH-18-037
pub fn evolve(bodies: &mut [Body], t_end: Time, eta: f64) -> Result<usize, CelestialError> {
    let end = t_end.value();
    if end.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(CelestialError::InvalidParameter("t_end must be positive"));
    }
    let mut t = 0.0;
    let mut steps = 0usize;
    while t < end {
        let dt = adaptive_step(bodies, eta)?.value().min(end - t);
        leapfrog(bodies, Time::new(dt), 1);
        t += dt;
        steps += 1;
    }
    Ok(steps)
}
