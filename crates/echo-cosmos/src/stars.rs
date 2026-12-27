//! 銀河の統計モデルによる星空（T-0099）。
//!
//! 出典：Bahcall, J. N. & Soneira, R. M. 1980, ApJS 44, 73。式 (1) 光度関数、式 (2c) 円盤、
//! 式 (4) 球状成分、式 (6)・(8) 減光。数値は `params/astro/galaxy.toml` に出典付きで置く。
//!
//! 数値の方針：方向ごとの星の数は、絶対等級 M と見かけの等級 m の 2 次元のセル（中点則）で求める。
//! 見かけの等級 m の上限はセルの縁に一致させるので、限界付近で棄却を使わない。
//! 標本は同じセルの重みを引いて作り、カウンタベース RNG で決定論的にする。
//!
//! 注意：色（B−V）は入れない。論文の付録 C は主系列だけで、巨星を含まない（`not_modelled`）。
//! 注意：実在の星表は使わない。
//!
//! Terms: PH-18-049

use rayon::prelude::*;
use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_params::ParamSet;

use crate::CosmosError;

/// 光度関数の定数（式 1）。M > 15 では φ(15) を一定に使う（論文の区分的定義）。
const LF_SPLIT_MAG: f64 = 15.0;
/// de Vaucouleurs の逆投影（式 4）の指数の係数 b。Bahcall & Soneira 1980 式 (4) の定数。
const SPHEROID_B: f64 = 7.669;
/// 銀河の北極の赤経・赤緯と、銀河面の昇交点（ICRS の赤道に対する）の銀経（度、定義値）。
/// ESA SP-1200 Vol. 1 (1997) §1.5.3 式 [1.5.9]・[1.5.10]（リードが本文で確認、2026-12-23）。
const GALACTIC_POLE_RA_DEG: f64 = 192.85948;
const GALACTIC_POLE_DEC_DEG: f64 = 27.12825;
const GALACTIC_NODE_LONGITUDE_DEG: f64 = 32.93192;
/// 求積の M 方向のセル数（M_b..M_d を等分）。
const N_MAG: usize = 250;
/// 求積の見かけの等級方向のセル数（m_floor..m_lim を等分）。
const N_APP: usize = 240;
/// 距離の上限（pc）。
const R_MAX_PC: f64 = 1.0e7;
/// 1 平方度あたりの sr の換算（deg² から sr への倍率は (π/180)²）。
const DEG2_PER_SR: f64 = (180.0 / PI) * (180.0 / PI);
/// 距離の下限（pc）。R ≥ 1 pc の範囲だけを数える（M ≥ M_b なら m ≥ M_b − 5 になる）。
const R_MIN_PC: f64 = 1.0;

/// 銀河モデルのパラメータ（長さは pc に換算して保持する）。
///
/// Terms: PH-18-049
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GalaxyModel {
    /// 局所の光度関数の規格化 n*（pc⁻³ mag⁻¹）。
    pub local_density: f64,
    /// 光度関数の折れ点 M*。
    pub m_star: f64,
    /// 光度関数の下限 M_b。
    pub m_bright: f64,
    /// 光度関数の上限 M_d。
    pub m_faint: f64,
    /// 光度関数の明るい側の傾き α。
    pub alpha: f64,
    /// 光度関数の暗い側の傾き β。
    pub beta: f64,
    /// 光度関数の指数 1/δ。
    pub inv_delta: f64,
    /// 太陽の銀河中心からの距離 r0（pc）。
    pub r0_pc: f64,
    /// 円盤の長さ尺度 h（pc）。
    pub disk_scale_length_pc: f64,
    /// 鉛直スケール高（明るい側の一定値）（pc）。
    pub scale_height_bright_pc: f64,
    /// 鉛直スケール高（暗い側の一定値）（pc）。
    pub scale_height_faint_pc: f64,
    /// スケール高の折れ点（明るい側）。
    pub scale_break_bright: f64,
    /// スケール高の折れ点（暗い側）。
    pub scale_break_faint: f64,
    /// 球状成分の局所の密度比（円盤に対する）。
    pub spheroid_ratio: f64,
    /// 球状成分の有効半径 r_e（pc）。
    pub spheroid_re_pc: f64,
    /// 極での減光 A_V(90°)（mag）。
    pub dust_pole_mag: f64,
    /// 塵の層のスケール高（pc）。
    pub dust_scale_height_pc: f64,
}

/// 求積のセル。重みは、このセルが表す星の数（sr あたり）。
///
/// セルは (M, m) 平面を隙間なく覆う。標本化では、セルの中で一様に M と m を引く。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    /// セルの中心の絶対等級 M。
    pub m_abs: f64,
    /// セルの M 方向の幅。
    pub dm_abs: f64,
    /// セルの中心の見かけの等級 m（減光込み）。
    pub app_mag: f64,
    /// セルの m 方向の幅。
    pub dapp_mag: f64,
    /// セルの重み（星の数、sr あたり）。
    pub weight: f64,
}

impl GalaxyModel {
    /// 既定の `params/` から作る。
    ///
    /// 長さは `astro.au` を使って pc に換算する（pc = 648000 / π × au）。
    ///
    /// Terms: PH-18-049
    pub fn from_params(params: &ParamSet) -> Result<Self, CosmosError> {
        let data = |e: echo_params::ParamError| CosmosError::Data(e.to_string());
        let au = params.get::<Length>("astro.au").map_err(data)?.value();
        let pc = au * 648_000.0 / PI;
        let len = |id: &str| -> Result<f64, CosmosError> {
            Ok(params.get::<Length>(id).map_err(data)?.value() / pc)
        };
        let dimless = |id: &str| params.get_f64(id).map_err(data);
        Ok(Self {
            local_density: dimless("astro.galaxy.local_density")?,
            m_star: dimless("astro.galaxy.lf_m_star")?,
            m_bright: dimless("astro.galaxy.lf_m_bright")?,
            m_faint: dimless("astro.galaxy.lf_m_faint")?,
            alpha: dimless("astro.galaxy.lf_alpha")?,
            beta: dimless("astro.galaxy.lf_beta")?,
            inv_delta: dimless("astro.galaxy.lf_inverse_delta")?,
            r0_pc: len("astro.galaxy.solar_galactocentric_radius")?,
            disk_scale_length_pc: len("astro.galaxy.disk_scale_length")?,
            scale_height_bright_pc: len("astro.galaxy.scale_height_bright")?,
            scale_height_faint_pc: len("astro.galaxy.scale_height_faint")?,
            scale_break_bright: dimless("astro.galaxy.scale_height_break_bright")?,
            scale_break_faint: dimless("astro.galaxy.scale_height_break_faint")?,
            spheroid_ratio: dimless("astro.galaxy.spheroid_density_ratio")?,
            spheroid_re_pc: len("astro.galaxy.spheroid_effective_radius")?,
            dust_pole_mag: dimless("astro.galaxy.dust_pole_absorption")?,
            dust_scale_height_pc: len("astro.galaxy.dust_scale_height")?,
        })
    }

    /// 光度関数 φ(M)（pc⁻³ mag⁻¹）。式 (1)。
    ///
    /// φ(M) = n* 10^{β(M−M*)} / [1 + 10^{−(α−β)δ(M−M*)}]^{1/δ}（M_b ≤ M ≤ 15）、
    /// M > 15 では φ(15)、M < M_b または M > M_d では 0。
    ///
    /// Terms: PH-18-049
    pub fn luminosity_function(&self, m_abs: f64) -> f64 {
        if m_abs < self.m_bright || m_abs > self.m_faint {
            return 0.0;
        }
        let m = m_abs.min(LF_SPLIT_MAG);
        let x = m - self.m_star;
        let delta = 1.0 / self.inv_delta;
        let denom = (1.0 + 10f64.powf(-(self.alpha - self.beta) * delta * x)).powf(self.inv_delta);
        self.local_density * 10f64.powf(self.beta * x) / denom
    }

    /// 鉛直スケール高 H(M)（pc）。図 2 の区分線形（折れ点の外は一定値）。
    ///
    /// Terms: PH-18-049
    pub fn scale_height_pc(&self, m_abs: f64) -> f64 {
        let (m1, m2) = (self.scale_break_bright, self.scale_break_faint);
        let (h1, h2) = (self.scale_height_bright_pc, self.scale_height_faint_pc);
        if m_abs <= m1 {
            h1
        } else if m_abs >= m2 {
            h2
        } else {
            h1 + (h2 - h1) * (m_abs - m1) / (m2 - m1)
        }
    }

    /// 円盤の密度（pc⁻³ mag⁻¹）。式 (2c)。x は銀河中心からの面内距離、z は面からの高さ（pc）。
    ///
    /// Terms: PH-18-049
    pub fn disk_density(&self, x_pc: f64, z_pc: f64, m_abs: f64) -> f64 {
        let phi = self.luminosity_function(m_abs);
        if phi == 0.0 {
            return 0.0;
        }
        phi * (-z_pc.abs() / self.scale_height_pc(m_abs)).exp()
            * (-(x_pc - self.r0_pc) / self.disk_scale_length_pc).exp()
    }

    /// 球状成分の密度（pc⁻³ mag⁻¹）。式 (4) と局所の密度比（円盤の 1/800）。
    ///
    /// 形：f(r) = exp(−b (r/r_e)^{1/4}) / (r/r_e)^{7/8}、ρ(r) = φ(M)·(局所の比)·f(r)/f(r0)。
    ///
    /// Terms: PH-18-049
    pub fn spheroid_density(&self, r_pc: f64, m_abs: f64) -> f64 {
        let phi = self.luminosity_function(m_abs);
        if phi == 0.0 {
            return 0.0;
        }
        let f = |r: f64| {
            let s = r / self.spheroid_re_pc;
            (-SPHEROID_B * s.powf(0.25)).exp() / s.powf(7.0 / 8.0)
        };
        phi * self.spheroid_ratio * f(r_pc) / f(self.r0_pc)
    }

    /// 星の全密度（円盤と球状成分の和、pc⁻³ mag⁻¹）。銀河座標 (l, b) と距離 R（pc）から。
    ///
    /// Terms: PH-18-049
    pub fn star_density(&self, l: f64, b: f64, dist_pc: f64, m_abs: f64) -> f64 {
        let (x, z, r) = self.geometry(l, b, dist_pc);
        self.disk_density(x, z, m_abs) + self.spheroid_density(r, m_abs)
    }

    /// 減光（mag）。式 (6)、(8)。b は銀緯（rad）、距離は pc。
    ///
    /// A(R) = A∞(b)[1 − exp(−R|sin b|/H)]、A∞(b) = A(90°) / |sin b|。
    /// すべての銀緯に使う（論文 Table 1 の減光モデルの一つ、A = 0.15 csc b）。論文の Table 6 は |b| ≥ 50° を
    /// 減光 0 で計算しているが、そのまま使うと銀緯 50° で星の数が不連続に変わるので、既定では使わない。
    /// b → 0 の極限は A(90°) R / H。
    ///
    /// Terms: PH-18-049
    pub fn extinction_mag(&self, b: f64, dist_pc: f64) -> f64 {
        let s = b.sin().abs();
        if s < 1e-12 {
            return self.dust_pole_mag * dist_pc / self.dust_scale_height_pc;
        }
        let x = dist_pc * s / self.dust_scale_height_pc;
        self.dust_pole_mag * (-(-x).exp_m1()) / s
    }

    /// 減光の対数距離微分 dA/d(ln R)（mag）。解の求め方（ニュートン法）に使う。
    fn extinction_slope(&self, b: f64, dist_pc: f64) -> f64 {
        let s = b.sin().abs();
        let x = dist_pc * s / self.dust_scale_height_pc;
        self.dust_pole_mag * (dist_pc / self.dust_scale_height_pc) * (-x).exp()
    }

    /// 見かけの等級 m = M + 5 log10(R/10 pc) + A(R)。`dist_pc` は pc。
    ///
    /// Terms: PH-18-049
    pub fn apparent_mag(&self, b: f64, dist_pc: f64, m_abs: f64) -> f64 {
        m_abs + 5.0 * (dist_pc / 10.0).log10() + self.extinction_mag(b, dist_pc)
    }

    /// 与えられた M と見かけの等級 m を満たす距離 ln(R/pc) を返す（単調増加なので一意）。
    ///
    /// 範囲外（R < 1 pc または R > R_max）なら `None`。ニュートン法で解く。
    ///
    /// Terms: PH-18-049
    pub fn ln_r_for_apparent(&self, b: f64, m_abs: f64, m_app: f64) -> Option<f64> {
        let g_at = |t: f64| self.apparent_mag(b, t.exp(), m_abs) - m_app;
        let t_lo = R_MIN_PC.ln();
        let t_hi = R_MAX_PC.ln();
        if g_at(t_lo) > 0.0 || g_at(t_hi) < 0.0 {
            return None;
        }
        // 初期値：減光を無視した解。
        let mut t = ((m_app - m_abs + 5.0) * std::f64::consts::LN_10 / 5.0).clamp(t_lo, t_hi);
        for _ in 0..60 {
            let r = t.exp();
            let g = self.apparent_mag(b, r, m_abs) - m_app;
            let dg = 5.0 / std::f64::consts::LN_10 + self.extinction_slope(b, r);
            let step = g / dg;
            t = (t - step).clamp(t_lo, t_hi);
            if step.abs() < 1e-13 {
                break;
            }
        }
        Some(t)
    }

    /// 銀河中心からの面内距離 x、高さ z、銀河中心からの距離 r（pc）。式 (5b)。
    fn geometry(&self, l: f64, b: f64, dist_pc: f64) -> (f64, f64, f64) {
        let (cb, sb) = (b.cos(), b.sin());
        let x2 = self.r0_pc * self.r0_pc + dist_pc * dist_pc * cb * cb
            - 2.0 * dist_pc * self.r0_pc * cb * l.cos();
        let x = x2.max(0.0).sqrt();
        let z = dist_pc * sb;
        let r = (x * x + z * z).sqrt();
        (x, z, r)
    }

    /// 見かけの等級が `m_lim` 以下の星の求積セル（sr あたり）を返す。
    ///
    /// (M, m) 平面で、M は [M_b, M_d] を N_MAG 等分、m は [M_b − 5, m_lim] を N_APP 等分して、
    /// 各セルの中心 (M, m) に対応する距離 R で密度を評価する。
    /// 重み = R³ ρ(R, M) × (d ln R / dm) × ΔM × Δm。R < 1 pc のセルは含まない。
    ///
    /// Terms: PH-18-049
    pub fn nodes(&self, l: f64, b: f64, m_lim: f64) -> Vec<Node> {
        let dm_abs = (self.m_faint - self.m_bright) / N_MAG as f64;
        let m_floor = self.m_bright - 5.0;
        let dapp = (m_lim - m_floor) / N_APP as f64;
        let mut out = Vec::new();
        for i in 0..N_MAG {
            let m_abs = self.m_bright + dm_abs * (i as f64 + 0.5);
            for k in 0..N_APP {
                let app = m_floor + dapp * (k as f64 + 0.5);
                let Some(t) = self.ln_r_for_apparent(b, m_abs, app) else {
                    continue;
                };
                let r = t.exp();
                let dt_dm = 1.0 / (5.0 / std::f64::consts::LN_10 + self.extinction_slope(b, r));
                let weight = dm_abs * dapp * dt_dm * r * r * r * self.star_density(l, b, r, m_abs);
                if weight > 0.0 {
                    out.push(Node {
                        m_abs,
                        dm_abs,
                        app_mag: app,
                        dapp_mag: dapp,
                        weight,
                    });
                }
            }
        }
        out
    }

    /// 見かけの等級が `m_lim` 以下の星の数（sr あたり）。セルの重みの和。
    ///
    /// Terms: PH-18-049
    pub fn cumulative_per_sr(&self, l: f64, b: f64, m_lim: f64) -> f64 {
        self.nodes(l, b, m_lim).iter().map(|n| n.weight).sum()
    }

    /// 見かけの等級が `m_lim` 以下の星の数（deg⁻²）。論文の Table 6 と同じ単位。
    ///
    /// Terms: PH-18-049
    pub fn cumulative_per_deg2(&self, l: f64, b: f64, m_lim: f64) -> f64 {
        self.cumulative_per_sr(l, b, m_lim) / DEG2_PER_SR
    }
}

/// 天球の格子（等面積の銀緯の帯、帯ごとに等しい幅の経度の区分）。
///
/// Terms: PH-18-049
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkyGrid {
    /// 銀緯の帯の数（sin b を等分する）。
    pub bands: usize,
}

/// 格子の一つのセル。中心方向で求積し、セル内は一様に標本化する。
///
/// Terms: PH-18-049
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// セルの番号（カウンタベース RNG の pixel に使う）。
    pub index: u32,
    /// 経度の下限（rad）。
    pub l_lo: f64,
    /// 経度の幅（rad）。
    pub l_width: f64,
    /// sin b の下限。
    pub sin_lo: f64,
    /// sin b の上限。
    pub sin_hi: f64,
    /// 中心の銀経（rad）。
    pub l_center: f64,
    /// 中心の銀緯（rad）。
    pub b_center: f64,
    /// 立体角（sr）。
    pub solid_angle: f64,
}

/// 標本の一つの星。
///
/// Terms: PH-18-049
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Star {
    /// 銀経（rad）。
    pub l: f64,
    /// 銀緯（rad）。
    pub b: f64,
    /// 見かけの V 等級（減光込み）。
    pub v_mag: f64,
    /// 絶対等級（M_V）。
    pub m_abs: f64,
    /// 距離（pc）。
    pub distance_pc: f64,
}

/// 銀河座標（銀経 `l`、銀緯 `b`、rad）の方向を、ICRS の単位ベクトルに変換する。
///
/// 銀河の軸は、ICRS で定義値から作る直交座標：z 軸は銀河の北極、銀河面と赤道の昇交点の銀経が l_Ω。
/// ESA SP-1200 Vol. 1 §1.5.3 式 [1.5.8]〜[1.5.11]。1960 年の定義とは約 0.1″ 以内で一致する（同書）。
///
/// Terms: PH-18-049
pub fn galactic_to_icrs(l: f64, b: f64) -> [f64; 3] {
    let (sa, ca) = GALACTIC_POLE_RA_DEG.to_radians().sin_cos();
    let (sd, cd) = GALACTIC_POLE_DEC_DEG.to_radians().sin_cos();
    // Node direction, pole, and the third axis (pole × node) that completes the right-handed frame.
    let node = [-sa, ca, 0.0];
    let pole = [cd * ca, cd * sa, sd];
    let third = [-sd * ca, -sd * sa, cd];
    let (sl, cl) = (l - GALACTIC_NODE_LONGITUDE_DEG.to_radians()).sin_cos();
    let (sb, cb) = b.sin_cos();
    std::array::from_fn(|k| cb * (cl * node[k] + sl * third[k]) + sb * pole[k])
}

impl Star {
    /// ICRS での方向（単位ベクトル）。
    ///
    /// Terms: PH-18-049
    pub fn direction_icrs(&self) -> [f64; 3] {
        galactic_to_icrs(self.l, self.b)
    }
}

impl SkyGrid {
    /// `bands` 本の帯の格子を作る。`bands` は 1 以上。
    ///
    /// Terms: PH-18-049
    pub fn new(bands: usize) -> Result<Self, CosmosError> {
        if bands == 0 {
            return Err(CosmosError::Data("sky grid needs at least one band".into()));
        }
        Ok(Self { bands })
    }

    /// 全セルを返す。各帯の経度の数は、帯の中心の銀緯の cos に比例し、セルの辺の長さがほぼ揃う。
    ///
    /// Terms: PH-18-049
    pub fn cells(&self) -> Vec<Cell> {
        let nb = self.bands;
        let dsin = 2.0 / nb as f64;
        let mut out = Vec::new();
        let mut index = 0u32;
        for k in 0..nb {
            let sin_lo = -1.0 + dsin * k as f64;
            let sin_hi = sin_lo + dsin;
            let sin_c = 0.5 * (sin_lo + sin_hi);
            let b_c = sin_c.asin();
            let n_l = ((PI * nb as f64 * b_c.cos()).round() as usize).max(1);
            let l_width = 2.0 * PI / n_l as f64;
            for j in 0..n_l {
                let l_lo = l_width * j as f64;
                out.push(Cell {
                    index,
                    l_lo,
                    l_width,
                    sin_lo,
                    sin_hi,
                    l_center: l_lo + 0.5 * l_width,
                    b_center: b_c,
                    solid_angle: dsin * l_width,
                });
                index += 1;
            }
        }
        out
    }

    /// 格子で数えた、見かけの等級 `m_lim` 以下の星の期待数（全天）。セル中心で求積した値の和。
    ///
    /// Terms: PH-18-049
    pub fn expected_count(&self, model: &GalaxyModel, m_lim: f64) -> f64 {
        self.cells()
            .iter()
            .map(|c| model.cumulative_per_sr(c.l_center, c.b_center, m_lim) * c.solid_angle)
            .sum()
    }

    /// 見かけの等級 `m_lim` 以下の星の標本（全天）。明るい順に並べる。
    ///
    /// 各セルの星の数は平均 λ_c（= 中心での期待数 × 立体角）のポアソン分布に従う。
    /// 各星は求積のセルの重みに比例して選び、セルの中で M と m を一様に引く。
    /// 距離は、その M と m を満たす R（ニュートン法）。物理量はセルの中心の方向で評価し、
    /// 星の位置（銀経・銀緯）だけをセル内で一様に引く（セル内の密度の変化は無視する）。
    /// 乱数はすべて `echo_core::rng::Rng`（カウンタベース）で、同じ `seed` からは同じ空になる。
    ///
    /// Terms: PH-18-049
    pub fn sample(&self, model: &GalaxyModel, seed: u64, m_lim: f64) -> Vec<Star> {
        let rng = Rng::new(seed, 0);
        let draw = |cell: &Cell| {
            let mut stars = Vec::new();
            let nodes = model.nodes(cell.l_center, cell.b_center, m_lim);
            let lambda: f64 = nodes.iter().map(|n| n.weight).sum::<f64>() * cell.solid_angle;
            if lambda <= 0.0 {
                return stars;
            }
            let mut cdf = Vec::with_capacity(nodes.len());
            let mut acc = 0.0;
            for n in &nodes {
                acc += n.weight;
                cdf.push(acc);
            }
            let total = acc;
            let count = poisson(lambda, |dim| rng.uniform_f64(cell.index, 0, dim));
            for k in 0..count {
                let s = k as u32;
                let u = |dim: u32| rng.uniform_f64(cell.index, s.wrapping_add(1), dim);
                let target = u(0) * total;
                let idx = cdf.partition_point(|&c| c < target).min(nodes.len() - 1);
                let node = nodes[idx];
                let l = cell.l_lo + u(1) * cell.l_width;
                let sin_b = cell.sin_lo + u(2) * (cell.sin_hi - cell.sin_lo);
                let b = sin_b.asin();
                let m_abs = node.m_abs + (u(3) - 0.5) * node.dm_abs;
                let app = node.app_mag + (u(4) - 0.5) * node.dapp_mag;
                let Some(t) = model.ln_r_for_apparent(cell.b_center, m_abs, app) else {
                    continue;
                };
                stars.push(Star {
                    l,
                    b,
                    v_mag: app,
                    m_abs,
                    distance_pc: t.exp(),
                });
            }
            stars
        };
        // Every cell has random numbers of its own: the order of the work does not matter.
        let mut stars: Vec<Star> = self.cells().par_iter().map(draw).flatten().collect();
        stars.sort_by(|a, c| a.v_mag.total_cmp(&c.v_mag));
        stars
    }
}

/// ポアソン分布の標本。`u(dim)` は 0 以上 1 未満の一様乱数（次元 `dim` ごとに独立）。
///
/// λ ≤ 30 は逆変換、それより大きいときは正規近似（Box–Muller）を使う。
fn poisson(lambda: f64, mut u: impl FnMut(u32) -> f64) -> u64 {
    if lambda <= 30.0 {
        let x = u(0);
        let mut p = (-lambda).exp();
        let mut cum = p;
        let mut k = 0u64;
        while x > cum && k < 1000 {
            k += 1;
            p *= lambda / k as f64;
            cum += p;
        }
        k
    } else {
        let u1 = u(0).max(1e-300);
        let u2 = u(1);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        (lambda + lambda.sqrt() * z).round().max(0.0) as u64
    }
}
