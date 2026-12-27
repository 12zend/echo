//! Galaxies, nebulae, the Sun and its corona, as a camera on a telescope records them.
//!
//! The light of stars and gas is put into emitting density fields: the field holds the power per
//! volume and solid angle, the spectrum its shape. Objects too small to be resolved, like a white
//! dwarf or a star of the foreground, are drawn as the disc that the air of a good night smears
//! them into, with their real flux.
//!
//! Terms: PH-18-015, PH-18-016, PH-18-017, PH-18-018, PH-18-010, PH-18-012, PH-18-024, PH-18-025,
//! PH-18-044, PH-18-050, PH-18-006

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_cosmos::stars::GalaxyModel;
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::extended::{ToLocal, Volume, VolumeEmission};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use crate::fields::cloud;
use crate::gallery::{Setting, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::matte;
use crate::{Cx, Group, Phenomenon, flat, input, phases, rgb};

mod galaxies;
mod jets;
mod lens;
mod nebulae;
mod seasons;
mod stars;
mod sun;

/// Text of an error of a domain crate.
pub(super) fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// One parsec, m (IAU 2015 B2).
pub(super) const PC: f64 = 3.085_677_581_491_367e16;
/// Mass of the Sun, kg (IAU 2015 B3 nominal GM over CODATA G).
pub(super) const SUN_MASS: f64 = 1.988_41e30;
/// One year, s (Julian).
pub(super) const YEAR: f64 = 365.25 * 86_400.0;
/// Mass of a hydrogen atom, kg.
pub(super) const M_H: f64 = 1.673_557_5e-27;
/// Spectral flux of a star of the visual magnitude zero at 550 nm, W m⁻² m⁻¹ (Bessell et al. 1998,
/// 3.63e-11 W m⁻² nm⁻¹).
const V_ZERO: f64 = 3.63e-2;

/// Planck's law, W m⁻² sr⁻¹ m⁻¹, at the wavelength `l` (m) and the temperature `t` (K).
pub(super) fn planck_with(h: f64, c: f64, k: f64, l: f64, t: f64) -> f64 {
    let x = h * c / (l * k * t);
    if x > 700.0 {
        return 0.0;
    }
    2.0 * h * c * c / l.powi(5) / x.exp_m1()
}

/// Constants of Planck's law from the parameters: `h`, `c`, `k_B`.
pub(super) fn constants(cx: &Cx) -> Result<(f64, f64, f64), String> {
    Ok((cx.si("const.h")?, cx.si("const.c")?, cx.si("const.k_B")?))
}

/// Spectrum of a black body at `t`, scaled to the integral one over 360–830 nm (m⁻¹).
pub(super) fn body_shape(cx: &Cx, t: f64) -> Result<Spectrum, String> {
    let (h, c, k) = constants(cx)?;
    let total: f64 = (360..830)
        .map(|nm| planck_with(h, c, k, (f64::from(nm) + 0.5) * 1e-9, t) * 1e-9)
        .sum();
    Ok(rgb::sampled(|l| planck_with(h, c, k, l.value(), t) / total))
}

/// Emission lines `(nm, share)` of the Gaussian width `sigma` (nm). Each line integrates to its
/// share (m⁻¹ per unit of the field that carries it). Spectra are sampled every 5 nm, so a line
/// needs a width of some nm.
pub(super) fn lines(list: &[(f64, f64)], sigma: f64) -> Spectrum {
    let norm = 1.0 / (sigma * 1e-9 * (2.0 * PI).sqrt());
    rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        list.iter()
            .map(|&(c, s)| s * norm * (-0.5 * ((nm - c) / sigma).powi(2)).exp())
            .sum()
    })
}

/// Lattice of `f` with `n` nodes along each side of `lo..hi`, and the map from the scene into it.
/// The cells need not be cubes.
pub(super) fn grid(
    (lo, hi): (V, V),
    n: [usize; 3],
    f: impl Fn(V) -> f64 + Sync,
) -> Result<(Lattice, ToLocal), String> {
    let s = hi - lo;
    let size = [s.x, s.y, s.z];
    let step: [f64; 3] = std::array::from_fn(|k| size[k] / (n[k] - 1) as f64);
    let values = (0..n[0] * n[1] * n[2])
        .into_par_iter()
        .map(|i| {
            let k = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
            f(lo + v(
                k[0] as f64 * step[0],
                k[1] as f64 * step[1],
                k[2] as f64 * step[2],
            ))
        })
        .collect();
    let l = Lattice::new(
        v(0.0, 0.0, 0.0),
        echo_core::units::Length::new(1.0),
        n,
        values,
    )
    .map_err(|e| format!("{e:?}"))?;
    let map = ToLocal {
        linear: Mat3::from_rows([
            [1.0 / step[0], 0.0, 0.0],
            [0.0, 1.0 / step[1], 0.0],
            [0.0, 0.0, 1.0 / step[2]],
        ]),
        translation: v(-lo.x / step[0], -lo.y / step[1], -lo.z / step[2]),
    };
    Ok((l, map))
}

/// Gas or stars that give light and take none: the emission coefficient is `field · spectrum`
/// (W sr⁻¹ m⁻³ m⁻¹).
pub(super) fn shine(
    (field, map): (Lattice, ToLocal),
    spectrum: Spectrum,
) -> Result<Volume, String> {
    let field = Arc::new(field);
    Ok(
        cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
            .with_emission(VolumeEmission::Field(field, spectrum))
            .placed(&map),
    )
}

/// Glowing gas over `lo..hi` with about `n` nodes along the longest side, cut into `k` tiles along
/// each side. `f` gives the emission coefficients at a point, one for each spectrum. The renderer
/// looks for light at a fixed number of points along the diagonal of a box, so small boxes find thin
/// shells and filaments with less noise; tiles without light are left out.
pub(super) fn glowing<const N: usize>(
    (lo, hi): (V, V),
    n: usize,
    k: usize,
    f: impl Fn(V) -> [f64; N] + Sync,
    spectra: [Spectrum; N],
) -> Result<Vec<Volume>, String> {
    let s = hi - lo;
    let h = s.x.max(s.y).max(s.z) / (n - 1) as f64;
    let dims = [s.x, s.y, s.z].map(|a| ((a / h / k as f64).ceil() as usize + 1).max(2));
    let mut out = Vec::new();
    for t in 0..k * k * k {
        let tile = [t % k, t / k % k, t / (k * k)];
        let corner = lo
            + v(
                (tile[0] * (dims[0] - 1)) as f64 * h,
                (tile[1] * (dims[1] - 1)) as f64 * h,
                (tile[2] * (dims[2] - 1)) as f64 * h,
            );
        let count = dims[0] * dims[1] * dims[2];
        let values: Vec<[f64; N]> = (0..count)
            .into_par_iter()
            .map(|i| {
                let q = [i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1])];
                f(corner + v(q[0] as f64, q[1] as f64, q[2] as f64) * h)
            })
            .collect();
        if values.iter().all(|x| x.iter().all(|&e| e <= 0.0)) {
            continue;
        }
        let mut volume: Option<Volume> = None;
        for (j, spectrum) in spectra.iter().enumerate() {
            let field = Lattice::new(
                corner,
                echo_core::units::Length::new(h),
                dims,
                values.iter().map(|x| x[j].max(0.0)).collect(),
            )
            .map_err(|e| format!("{e:?}"))?;
            let base = match volume.take() {
                Some(b) => b,
                None => cloud(field.clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?,
            };
            volume =
                Some(base.with_emission(VolumeEmission::Field(Arc::new(field), spectrum.clone())));
        }
        out.extend(volume);
    }
    Ok(out)
}

/// Dust that takes light: `field` is the extinction per metre at 550 nm; it goes with `1/λ` (the
/// optical part of the law of Cardelli et al. 1989, roughly). Its scattered light is left out.
pub(super) fn dust((field, map): (Lattice, ToLocal)) -> Result<Volume, String> {
    Ok(cloud(
        field,
        rgb::sampled(|l| 550e-9 / l.value()),
        flat(0.0),
        phases::hg(0.0)?,
    )?
    .placed(&map))
}

/// Picture of glowing gas or of unresolved stars that hide nothing behind them: the light along every line
/// of sight, summed beforehand, on a sheet across the view. The radiance does not depend on the distance of
/// the sheet, which stands behind the [`field_stars`]. `texels` holds, for `w` columns by rows from the top
/// left, the amounts of three kinds of light; `basis` their spectra, W m⁻² sr⁻¹ m⁻¹ for an amount of one.
/// `wide` is the width of the sheet at the distance of the target, m, and `middle` its centre there.
///
/// `guide` gives the colour of each kind of light, with a sum of at most one. The sheet has it as its
/// reflectance; nothing shines on it, but the step that removes the grain of the computation keeps edges
/// where the colour of the surface changes, and would blur the threads of a nebula otherwise.
pub(super) fn sheet(
    view: &View,
    (middle, wide): (V, f64),
    (w, texels): (usize, &[[f64; 3]]),
    basis: [Spectrum; 3],
    guide: [[f64; 3]; 3],
) -> Result<Primitive, String> {
    let rows = texels.len() / w;
    let eye = v(view.eye[0], view.eye[1], view.eye[2]);
    let target = v(view.target[0], view.target[1], view.target[2]);
    let forward = (target - eye).normalized();
    let right = forward.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(forward);
    let away = 3.3;
    let (a, b) = (0.5 * wide, 0.5 * wide * rows as f64 / w as f64);
    let corner = |x: f64, y: f64| eye + (middle + right * (a * x) + up * (b * y) - eye) * away;
    let surf = Surf {
        v: vec![
            corner(-1.0, -1.0),
            corner(1.0, -1.0),
            corner(1.0, 1.0),
            corner(-1.0, 1.0),
        ],
        t: vec![[0, 1, 2], [0, 2, 3]],
    };
    let uv = [[0.0f32, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let uvs = Arc::new(vec![[uv[0], uv[1], uv[2]], [uv[0], uv[2], uv[3]]]);
    let map = |f: &(dyn Fn(&[f64; 3]) -> [f64; 3] + Sync), basis: [Spectrum; 3]| {
        let image = texels
            .iter()
            .map(|c| {
                let c = f(c).map(|x| x as f32);
                [c[0], c[1], c[2], 1.0]
            })
            .collect();
        Ok::<_, String>(SpectralMap {
            placement: Placement {
                image: Arc::new(Image::new(w, rows, image).ok_or("image")?),
                uvs: uvs.clone(),
                transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                wrap: [Wrap::Clamp; 2],
            },
            basis: Arc::new(basis),
        })
    };
    let mean: [f64; 3] = std::array::from_fn(|k| {
        (texels.iter().map(|c| c[k]).sum::<f64>() / texels.len() as f64).max(1e-300)
    });
    // In proportion to the light, up to the brightest half per cent.
    let colour = |c: &[f64; 3]| -> [f64; 3] {
        std::array::from_fn(|j| (0..3).map(|k| guide[k][j] * c[k]).sum())
    };
    let mut order: Vec<f64> = texels.iter().map(|c| colour(c)[1]).collect();
    order.sort_by(f64::total_cmp);
    let top = order[order.len() * 995 / 1000].max(1e-300);
    let tone = move |c: &[f64; 3]| colour(c).map(|x| (0.9 * x / top).min(0.95));
    let one: [Spectrum; 3] = std::array::from_fn(|k| rgb::sampled(move |l| rgb::basis_at(l)[k]));
    // The strength of the lamp, seen by the search for lights; the image is relative to it.
    let at = echo_core::units::Length::new(580e-9);
    let level = (0..3)
        .map(|k| mean[k] * basis[k].eval(at))
        .sum::<f64>()
        .max(1e-300);
    let glow = Material {
        emission: echo_core::units::SpectralRadiance::new(level),
        ..Material::lambertian(flat(1.0))
    };
    surf.with(
        glow.with_emission_map(map(&|c| c.map(|x| x / level), basis)?)
            .with_reflectance_map(map(&tone, one)?),
    )
}

/// Star too small to be resolved, drawn as a disc of the angular radius `seeing` (rad) seen from
/// `eye`, with the spectral flux `flux(λ)` (W m⁻² m⁻¹) at the eye.
pub(super) fn point(at: V, eye: V, seeing: f64, flux: impl Fn(f64) -> f64) -> Primitive {
    let d = (at - eye).norm();
    let radiance = rgb::sampled(|l| flux(l.value()) / (PI * seeing * seeing));
    Primitive::new(
        Shape::Sphere(Sphere::new(at, seeing * d)),
        matte([0.0; 3]).with_emission_spectrum(radiance),
    )
}

/// Stars of the Milky Way in front of a distant object, as many as the model of the Galaxy of
/// Bahcall & Soneira (`echo-cosmos`) gives at the galactic latitude `b` (degrees) down to the
/// magnitude `faint`, at most `cap` of the brightest. They stand on a plane behind the object, which
/// changes nothing for a camera near the view. Places and colours are random.
pub(super) fn field_stars(
    cx: &Cx,
    view: &View,
    b: f64,
    faint: f64,
    cap: usize,
    seed: u64,
) -> Result<Vec<Primitive>, String> {
    let model = GalaxyModel::from_params(cx.params).map_err(text)?;
    let (b, l) = (b.to_radians(), 0.5 * PI);
    let eye = v(view.eye[0], view.eye[1], view.eye[2]);
    let at = v(view.target[0], view.target[1], view.target[2]);
    let forward = (at - eye).normalized();
    let right = forward.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(forward);
    // Somewhat more than a 3:2 picture.
    let half = (0.5 * view.fov).to_radians() * 1.15;
    let area = (2.0 * half.to_degrees()) * (3.0 * half.to_degrees());
    let mags: Vec<f64> = (0..=((faint - 3.0) * 2.0) as usize)
        .map(|k| 3.0 + 0.5 * k as f64)
        .collect();
    let counts: Vec<f64> = mags
        .iter()
        .map(|&m| model.cumulative_per_deg2(l, b, m) * area)
        .collect();
    let all = counts.last().copied().unwrap_or(0.0);
    let n = (all.round() as usize).min(cap);
    let rng = Rng::new(seed, 0x57A6);
    let far = (at - eye).norm() * 3.0;
    let seeing = (0.5 * view.fov).to_radians() / 160.0;
    let (h, c, k) = constants(cx)?;
    Ok((0..n as u32)
        .map(|i| {
            let u = |j| rng.uniform_f64(i, 0, j);
            // Magnitude where the count reaches the share u of the n brightest.
            let want = u(0) * n as f64;
            let j = counts
                .iter()
                .position(|&c| c >= want)
                .unwrap_or(mags.len() - 1);
            let m = if j == 0 {
                mags[0]
            } else {
                let (a, b) = (counts[j - 1], counts[j]);
                mags[j - 1] + 0.5 * ((want - a) / (b - a).max(1e-12)).clamp(0.0, 1.0)
            };
            // Most faint stars at high latitudes are K and M dwarfs and old turn-off stars.
            let t = 3400.0 + 3600.0 * u(1).powf(1.5);
            let x = (2.0 * u(2) - 1.0) * 1.5 * half;
            let y = (2.0 * u(3) - 1.0) * half;
            let dir = (forward + right * x.tan() + up * y.tan()).normalized();
            let v550 = V_ZERO * 10f64.powf(-0.4 * m) / planck_with(h, c, k, 550e-9, t);
            point(eye + dir * far, eye, seeing, |l| {
                v550 * planck_with(h, c, k, l, t)
            })
        })
        .collect())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "spiral_galaxy",
        label: "渦巻銀河",
        group: Group::Space,
        terms: &["PH-18-024", "PH-18-025"],
        about: "古い星の円盤とバルジ、腕の少し下流で生まれる若い青い星と電離ガス（赤い HII 領域）、腕の内側の塵の帯。回転は星の円盤・バルジと暗黒物質のハロー（NFW）の重力から求め、ハローのおかげで外側でも速さが落ちない。腕の模様は共回転半径（円盤の尺度の 3 倍）のガスと同じ角速度で回り、星の塊は場所ごとの角速度で引き伸ばされる。腕は対数らせんで決まった形、塊とガスのむらは乱数。輝線は色のために 8 nm に広げる。時間は 1 秒を 1000 万年に縮める",
        inputs: &[
            input("scale", "円盤の長さの尺度", "kpc", 3.0, 1.0, 8.0),
            input("pitch", "腕の巻きの角度", "°", 15.0, 5.0, 35.0),
            input("arms", "腕の数", "1", 2.0, 1.0, 4.0),
            input("halo", "暗黒物質のハローの質量", "10¹² M☉", 1.0, 0.0, 5.0),
            input("tilt", "円盤の傾き（0 が正面）", "°", 30.0, 0.0, 89.0),
            input("dust", "塵の量（1 が現実）", "1", 1.0, 0.0, 5.0),
            SEED,
        ],
        duration: Some(20.0),
        view: galaxies::SPIRAL_VIEW,
        build: galaxies::spiral_galaxy,
    },
    Phenomenon {
        id: "galaxy_collision",
        label: "銀河の衝突と潮汐の尾",
        group: Group::Space,
        terms: &["PH-18-050"],
        about: "二つの銀河をプラマー球の重力の塊とし、放物線の軌道ですれ違わせる。円盤の星は試験粒子として両方の重力で動き、軌道と同じ向きに回る円盤から長い潮汐の尾と橋が伸びる（Toomre & Toomre 1972 の制限多体計算）。星どうしの重力、ハローの摩擦による合体、ガスと星の誕生は扱わない。星の初めの場所は乱数。時間は 1 秒を 2000 万年に縮め、最接近は 12.5 秒",
        inputs: &[
            input("mass", "大きい銀河の質量", "10¹¹ M☉", 1.0, 0.1, 10.0),
            input("ratio", "小さい銀河の質量の比", "1", 0.6, 0.1, 1.0),
            input("peri", "最接近の距離", "kpc", 18.0, 5.0, 80.0),
            input("tilt", "小さい銀河の円盤の傾き", "°", 50.0, 0.0, 180.0),
            SEED,
        ],
        duration: Some(40.0),
        view: galaxies::COLLISION_VIEW,
        build: galaxies::galaxy_collision,
    },
    Phenomenon {
        id: "lensed_arcs",
        label: "銀河団の重力レンズと弧",
        group: Group::Space,
        terms: &["PH-18-025", "PH-18-006"],
        about: "銀河団の暗黒物質のハロー（NFW）の重力が、遠くの青い銀河の光を曲げて弧や多重の像にする。弱い重力の中の光の道は屈折率 n = 1 − 2Φ/c² の媒質の中と同じなので、ハローの重力ポテンシャルを屈折率の場にして光線を追う。距離は膨張宇宙の角径距離で、角度が変わらないように平らな場面に置き直す。手前の銀河団の黄色い銀河の場所と、背景の銀河の星の塊は乱数",
        inputs: &[
            input(
                "mass",
                "銀河団のハローの質量 M₂₀₀",
                "10¹⁵ M☉",
                1.0,
                0.05,
                3.0,
            ),
            input("concentration", "ハローの集中度 c₂₀₀", "1", 6.0, 2.0, 15.0),
            input("zl", "銀河団の赤方偏移", "1", 0.3, 0.05, 1.0),
            input("zs", "背景の銀河の赤方偏移", "1", 1.5, 0.5, 5.0),
            input("offset", "背景の銀河のずれ", "″", 3.0, 0.0, 30.0),
            SEED,
        ],
        duration: None,
        view: lens::VIEW,
        build: lens::lensed_arcs,
    },
    Phenomenon {
        id: "redshift_field",
        label: "遠い銀河ほど赤く小さい深宇宙の写真",
        group: Group::Space,
        terms: &["PH-18-012", "PH-18-010"],
        about: "銀河を共動体積に一様に散らす。膨張する宇宙（ΛCDM）の距離から、見かけの大きさは角径距離で決まり（赤方偏移 1.6 あたりより遠いとかえって大きく見える）、光は波長が 1+z 倍に伸び、面の明るさは (1+z)⁴ で暗くなる。どの銀河も大きさと明るさは同じで、古い星だけの赤い銀河と若い星をまぜた銀河の二種類。場所・向き・種類は乱数。銀河の進化と銀河間の水素の吸収は扱わない",
        inputs: &[
            input("count", "銀河の数", "1", 60.0, 5.0, 400.0),
            input("zmax", "いちばん遠い赤方偏移", "1", 3.0, 0.2, 6.0),
            SEED,
        ],
        duration: None,
        view: galaxies::DEEP_VIEW,
        build: galaxies::redshift_field,
    },
    Phenomenon {
        id: "planetary_nebula",
        label: "惑星状星雲と白色矮星",
        group: Group::Space,
        terms: &["PH-18-044"],
        about: "白色矮星（半径は質量から Nauenberg の式）の強い紫外線が、膨らむガスの殻を光らせる。星に近い内側は二重電離の酸素で青緑、外側の電離の境目は水素とイオン化窒素で赤い。殻の半径は速さ×年齢。中心の星は見かけの大きさを星像にし、明るさは計算値。殻の形は決まった形、むらは乱数",
        inputs: &[
            input("mass", "白色矮星の質量", "M☉", 0.6, 0.2, 1.35),
            input("temperature", "白色矮星の温度", "K", 1.2e5, 3.0e4, 2.5e5),
            input(
                "age",
                "殻を吹き出してからの年数",
                "年",
                7000.0,
                500.0,
                30000.0,
            ),
            input("speed", "殻の膨らむ速さ", "km/s", 25.0, 5.0, 60.0),
            SEED,
        ],
        duration: Some(20.0),
        view: nebulae::PN_VIEW,
        build: nebulae::planetary_nebula,
    },
    Phenomenon {
        id: "supernova_remnant",
        label: "超新星残骸",
        group: Group::Space,
        terms: &["PH-18-018"],
        about: "爆発の放出物はまず一定の速さで広がり、掃き集めた星間ガスが放出物の質量に並ぶとセドフ・テイラーの爆風（R ∝ (E t²/ρ)^⅕）になる。殻のガスは衝撃で 4 倍に詰まり、冷えながら水素（赤）・硫黄（赤）・酸素（青緑）の線で光る。網目の筋（レイリー・テイラー不安定と星間ガスのむら）は乱数。中の高温のガスは X 線でしか光らないので見えない。時間は 1 秒を 500 年に縮める",
        inputs: &[
            input("energy", "爆発のエネルギー", "10⁴⁴ J", 1.0, 0.1, 10.0),
            input("density", "星間ガスの密度", "個/cm³", 1.0, 0.01, 100.0),
            input("ejecta", "放出物の質量", "M☉", 1.4, 0.5, 20.0),
            input("age", "爆発からの年数", "年", 10000.0, 100.0, 40000.0),
            SEED,
        ],
        duration: Some(20.0),
        view: nebulae::SNR_VIEW,
        build: nebulae::supernova_remnant,
    },
    Phenomenon {
        id: "sun_disc",
        label: "太陽面（黒点・周縁減光・白色光フレア）",
        group: Group::Space,
        terms: &["PH-18-015", "PH-18-017"],
        about: "光度と半径から有効温度を求め、灰色大気（エディントン近似）の温度の深さ分布から、縁ほど浅く冷たい層が見えて暗く赤くなる。黒点の暗部と半暗部は低い温度、縁の白斑は少し高い温度。大きな黒点群でフレアが起こり、磁場のエネルギーが光の曲線（急な立ち上がりと指数の減衰）で二本のリボンを明るくする。黒点の場所と大きさは乱数。光る面の明るさは既定の向き（+z）から見た近似で、粒状斑は扱わない",
        inputs: &[
            input("spots", "黒点群の数", "1", 5.0, 0.0, 20.0),
            input("field", "フレアの磁場", "T", 0.1, 0.0, 0.3),
            input("size", "フレアの領域の大きさ", "Mm", 30.0, 5.0, 60.0),
            SEED,
        ],
        duration: Some(3600.0),
        view: sun::DISC_VIEW,
        build: sun::sun_disc,
    },
    Phenomenon {
        id: "solar_corona",
        label: "皆既日食のコロナとプロミネンス",
        group: Group::Space,
        terms: &["PH-18-016"],
        about: "月が太陽の光球を隠し、コロナの電子が散らす光球の光（白い）と、縁のプロミネンスの水素の光（赤い）が見える。電子の密度は内側を Baumbach の式、外側をパーカーの太陽風（速さが増すぶん薄くなる）でつなぐ。ストリーマーの形とプロミネンスの場所は乱数、散乱は向きによらないとする。月は時間とともに動き、初めと終わりに光球が縁から覗く。地球の自転と空の明るさは扱わない",
        inputs: &[
            input("moon", "月までの距離", "千 km", 363.3, 356.0, 406.0),
            input("wind", "コロナの温度", "MK", 1.5, 0.8, 3.0),
            input("streamers", "ストリーマーの強さ", "1", 1.0, 0.0, 3.0),
            SEED,
        ],
        duration: Some(300.0),
        view: sun::ECLIPSE_VIEW,
        build: sun::solar_corona,
    },
    Phenomenon {
        id: "nova",
        label: "天の川に現れた新星",
        group: Group::Space,
        terms: &["PH-18-045"],
        about: "白色矮星に降り積もった水素が燃え、暗い連星が数日で 11 等ほど明るくなって、また暗くなる。明るさは最大の絶対等級と距離から（ピークの絶対等級と減光の速さ t₂ は param）、上がりは 2 日で、そのあとは t₂ ごとに 2 等ずつ下がる。初めは 8000 K の火の玉の色で、暗くなるほど水素の Hα が強くなって赤くなる（割合は未照合）。天の川の塵で 1 kpc あたり 1 等暗く赤くなる。周りの星は銀河のモデルの数で、場所と色は乱数。殻は小さすぎて写らない。時間は 1 秒を 1 日に縮める",
        inputs: &[SEED],
        duration: Some(60.0),
        view: stars::NOVA_VIEW,
        build: stars::nova,
    },
    Phenomenon {
        id: "pulsar",
        label: "かに星雲とパルサー",
        group: Group::Space,
        terms: &["PH-18-019", "PH-18-020"],
        about: "超新星の跡に残った中性子星が 33 ミリ秒で回り、磁極の光の束が視線を横切るたびに光る（周期・周期の伸び・磁軸の傾き・束の幅は param）。回転が遅くなって失うエネルギー 4π²IṖ/P³ が星雲の電子を光らせ、その 2.5 % が青白いシンクロトロンの光になる（未照合）。外側の網目の筋は水素・窒素・硫黄・酸素の線で光る。星雲は 4.4×2.9 pc の楕円体で、縁のでこぼこと網目の筋は乱数の場がゼロになる所に置いた作り物。手前の塵が 1.6 等暗く赤くする（未照合）。奥を隠さない光なので、視線に沿った和を背後の一枚の面に描く。時間は本当の速さ",
        inputs: &[SEED],
        duration: Some(0.067),
        view: stars::CRAB_VIEW,
        build: stars::pulsar,
    },
    Phenomenon {
        id: "seasons",
        label: "一年の同じ時刻の太陽（アナレンマ）",
        group: Group::Space,
        terms: &["PH-18-054"],
        about: "毎週同じ時計の時刻に同じ向きで撮った太陽の像を、前景の一枚に重ねた写真。地軸の傾きで太陽は夏に高く冬に低くなり、軌道が楕円で傾いているので時計の時刻とずれて 8 の字を描く。太陽の向きは地球の軌道と自転の暦の計算（歳差・光行差を含む）から求め、大気の屈折と減光は入れない。太陽の像は光を 10 万分の 1 にするフィルター越し。前景と空は 3 月の一枚。時間は 1 秒を 1 日に縮め、2027 年 1 月 1 日から始める",
        inputs: &[
            input("latitude", "緯度", "°", 35.0, -66.0, 66.0),
            input("longitude", "経度（東が正）", "°", 135.0, -180.0, 180.0),
            input(
                "zone",
                "時計の時刻帯（世界時からの時間）",
                "h",
                9.0,
                -12.0,
                14.0,
            ),
            input("hour", "撮る時刻", "h", 9.0, 6.0, 18.0),
            input("every", "撮る間隔", "日", 7.0, 1.0, 30.0),
        ],
        duration: Some(365.0),
        view: seasons::VIEW,
        build: seasons::seasons,
    },
    Phenomenon {
        id: "relativistic_jet",
        label: "巨大楕円銀河の相対論的ジェット",
        group: Group::Space,
        terms: &["PH-18-023"],
        about: "M87 のような銀河の中心から、光速に近いプラズマの噴流が出る。こちらへ向かう側の光はドップラー効果で δ^(2+α) 倍に強まり、反対側はほとんど見えない。塊は見かけの速さ β sinθ/(1−β cosθ) で光速より速く動いて見える。光はシンクロトロンの冪（α = 0.7）で青白く、銀河は古い星の黄色い光で、中心が平らな Nuker の形に置き、明るさは全光度のヘルンクイスト球に 40″ で合わせる（未照合）。塊の初めの場所は M87 のハッブルの写真を目で読んだ値、球状星団の場所とジェットのねじれは乱数。光を吸うものは無いので、視線に沿った和を一枚の面に描く。時間は 1 秒を 10 年に縮める",
        inputs: &[
            input("lorentz", "ローレンツ因子 Γ", "1", 4.0, 1.05, 20.0),
            input("angle", "視線とジェットの角度", "°", 17.0, 2.0, 90.0),
            input(
                "power",
                "ジェット自身の座標での光の強さ",
                "10³³ W",
                3.8,
                0.1,
                100.0,
            ),
            SEED,
        ],
        duration: Some(100.0),
        view: jets::VIEW,
        build: jets::relativistic_jet,
    },
];

/// Surroundings of the entries in their sample pictures: most stand in space.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[("seasons", Setting::Place("meadow"))];

#[cfg(test)]
mod tests {
    use super::*;

    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 299_792_458.0;
    const K: f64 = 1.380_649e-23;

    /// The black body integrates to one over the band, and lines to their shares.
    #[test]
    fn spectra_are_normalised() {
        let p = crate::library::params();
        let cx = Cx::new(p, &[], &[], 0.0).unwrap();
        let s = body_shape(&cx, 5772.0).unwrap();
        let at = |nm: f64| echo_core::units::Length::new(nm * 1e-9);
        let sum: f64 = (360..830)
            .map(|nm| s.eval(at(f64::from(nm) + 0.5)) * 1e-9)
            .sum();
        assert!((sum - 1.0).abs() < 0.02, "{sum}");
        let l = lines(&[(500.7, 2.0), (656.3, 1.0)], 8.0);
        let sum: f64 = (4000..8000)
            .map(|k| l.eval(at(f64::from(k) * 0.1)) * 0.1e-9)
            .sum();
        assert!((sum - 3.0).abs() < 0.05, "{sum}");
    }

    /// Wien's displacement law: the peak of the black body at 5772 K lies near 502 nm.
    #[test]
    fn planck_peaks_where_wien_says() {
        let peak = (3000..10000)
            .map(|k| f64::from(k) * 1e-10)
            .max_by(|a, b| {
                planck_with(H, C, K, *a, 5772.0).total_cmp(&planck_with(H, C, K, *b, 5772.0))
            })
            .unwrap();
        let wien = 2.897_771_955e-3 / 5772.0;
        assert!((peak - wien).abs() < 1e-9, "{peak} {wien}");
    }

    /// Near the north galactic pole the model gives some hundreds of stars per square degree down to
    /// the magnitude 20 (Bahcall & Soneira 1980, Table 6, about 500 at b = 90°; unverified).
    #[test]
    fn foreground_stars_are_few() {
        let p = crate::library::params();
        let cx = Cx::new(p, &[], &[], 0.0).unwrap();
        let view = View::new(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            0.5,
            crate::gallery::Light::Void,
        );
        let stars = field_stars(&cx, &view, 60.0, 20.0, 10_000, 1).unwrap();
        // 0.575° × 0.86° of sky.
        let per_deg2 = stars.len() as f64 / (0.575 * 0.8625);
        assert!((100.0..2000.0).contains(&per_deg2), "{per_deg2}");
    }
}
