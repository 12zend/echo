//! Radio waves and light that run free, run in a guide, leak through a gap and grow in a laser.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::units::{Frequency, Length, Quantity};
use echo_em::discharges::spectra::{NEON_GLOW, line_spectrum};
use echo_em::waves::dipole::{fields, larmor_power};
use echo_em::waves::waveguide::{PlateMode, plate_mode};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::{ToLocal, Volume, VolumeEmission};
use echo_optmat::emission::planck::spectral_radiance;
use echo_optmat::wave_optics::multilayer::{Film, Stack, respond};

use super::kit::{
    Ink, brass, cable, drum, laboratory, lines, pictured, plastic, rod, scaled, sheet, text,
    thin_glass, turned,
};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::surfaces::{clear, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, library, phases, rgb, stuff};

const VACUUM: f64 = 299_792_458.0;

/// Light of a laser beam from `a` to `b` that the smoke in the room scatters: `sigma` of the power per metre, evenly
/// to all sides. The profile is Gaussian with the 1/e² radius `r`.
pub(super) fn beam(
    a: V,
    b: V,
    r: f64,
    (watts, nm): (f64, f64),
    sigma: f64,
) -> Result<Volume, String> {
    let long = (b - a).norm();
    let x = (b - a).normalized();
    let y = perpendicular(x);
    let z = x.cross(y);
    let field = tabulate(v(0.0, -1.0, -1.0), v(1.0, 1.0, 1.0), 33, |p| {
        let q = p.y * p.y + p.z * p.z;
        if q < 1.0 { 2.0 * (-4.5 * q).exp() } else { 0.0 }
    })?;
    let field = Arc::new(field);
    // The box is 1.5 radii wide on each side.
    let w = 1.5 * r;
    let rows = [
        [x.x / long, x.y / long, x.z / long],
        [y.x / w, y.y / w, y.z / w],
        [z.x / w, z.y / w, z.z / w],
    ];
    let linear = Mat3::from_rows(rows);
    let map = ToLocal {
        linear,
        translation: linear.mul_vec(a) * -1.0,
    };
    let light = lines(watts * sigma / (4.0 * PI * PI * r * r), &[(nm, 1.0)]);
    Ok(
        cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
            .with_emission(VolumeEmission::Field(field, light))
            .placed(&map),
    )
}

/// White card with the spot of a beam of `watts` in its middle.
pub(super) fn card(
    origin: V,
    (eu, ev): (V, V),
    r: f64,
    (watts, nm): (f64, f64),
) -> Result<Primitive, String> {
    let (w, h) = (eu.norm(), ev.norm());
    let peak = 2.0 * watts / (PI * r * r);
    // Paper returns about 0.8.
    let light = lines(0.8 * peak / PI, &[(nm, 1.0)]);
    sheet(
        origin,
        (eu, ev),
        (600, 600),
        Ink::Glow(Box::new([light, flat(0.0), flat(0.0)]), [0.8, 0.8, 0.78]),
        |a, b| {
            let q = ((a - 0.5) * w).hypot((b - 0.5) * h) / r;
            [(-2.0 * q * q).exp(), 0.0, 0.0]
        },
    )
}

/// Power (W) that a half-wave aerial gives to a matched lamp at the place `at` from a small upright dipole that
/// radiates `watts`. `lie` is the direction of its rods. The voltage in it is that of the field along the rods over
/// the length `λ/π`; its resistance is 73 Ω.
///
/// Terms: PH-07-023, PH-07-024, PH-07-025, PH-07-026
fn received(watts: f64, hertz: f64, at: V, lie: V) -> Result<f64, String> {
    let f = Frequency::new(hertz);
    // Moment for the wanted power: the power goes with its square.
    let unit = larmor_power(Quantity::new(1e-12), f).value();
    let moment = 1e-12 * (watts / unit).sqrt();
    let r = at.norm();
    let theta = (at.y / r).acos();
    let e = fields(Quantity::new(moment), f, Length::new(r), theta).map_err(text)?;
    let out = at.normalized();
    let ring = out.cross(v(0.0, 1.0, 0.0));
    // Direction in which the polar angle grows.
    let down = if ring.norm() > 1e-9 {
        out.cross(ring.normalized()) * -1.0
    } else {
        v(1.0, 0.0, 0.0)
    };
    let part = |er: f64, et: f64| (out * er + down * et).dot(lie);
    let (re, im) = (
        part(e.e_r.re.value(), e.e_theta.re.value()),
        part(e.e_r.im.value(), e.e_theta.im.value()),
    );
    let volts = (re * re + im * im).sqrt() * VACUUM / hertz / PI;
    Ok(volts * volts / (8.0 * 73.0))
}

fn aerial_lamps(cx: &Cx) -> Result<Parts, String> {
    let hertz = cx.get("frequency") * 1e6;
    let wave = VACUUM / hertz;
    let watts = cx.get("power");
    let high = 0.17;
    let from = v(-0.50, high, 0.0);
    let half = 0.25 * wave;
    let planck = cx.planck()?;
    let mut parts = laboratory(0.5, cx.get("room"))?;
    let up = v(0.0, 1.0, 0.0);
    // Transmitter: a box with two brass rods on a post.
    let mut post = drum(v(from.x, 0.0, 0.0), up, 0.04, 0.012);
    post.add(rod(
        v(from.x, 0.01, 0.0),
        v(from.x, high - 0.05, 0.0),
        0.007,
    ));
    post.add(Surf::block(
        from + v(-0.05, -0.02, -0.02),
        from + v(-0.008, 0.02, 0.02),
        0.002,
    ));
    post.add(Surf::block(
        v(from.x - 0.006, high - 0.055, -0.006),
        v(from.x + 0.006, high - 0.05, 0.006),
        0.001,
    ));
    parts.push(post.with(plastic([0.04, 0.045, 0.05], 561)?)?);
    let mut metal_rods = Surf::default();
    let rods = |at: V, lie: V| {
        let mut s = rod(at + lie * 0.004, at + lie * half, 0.0018);
        s.add(rod(at - lie * 0.004, at - lie * half, 0.0018));
        s
    };
    metal_rods.add(rods(from, up));
    parts.push(
        cable(
            &[
                from + v(-0.05, 0.0, 0.0),
                v(-0.62, 0.12, 0.01),
                v(-0.68, 0.01, 0.03),
                v(-0.85, 0.003, 0.1),
                v(-1.2, 0.003, 0.05),
            ],
            0.003,
        )
        .round(matte([0.02; 3]))?,
    );
    // Lamps: place and direction of the rods. The last two lie across the field and stand above the end of the
    // transmitting rods.
    let list = [
        (v(-0.36, high, 0.02), up),
        (v(-0.22, high, -0.10), up),
        (v(-0.04, high, 0.0), up),
        (v(0.18, high, -0.12), up),
        (v(0.44, high, -0.02), up),
        (v(-0.10, high, 0.16), v(0.94, 0.0, 0.342)),
    ];
    let mut bases = Surf::default();
    let mut bulbs = Surf::default();
    for (at, lie) in list {
        metal_rods.add(rods(at, lie));
        bases.add(drum(v(at.x, 0.0, at.z - 0.004), up, 0.026, 0.01));
        bases.add(rod(
            v(at.x, 0.008, at.z - 0.006),
            v(at.x, high, at.z - 0.006),
            0.003,
        ));
        let got = received(watts, hertz, at - from, lie)?;
        // Small lamp of 0.3 W at 2300 K. Its heat leaves as light and as heat rays: T goes as the fourth root.
        let kelvin = (300f64.powi(4) + 2300f64.powi(4) * got / 0.3)
            .powf(0.25)
            .min(3400.0);
        // Tungsten shines with about 0.43 of a black body in the visible; the area gives off 0.3 W with 0.28.
        let area = 0.3 / (0.28 * 5.670_374e-8 * 2300f64.powi(4));
        let long = 0.004;
        let thick = area / (2.0 * PI * long);
        let light =
            rgb::sampled(|l| 0.43 * spectral_radiance(&planck, l, Quantity::new(kelvin)).value());
        let front = at + v(0.0, 0.0, 0.011);
        parts.push(
            rod(
                front - v(0.5 * long, 0.0, 0.0),
                front + v(0.5 * long, 0.0, 0.0),
                thick,
            )
            .with(matte([0.3; 3]).with_emission_spectrum(light))?,
        );
        let mut bulb = Surf::lathe(
            &(0..=24)
                .map(|i| {
                    let a = PI * (f64::from(i) / 24.0 - 0.5);
                    ((0.008 * a.cos()).max(0.0), 0.008 * a.sin())
                })
                .collect::<Vec<_>>(),
            32,
        );
        bulb.map(|p| p + front);
        bulbs.add(bulb);
    }
    parts.push(bulbs.round(thin_glass()?)?);
    parts.push(metal_rods.with(brass(0.2)?)?);
    parts.push(bases.with(stuff::pine(0.4, 562)?)?);
    Ok(parts.into())
}

/// Shares of the light that come back from a gap of air of the width `gap` between two glasses of the index `n`, and
/// that go on through it, at 45°, for light that vibrates half across and half along the plane.
///
/// Terms: PH-08-080
fn through_the_gap(n: f64, gap: f64, nm: f64) -> Result<(f64, f64), String> {
    use echo_optmat::thinfilm::Polarization;
    let c = |x: f64| echo_core::math::complex::Complex64::new(x, 0.0);
    let stack = Stack {
        incident: c(n),
        films: vec![Film {
            index: c(1.0),
            thickness: Length::new(gap),
        }],
        substrate: c(n),
    };
    let mut out = (0.0, 0.0);
    for pol in [Polarization::S, Polarization::P] {
        let r = respond(&stack, 0.25 * PI, Length::new(nm * 1e-9), pol).map_err(text)?;
        out.0 += 0.5 * r.reflectance;
        out.1 += 0.5 * r.transmittance;
    }
    Ok(out)
}

/// Corner prism with the right angle at `corner` and legs `a` and `b`, of the height `h`.
fn corner_prism(corner: V, a: V, b: V, h: f64) -> Surf {
    let e = 0.02;
    // Edges are ground off a little.
    let ring = [
        corner + a * e,
        corner + a * (1.0 - e),
        corner + a * (1.0 - e) + b * (0.4 * e),
        corner + b * (1.0 - e) + a * (0.4 * e),
        corner + b * (1.0 - e),
        corner + b * e,
    ];
    let up = v(0.0, h, 0.0);
    let mut s = Surf {
        v: ring
            .iter()
            .copied()
            .chain(ring.iter().map(|p| *p + up))
            .collect(),
        t: Vec::new(),
    };
    for k in 1..5 {
        s.push(0, k + 1, k);
        s.push(6, 6 + k, 7 + k);
    }
    for k in 0..6 {
        let j = (k + 1) % 6;
        s.push(k, j, 6 + j);
        s.push(k, 6 + j, 6 + k);
    }
    let volume: f64 =
        s.t.iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| s.v[i as usize] - corner);
                a.dot(b.cross(c))
            })
            .sum();
    if volume < 0.0 {
        s.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    s
}

fn prism_gap(cx: &Cx) -> Result<Parts, String> {
    let nm = cx.get("wavelength");
    let glass = library::clear("N-BK7")?;
    let n = glass
        .refractive_index(Length::new(nm * 1e-9))
        .map_err(text)?;
    // The piezo closes the gap evenly.
    let far = cx.get("gap") * 1e-9;
    let gap = far * (1.0 - cx.time / 8.0).clamp(0.0, 1.0);
    let (back, on) = through_the_gap(n, gap, nm)?;
    // Faces towards the beam lose 4.2 % each.
    let face = 1.0 - ((n - 1.0) / (n + 1.0)).powi(2);
    let watts = 1e-3 * cx.get("power");
    let (a, y) = (0.040, 0.085);
    let half = 0.5 * a;
    let r = 1.2e-3;
    let mut parts = laboratory(0.45, cx.get("room"))?;
    // The beam goes along +x; the gap turns the light back towards −z. It is drawn 0.1 mm wide: the eye cannot tell.
    let d = 5e-5;
    let low = y - half;
    let first = corner_prism(v(-half - d, low, -half), v(a, 0.0, 0.0), v(0.0, 0.0, a), a);
    let second = corner_prism(v(half + d, low, half), v(-a, 0.0, 0.0), v(0.0, 0.0, -a), a);
    parts.push(first.with(clear("N-BK7")?)?);
    parts.push(second.with(clear("N-BK7")?)?);
    // Table for the prisms with the piezo that pushes the second one.
    let mut stand = drum(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.035, 0.008);
    stand.add(rod(v(0.0, 0.006, 0.0), v(0.0, low - 0.006, 0.0), 0.008));
    stand.add(Surf::block(
        v(-0.75 * a, low - 0.0065, -0.75 * a),
        v(0.75 * a, low - 1e-4, 0.75 * a),
        0.001,
    ));
    parts.push(stand.with(plastic([0.03; 3], 571)?)?);
    let at = |x: f64, z: f64| v(x, y, z);
    // Laser on a post.
    let mut tube = rod(at(-0.36, 0.0), at(-0.16, 0.0), 0.014);
    tube.add(rod(v(-0.26, 0.006, 0.0), v(-0.26, y - 0.01, 0.0), 0.007));
    tube.add(drum(v(-0.26, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.03, 0.008));
    parts.push(tube.with(plastic([0.025; 3], 572)?)?);
    parts.push(rod(at(-0.16, 0.0), at(-0.152, 0.0), 0.008).with(metal("Al", 0.2)?)?);
    let (dx, dz, tall) = (0.17, -0.17, 0.10);
    let went = watts * face * on * face;
    let came = watts * face * back * face;
    parts.push(card(
        at(dx, -0.05) - v(0.0, 0.5 * tall, 0.0),
        (v(0.0, 0.0, 0.1), v(0.0, tall, 0.0)),
        r,
        (went, nm),
    )?);
    parts.push(card(
        at(-0.05, dz) - v(0.0, 0.5 * tall, 0.0),
        (v(0.1, 0.0, 0.0), v(0.0, tall, 0.0)),
        r,
        (came, nm),
    )?);
    let mut boards = Surf::block(
        at(dx + 5e-4, -0.052) - v(0.0, 0.052, 0.0),
        at(dx + 0.004, 0.052) + v(0.0, 0.052, 0.0),
        5e-4,
    );
    boards.add(Surf::block(
        at(-0.052, dz - 0.004) - v(0.0, 0.052, 0.0),
        at(0.052, dz - 5e-4) + v(0.0, 0.052, 0.0),
        5e-4,
    ));
    for foot in [v(dx + 0.006, 0.0, 0.0), v(0.0, 0.0, dz - 0.006)] {
        boards.add(drum(foot, v(0.0, 1.0, 0.0), 0.022, 0.008));
        boards.add(rod(foot, foot + v(0.0, 0.05, 0.0), 0.004));
    }
    parts.push(boards.with(plastic([0.06; 3], 573)?)?);
    let sigma = 3.912 / cx.get("visibility");
    let volumes = vec![
        beam(at(-0.152, 0.0), at(-half - d, 0.0), r, (watts, nm), sigma)?,
        beam(at(half + d, 0.0), at(dx, 0.0), r, (went, nm), sigma)?,
        beam(at(0.0, -half), at(0.0, dz), r, (came, nm), sigma)?,
    ];
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

/// Rise of the temperature (K) of damp paper after `seconds` where the field is strongest, in a guide `a × b` that
/// carries `watts` to a closed end and back. Losses `ω ε₀ ε″ E²/2` heat it; both faces cool with 10 W m⁻² K⁻¹.
///
/// Terms: PH-07-067
fn paper_heat(
    watts: f64,
    hertz: f64,
    (a, b): (f64, f64),
    loss: f64,
    seconds: f64,
) -> Option<(f64, f64)> {
    let Ok(PlateMode::Propagating { beta, .. }) =
        plate_mode(1, Length::new(a), Frequency::new(hertz))
    else {
        return None;
    };
    let beta = beta.value();
    let omega = 2.0 * PI * hertz;
    // Impedance of the wave: field across over field along the walls.
    let z = 4e-7 * PI * omega / beta;
    // The wave carries E² a b / 4 Z; with the one that comes back the field doubles.
    let e2 = 4.0 * (4.0 * watts * z / (a * b));
    let heat = 0.5 * omega * 8.854_188e-12 * loss * e2;
    // Paper of 0.1 mm: 800 kg/m³ and 1400 J/(kg K).
    let (thick, store) = (1e-4, 800.0 * 1400.0);
    let rate = 20.0 / (thick * store);
    Some((heat / store / rate * (1.0 - (-rate * seconds).exp()), beta))
}

fn waveguide_paper(cx: &Cx) -> Result<Parts, String> {
    let (a, b) = (0.08636, 0.04318);
    let (hertz, watts) = (cx.get("frequency") * 1e9, cx.get("power"));
    let (rise, beta) =
        paper_heat(watts, hertz, (a, b), cx.get("loss"), cx.time).unwrap_or((0.0, 1.0));
    let long = 0.42;
    let wall = 0.002;
    let base = 0.012;
    // Closed end at +x. The upper wall is taken off and leans behind.
    let x1 = 0.5 * long;
    let mut guide = Surf::default();
    for (p, q) in [
        (
            v(-x1, base, -0.5 * a - wall),
            v(x1, base + wall, 0.5 * a + wall),
        ),
        (
            v(-x1, base + wall, -0.5 * a - wall),
            v(x1, base + wall + b, -0.5 * a),
        ),
        (
            v(-x1, base + wall, 0.5 * a),
            v(x1, base + wall + b, 0.5 * a + wall),
        ),
        (
            v(x1, base, -0.5 * a - wall),
            v(x1 + wall, base + wall + b, 0.5 * a + wall),
        ),
    ] {
        guide.add(Surf::block(p, q, 3e-4));
    }
    // Flange at the open end, four bolt heads on it.
    let f = 0.02;
    for (y0, y1, z0, z1) in [
        (0.0, base, -0.5 * a - f, 0.5 * a + f),
        (base, base + wall + b + 0.012, -0.5 * a - f, -0.5 * a - wall),
        (base, base + wall + b + 0.012, 0.5 * a + wall, 0.5 * a + f),
    ] {
        guide.add(Surf::block(v(-x1 - 0.008, y0, z0), v(-x1, y1, z1), 5e-4));
    }
    let mut lid = Surf::block(
        v(-x1, 0.0, -0.5 * a - 0.012),
        v(x1, wall, 0.5 * a + 0.012),
        3e-4,
    );
    let (s, c) = 1.25f64.sin_cos();
    lid.map(|p| {
        v(
            p.x + 0.05,
            0.056 + p.z * s + p.y * c,
            -0.135 - p.z * c + p.y * s,
        )
    });
    let foot = Surf::block(v(-0.12, 0.0, -0.03), v(0.16, base - 1e-4, 0.03), 0.001);
    // Strip of the paper of a till: turns black at 70 to 90 °C (representative, unverified).
    let (pl, pw) = (long - 0.03, a - 0.003);
    let room = 22.0;
    let seed = 7;
    let paper = Surf::grid(120, 12, false, |u, w| {
        let (x, z) = (pl * (u - 0.5) + 0.012, pw * (0.5 - w));
        let lift = 6e-4 * (0.6 + noise(seed, v(x * 18.0, z * 18.0, 0.0), 2));
        v(x, base + wall + 2e-4 + lift, z)
    });
    let picture = pictured(
        paper,
        |i, _| [(i % 121) as f64 / 120.0, (i / 121) as f64 / 12.0],
        (1800, 400),
        Ink::Print,
        |u, w| {
            let (x, z) = (pl * (u - 0.5) + 0.012, pw * (0.5 - w));
            // The field vanishes at the side walls and at the closed end.
            let e = (PI * (z / a + 0.5)).sin() * (beta * (x1 - x)).sin();
            let t = room + rise * e * e * (1.0 + 0.05 * noise(11, v(x, z, 0.0) * 900.0, 3));
            let ink = 1.0 / (1.0 + (-(t - 80.0) / 3.0).exp());
            [0.84, 0.84, 0.82].map(|p| p * (1.0 - 0.95 * ink))
        },
    )?;
    let mut parts = laboratory(0.45, 90.0)?;
    parts.extend([
        guide.with(metal("Al", 0.22)?)?,
        lid.with(metal("Al", 0.22)?)?,
        foot.with(stuff::pine(0.2, 581)?)?,
        picture,
    ]);
    Ok(parts.into())
}

/// Power (W/m²) that runs in the resonator of a laser one way: the gain `g l` of a pass, weakened by the light of
/// both directions, makes up for the losses of a round trip. Zero below the threshold.
///
/// Terms: PH-08-067
fn running(gain: f64, long: f64, out: f64, lost: f64, saturation: f64) -> f64 {
    let need = 0.5 * (out + lost);
    (0.5 * saturation * (gain * long / need - 1.0)).max(0.0)
}

fn laser_cavity(cx: &Cx) -> Result<Parts, String> {
    let (long, y) = (0.30, 0.10);
    let nm = 632.8;
    // Gain 0.12 per metre and 6 W/cm² are typical of helium and neon in a bore of a millimetre (unverified).
    let out = 1e-2 * cx.get("mirror");
    let lost = 1e-2 * cx.get("loss");
    let inside = running(cx.get("gain"), long, out, lost, 6.2e4);
    let w = 0.35e-3;
    let area = 0.5 * PI * w * w;
    let (in_beam, out_beam) = (2.0 * inside * area, out * inside * area);
    let axis = v(1.0, 0.0, 0.0);
    let at = |x: f64| v(x, y, 0.0);
    let mut parts = laboratory(0.45, cx.get("room"))?;
    // Capillary in a wider tube that holds the gas, with slanted windows (Brewster's angle) at the ends.
    let h = 0.5 * long;
    let mut glass = rod(at(-h + 0.02), at(h - 0.02), 0.013);
    glass.add(rod(at(-h - 0.012), at(-h + 0.02), 0.0045));
    glass.add(rod(at(h - 0.02), at(h + 0.012), 0.0045));
    // Side arm with the hollow cathode.
    glass.add(rod(
        v(-0.09, y - 0.012, 0.0),
        v(-0.09, y - 0.045, 0.0),
        0.010,
    ));
    parts.push(glass.round(thin_glass()?)?);
    let mut windows = Surf::default();
    for s in [-1.0, 1.0] {
        let mut p = drum(v(0.0, -5e-4, 0.0), v(0.0, 1.0, 0.0), 0.0085, 1e-3);
        // The normal stands 56.6° from the beam.
        let (sn, cs) = (56.6f64.to_radians() * s).sin_cos();
        p.map(|q| v(q.y * cs - q.x * sn, q.y * sn + q.x * cs, q.z) + at(s * (h + 0.014)));
        windows.add(p);
    }
    parts.push(windows.with(clear("fused_silica")?)?);
    let mut can = rod(v(-0.09, y - 0.042, 0.0), v(-0.09, y - 0.016, 0.0), 0.0065);
    can.add(rod(at(h - 0.028), at(h - 0.022), 0.004));
    parts.push(can.with(metal("Al", 0.3)?)?);
    // Glow of the gas: spontaneous emission goes to all sides. About 0.5 % of the power leaves as light (unverified).
    let helium: [(f64, f64); 6] = [
        (447.1, 0.12),
        (471.3, 0.04),
        (492.2, 0.05),
        (501.6, 0.20),
        (587.6, 1.0),
        (667.8, 0.35),
    ];
    let neon: f64 = NEON_GLOW.iter().map(|l| l.1).sum();
    let shape = |nm: f64| {
        // Nine parts of helium to one of neon; neon is easier to excite: half of the light each (unverified).
        line_spectrum(NEON_GLOW, 3.0, nm) / neon
            + helium
                .iter()
                .map(|(l, k)| k / 1.76 * (-0.5 * ((nm - l) / 3.0).powi(2)).exp())
                .sum::<f64>()
    };
    let bore = 0.9e-3;
    let watts = cx.get("discharge") * 5e-3;
    let volume = PI * bore * bore * (long - 0.05);
    let field = tabulate(v(0.0, -1.0, -1.0), v(1.0, 1.0, 1.0), 41, |p| {
        let q = p.y.hypot(p.z);
        if q < 1.0 {
            echo_optmat::wave_optics::bessel::j0(2.405 * q) / 0.432
        } else {
            0.0
        }
    })?;
    let field = Arc::new(field);
    let map = ToLocal {
        linear: Mat3::from_rows([
            [1.0 / (long - 0.05), 0.0, 0.0],
            [0.0, 1.0 / bore, 0.0],
            [0.0, 0.0, 1.0 / bore],
        ]),
        translation: v(0.5, -y / bore, 0.0),
    };
    let gas = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(
            field,
            scaled(watts / volume / (4.0 * PI), shape),
        ))
        .placed(&map);
    parts.push(rod(at(-h + 0.015), at(h - 0.02), 0.0026).round(thin_glass()?)?);
    // Mirrors in holders with three screws each.
    let far = h + 0.055;
    let mut holders = Surf::default();
    let mut screws = Surf::default();
    let mut mirrors = Surf::default();
    for s in [-1.0, 1.0] {
        for shift in [0.0, 0.016] {
            let x = s * (far + 0.004 + shift);
            // Plate with a hole.
            for (y0, y1, z0, z1) in [
                (-0.026, -0.008, -0.026, 0.026),
                (0.008, 0.026, -0.026, 0.026),
                (-0.008, 0.008, -0.026, -0.008),
                (-0.008, 0.008, 0.008, 0.026),
            ] {
                holders.add(Surf::block(
                    v(x - 0.0035, y + y0, z0),
                    v(x + 0.0035, y + y1, z1),
                    6e-4,
                ));
            }
        }
        for (dy, dz) in [(0.019, 0.019), (0.019, -0.019), (-0.019, 0.019)] {
            screws.add(rod(
                v(s * (far + 0.008), y + dy, dz),
                v(s * (far + 0.034), y + dy, dz),
                0.0028,
            ));
            screws.add(rod(
                v(s * (far + 0.034), y + dy, dz),
                v(s * (far + 0.041), y + dy, dz),
                0.0048,
            ));
        }
        holders.add(rod(
            v(s * (far + 0.020), 0.0, 0.0),
            v(s * (far + 0.020), y - 0.026, 0.0),
            0.007,
        ));
        holders.add(drum(
            v(s * (far + 0.020), 0.0, 0.0),
            v(0.0, 1.0, 0.0),
            0.028,
            0.008,
        ));
        mirrors.add(turned(
            at(s * far),
            axis * s,
            &[(0.0, 0.0), (0.0095, 0.0), (0.0095, 0.004), (0.0, 0.004)],
            64,
        ));
        // Clamps of the tube.
        holders.add(rod(
            v(s * 0.075, 0.0, 0.0),
            v(s * 0.075, y - 0.013, 0.0),
            0.006,
        ));
        holders.add(drum(v(s * 0.075, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.024, 0.008));
        holders.add(Surf::block(
            v(s * 0.075 - 0.007, y - 0.022, -0.016),
            v(s * 0.075 + 0.007, y - 0.0131, 0.016),
            0.001,
        ));
    }
    parts.push(holders.with(plastic([0.03; 3], 591)?)?);
    parts.push(screws.with(brass(0.2)?)?);
    parts.push(mirrors.with(metal("Ag", 0.02)?)?);
    let wall = 0.40;
    parts.push(card(
        v(wall, y - 0.05, -0.05),
        (v(0.0, 0.0, 0.1), v(0.0, 0.1, 0.0)),
        1.2e-3,
        (out_beam, nm),
    )?);
    let mut board = Surf::block(
        v(wall + 5e-4, y - 0.052, -0.052),
        v(wall + 0.004, y + 0.052, 0.052),
        5e-4,
    );
    board.add(rod(
        v(wall + 0.007, 0.0, 0.0),
        v(wall + 0.007, y - 0.03, 0.0),
        0.004,
    ));
    board.add(drum(
        v(wall + 0.007, 0.0, 0.0),
        v(0.0, 1.0, 0.0),
        0.022,
        0.008,
    ));
    parts.push(board.with(plastic([0.06; 3], 592)?)?);
    let sigma = 3.912 / cx.get("visibility");
    let mut volumes = vec![gas];
    if inside > 0.0 {
        // Drawn wider than the beam, with the same light per metre: 0.35 mm would be lost between the pixels.
        let r = 0.8e-3;
        for (a, b, p) in [
            (-far, -h - 0.022, in_beam),
            (h + 0.022, far, in_beam),
            (far + 0.024, wall, out_beam),
        ] {
            volumes.push(beam(at(a), at(b), r, (p, nm), sigma)?);
        }
    }
    parts.push(
        cable(
            &[
                v(-0.09, y - 0.045, 0.0),
                v(-0.09, 0.03, 0.01),
                v(-0.10, 0.004, -0.05),
                v(-0.2, 0.004, -0.2),
                v(-0.5, 0.004, -0.3),
            ],
            0.002,
        )
        .round(plastic([0.4, 0.02, 0.02], 593)?)?,
    );
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

pub(crate) const AERIAL_LAMPS: Phenomenon = Phenomenon {
    id: "aerial_lamps",
    label: "電波でともる豆電球",
    group: Group::Electric,
    terms: &["PH-07-023", "PH-07-024", "PH-07-025", "PH-07-026"],
    about: "左の送信機の 2 本の棒を高い周波数の電流が行き来し、電波が出る。半波長の棒に豆電球をはさんだ受信アンテナは、線がつながっていないのにともる。すぐそばでは近接場、離れると距離に反比例する遠方場になり、遠いほど暗い。手前の横に寝かせたものは電場の向きと直角なのでともらない。電場は小さな双極子の厳密な式、受ける電力は半波長アンテナの長さ λ/π と 73 Ω、明るさは電力の 4 乗根で変わるフィラメントの温度から計算する。アンテナどうしの影響と、机・壁の反射は省く。電球の定格（0.3 W、2300 K）は決めた値",
    inputs: &[
        input("frequency", "周波数", "MHz", 1280.0, 900.0, 3000.0),
        input("power", "送信の電力", "W", 12.0, 0.0, 200.0),
        input("room", "部屋の明るさ", "cd/m²", 2.5, 0.0, 200.0),
    ],
    duration: None,
    view: View::new([0.02, 0.34, 0.92], [-0.04, 0.135, 0.0], 36.0, Light::Void),
    build: aerial_lamps,
};

pub(crate) const PRISM_GAP: Phenomenon = Phenomenon {
    id: "prism_gap",
    label: "すき間を越える光",
    group: Group::Light,
    terms: &["PH-08-080"],
    about: "直角プリズム 2 個の斜めの面を向かい合わせる。すき間が広いと光は全反射して奥の紙に当たるが、波長より狭くすると、面の外へしみ出した光が向こうのガラスに届いて、右の紙へまっすぐ抜ける。8 秒かけてすき間を閉じ、二つの紙の明るさが入れ替わる。割合は空気の層 1 枚の多層膜の式で計算する。すき間は目に見えない幅なので 0.1 mm に描く。光の筋は部屋の薄い煙で見える。粒子が壁を抜けるトンネル効果と同じ形の式だが、ここで見えるのは光",
    inputs: &[
        input("gap", "初めのすき間", "nm", 1500.0, 0.0, 5000.0),
        input("wavelength", "波長", "nm", 632.8, 400.0, 700.0),
        input("power", "光の強さ", "mW", 5.0, 0.0, 100.0),
        input("visibility", "煙のある部屋の見通し", "m", 60.0, 5.0, 1.0e5),
        input("room", "部屋の明るさ", "cd/m²", 3.0, 0.0, 200.0),
    ],
    duration: Some(8.0),
    view: View::new([-0.05, 0.24, 0.30], [0.012, 0.075, -0.045], 45.0, Light::Void),
    build: prism_gap,
};

pub(crate) const WAVEGUIDE_PAPER: Phenomenon = Phenomenon {
    id: "waveguide_paper",
    label: "導波管の中で焼けた感熱紙",
    group: Group::Electric,
    terms: &["PH-07-067"],
    about: "四角い金属の管（内幅 86.4 mm）に 2.45 GHz の電波を入れ、右の閉じた端で返す。中に敷いた湿った感熱紙は、電場の強い所だけ熱くなって黒くなる。電場は横の壁で 0、まん中で最大になり、管の中の半波長（87 mm）ごとに強弱を繰り返す。管の中の波長は外（122 mm）より長い。熱は紙の誘電損失と両面の冷えから計算し、紙の損失率・色の変わる温度（70〜90 °C）は代表値（照合していない）。上のふたは外して奥に立てかけた",
    inputs: &[
        input("frequency", "周波数", "GHz", 2.45, 1.5, 3.4),
        input("power", "電力", "W", 600.0, 0.0, 3000.0),
        input("loss", "紙の誘電率の虚部", "1", 0.3, 0.01, 5.0),
    ],
    duration: Some(20.0),
    view: View::new([0.02, 0.50, 0.34], [0.005, 0.025, -0.045], 40.0, Light::Void),
    build: waveguide_paper,
};

pub(crate) const LASER_CAVITY: Phenomenon = Phenomenon {
    id: "laser_cavity",
    label: "開いたヘリウムネオンレーザー",
    group: Group::Light,
    terms: &["PH-08-067", "PH-08-095"],
    about: "細いガラス管の放電は、励起された原子がばらばらに出す光（自然放出）で、桃色に四方へ光る。両側の鏡の間を行き来する赤い光は、通るたびに原子から同じ向き・同じ波の光を引き出して（誘導放出）強まり、右の鏡から 1 % だけ外へ出る。中の強さは、弱まる利得と 1 往復の損失のつり合いから計算し、損失を増やすとしきい値で赤い筋だけが消える。筋は部屋の薄い煙で見え、同じ光の量で太く描く。利得・飽和の強さ・放電の光の割合と色は代表値（照合していない）",
    inputs: &[
        input("gain", "弱い光の利得", "1/m", 0.12, 0.0, 1.0),
        input("mirror", "右の鏡が通す割合", "%", 1.0, 0.1, 20.0),
        input("loss", "ほかの損失（1 往復）", "%", 0.6, 0.0, 50.0),
        input("discharge", "放電の電力", "W", 8.0, 0.0, 50.0),
        input("visibility", "煙のある部屋の見通し", "m", 60.0, 5.0, 1.0e5),
        input("room", "部屋の明るさ", "cd/m²", 25.0, 0.0, 200.0),
    ],
    duration: None,
    view: View::new([0.10, 0.25, 0.60], [0.07, 0.085, 0.0], 48.0, Light::Void),
    build: laser_cavity,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Far away the lamp gets `S A` with the flux 1.5 P/4πr² of a small dipole and the area 0.1305 λ² of a half-wave
    /// aerial; across the field and above the end of the rods it gets nothing (but for the near field).
    #[test]
    fn aerials_catch_the_wave() {
        let (p, f) = (25.0, 1.28e9);
        let wave = VACUUM / f;
        let up = v(0.0, 1.0, 0.0);
        let r = 20.0;
        let got = received(p, f, v(r, 0.0, 0.0), up).unwrap();
        let expected = 1.5 * p / (4.0 * PI * r * r) * 0.1305 * wave * wave;
        assert!((got / expected - 1.0).abs() < 0.01, "{got} {expected}");
        let across = received(p, f, v(r, 0.0, 0.0), v(0.0, 0.0, 1.0)).unwrap();
        assert!(across < 1e-12 * got);
        // Twice as far: a quarter.
        let twice = received(p, f, v(2.0 * r, 0.0, 0.0), up).unwrap();
        assert!((got / twice - 4.0).abs() < 0.01);
        assert!(received(p, f, v(0.0, r, 0.0), up).unwrap() < 1e-3 * got);
    }

    /// Closed form for one gap at 45° (frustrated total reflection, s light): 1/T = 1 + α sinh²(κ d).
    #[test]
    fn light_leaks_through_narrow_gaps() {
        let (n, nm) = (1.515, 632.8);
        assert!(through_the_gap(n, 0.0, nm).unwrap().1 > 0.999_999);
        let d = 200e-9;
        let s2 = 0.5f64;
        let kappa = 2.0 * PI / 632.8e-9 * (n * n * s2 - 1.0).sqrt();
        let sh = (kappa * d).sinh().powi(2);
        let (q, k) = (n * n * (1.0 - s2), n * n * s2 - 1.0);
        let ts = 1.0 / (1.0 + (q + k).powi(2) / (4.0 * q * k) * sh);
        // For p light the normal parts are divided by the squares of the indices.
        let (qp, kp) = (q / n.powi(4), k);
        let tp = 1.0 / (1.0 + (qp + kp).powi(2) / (4.0 * qp * kp) * sh);
        let (r, t) = through_the_gap(n, d, nm).unwrap();
        assert!((t - 0.5 * (ts + tp)).abs() < 1e-6, "{t} {ts} {tp}");
        assert!((r + t - 1.0).abs() < 1e-9);
        assert!(through_the_gap(n, 3e-6, nm).unwrap().1 < 1e-3);
    }

    /// Wavelength in a WR-340 guide at 2.45 GHz: 173.3 mm (tables of makers); no wave below 1.736 GHz.
    #[test]
    fn the_guide_stretches_the_wave() {
        let (_, beta) = paper_heat(600.0, 2.45e9, (0.08636, 0.04318), 0.3, 10.0).unwrap();
        assert!(
            (2.0 * PI / beta - 0.1734).abs() < 5e-4,
            "{}",
            2.0 * PI / beta
        );
        assert!(paper_heat(600.0, 1.7e9, (0.08636, 0.04318), 0.3, 10.0).is_none());
        // With so little time that nothing cools, the heat is that of the field.
        let (t, beta) = paper_heat(600.0, 2.45e9, (0.08636, 0.04318), 0.3, 1e-3).unwrap();
        let omega = 2.0 * PI * 2.45e9;
        let e2 = 16.0 * 600.0 * 4e-7 * PI * omega / beta / (0.08636 * 0.04318);
        let direct = 0.5 * omega * 8.854_188e-12 * 0.3 * e2 / 1.12e6 * 1e-3;
        assert!((t / direct - 1.0).abs() < 1e-3);
    }

    /// Light sent round and round through the saturated gain settles at the balance; below the threshold it dies.
    #[test]
    fn the_laser_settles() {
        let (g, l, out, lost, sat) = (0.12, 0.30, 0.01, 0.006, 6.2e4);
        let settle = |g: f64, lost: f64| {
            let mut i = 1e-3;
            for _ in 0..40_000 {
                // Both directions together weaken the gain.
                i *= (2.0 * g * l / (1.0 + 2.0 * i / sat) - out - lost).exp();
            }
            i
        };
        let i = running(g, l, out, lost, sat);
        assert!((settle(g, lost) / i - 1.0).abs() < 1e-3, "{i}");
        assert!(running(g, l, out, 0.08, sat) == 0.0 && settle(g, 0.08) < 1e-6);
    }
}
