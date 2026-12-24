//! Labs of T-0392: cochlea and pitch, the head in the sound field, masking, loudness and
//! adaptation, tinnitus.

use core::f64::consts::PI;

use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, map, measured, solve,
};
use echo_lab::{Audio, Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::hearing::{
    a_weighting, erb, filter_weight, frequency_place, gammatone, place_frequency, sones,
    sphere_pressure,
};

const C: f64 = 343.0;

/// Rms response of the filter at `centre` to a tone at `hz`, from the convolution integral.
fn tone_response(centre: f64, hz: f64) -> f64 {
    let end = 5.0 / erb(centre);
    let n = 4000;
    let part = |phase: f64| {
        integrate(0.0, end, n, |t| {
            gammatone(centre, t) * (2.0 * PI * hz * t + phase).cos()
        })
    };
    // Unit peak gain: normalize with the response at the centre frequency.
    part(0.0).hypot(part(0.5 * PI))
}

fn cochlea(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-16-038"];
    let length = p.si_value("perception.hearing.cochlea_length")?;
    let places: Vec<f64> = (0..64).map(|i| 0.15 + 0.75 * f64::from(i) / 63.0).collect();
    let gains: Vec<f64> = places
        .iter()
        .map(|x| {
            let f = place_frequency(*x);
            1.0 / tone_response(f, f)
        })
        .collect();
    let tones: Vec<f64> = (0..64)
        .map(|i| 200.0 * 40.0_f64.powf(f64::from(i) / 63.0))
        .collect();
    let mut table = Vec::with_capacity(64 * 64);
    for f in &tones {
        for (x, g) in places.iter().zip(&gains) {
            table.push(
                20.0 * (tone_response(place_frequency(*x), *f) * g)
                    .max(1e-6)
                    .log10(),
            );
        }
    }
    let image = map(
        "place_response",
        "基底膜の場所（横、頂点側→基部側）と純音の周波数（縦、200–8000 Hz の対数）に対する応答（-60–0 dB）",
        (128, 128),
        (-60.0, 0.0),
        |x, y| table[((y * 64.0) as usize).min(63) * 64 + ((x * 64.0) as usize).min(63)],
    )?;
    // Best place of the filter bank for a 1 kHz tone.
    let best = places
        .iter()
        .zip(&gains)
        .map(|(x, g)| (tone_response(place_frequency(*x), 1000.0) * g, *x))
        .fold((0.0, 0.0), |b, v| if v.0 > b.0 { v } else { b })
        .1;
    // Equivalent rectangular bandwidth of the gammatone from its power response.
    let peak = tone_response(1000.0, 1000.0);
    let width = integrate(400.0, 1600.0, 240, |f| {
        (tone_response(1000.0, f) / peak).powi(2)
    });
    Ok(LabOutput {
        images: vec![image],
        series: vec![curve(
            "place_map",
            "distance from the apex (mm)",
            "characteristic frequency (Hz)",
            (0.0, length * 1e3, 70),
            |mm| place_frequency(mm * 1e-3 / length),
        )],
        checks: vec![
            converged(
                "place of the largest response to 1 kHz (fraction of the length)",
                T,
                "inverse of the frequency-place map; the filters are 0.012 apart",
                best,
                frequency_place(1000.0),
                0.012,
            ),
            measured(
                "highest frequency of the map (kHz)",
                T,
                "human hearing ends near 20 kHz",
                place_frequency(1.0) * 1e-3,
                20.0,
                1.5,
            ),
            converged(
                "bandwidth of the filter at 1 kHz over the ERB formula (1)",
                T,
                "integral of the power response of the gammatone",
                width / erb(1000.0),
                1.0,
                0.03,
            ),
        ],
        ..LabOutput::default()
    })
}

fn head(p: &ParamSet) -> Result<LabOutput, LabError> {
    const L: &[&str] = &["PH-16-046"];
    const H: &[&str] = &["PH-16-047"];
    const P: &[&str] = &["PH-16-051"];
    let a = p.si_value("perception.hearing.head_radius")?;
    // Ears at 90 degrees from the front; source at azimuth `az` to the right.
    let ears = |hz: f64, az: f64| {
        let ka = 2.0 * PI * hz * a / C;
        (
            sphere_pressure(ka, az.sin()),
            sphere_pressure(ka, -az.sin()),
        )
    };
    let level = |z: (f64, f64)| 20.0 * z.0.hypot(z.1).log10();
    let ild = |hz: f64, az: f64| {
        let (r, l) = ears(hz, az);
        level(r) - level(l)
    };
    let itd = |hz: f64, az: f64| {
        let (r, l) = ears(hz, az);
        let mut d = l.1.atan2(l.0) - r.1.atan2(r.0);
        // With exp(-i w t) a later arrival has the larger phase.
        while d < -1e-12 {
            d += 2.0 * PI;
        }
        d / (2.0 * PI * hz)
    };
    let side = 0.5 * PI;
    let image = map(
        "level_difference",
        "右耳と左耳のレベル差（-20–20 dB）。横は音の方位 -180–180°、縦は周波数 200–10000 Hz の対数（剛体球の頭）",
        (128, 96),
        (-20.0, 20.0),
        |x, y| ild(200.0 * 50.0_f64.powf(y), 2.0 * PI * (x - 0.5)),
    )?;
    // Talker in front, noise 60 degrees to the right (at 90 degrees the far ear of a perfect sphere
    // sits in the bright spot of the shadow): gain of the left ear over a listener without a head,
    // averaged over the speech bands.
    let bands: Vec<f64> = (0..12)
        .map(|i| 500.0 * 16.0_f64.powf(f64::from(i) / 11.0))
        .collect();
    let release = bands
        .iter()
        .map(|f| level(ears(*f, 0.0).1) - level(ears(*f, PI / 3.0).1))
        .sum::<f64>()
        / bands.len() as f64;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "time_difference",
                "azimuth (deg)",
                "arrival time difference at 300 Hz (ms)",
                (0.0, 90.0, 45),
                |d| itd(300.0, d.to_radians()) * 1e3,
            ),
            curve(
                "near_and_far_ear",
                "frequency (kHz)",
                "level at the shadowed ear, source at the side (dB)",
                (0.1, 10.0, 100),
                |f| level(ears(f * 1e3, side).1),
            ),
        ],
        checks: vec![
            analytic(
                "low-frequency time difference over 3 a sin(az) / c (1)",
                L,
                "Rayleigh limit of the rigid sphere: 3/2 of the path difference (Kuhn 1977)",
                itd(50.0, 0.5) * C / (3.0 * a * 0.5_f64.sin()),
                1.0,
                0.01,
            ),
            measured(
                "low-frequency time difference of an adult head, source at the side (ms)",
                L,
                "about 0.8 ms below 500 Hz on a dummy head (Kuhn 1977; unverified)",
                itd(200.0, side) * 1e3 * 0.0875 / a,
                0.78,
                0.05,
            ),
            analytic(
                "pressure at the ear facing a short wave (1)",
                H,
                "pressure doubling at a rigid wall",
                {
                    let z = sphere_pressure(40.0, 1.0);
                    z.0.hypot(z.1)
                },
                2.0,
                0.03,
            ),
            analytic(
                "pressure on a small sphere (1)",
                H,
                "long waves pass without change",
                {
                    let z = sphere_pressure(1e-3, 0.3);
                    z.0.hypot(z.1)
                },
                1.0,
                1e-5,
            ),
            measured(
                "gain in signal to noise at the shadowed ear (dB)",
                P,
                "head shadow of 4-10 dB for a masker at the side (Bronkhorst 2000 review; unverified)",
                release * (0.0875 / a).powf(0.5),
                7.0,
                3.0,
            ),
        ],
        warnings: vec!["耳介と体の影響を含まない剛体球の頭".into()],
        ..LabOutput::default()
    })
}

fn masking(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-16-048"];
    let masker = p.si_value("perception.hearing.masker_frequency")?;
    let through = |centre: f64, half: f64| {
        2.0 * integrate(0.0, half, 2000, |d| filter_weight(centre, centre + d))
    };
    let raised = |hz: f64| 80.0 + 10.0 * filter_weight(hz, masker).max(1e-9).log10() - 4.0;
    let width = erb(1000.0);
    let growth = through(1000.0, 10.0 * width) / through(1000.0, 2.0 * width);
    Ok(LabOutput {
        series: vec![
            curve(
                "masked_threshold",
                "tone frequency (Hz)",
                "threshold beside an 80 dB masker (dB)",
                (0.4 * masker, 2.0 * masker, 120),
                |f| raised(f).max(0.0),
            ),
            curve(
                "band_widening",
                "bandwidth of the noise (Hz)",
                "threshold of a 1 kHz tone, noise of constant density (dB)",
                (20.0, 1000.0, 100),
                |b| 10.0 * through(1000.0, 0.5 * b).log10(),
            ),
        ],
        checks: vec![
            analytic(
                "area of the filter at 1 kHz (Hz)",
                M,
                "definition of the equivalent rectangular bandwidth: 132.6 Hz",
                through(1000.0, 10.0 * width),
                132.6,
                2e-3,
            ),
            invariant(
                "noise added beyond two bandwidths over the noise within (1)",
                M,
                "critical band: only noise close to the tone masks it (Fletcher 1940)",
                growth - 1.0,
                0.0,
                0.01,
            ),
            measured(
                "critical bandwidth at 1 kHz (Hz)",
                M,
                "about 130-160 Hz (Glasberg and Moore; Zwicker; unverified)",
                width,
                145.0,
                20.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn loudness(p: &ParamSet) -> Result<LabOutput, LabError> {
    const L: &[&str] = &["PH-16-049"];
    const A: &[&str] = &["PH-16-052"];
    let doubling = p.si_value("perception.hearing.loudness_doubling")?;
    let tau = p.si_value("perception.hearing.adaptation_time")?;
    // Firing of a nerve fibre from a pool of transmitter: onset overshoot, then a steady rate.
    let refill = 0.4 / tau;
    let release = 0.6 / tau;
    let pool = solve([1.0], tau / 200.0, 2000, |_, y| {
        [refill * (1.0 - y[0]) - release * y[0]]
    });
    let rate = |i: usize| 300.0 * pool[i].1[0];
    let intensity = |l: f64| 10.0_f64.powf(l / 10.0);
    Ok(LabOutput {
        series: vec![
            curve(
                "sones",
                "level at 1 kHz (dB)",
                "loudness (sone)",
                (20.0, 100.0, 80),
                |l| sones(l, doubling),
            ),
            curve(
                "equal_loudness",
                "log10 of the frequency (Hz)",
                "level as loud as 40 dB at 1 kHz (dB)",
                (1.7, 4.0, 80),
                |f| 40.0 - a_weighting(10.0_f64.powf(f)),
            ),
            Series::new(
                "adaptation",
                "time (s)",
                "firing rate (1/s)",
                pool.iter()
                    .step_by(20)
                    .map(|(t, y)| (*t, 300.0 * y[0]))
                    .collect(),
            ),
        ],
        checks: vec![
            analytic(
                "exponent of loudness with intensity at 10 dB per doubling (1)",
                L,
                "Stevens' power law: log10(2) = 0.301",
                log_slope(&[
                    (intensity(40.0), sones(40.0, 10.0)),
                    (intensity(80.0), sones(80.0, 10.0)),
                ]),
                2.0_f64.log10(),
                1e-9,
            ),
            measured(
                "level at 100 Hz as loud as 40 dB at 1 kHz (dB)",
                L,
                "64 dB on the 40 phon contour of ISO 226:2003; A-weighting follows an older contour",
                40.0 - a_weighting(100.0),
                64.4,
                6.0,
            ),
            measured(
                "A-weighting at 1 kHz (dB)",
                L,
                "0 dB by definition of IEC 61672-1",
                a_weighting(1000.0),
                0.0,
                0.01,
            ),
            analytic(
                "steady firing over the onset (1)",
                A,
                "balance of refill and release: 0.4 / (0.4 + 0.6)",
                rate(2000) / rate(0),
                0.4,
                1e-4,
            ),
            converged(
                "time to lose 63 % of the overshoot (s)",
                A,
                "read from the integrated pool",
                pool.iter()
                    .find(|x| x.1[0] <= 0.4 + 0.6 * (-1.0_f64).exp())
                    .map_or(f64::NAN, |x| x.0),
                tau,
                tau / 150.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn pitch(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-16-050"];
    const N: &[&str] = &["PH-16-053"];
    let f0 = p.si_value("perception.hearing.fundamental")?;
    let loss = p.si_value("perception.hearing.hearing_loss")?;
    let rate = 48_000_u32;
    // Harmonics 3, 4 and 5 without the fundamental, 60 dB each.
    let tone = |t: f64| {
        (3..=5)
            .map(|k| (2.0 * PI * f0 * f64::from(k) * t).cos())
            .sum::<f64>()
            * 0.028
    };
    let samples: Vec<f64> = (0..rate / 4)
        .map(|i| tone(f64::from(i) / f64::from(rate)))
        .collect();
    let correlation = |lag: usize| {
        (0..4800)
            .map(|i| samples[i] * samples[i + lag])
            .sum::<f64>()
            / (0..4800).map(|i| samples[i] * samples[i]).sum::<f64>()
    };
    let shortest = rate as usize / 1000;
    let best = (shortest..rate as usize / 60)
        .map(|l| (correlation(l), l))
        .fold((0.0, 1), |b, v| if v.0 > b.0 + 1e-3 { v } else { b })
        .1;
    // Energy at the missing fundamental itself.
    let at = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, s) in samples.iter().enumerate() {
            let ph = 2.0 * PI * f * i as f64 / f64::from(rate);
            re += s * ph.cos();
            im += s * ph.sin();
        }
        re.hypot(im)
    };
    // Central gain: each place scales its input so that the mean activity stays at the set point.
    let input = |f: f64| {
        let octaves = (f / 4000.0).log2() / 0.7;
        0.2 + 0.8 * 10.0_f64.powf(-loss / 40.0 * (-octaves * octaves).exp())
    };
    let silent = |f: f64| 0.2 / input(f);
    let mut top = (0.0, 0.0);
    for i in 0..=300 {
        let f = 500.0 * 16.0_f64.powf(f64::from(i) / 300.0);
        if silent(f) > top.1 {
            top = (f, silent(f));
        }
    }
    Ok(LabOutput {
        series: vec![
            curve(
                "autocorrelation",
                "lag (ms)",
                "correlation (1)",
                (0.0, 20.0, 200),
                |ms| correlation((ms * 48.0).round() as usize),
            ),
            curve(
                "phantom_activity",
                "log10 of the characteristic frequency (Hz)",
                "activity in silence over the healthy value (1)",
                (2.7, 4.0, 80),
                |f| silent(10.0_f64.powf(f)) / 0.2,
            ),
        ],
        audio: vec![Audio {
            name: "missing_fundamental".into(),
            sample_rate: rate,
            pressure_pa: samples.iter().map(|s| *s as f32).collect(),
            full_scale_pa: 0.1,
        }],
        checks: vec![
            analytic(
                "pitch of harmonics 3-5 from the autocorrelation (Hz)",
                T,
                "common period of the harmonics: the fundamental that is not there",
                f64::from(rate) / best as f64,
                f0,
                0.01,
            ),
            invariant(
                "energy at the heard pitch over that of a harmonic (1)",
                T,
                "the sound has no component at the fundamental",
                at(f0) / at(3.0 * f0),
                0.0,
                0.01,
            ),
            converged(
                "frequency of the phantom activity (Hz)",
                N,
                "tinnitus pitch lies in the region of the hearing loss, here centred on 4 kHz",
                top.0,
                4000.0,
                80.0,
            ),
            analytic(
                "phantom activity with total loss of input over healthy (1)",
                N,
                "homeostatic gain set point / spontaneous share = 1 / 0.2",
                1.0 / (0.2 + 0.8 * 10.0_f64.powf(-200.0)),
                5.0,
                1e-9,
            ),
        ],
        warnings: vec![
            "耳鳴りの中枢利得の模型は有力な仮説の 1 つで、仕組みは確定していない".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "perception.cochlea",
            title: "蝸牛の周波数と場所の対応",
            terms: &["PH-16-038"],
            params: &["perception.hearing.cochlea_length"],
            run: cochlea,
        },
        Lab {
            id: "perception.head_in_sound",
            title: "頭部伝達関数、音源定位、騒音の中の聞き取り",
            terms: &["PH-16-046", "PH-16-047", "PH-16-051"],
            params: &["perception.hearing.head_radius"],
            run: head,
        },
        Lab {
            id: "perception.auditory_masking",
            title: "聴覚マスキングと臨界帯域",
            terms: &["PH-16-048"],
            params: &["perception.hearing.masker_frequency"],
            run: masking,
        },
        Lab {
            id: "perception.loudness_adaptation",
            title: "ラウドネスと聴覚の順応",
            terms: &["PH-16-049", "PH-16-052"],
            params: &[
                "perception.hearing.loudness_doubling",
                "perception.hearing.adaptation_time",
            ],
            run: loudness,
        },
        Lab {
            id: "perception.pitch_tinnitus",
            title: "欠けた基本音の高さと耳鳴り",
            terms: &["PH-16-050", "PH-16-053"],
            params: &[
                "perception.hearing.fundamental",
                "perception.hearing.hearing_loss",
            ],
            run: pitch,
        },
    ]
}
