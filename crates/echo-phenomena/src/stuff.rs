//! Everyday materials as they are found: wood with its rings and fibres, concrete with stains and pores,
//! bricks in mortar, asphalt, soil, stone, bark, leaves, linen, glaze.
//!
//! Colours and heights are representative values for the kind of material (unverified unless a
//! measurement is named). What makes them look like themselves is that the reflectance, the gloss and the
//! height vary over many lengths at once, with the power laws and the regular structures of
//! [`echo_light::integrator::extended::grain`].
//!
//! Terms: PH-08-007, PH-08-083, PH-08-084, PH-19-016

use echo_core::math::{Mat3, Vec3};
use echo_core::spectral::Spectrum;
use echo_light::integrator::Material;
use echo_light::integrator::extended::ToLocal;
use echo_light::integrator::extended::grain::{Grain, Pattern, Term};
use echo_light::integrator::extended::surface::{Extended, Real, Weave};

use crate::surfaces::special;
use crate::{library, rgb};

type Made = Result<Material, String>;

/// Fractal of the size `size` along the axes and the strength `weight`.
pub(crate) fn fractal(size: [f64; 3], octaves: u8, weight: f64, seed: u32) -> Term {
    Term {
        pattern: Pattern::Fractal {
            octaves,
            hurst: 0.8,
        },
        size,
        weight,
        seed,
    }
}

pub(crate) fn term(pattern: Pattern, size: f64, weight: f64, seed: u32) -> Term {
    Term {
        pattern,
        size: [size; 3],
        weight,
        seed,
    }
}

/// Field limited to `range`.
pub(crate) fn grain(base: f64, range: (f64, f64), terms: Vec<Term>) -> Grain {
    Grain {
        base,
        terms,
        range,
        formula: None,
    }
}

/// Heights, m.
fn heights(terms: Vec<Term>) -> Option<Grain> {
    Some(grain(0.0, (-1.0, 1.0), terms))
}

fn colours(list: &[[f64; 3]]) -> Vec<Spectrum> {
    list.iter().map(|&c| rgb::reflectance(c)).collect()
}

/// Description of a material, turned into one by [`Kit::made`].
pub(crate) struct Kit {
    pub(crate) tones: Vec<Spectrum>,
    pub(crate) tone: Grain,
    pub(crate) index: f64,
    pub(crate) alpha: Grain,
    pub(crate) relief: Option<Grain>,
    pub(crate) through: f64,
    /// The patterns lie in the plane `x`, `z`: a floor instead of a wall.
    pub(crate) lying: bool,
}

impl Kit {
    pub(crate) fn made(self) -> Made {
        self.woven(Weave::default())
    }

    /// The same as cloth.
    pub(crate) fn woven(self, weave: Weave) -> Made {
        let mut m = Real::new(self.tones, self.tone, self.index)?;
        m.alpha = self.alpha;
        m.relief = self.relief;
        m.through = self.through;
        m.weave = weave;
        if self.lying {
            m.to_local = ToLocal {
                linear: Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
                translation: Vec3::zero(),
            };
        }
        Ok(special(Extended::Real(m)))
    }
}

/// Board of oak with the grain along `x`. `varnish` from 0 (bare) to 1 (glossy).
pub(crate) fn wood(light: [f64; 3], dark: [f64; 3], varnish: f64, seed: u32) -> Made {
    let ring = 0.0024;
    let fibre = |w: f64, s: u32| fractal([0.09, 0.0011, 0.0011], 3, w, s);
    Kit {
        tones: colours(&[light, dark, dark.map(|x| 0.45 * x)]),
        tone: grain(
            0.13,
            (0.0, 1.0),
            vec![
                term(Pattern::Rings { wander: 5.0 }, ring, 0.3, seed),
                fibre(0.16, seed + 1),
                fractal([0.7, 0.09, 0.09], 3, 0.09, seed + 2),
                // Pores: short dark streaks.
                Term {
                    pattern: Pattern::Fractal {
                        octaves: 1,
                        hurst: 0.8,
                    },
                    size: [0.012, 0.00035, 0.00035],
                    weight: 0.13,
                    seed: seed + 3,
                },
            ],
        ),
        index: 1.5,
        alpha: grain(
            0.5 - 0.38 * varnish,
            (0.05, 0.8),
            vec![
                fractal([0.3, 0.12, 0.12], 4, 0.06, seed + 4),
                fibre(0.08 * (1.0 - 0.7 * varnish), seed + 5),
            ],
        ),
        relief: heights(vec![
            fibre(2.8e-5 * (1.0 - 0.8 * varnish), seed + 1),
            term(
                Pattern::Rings { wander: 5.0 },
                ring,
                2.0e-5 * (1.0 - 0.6 * varnish),
                seed,
            ),
            fractal([0.4, 0.05, 0.05], 2, 9.0e-5, seed + 6),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Oak: pale brown.
pub(crate) fn oak(varnish: f64, seed: u32) -> Made {
    wood([0.42, 0.26, 0.13], [0.2, 0.105, 0.045], varnish, seed)
}

/// Walnut: dark brown.
pub(crate) fn walnut(varnish: f64, seed: u32) -> Made {
    wood([0.2, 0.115, 0.06], [0.085, 0.043, 0.021], varnish, seed)
}

/// Pine: yellowish with strong rings.
pub(crate) fn pine(varnish: f64, seed: u32) -> Made {
    wood([0.62, 0.44, 0.25], [0.4, 0.22, 0.095], varnish, seed)
}

/// Cast concrete with stains, sand grains and small pores.
pub(crate) fn concrete(seed: u32) -> Made {
    Kit {
        tones: colours(&[[0.16, 0.155, 0.145], [0.32, 0.31, 0.29], [0.44, 0.43, 0.41]]),
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.6; 3], 6, 0.24, seed),
                term(Pattern::GrainTone, 0.0018, 0.16, seed + 1),
                term(Pattern::Cracks { width: 0.02 }, 0.9, -0.35, seed + 2),
            ],
        ),
        index: 1.5,
        alpha: grain(
            0.62,
            (0.35, 0.9),
            vec![fractal([0.25; 3], 4, 0.12, seed + 3)],
        ),
        relief: heights(vec![
            fractal([0.05; 3], 6, 4.0e-4, seed + 4),
            fractal([0.7; 3], 2, 1.6e-3, seed + 5),
            term(Pattern::Cracks { width: 0.02 }, 0.9, -6e-4, seed + 2),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Painted plaster wall, rolled on: fine orange-peel, slightly uneven.
pub(crate) fn plaster(colour: [f64; 3], seed: u32) -> Made {
    Kit {
        tones: colours(&[colour.map(|c| 0.86 * c), colour]),
        tone: grain(0.7, (0.0, 1.0), vec![fractal([0.8; 3], 5, 0.3, seed)]),
        index: 1.5,
        alpha: grain(0.55, (0.3, 0.8), vec![fractal([0.3; 3], 3, 0.08, seed + 1)]),
        relief: heights(vec![
            fractal([0.0045; 3], 3, 8.0e-5, seed + 2),
            fractal([0.6; 3], 3, 1.0e-3, seed + 3),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Fired bricks (21 × 6.5 cm) in lime mortar, in the plane `x`, `y`.
pub(crate) fn bricks(seed: u32) -> Made {
    let (long, ratio) = (0.225, 0.333);
    let joint = Pattern::Joints {
        ratio,
        joint: 0.075,
    };
    Kit {
        tones: colours(&[
            [0.1, 0.035, 0.022],
            [0.25, 0.085, 0.045],
            [0.33, 0.135, 0.075],
            [0.4, 0.37, 0.32],
        ]),
        tone: grain(
            0.1,
            (0.0, 1.0),
            vec![
                term(Pattern::BlockTone { ratio }, long, 0.42, seed),
                fractal([0.05; 3], 5, 0.1, seed + 1),
                term(joint, long, 0.95, seed),
            ],
        ),
        index: 1.5,
        alpha: grain(0.65, (0.4, 0.9), vec![fractal([0.05; 3], 3, 0.1, seed + 2)]),
        relief: heights(vec![
            term(joint, long, -5.0e-3, seed),
            fractal([0.02; 3], 5, 5.0e-4, seed + 3),
            fractal([0.3; 3], 2, 1.5e-3, seed + 4),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Worn asphalt: stones of a centimetre in black binder.
pub(crate) fn asphalt(seed: u32) -> Made {
    let stone = 0.0105;
    Kit {
        tones: colours(&[
            [0.022, 0.022, 0.023],
            [0.06, 0.06, 0.06],
            [0.12, 0.118, 0.112],
            [0.24, 0.23, 0.21],
        ]),
        tone: grain(
            0.0,
            (0.0, 1.0),
            vec![
                term(Pattern::Grains, stone, 0.22, seed),
                term(Pattern::GrainTone, stone, 0.4, seed),
                fractal([0.8; 3], 7, 0.13, seed + 1),
            ],
        ),
        index: 1.55,
        alpha: grain(
            0.5,
            (0.25, 0.85),
            vec![fractal([0.4; 3], 5, 0.14, seed + 2)],
        ),
        relief: heights(vec![
            term(Pattern::Grains, stone, 2.0e-3, seed),
            fractal([0.006; 3], 3, 2.5e-4, seed + 3),
            fractal([0.9; 3], 3, 4.0e-3, seed + 4),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Garden soil. `wet` from 0 to 1 darkens it and makes it shine: water between the grains lets light run
/// deeper (Lekner & Dorf 1988).
pub(crate) fn soil(wet: f64, seed: u32) -> Made {
    let dark = 1.0 - 0.55 * wet;
    let c = |c: [f64; 3]| c.map(|x| x * dark);
    Kit {
        tones: colours(&[
            c([0.045, 0.03, 0.02]),
            c([0.115, 0.08, 0.052]),
            c([0.2, 0.15, 0.105]),
            c([0.33, 0.28, 0.21]),
        ]),
        tone: grain(
            0.38,
            (0.0, 1.0),
            vec![
                fractal([0.6; 3], 9, 0.24, seed),
                term(Pattern::GrainTone, 0.0032, 0.24, seed + 1),
                term(Pattern::GrainTone, 0.012, -0.14, seed + 2),
            ],
        ),
        index: 1.4,
        alpha: grain(
            0.8 - 0.5 * wet,
            (0.15, 0.95),
            vec![fractal([0.25; 3], 5, 0.12, seed + 3)],
        ),
        relief: heights(vec![
            term(Pattern::Grains, 0.012, 3.0e-3, seed + 2),
            term(Pattern::Grains, 0.0032, 1.0e-3, seed + 1),
            fractal([0.08; 3], 5, 4.0e-3, seed + 4),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Dry sand of the measured colour `id`, with grains of 0.4 mm.
pub(crate) fn sand(id: &str, seed: u32) -> Made {
    let c = library::surface(id)?;
    let times = |k: f64| rgb::sampled(|l| (c.eval(l) * k).min(1.0));
    Kit {
        tones: vec![times(0.55), times(1.0), times(1.4)],
        tone: grain(
            0.32,
            (0.0, 1.0),
            vec![
                term(Pattern::GrainTone, 0.0005, 0.36, seed),
                fractal([1.5; 3], 8, 0.12, seed + 1),
            ],
        ),
        index: 1.3,
        alpha: Grain::even(0.75),
        relief: heights(vec![
            term(Pattern::Grains, 0.0005, 1.5e-4, seed),
            fractal([0.2; 3], 6, 1.6e-3, seed + 2),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Weathered stone of the measured colour `id`.
pub(crate) fn stone(id: &str, seed: u32) -> Made {
    let c = library::surface(id)?;
    let times = |k: f64| rgb::sampled(|l| (c.eval(l) * k).min(1.0));
    // Lichen and iron stains.
    let stain = |a: [f64; 3]| {
        let s = rgb::reflectance(a);
        // As a tint: a dark rock keeps dark stains.
        rgb::sampled(|l| c.eval(l) * (0.5 + 1.7 * s.eval(l)))
    };
    Kit {
        tones: vec![
            times(0.5),
            times(0.85),
            times(1.15),
            stain([0.34, 0.3, 0.16]),
        ],
        tone: grain(
            0.36,
            (0.0, 1.0),
            vec![
                fractal([0.5; 3], 9, 0.24, seed),
                term(Pattern::GrainTone, 0.0025, 0.16, seed + 1),
                term(Pattern::Cracks { width: 0.03 }, 0.35, -0.25, seed + 2),
            ],
        ),
        index: 1.5,
        alpha: grain(0.65, (0.3, 0.9), vec![fractal([0.1; 3], 5, 0.14, seed + 3)]),
        relief: heights(vec![
            fractal([0.12; 3], 8, 4.0e-3, seed + 4),
            term(Pattern::Cracks { width: 0.03 }, 0.35, -2.5e-3, seed + 2),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Bark of an old tree whose stem stands along `y`: ridges between long cracks.
pub(crate) fn bark(seed: u32) -> Made {
    let ridge = Term {
        pattern: Pattern::Cracks { width: 0.45 },
        size: [0.03, 0.14, 0.03],
        weight: 1.0,
        seed,
    };
    let with = |weight: f64| Term { weight, ..ridge };
    Kit {
        tones: colours(&[
            [0.22, 0.17, 0.125],
            [0.125, 0.09, 0.063],
            [0.03, 0.021, 0.015],
        ]),
        tone: grain(
            0.18,
            (0.0, 1.0),
            vec![with(0.62), fractal([0.12, 0.3, 0.12], 6, 0.2, seed + 1)],
        ),
        index: 1.4,
        alpha: Grain::even(0.75),
        relief: heights(vec![with(-7.0e-3), fractal([0.02; 3], 5, 1.4e-3, seed + 2)]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Leaf or blade: about half of the diffuse light goes through. `young` 0 dark to 1 pale green.
pub(crate) fn leaf(tones: &[[f64; 3]], seed: u32) -> Made {
    Kit {
        tones: colours(tones),
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                // One value for each copy: the pattern is far larger than a leaf.
                term(Pattern::GrainTone, 40.0, 0.75, seed),
                term(Pattern::GrainTone, 40.0, -0.35, seed + 9),
                fractal([0.03; 3], 4, 0.14, seed + 1),
            ],
        ),
        index: 1.45,
        alpha: grain(
            0.36,
            (0.2, 0.6),
            vec![fractal([0.02; 3], 3, 0.06, seed + 2)],
        ),
        relief: heights(vec![fractal([0.008; 3], 2, 1.3e-4, seed + 3)]),
        through: 0.45,
        lying: false,
    }
    .made()
}

/// Blades of grass, a few of them dry.
pub(crate) fn grass(seed: u32) -> Made {
    leaf(
        &[
            [0.055, 0.125, 0.022],
            [0.095, 0.2, 0.035],
            [0.15, 0.27, 0.055],
            [0.4, 0.35, 0.16],
        ],
        seed,
    )
}

/// Leaves of a broad-leaved tree in summer.
pub(crate) fn foliage(seed: u32) -> Made {
    leaf(
        &[
            [0.045, 0.11, 0.022],
            [0.075, 0.17, 0.03],
            [0.13, 0.25, 0.045],
        ],
        seed,
    )
}

/// Leaves on the ground in autumn.
pub(crate) fn litter(seed: u32) -> Made {
    leaf(
        &[
            [0.11, 0.055, 0.025],
            [0.25, 0.13, 0.045],
            [0.38, 0.24, 0.09],
            [0.3, 0.1, 0.03],
        ],
        seed,
    )
}

/// Woven cloth lying in the plane `x`, `z`, two threads to `pitch` (m).
pub(crate) fn linen(colour: [f64; 3], pitch: f64, seed: u32) -> Made {
    let slub = |axis: usize, s: u32| {
        let mut size = [0.7 * pitch; 3];
        size[axis] = 30.0 * pitch;
        fractal(size, 2, 0.16, s)
    };
    Kit {
        tones: colours(&[colour.map(|c| 0.55 * c), colour]),
        tone: grain(
            0.42,
            (0.0, 1.0),
            vec![
                term(Pattern::Weave, pitch, 0.5, seed),
                slub(0, seed + 1),
                slub(1, seed + 2),
            ],
        ),
        index: 1.25,
        alpha: Grain::even(0.8),
        relief: heights(vec![term(Pattern::Weave, pitch, 0.16 * pitch, seed)]),
        through: 0.2,
        lying: true,
    }
    .woven(Weave {
        fuzz: 0.03,
        ..Weave::default()
    })
}

/// Threads of a cloth that hangs or is wrapped around something: the pattern lies in the plane `x`, `y`.
fn threads(colour: [f64; 3], pitch: f64, deep: f64, seed: u32) -> Kit {
    let slub = |axis: usize, s: u32| {
        let mut size = [0.8 * pitch; 3];
        size[axis] = 40.0 * pitch;
        fractal(size, 2, 0.14, s)
    };
    Kit {
        tones: colours(&[colour.map(|c| 0.62 * c), colour]),
        tone: grain(
            0.55,
            (0.0, 1.0),
            vec![
                term(Pattern::Weave, pitch, 0.35, seed),
                slub(0, seed + 1),
                slub(1, seed + 2),
                fractal([0.25; 3], 3, 0.10, seed + 3),
            ],
        ),
        index: 1.0,
        alpha: Grain::even(0.8),
        relief: heights(vec![term(Pattern::Weave, pitch, deep * pitch, seed)]),
        through: 0.0,
        lying: false,
    }
}

/// Sheer curtain of clear polyester: `open` of it is gaps. The fibres swallow almost nothing; most of the
/// light that meets a thread goes on, spread by about 20° (values unverified).
pub(crate) fn sheer(colour: [f64; 3], open: f64, seed: u32) -> Made {
    let mut k = threads(colour, 4.5e-4, 0.05, seed);
    k.through = 0.58;
    k.woven(Weave {
        open,
        ahead: 0.55,
        spread: 0.35,
        fuzz: 0.0,
    })
}

/// Heavy curtain or upholstery: thick threads with short loose fibres.
pub(crate) fn upholstery(colour: [f64; 3], seed: u32) -> Made {
    threads(colour, 1.3e-3, 0.14, seed).woven(Weave {
        fuzz: 0.05,
        ..Weave::default()
    })
}

/// Fleece or a blanket: fibres stand off in tufts of a few millimetres.
pub(crate) fn fleece(colour: [f64; 3], seed: u32) -> Made {
    Kit {
        tones: colours(&[
            colour.map(|c| 0.66 * c),
            colour,
            colour.map(|c| 1.0 - 0.8 * (1.0 - c)),
        ]),
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.006; 3], 4, 0.55, seed),
                fractal([0.12; 3], 3, 0.20, seed + 1),
            ],
        ),
        index: 1.0,
        alpha: Grain::even(0.9),
        relief: heights(vec![
            fractal([0.006; 3], 4, 1.3e-3, seed + 2),
            fractal([0.05; 3], 2, 2.5e-3, seed + 3),
        ]),
        through: 0.0,
        lying: false,
    }
    .woven(Weave {
        fuzz: 0.16,
        ..Weave::default()
    })
}

/// Velvet: a dense pile that stands upright. Seen from above the light is lost between the fibres; at a
/// slant their sides shine.
pub(crate) fn velvet(colour: [f64; 3], seed: u32) -> Made {
    let mut k = threads(colour, 9e-4, 0.05, seed);
    k.tones = colours(&[colour.map(|c| 0.35 * c), colour.map(|c| 0.7 * c)]);
    k.relief = heights(vec![fractal([0.03; 3], 3, 1.2e-3, seed + 5)]);
    k.woven(Weave {
        fuzz: 0.30,
        ..Weave::default()
    })
}

/// Paper: matte, and a little light goes through.
pub(crate) fn leaf_of_paper(colour: [f64; 3], seed: u32) -> Made {
    Kit {
        tones: colours(&[colour.map(|c| 0.93 * c), colour]),
        tone: grain(0.5, (0.0, 1.0), vec![fractal([0.05; 3], 4, 0.3, seed)]),
        index: 1.3,
        alpha: Grain::even(0.6),
        relief: heights(vec![fractal([0.03; 3], 3, 1.5e-4, seed + 1)]),
        through: 0.12,
        lying: false,
    }
    .made()
}

/// Glazed or painted smooth ware: the face is slightly wavy.
pub(crate) fn glaze(colour: [f64; 3], alpha: f64, seed: u32) -> Made {
    Kit {
        tones: colours(&[colour.map(|c| 0.9 * c), colour]),
        tone: grain(0.7, (0.0, 1.0), vec![fractal([0.05; 3], 4, 0.22, seed)]),
        index: 1.5,
        alpha: grain(
            alpha,
            (0.02, 0.7),
            vec![fractal([0.03; 3], 5, 0.25 * alpha, seed + 1)],
        ),
        relief: heights(vec![
            fractal([0.012; 3], 2, 1.6e-5, seed + 2),
            fractal([0.002; 3], 2, 1.5e-6, seed + 3),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Old snow on the ground.
pub(crate) fn snow(seed: u32) -> Made {
    let c = library::surface("snow_melting_mSnw01a")?;
    let times = |k: f64| rgb::sampled(|l| (c.eval(l) * k).min(0.98));
    Kit {
        tones: vec![times(0.8), times(1.0)],
        tone: grain(0.75, (0.0, 1.0), vec![fractal([1.0; 3], 6, 0.2, seed)]),
        index: 1.2,
        alpha: Grain::even(0.7),
        relief: heights(vec![
            fractal([0.3; 3], 6, 6.0e-3, seed + 1),
            term(Pattern::Grains, 0.0015, 4.0e-4, seed + 2),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Grass seen from so far that its blades cannot be told apart.
pub(crate) fn turf(seed: u32) -> Made {
    Kit {
        tones: colours(&[
            [0.024, 0.036, 0.011],
            [0.038, 0.057, 0.016],
            [0.058, 0.078, 0.025],
            [0.1, 0.096, 0.045],
        ]),
        tone: grain(
            0.42,
            (0.0, 1.0),
            vec![
                fractal([90.0; 3], 6, 0.2, seed),
                fractal([0.5; 3], 5, 0.16, seed + 1),
            ],
        ),
        index: 1.0,
        alpha: Grain::even(0.8),
        relief: heights(vec![fractal([0.12; 3], 4, 0.03, seed + 2)]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Gravel seen as one surface, with stones of the size `stone` (m).
pub(crate) fn gravel_bed(stone: f64, seed: u32) -> Made {
    Kit {
        tones: colours(&[
            [0.03, 0.028, 0.025],
            [0.13, 0.12, 0.105],
            [0.24, 0.225, 0.195],
            [0.36, 0.34, 0.3],
        ]),
        tone: grain(
            0.0,
            (0.0, 1.0),
            vec![
                term(Pattern::Grains, stone, 0.3, seed),
                term(Pattern::GrainTone, stone, 0.5, seed),
                fractal([1.5; 3], 7, 0.12, seed + 1),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.7),
        relief: heights(vec![term(Pattern::Grains, stone, 0.35 * stone, seed)]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// White paint on a road, worn off the stones.
pub(crate) fn road_paint(seed: u32) -> Made {
    Kit {
        tones: colours(&[[0.09, 0.09, 0.088], [0.45, 0.44, 0.42], [0.62, 0.61, 0.58]]),
        tone: grain(
            0.72,
            (0.0, 1.0),
            vec![
                fractal([0.12; 3], 7, 0.42, seed),
                term(Pattern::GrainTone, 0.0105, 0.2, seed + 1),
            ],
        ),
        index: 1.5,
        alpha: Grain::even(0.5),
        relief: heights(vec![term(Pattern::Grains, 0.0105, 1.0e-3, seed + 1)]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Slopes seen from far away: woods, meadows and bare soil in patches of hundreds of metres down to
/// single trees.
pub(crate) fn hillside(seed: u32) -> Made {
    Kit {
        tones: colours(&[
            [0.012, 0.022, 0.009],
            [0.022, 0.038, 0.013],
            [0.055, 0.075, 0.026],
            [0.13, 0.115, 0.06],
        ]),
        tone: grain(
            0.36,
            (0.0, 1.0),
            vec![
                fractal([700.0; 3], 6, 0.34, seed),
                term(Pattern::GrainTone, 9.0, 0.2, seed + 1),
            ],
        ),
        index: 1.2,
        alpha: Grain::even(0.9),
        // Crowns of trees.
        relief: heights(vec![term(Pattern::Grains, 9.0, 3.0, seed + 1)]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Rock faces seen from far away, with layers and screes, of the measured colour `id`.
pub(crate) fn cliff(id: &str, seed: u32) -> Made {
    let c = library::surface(id)?;
    let times = |k: f64| rgb::sampled(|l| (c.eval(l) * k).min(1.0));
    Kit {
        tones: vec![times(0.3), times(0.55), times(0.9)],
        tone: grain(
            0.45,
            (0.0, 1.0),
            vec![
                fractal([500.0; 3], 8, 0.3, seed),
                fractal([400.0, 14.0, 400.0], 4, 0.22, seed + 1),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.85),
        relief: heights(vec![fractal([60.0; 3], 7, 9.0, seed + 2)]),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Dried mud of the measured colour `id`: fine silt with a few grains of sand.
pub(crate) fn mud(id: &str, seed: u32) -> Made {
    let c = library::surface(id)?;
    let times = |k: f64| rgb::sampled(|l| (c.eval(l) * k).min(1.0));
    Kit {
        tones: vec![times(0.7), times(1.0), times(1.25)],
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.12; 3], 7, 0.3, seed),
                term(Pattern::GrainTone, 0.0009, 0.16, seed + 1),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.7),
        relief: heights(vec![
            fractal([0.03; 3], 6, 6.0e-4, seed + 2),
            term(Pattern::Grains, 0.0009, 1.2e-4, seed + 1),
        ]),
        through: 0.0,
        lying: false,
    }
    .made()
}
