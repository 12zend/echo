//! Progressive renderer on its own thread.
//!
//! All light transport is [`echo_cli::render::render`]: the reference path tracer of `echo-light` with the
//! light tracer for caustics (ADR-0004), or the polarized tracer behind a polarizer. This file
//! only calls it repeatedly with different seeds and averages the pictures.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use echo_cli::develop::to_xyz;
use echo_cli::setup::RenderSetup;
use echo_observer::output::denoise::{Look, Parts};

use super::build::{Builder, SKY_DRAFT, SKY_FINAL};
use crate::doc::{Camera, Document};

/// What to render.
#[derive(Clone)]
pub struct Job {
    /// Document.
    pub doc: Arc<Document>,
    /// Camera (the view of the window, or the document's).
    pub camera: Camera,
    /// Size, px.
    pub size: (usize, usize),
    /// Samples per pixel.
    pub spp: u32,
    /// Show pictures early: a draft of the sky, and small passes first.
    pub interactive: bool,
    /// Show a small picture before the first one.
    pub coarse: bool,
}

/// State of the picture.
#[derive(Clone, Default)]
pub struct Picture {
    /// Width, px.
    pub width: usize,
    /// Height, px.
    pub height: usize,
    /// XYZ of the sensor irradiance, W/m².
    pub xyz: Arc<Vec<[f32; 3]>>,
    /// The same as independent parts in linear sRGB, and what each pixel looks at, for the removal of grain.
    pub parts: Option<(Arc<Parts>, Arc<Vec<Look>>)>,
    /// Area of a pixel of the sensor, m².
    pub pixel_area: f64,
    /// Finished samples per pixel.
    pub samples: u32,
    /// Requested samples per pixel.
    pub spp: u32,
    /// Seconds spent on tracing.
    pub seconds: f64,
    /// Increases with every change.
    pub version: u64,
    /// Finished, stopped or failed.
    pub done: bool,
    /// Problem that prevented the render.
    pub error: Option<String>,
}

struct Shared {
    next: Mutex<Option<Job>>,
    wake: Condvar,
    generation: AtomicU64,
    picture: Mutex<Picture>,
}

/// Handle of the render thread.
pub struct Engine {
    shared: Arc<Shared>,
}

impl Engine {
    /// Starts the thread. `notify` is called after each change of the picture.
    pub fn new(notify: impl Fn() + Send + Sync + 'static) -> Self {
        let shared = Arc::new(Shared {
            next: Mutex::new(None),
            wake: Condvar::new(),
            generation: AtomicU64::new(0),
            picture: Mutex::new(Picture {
                done: true,
                ..Picture::default()
            }),
        });
        let s = shared.clone();
        std::thread::Builder::new()
            .name("echo-render".into())
            .spawn(move || work(&s, &notify))
            .expect("the operating system can start a thread");
        Self { shared }
    }

    /// Replaces the current job.
    pub fn start(&self, job: Job) {
        let mut next = lock(&self.shared.next);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        lock(&self.shared.picture).done = false;
        *next = Some(job);
        self.shared.wake.notify_one();
    }

    /// Stops after the current pass; the samples so far stay.
    pub fn stop(&self) {
        let mut next = lock(&self.shared.next);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        *next = None;
        lock(&self.shared.picture).done = true;
    }

    /// Current picture (cheap copy).
    pub fn picture(&self) -> Picture {
        lock(&self.shared.picture).clone()
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn work(shared: &Shared, notify: &(dyn Fn() + Sync)) {
    let mut builder = Builder::default();
    // One core stays free for the window.
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    let threads = cores.saturating_sub(1).max(1);
    loop {
        let (job, generation) = {
            let mut next = lock(&shared.next);
            loop {
                if let Some(job) = next.take() {
                    break (job, shared.generation.load(Ordering::SeqCst));
                }
                next = shared.wake.wait(next).unwrap_or_else(|e| e.into_inner());
            }
        };
        let stop = || shared.generation.load(Ordering::SeqCst) != generation;
        let mut publish = |edit: &mut dyn FnMut(&mut Picture)| {
            let mut p = lock(&shared.picture);
            if stop() {
                return;
            }
            edit(&mut p);
            p.version += 1;
            drop(p);
            notify();
        };
        // A panic (a mesh or setting the checks missed) must not end the thread for good.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(&mut builder, &job, threads, &stop, &mut publish)
        }))
        .unwrap_or_else(|_| {
            builder = Builder::default();
            Err("計算中に内部エラーが起きました".into())
        });
        if let Err(e) = result {
            publish(&mut |p| {
                p.error = Some(e.clone());
                p.done = true;
            });
        }
    }
}

type Publish<'a> = dyn FnMut(&mut dyn FnMut(&mut Picture)) + 'a;

/// Seed of a pass. Passes are independent renders of `echo-cli`, so their mean is unbiased.
fn pass_seed(seed: u64, pass: u64) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pass
}

fn run(
    builder: &mut Builder,
    job: &Job,
    threads: usize,
    stop: &dyn Fn() -> bool,
    publish: &mut Publish,
) -> Result<(), String> {
    let sky = if job.interactive {
        SKY_DRAFT
    } else {
        SKY_FINAL
    };
    let mut setup = builder.build(&job.doc, &job.camera, job.size, sky)?;
    let start = Instant::now();
    let render = |setup: &mut RenderSetup, pass: u64, spp: u32| {
        setup.seed = pass_seed(job.doc.render.seed, pass);
        setup.spp = spp;
        echo_cli::render::render(setup, threads).map_err(|e| e.to_string())
    };
    let (w, h) = job.size;
    if stop() {
        return Ok(());
    }
    if job.coarse && w >= 64 && h >= 64 {
        let small = (w.div_ceil(4), h.div_ceil(4));
        let mut coarse = builder.build(&job.doc, &job.camera, small, sky)?;
        let frame = render(&mut coarse, 0, 1)?;
        let xyz = Arc::new(frame.preview.pixels().iter().map(|&p| to_xyz(p)).collect());
        publish(&mut |p| {
            (p.width, p.height) = small;
            p.pixel_area = coarse.sensor.pixel_area.value();
            p.xyz = Arc::clone(&xyz);
            p.parts = None;
            (p.samples, p.spp, p.error) = (0, job.spp, None);
        });
    }
    let mut sum = vec![[0.0_f64; 3]; w * h];
    let (mut done, mut pass) = (0, 1);
    // In a window the first pictures wait for a rough look at the pixels only.
    let mut rough = job.interactive;
    let rays = if rough { 1 } else { 8 };
    let mut looks = Arc::new(echo_cli::render::looks(&setup, rays, threads));
    let mut parts = Parts::default();
    while done < job.spp && !stop() {
        // A fixed schedule: the picture depends on the seed and the sample count only.
        let n = match (job.interactive, done) {
            // A picture of a few samples is made at once: its wavelengths are spread evenly.
            (true, 0) if job.spp <= 4 => 4,
            (true, 0..4) => 1,
            (true, _) => 4,
            (false, _) => 8,
        }
        .min(job.spp - done);
        if rough && done >= 4 {
            looks = Arc::new(echo_cli::render::looks(&setup, 8, threads));
            rough = false;
        }
        let frame = render(&mut setup, pass, n)?;
        for (s, p) in sum.iter_mut().zip(frame.preview.pixels()) {
            (0..3).for_each(|k| s[k] += p[k] * f64::from(n));
        }
        done += n;
        pass += 1;
        let picture: Vec<[f32; 3]> = frame
            .preview
            .pixels()
            .iter()
            .map(|p| p.map(|v| v as f32))
            .collect();
        parts.add(&picture, n, 6);
        let shared = Arc::new(parts.clone());
        let k = 1.0 / f64::from(done);
        let xyz = Arc::new(sum.iter().map(|s| to_xyz(s.map(|v| v * k))).collect());
        publish(&mut |p| {
            (p.width, p.height) = (w, h);
            p.pixel_area = setup.sensor.pixel_area.value();
            p.xyz = Arc::clone(&xyz);
            p.parts = Some((Arc::clone(&shared), Arc::clone(&looks)));
            (p.samples, p.spp, p.error) = (done, job.spp, None);
            p.seconds = start.elapsed().as_secs_f64();
            p.done = done >= job.spp;
        });
    }
    Ok(())
}

/// Renders a document to completion on the calling thread (command line, tests).
pub fn render(doc: &Document, size: (usize, usize), spp: u32) -> Result<Picture, String> {
    let job = Job {
        doc: Arc::new(doc.clone()),
        camera: doc.camera,
        size,
        spp,
        interactive: false,
        coarse: false,
    };
    let mut out = Picture::default();
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    run(&mut Builder::default(), &job, cores, &|| false, &mut |f| {
        f(&mut out);
    })?;
    Ok(out)
}
