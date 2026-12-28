//! Runs a program next to the window: its own thread moves the stage and hands every frame to the renderer.
//!
//! In the view of echo the time of the stage waits for the pictures: each frame that differs from the last
//! one is drawn before the next one begins. When nothing changes, time goes on and the picture gets finer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use echo_studio::doc::{Camera, Document, ObjectKind};
use echo_studio::render::engine::{Engine, Job, Picture};
use glam::DVec3;

use crate::compile::Problem;
use crate::program::Project;
use crate::stage::Stage;
use crate::vm::{Input, Machine, Pointer, Shot};

/// How the stage is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    /// Shapes only, by the graphics card, in real time.
    Draft,
    /// The renderer of echo.
    Echo,
}

/// Wishes of the window about the picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// View.
    pub view: View,
    /// Size of the picture while the stage moves, px.
    pub size: [usize; 2],
    /// Size of the picture once it rests, px.
    pub fine: [usize; 2],
    /// Samples per pixel before the next frame.
    pub samples: u32,
    /// Camera of the user in place of that of the program.
    pub camera: Option<Camera>,
}

enum Command {
    Run(Box<Project>, Option<u64>, PathBuf),
    Stop,
    Pause(bool),
    Step,
    Answer(String),
}

/// What the window shows.
#[derive(Clone, Default)]
pub struct Status {
    /// A program runs.
    pub running: bool,
    /// It is halted.
    pub paused: bool,
    /// The scene.
    pub doc: Arc<Document>,
    /// Names of the objects.
    pub names: Arc<HashMap<u64, String>>,
    /// Time of the stage, s.
    pub time: f64,
    /// Name, kind and place of the things.
    pub things: Vec<(String, &'static str, DVec3)>,
    /// Variables and lists as text.
    pub values: Vec<(String, String)>,
    /// Messages.
    pub log: Vec<(f64, String)>,
    /// Problems.
    pub problems: Vec<Problem>,
    /// Blocks at which the program is.
    pub at: Vec<u64>,
    /// Text under the stage.
    pub caption: String,
    /// Question.
    pub question: Option<String>,
    /// Picture of echo.
    pub picture: Picture,
    /// Number that changes with the picture.
    pub picture_version: u64,
    /// What keeps the renderer from drawing.
    pub error: Option<String>,
    /// Picture that is being taken: its name, finished and wanted samples.
    pub taking: Option<(String, u32, u32)>,
    /// Pictures that were saved, or why not.
    pub saved: Vec<Result<PathBuf, String>>,
}

struct Shared {
    commands: Vec<Command>,
    look: Look,
    input: Input,
    status: Status,
    /// The renderer has something new.
    news: bool,
    quit: bool,
}

type Common = Arc<(Mutex<Shared>, Condvar)>;

fn lock(c: &Common) -> MutexGuard<'_, Shared> {
    c.0.lock().unwrap_or_else(|e| e.into_inner())
}

/// Handle of the thread that runs programs.
pub struct Player {
    common: Common,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Player {
    /// Starts the thread. `notify` is called when there is something new to show.
    pub fn new(project: &Project, notify: impl Fn() + Send + Sync + 'static) -> Self {
        let common: Common = Arc::new((
            Mutex::new(Shared {
                commands: Vec::new(),
                look: Look {
                    view: View::Draft,
                    size: [640, 360],
                    fine: [640, 360],
                    samples: 4,
                    camera: None,
                },
                input: Input::default(),
                status: Status::default(),
                news: false,
                quit: false,
            }),
            Condvar::new(),
        ));
        lock(&common).status.doc = Arc::new(Stage::new(project).document());
        let c = common.clone();
        let thread = std::thread::Builder::new()
            .name("echo-ide-player".into())
            .spawn(move || Worker::new(c, notify).work())
            .expect("the operating system can start a thread");
        Self {
            common,
            thread: Some(thread),
        }
    }

    fn send(&self, c: Command) {
        lock(&self.common).commands.push(c);
        self.common.1.notify_all();
    }

    /// Runs a project from the start; pictures go into `folder`. With `only`, just the stack with that block.
    pub fn run(&self, project: &Project, only: Option<u64>, folder: PathBuf) {
        self.send(Command::Run(Box::new(project.clone()), only, folder));
    }

    /// Ends the program. The scene stays.
    pub fn stop(&self) {
        self.send(Command::Stop);
    }

    /// Halts or goes on.
    pub fn pause(&self, on: bool) {
        self.send(Command::Pause(on));
    }

    /// One frame while halted.
    pub fn step(&self) {
        self.send(Command::Step);
    }

    /// Answers the question.
    pub fn answer(&self, text: String) {
        self.send(Command::Answer(text));
    }

    /// Changes the picture.
    pub fn look(&self, look: Look) {
        let mut s = lock(&self.common);
        if s.look != look {
            s.look = look;
            self.common.1.notify_all();
        }
    }

    /// Reports what the user does.
    pub fn input(&self, f: impl FnOnce(&mut Input)) {
        f(&mut lock(&self.common).input);
    }

    /// What there is to show.
    pub fn status(&self) -> Status {
        lock(&self.common).status.clone()
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        lock(&self.common).quit = true;
        self.common.1.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Moments of a phenomenon that the live picture tells apart. The gases and liquids of each one are computed
/// from the start, which takes up to seconds; a loop of these stays in memory. Photographs are exact.
const MOMENTS: f64 = 24.0;

/// The scene with its phenomena at the last of their [`MOMENTS`].
fn coarse(doc: &Arc<Document>) -> Arc<Document> {
    let snapped = |u: &echo_studio::phenomena::Use| {
        let step = echo_phenomena::find(&u.id)?.duration? / MOMENTS;
        let time = (u.time / step + 1e-6).floor() * step;
        (time != u.time).then_some(time)
    };
    let mut out = None;
    for (i, o) in doc.objects.iter().enumerate() {
        if let ObjectKind::Phenomenon(u) = &o.kind
            && let Some(time) = snapped(u)
            && let ObjectKind::Phenomenon(u) =
                &mut out.get_or_insert_with(|| (**doc).clone()).objects[i].kind
        {
            u.time = time;
        }
    }
    out.map_or_else(|| doc.clone(), Arc::new)
}

/// Time without a change after which the stage rests.
const REST: Duration = Duration::from_millis(500);

/// Samples after which the picture of a stage that rests is done: more are not seen, and the computer rests.
const FINE_SAMPLES: u32 = 1024;

struct Drawing {
    doc: Arc<Document>,
    look: Look,
    /// The larger picture of a stage that rests.
    fine: bool,
    /// When its picture was there with all of its samples.
    seen: Option<Instant>,
    /// Version of the picture before.
    before: u64,
}

struct Worker<N> {
    common: Common,
    notify: Arc<N>,
    engine: Engine,
    machine: Option<Machine>,
    paused: bool,
    folder: PathBuf,
    film: Option<PathBuf>,
    /// What the renderer is at.
    drawing: Option<Drawing>,
    /// Scene of the last frame of a film: its picture is on the stage already.
    filmed: Option<Arc<Document>>,
    /// Picture for a file.
    taking: Option<(Shot, u64)>,
    due: Instant,
    started: Instant,
}

impl<N: Fn() + Send + Sync + 'static> Worker<N> {
    fn new(common: Common, notify: N) -> Self {
        let c = common.clone();
        let engine = Engine::new(move || {
            lock(&c).news = true;
            c.1.notify_all();
        });
        Self {
            common,
            notify: Arc::new(notify),
            engine,
            machine: None,
            paused: false,
            folder: PathBuf::new(),
            film: None,
            drawing: None,
            filmed: None,
            taking: None,
            due: Instant::now(),
            started: Instant::now(),
        }
    }

    fn work(mut self) {
        loop {
            let (commands, look) = {
                let mut s = lock(&self.common);
                if s.quit {
                    self.engine.stop();
                    return;
                }
                s.news = false;
                (std::mem::take(&mut s.commands), s.look)
            };
            let mut step = false;
            for c in commands {
                self.command(c, &mut step);
            }
            let ready = self.draw(look);
            let wait = if self.taking.is_some() {
                None
            } else if self.machine.is_some() && (step || !self.paused) && ready {
                let now = Instant::now();
                if step || now >= self.due {
                    self.tick();
                    continue;
                }
                Some(self.due - now)
            } else {
                None
            };
            let s = lock(&self.common);
            if s.quit || s.news || !s.commands.is_empty() || s.look != look {
                continue;
            }
            // Without a time the thread sleeps until something happens.
            let longest = wait.unwrap_or(Duration::from_secs(1));
            drop(self.common.1.wait_timeout(s, longest));
        }
    }

    fn command(&mut self, c: Command, step: &mut bool) {
        match c {
            Command::Run(project, only, folder) => {
                self.cancel();
                self.folder = folder;
                self.film = None;
                self.paused = false;
                self.machine = Some(Machine::new(&project, only));
                self.due = Instant::now();
                let mut s = lock(&self.common);
                s.input = Input {
                    pointer: s.input.pointer,
                    held: std::mem::take(&mut s.input.held),
                    ..Input::default()
                };
                s.status.saved.clear();
            }
            Command::Stop => {
                self.cancel();
                self.machine = None;
                self.publish();
            }
            Command::Pause(on) => {
                self.paused = on;
                self.due = Instant::now();
                self.publish();
            }
            Command::Step => *step = true,
            Command::Answer(text) => {
                if let Some(m) = &mut self.machine {
                    m.answer(&text);
                }
                self.publish();
            }
        }
    }

    /// Gives up the picture that is being taken.
    fn cancel(&mut self) {
        if self.taking.take().is_some() {
            self.engine.stop();
            self.drawing = None;
            lock(&self.common).status.taking = None;
        }
    }

    fn tick(&mut self) {
        let Some(m) = &mut self.machine else { return };
        let input = {
            let mut s = lock(&self.common);
            if m.fresh() {
                let next = Input {
                    held: s.input.held.clone(),
                    pointer: s.input.pointer,
                    ..Input::default()
                };
                std::mem::replace(&mut s.input, next)
            } else {
                Input::default()
            }
        };
        let fresh = m.fresh();
        m.tick(input);
        if fresh {
            // Behind the clock the stage goes on from now, without a chase.
            let length = Duration::from_secs_f64(m.frame_seconds());
            self.due = (self.due + length).max(Instant::now());
        }
        let ended = m.idle();
        self.publish();
        if ended {
            self.machine = None;
            lock(&self.common).status.running = false;
            (self.notify)();
        }
    }

    /// Shows the state of the program.
    fn publish(&mut self) {
        let mut s = lock(&self.common);
        let status = &mut s.status;
        status.running = self.machine.is_some();
        status.paused = self.paused && self.machine.is_some();
        status.at.clear();
        if let Some(m) = &self.machine {
            let doc = m.stage.document();
            if *status.doc != doc {
                status.names =
                    Arc::new(doc.objects.iter().map(|o| (o.id, o.name.clone())).collect());
                status.doc = Arc::new(doc);
            }
            status.time = m.time();
            status.things = m.stage.list();
            status.values = m
                .vars
                .iter()
                .map(|(n, v)| (n.clone(), v.text()))
                .chain(m.lists.iter().map(|(n, l)| {
                    let some: Vec<_> = l.iter().take(20).map(|v| v.text()).collect();
                    let more = if l.len() > 20 { ", …" } else { "" };
                    (
                        n.clone(),
                        format!("[{}{more}]（{}）", some.join(", "), l.len()),
                    )
                }))
                .collect();
            status.log = m.log.iter().rev().take(500).rev().cloned().collect();
            status.problems.clone_from(&m.problems);
            status.at.clone_from(&m.at);
            status.caption.clone_from(&m.caption);
            status.question.clone_from(&m.question);
        } else {
            status.question = None;
        }
        drop(s);
        (self.notify)();
    }

    /// Keeps the renderer busy with the right picture. Returns whether the stage may go on.
    fn draw(&mut self, look: Look) -> bool {
        if self.taking.is_some() {
            return self.take();
        }
        if let Some(shot) = self.machine.as_ref().and_then(|m| m.shots.front()).cloned() {
            let r = shot.doc.render;
            self.engine.start(Job {
                camera: shot.doc.camera,
                doc: shot.doc.clone(),
                size: (r.width as usize, r.height as usize),
                spp: shot.spp,
                interactive: false,
                coarse: false,
            });
            lock(&self.common).status.taking = Some((shot.name.clone(), 0, shot.spp));
            self.drawing = None;
            self.taking = Some((shot, self.engine.picture().version));
            (self.notify)();
            return false;
        }
        if look.view == View::Draft {
            if self.drawing.take().is_some() {
                self.engine.stop();
            }
            return true;
        }
        let mut doc = lock(&self.common).status.doc.clone();
        let running = self.machine.is_some() && !self.paused;
        if running {
            doc = coarse(&doc);
        }
        if self.machine.is_some() && self.filmed.as_ref().is_some_and(|f| **f == *doc) {
            return true;
        }
        self.filmed = None;
        let view = |l: &Look| (l.size, l.camera, l.samples);
        let same = self.drawing.as_ref().is_some_and(|d| {
            (Arc::ptr_eq(&d.doc, &doc) || *d.doc == *doc) && view(&d.look) == view(&look)
        });
        // While the stage moves, each picture ends with its samples: the renderer is free for the next one. Once
        // it rests, a larger picture goes on for as long as nothing changes.
        let rested = |d: &Drawing| {
            if d.fine {
                d.look.fine != look.fine
            } else {
                d.seen.is_some_and(|t| t.elapsed() > REST)
            }
        };
        let fine = same && self.drawing.as_ref().is_some_and(rested);
        if !same || fine {
            let size = if fine { look.fine } else { look.size };
            self.engine.start(Job {
                camera: look.camera.unwrap_or(doc.camera),
                doc: doc.clone(),
                size: (size[0].max(1), size[1].max(1)),
                spp: if fine { FINE_SAMPLES } else { look.samples },
                interactive: true,
                // A moving scene is better served by the next picture.
                coarse: self.machine.is_none() && !fine,
            });
            self.started = Instant::now();
            self.drawing = Some(Drawing {
                doc,
                look,
                fine,
                seen: None,
                before: self.engine.picture().version,
            });
            return fine;
        }
        let Some(Drawing { before, fine, .. }) = self.drawing else {
            return false;
        };
        let p = self.engine.picture();
        if p.version <= before {
            return fine;
        }
        // The larger picture takes the place of the small one when it is the better of the two.
        let enough = if fine { 2 * look.samples } else { look.samples };
        let done = p.error.is_some() || p.samples >= enough || p.done;
        // Coarse pictures are shown only when the frame takes long.
        let late = self.started.elapsed() > Duration::from_millis(700) || self.machine.is_none();
        if done || late && !fine {
            let mut s = lock(&self.common);
            if s.status.picture_version != p.version {
                s.status.picture_version = p.version;
                s.status.error.clone_from(&p.error);
                if p.error.is_none() {
                    s.status.picture = p;
                }
                drop(s);
                (self.notify)();
            }
        }
        if done && let Some(d) = &mut self.drawing {
            d.seen.get_or_insert_with(Instant::now);
        }
        done || fine
    }

    /// Looks after the picture for a file.
    fn take(&mut self) -> bool {
        let p = self.engine.picture();
        let Some((shot, before)) = &self.taking else {
            return true;
        };
        if p.version <= *before || !p.done {
            if p.version > *before {
                lock(&self.common).status.taking = Some((shot.name.clone(), p.samples, p.spp));
                (self.notify)();
            }
            return false;
        }
        let result = match &p.error {
            Some(e) => Err(format!("「{}」を撮れません: {e}", shot.name)),
            None => save(&p, shot, &self.folder, &mut self.film),
        };
        let failed = result.is_err();
        self.filmed = shot.frame.map(|_| shot.doc.clone());
        {
            let mut s = lock(&self.common);
            s.status.taking = None;
            s.status.saved.push(result);
            s.status.error = None;
            s.status.picture_version = p.version;
            s.status.picture = p;
        }
        self.taking = None;
        if let Some(m) = &mut self.machine {
            m.shots.pop_front();
            // A film would fail again and again.
            if failed {
                m.stop_film();
            }
        }
        self.due = Instant::now();
        (self.notify)();
        true
    }
}

/// Name without anything that leads out of its folder.
fn file_name(name: &str) -> String {
    let clean: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_control() || "/\\:*?\"<>|".contains(c) {
                '_'
            } else {
                c
            }
        })
        .take(80)
        .collect();
    let clean = clean.trim_start_matches('.').trim();
    if clean.is_empty() {
        "写真".into()
    } else {
        clean.into()
    }
}

/// First name that does not exist yet: `a`, `a-2`, `a-3`.
fn unused(folder: &Path, name: &str, end: &str) -> PathBuf {
    (1..)
        .map(|i| {
            folder.join(if i == 1 {
                format!("{name}{end}")
            } else {
                format!("{name}-{i}{end}")
            })
        })
        .find(|p| !p.exists())
        .expect("some number is free")
}

/// Saves a picture: a photo as a file, a frame into the folder of its film. Nothing is overwritten.
///
/// # Errors
/// Fails when the file cannot be written.
pub fn save(
    p: &Picture,
    shot: &Shot,
    folder: &Path,
    film: &mut Option<PathBuf>,
) -> Result<PathBuf, String> {
    let name = file_name(&shot.name);
    let make = |d: &Path| {
        std::fs::create_dir_all(d)
            .map_err(|e| format!("フォルダー {} を作れません: {e}", d.display()))
    };
    let path = match shot.frame {
        None => {
            make(folder)?;
            unused(folder, &name, ".png")
        }
        Some(n) => {
            if n == 1 || film.is_none() {
                let d = unused(folder, &name, "");
                make(&d)?;
                *film = Some(d);
            }
            let d = film.as_deref().unwrap_or(folder);
            d.join(format!("{n:05}.png"))
        }
    };
    echo_studio::render::save_image(p, &shot.doc.develop, &path)?;
    Ok(path)
}

/// Folder for the pictures of a project: beside its file, or with the pictures of the user.
pub fn folder(file: Option<&Path>) -> PathBuf {
    match file {
        Some(f) => f.with_extension("").with_file_name(format!(
            "{} の写真",
            f.file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into())
        )),
        None => std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map_or_else(std::env::temp_dir, PathBuf::from)
            .join("Pictures")
            .join("echo-ide"),
    }
}

/// Pointer on a picture of the scene: `at` from the left and from the top, 0 to 1.
pub fn pointer(doc: &Document, camera: &Camera, at: [f64; 2], down: bool) -> Pointer {
    use eframe::egui::{Rect, pos2, vec2};
    let r = doc.render;
    let rect = Rect::from_min_size(
        pos2(0.0, 0.0),
        vec2(1000.0, 1000.0 * r.height as f32 / r.width as f32),
    );
    let lens = echo_studio::gui::view::Lens::new(camera, rect);
    let p = rect.lerp_inside(vec2(at[0] as f32, at[1] as f32));
    Pointer {
        ground: lens.ground(p, 1e5).map(|g| [g.x, g.z]),
        at,
        down,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{Lit, Place};

    fn until(p: &Player, what: impl Fn(&Status) -> bool) -> Status {
        let start = Instant::now();
        loop {
            let s = p.status();
            if what(&s) {
                return s;
            }
            assert!(start.elapsed().as_secs() < 60, "nothing happened");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn project(ops: &[(&str, &[(&str, Lit)])]) -> Project {
        let mut p = Project::default();
        p.settings.size = [32, 18];
        for (i, (op, slots)) in ops.iter().enumerate() {
            let mut b = p.fresh(op).unwrap();
            for (key, v) in *slots {
                b.slots.get_mut(*key).unwrap().lit = v.clone();
            }
            let place = if i == 0 {
                Place::Loose(0, [0.0; 2])
            } else {
                Place::After(i as u64)
            };
            p.put(vec![b], &place);
        }
        p
    }

    /// The live picture knows a few moments of a phenomenon; everything else stays.
    #[test]
    fn moments_repeat() {
        let mut doc = Document::default();
        let t = echo_studio::doc::Transform::default();
        let u = |id: &str, time| echo_studio::phenomena::Use {
            id: id.into(),
            inputs: Default::default(),
            time,
        };
        doc.add("木", t, ObjectKind::Phenomenon(u("tree", 0.0)));
        let same = Arc::new(doc.clone());
        assert!(Arc::ptr_eq(&coarse(&same), &same));
        doc.add("火", t, ObjectKind::Phenomenon(u("campfire", 0.0)));
        let time = |x: f64| {
            let mut d = doc.clone();
            d.objects[1].kind = ObjectKind::Phenomenon(u("campfire", x));
            let d = coarse(&Arc::new(d));
            assert_eq!(d.objects[0], doc.objects[0]);
            let ObjectKind::Phenomenon(u) = &d.objects[1].kind else {
                panic!()
            };
            u.time
        };
        let step = 2.0 / MOMENTS;
        assert_eq!(time(0.0), 0.0);
        assert_eq!(time(0.4 * step), 0.0);
        assert!((time(5.5 * step) - 5.0 * step).abs() < 1e-12);
        // A moment stays where it is.
        assert_eq!(time(time(7.3 * step)), time(7.3 * step));
        assert_eq!(time(2.0), 2.0);
    }

    #[test]
    fn a_program_draws_and_takes_a_picture() {
        let light = |v: f64| Lit::Num(v);
        let p = project(&[
            ("on_run", &[]),
            ("sky_uniform", &[("nits", light(1000.0))]),
            ("put_shape", &[]),
            (
                "photo",
                &[("name", Lit::Text("../絵".into())), ("spp", light(2.0))],
            ),
            ("say", &[("text", Lit::Text("済".into()))]),
        ]);
        let folder = std::env::temp_dir().join(format!("echo-ide-player-{}", std::process::id()));
        let player = Player::new(&p, || {});
        player.look(Look {
            view: View::Echo,
            size: [32, 18],
            fine: [64, 36],
            samples: 1,
            camera: None,
        });
        player.run(&p, None, folder.clone());
        let s = until(&player, |s| !s.running && s.log.len() == 1);
        assert!(s.problems.is_empty());
        let path = s.saved[0].clone().unwrap();
        assert_eq!(path, folder.join("_絵.png"));
        assert!(path.exists());
        // Afterwards the view goes on, larger and finer.
        until(&player, |s| s.picture.samples >= 4 && s.picture.width == 64);
        drop(player);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Frames that take longer than the rest of a stage are shown all the same, one after the other.
    #[test]
    fn slow_frames_are_shown() {
        let light = |v: f64| Lit::Num(v);
        let mut p = project(&[
            ("on_run", &[]),
            ("sky_uniform", &[("nits", light(1000.0))]),
            ("put_shape", &[]),
            ("forever", &[]),
        ]);
        let mut step = p.fresh("move_by").unwrap();
        step.slots.get_mut("thing").unwrap().lit = Lit::Text("箱".into());
        p.sheets[0].stacks[0].blocks[3]
            .bodies
            .insert("body".into(), vec![step]);
        let player = Player::new(&p, || {});
        let look = Look {
            view: View::Echo,
            size: [240, 135],
            fine: [240, 135],
            samples: 256,
            camera: None,
        };
        player.look(look);
        player.run(&p, None, PathBuf::new());
        let s = until(&player, |s| s.running && s.picture.samples == 256);
        let first = s.picture_version;
        until(&player, |s| {
            s.picture_version > first && s.picture.samples == 256
        });
    }

    #[test]
    fn it_halts_steps_and_stops() {
        let p = project(&[("on_run", &[]), ("forever", &[])]);
        let player = Player::new(&p, || {});
        player.run(&p, None, PathBuf::new());
        until(&player, |s| s.running && s.time > 0.1);
        player.pause(true);
        let t = until(&player, |s| s.paused).time;
        player.step();
        until(&player, |s| s.time > t);
        player.stop();
        assert!(!until(&player, |s| !s.running).paused);
    }

    #[test]
    fn names_stay_in_the_folder() {
        assert_eq!(file_name("../../etc/a"), "_.._etc_a");
        assert_eq!(file_name(" .. "), "写真");
        let f = folder(Some(Path::new("/a/木.echo")));
        assert_eq!(f, Path::new("/a/木 の写真"));
    }
}
