//! Renders entries of the catalogue: `gallery <folder> [height] [spp] [id[:key=value,...]]...`.

use std::time::Instant;

use echo_phenomena::{Parts, entries, find, gallery, library, surfaces};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.first().ok_or("folder?")?;
    let number = |i: usize, d: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    let (h, spp) = (number(1, 180), number(2, 64) as u32);
    let mut ids: Vec<String> = args.iter().skip(3).cloned().collect();
    if ids.is_empty() {
        ids = entries().map(|e| e.id.to_string()).collect();
    } else if ids == ["@"] {
        ids = surfaces::FINISHES
            .iter()
            .map(|f| format!("@{}", f.id))
            .collect();
    }
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    for item in ids {
        let (id, rest) = item.split_once(':').unwrap_or((&item, ""));
        let (mut given, mut time, mut view) = (Vec::new(), None, None);
        if let Some(name) = id.strip_prefix('@') {
            let f = surfaces::find(name).ok_or_else(|| format!("no material {name}"))?;
            for pair in rest.split(',').filter(|p| !p.is_empty()) {
                let (k, v) = pair.split_once('=').ok_or("key=value")?;
                given.push((k.to_string(), v.parse::<f64>().map_err(|e| e.to_string())?));
            }
            match gallery::sample_ball(f, library::params(), &given, 0.0) {
                Ok((parts, view)) => save(out, &item, parts, &view, h, spp, 0.0)?,
                Err(e) => println!("{id}: FAILED {e}"),
            }
            continue;
        }
        let entry = find(id).ok_or_else(|| format!("no entry {id}"))?;
        for pair in rest.split(',').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').ok_or("key=value")?;
            let numbers: Vec<f64> = v.split('/').filter_map(|v| v.parse().ok()).collect();
            match k {
                "time" => time = Some(numbers[0]),
                "eye" => {
                    let v = view.get_or_insert(entry.view);
                    v.eye = [numbers[0], numbers[1], numbers[2]];
                }
                "at" => {
                    let v = view.get_or_insert(entry.view);
                    v.target = [numbers[0], numbers[1], numbers[2]];
                }
                "fov" => view.get_or_insert(entry.view).fov = numbers[0],
                _ => given.push((k.to_string(), numbers[0])),
            }
        }
        let mut view = view.unwrap_or(entry.view);
        let time = time.unwrap_or(entry.duration.unwrap_or(0.0) * 0.5);
        let start = Instant::now();
        let parts = match entry.build(library::params(), &given, time) {
            Ok(p) => p,
            Err(e) => {
                println!("{id}: FAILED {e}");
                continue;
            }
        };
        let mut parts = parts;
        gallery::furnish(id, &mut parts, &mut view, library::params())?;
        let built = start.elapsed().as_secs_f64();
        save(out, &item, parts, &view, h, spp, built)?;
    }
    Ok(())
}

fn save(
    out: &str,
    item: &str,
    parts: Parts,
    view: &gallery::View,
    h: usize,
    spp: u32,
    built: f64,
) -> Result<(), String> {
    let id = item;
    let start = Instant::now();
    let triangles: usize = parts
        .primitives
        .iter()
        .map(|p| match &p.shape {
            echo_light::integrator::PrimitiveShape::Mesh(m) => m.mesh().triangles.len(),
            echo_light::integrator::PrimitiveShape::Many(h) => h.copies().len(),
            _ => 1,
        })
        .sum();
    let scene = gallery::stage(parts, view, library::params())?;
    let w = h * 4 / 3;
    let shot = gallery::shoot(&scene, view, (w, h), spp, 1);
    let bad = shot.xyz.iter().filter(|c| !c[1].is_finite()).count();
    println!(
        "{id}: build {built:.2} s, trace {:.1} s, {triangles} triangles{}",
        start.elapsed().as_secs_f64(),
        if bad > 0 {
            format!(", {bad} BAD PIXELS")
        } else {
            String::new()
        }
    );
    let image = image::RgbImage::from_raw(w as u32, h as u32, shot.developed(0.0)).ok_or("size")?;
    image
        .save(format!(
            "{out}/{}.png",
            item.replace([':', '=', ',', '/'], "_")
        ))
        .map_err(|e| e.to_string())?;
    Ok(())
}
