//! Datasets in the common "images + labels" layout, picture augmentation and
//! batches made on the processor while the graphics card trains.
//!
//! Layout: `<root>/images/{train,val}/*.png|jpg` with `<root>/labels/{train,val}/*.txt`,
//! one line per object, `class cx cy w h` normalised to the picture. A
//! `data.yaml` beside them may name the classes.

use rayon::prelude::*;
use std::path::{Path, PathBuf};

pub const PAD: u8 = 114;

use crate::geom;

/// One object: class, centre x, centre y, width, height, angle (radians;
/// 0 for an upright box) -- in the letterboxed picture's pixels.
pub type Obj = [f32; 6];

/// Upright x1, y1, x2, y2 round an object.
pub fn env(o: &Obj) -> [f32; 4] {
    geom::envelope(&o[1..6])
}

/// A picture letterboxed to the training size, and its boxes in its pixels.
pub struct Sample {
    pub img: Vec<u8>, // S*S*3 RGB
    pub boxes: Vec<Obj>,
    pub name: String,
    /// Only some objects are labelled (a label line `partial`): unlabelled
    /// places are not background, so they are left out of the class loss.
    pub partial: bool,
}

pub struct Dataset {
    pub names: Vec<String>,
    pub train: Vec<Sample>,
    pub val: Vec<Sample>,
    pub size: usize,
}

#[derive(Clone, Debug)]
pub struct Aug {
    pub mosaic: f32,
    pub scale: f32,
    pub degrees: f32,
    pub translate: f32,
    pub hsv_v: f32,
    pub hsv_s: f32,
    pub fliplr: f32,
    pub flipud: f32,
    /// Share of objects painted out (and unlabelled): a network trained from
    /// scratch must be shown what a missing part looks like.
    pub erase: f32,
    /// Share of pictures turned to any angle (-180..180) instead of
    /// +-degrees: a network shown only straight boards finds nothing on a
    /// board placed at 30 degrees. Boxes turn with the picture exactly (a
    /// rotated-box network learns them turned; an upright one their bounds).
    pub rot_p: f32,
    /// Red and blue gains each drawn from 1/(1+wb)..(1+wb): the camera's
    /// white balance drifts (re-balanced, another program, a new lamp). A
    /// job taught before its camera's gains were changed by 1.3x found
    /// none of its parts (0.00) in the new colour.
    pub wb: f32,
}

impl Default for Aug {
    fn default() -> Self {
        Aug { mosaic: 0.5, scale: 0.2, degrees: 2.0, translate: 0.05, hsv_v: 0.3, hsv_s: 0.4, fliplr: 0.0, flipud: 0.0, erase: 0.1, rot_p: 0.0, wb: 0.3 }
    }
}

// ------------------------------------------------------------------ random

/// Small, fast, seedable random numbers (xorshift64*).
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

// ------------------------------------------------------------------ loading

fn parse_names(yaml: &str) -> (Vec<String>, Option<String>, Option<String>, Option<String>) {
    let mut names = Vec::new();
    let (mut path, mut train, mut val) = (None, None, None);
    let mut in_names = false;
    let clean = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_string();
    for line in yaml.lines() {
        let t = line.trim_end();
        if t.trim().is_empty() || t.trim_start().starts_with('#') {
            continue;
        }
        let indented = t.starts_with(' ') || t.starts_with('\t') || t.trim_start().starts_with('-');
        if in_names && indented {
            let s = t.trim().trim_start_matches('-').trim();
            let v = match s.split_once(':') {
                Some((_, v)) => v,
                None => s,
            };
            names.push(clean(v));
            continue;
        }
        in_names = false;
        if let Some((k, v)) = t.split_once(':') {
            let v = v.trim();
            match k.trim() {
                "path" => path = Some(clean(v)),
                "train" => train = Some(clean(v)),
                "val" => val = Some(clean(v)),
                "names" if v.is_empty() => in_names = true,
                "names" => {
                    names = v.trim_matches(|c| c == '[' || c == ']').split(',').map(clean).filter(|s| !s.is_empty()).collect()
                }
                _ => {}
            }
        }
    }
    (names, path, train, val)
}

/// (class names, train image folder, val image folder) for a data.yaml or a folder.
pub fn locate(data: &Path) -> Result<(Vec<String>, PathBuf, PathBuf), String> {
    let (yaml, root) = if data.is_file() {
        (Some(std::fs::read_to_string(data).map_err(|e| e.to_string())?), data.parent().unwrap().to_path_buf())
    } else {
        let y = data.join("data.yaml");
        (std::fs::read_to_string(&y).ok(), data.to_path_buf())
    };
    let (mut names, path, train, val) = yaml.as_deref().map(parse_names).unwrap_or_default();
    let base = match path {
        Some(p) if Path::new(&p).is_absolute() && Path::new(&p).is_dir() => PathBuf::from(p),
        Some(p) if root.join(&p).is_dir() => root.join(p),
        _ => root.clone(),
    };
    let tr = base.join(train.unwrap_or_else(|| "images/train".into()));
    let va = base.join(val.unwrap_or_else(|| "images/val".into()));
    if !tr.is_dir() {
        return Err(format!("no training pictures folder {}", tr.display()));
    }
    if names.is_empty() {
        // classes from the labels themselves
        let mut most = 0usize;
        for f in std::fs::read_dir(label_dir(&tr)).map_err(|e| e.to_string())?.flatten() {
            if let Ok(s) = std::fs::read_to_string(f.path()) {
                for l in s.lines() {
                    if let Some(c) = l.split_whitespace().next().and_then(|c| c.parse::<usize>().ok()) {
                        most = most.max(c + 1);
                    }
                }
            }
        }
        names = (0..most.max(1)).map(|i| format!("class{i}")).collect();
    }
    Ok((names, tr, va))
}

fn label_dir(images: &Path) -> PathBuf {
    let s = images.to_string_lossy().replace('\\', "/");
    match s.rfind("/images") {
        Some(i) => PathBuf::from(format!("{}/labels{}", &s[..i], &s[i + 7..])),
        None => images.to_path_buf(),
    }
}

fn is_image(p: &Path) -> bool {
    matches!(p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
             Some("png" | "jpg" | "jpeg" | "bmp"))
}

/// Picture -> letterboxed S x S RGB (scale, so boxes can follow).
pub fn letterbox(img: &image::RgbImage, size: usize) -> (Vec<u8>, f32) {
    let (w, h) = img.dimensions();
    let r = size as f32 / w.max(h) as f32;
    let nw = ((w as f32 * r).round() as u32).clamp(1, size as u32);
    let nh = ((h as f32 * r).round() as u32).clamp(1, size as u32);
    let resized;
    let src = if nw == w && nh == h {
        img
    } else {
        resized = image::imageops::resize(img, nw, nh, image::imageops::FilterType::Triangle);
        &resized
    };
    let mut out = vec![PAD; size * size * 3];
    for y in 0..nh as usize {
        let row = &src.as_raw()[y * nw as usize * 3..(y + 1) * nw as usize * 3];
        out[y * size * 3..y * size * 3 + row.len()].copy_from_slice(row);
    }
    (out, r)
}

fn load_split(images: &Path, size: usize, nc: usize) -> Result<Vec<Sample>, String> {
    if !images.is_dir() {
        return Ok(Vec::new());
    }
    let labels = label_dir(images);
    let mut files: Vec<PathBuf> = std::fs::read_dir(images)
        .map_err(|e| e.to_string())?
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_image(p))
        .collect();
    files.sort();
    let out: Vec<Option<Sample>> = files
        .par_iter()
        .map(|p| {
            let img = image::open(p).ok()?.to_rgb8();
            let (w, h) = img.dimensions();
            let (buf, r) = letterbox(&img, size);
            let lp = labels.join(p.file_stem()?).with_extension("txt");
            let mut boxes = Vec::new();
            let mut partial = false;
            if let Ok(s) = std::fs::read_to_string(&lp) {
                for l in s.lines() {
                    if l.trim() == "partial" {
                        partial = true;
                        continue;
                    }
                    let v: Vec<f32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                    if v.len() < 5 || v[0] as usize >= nc {
                        continue;
                    }
                    let (sx, sy) = (w as f32 * r, h as f32 * r);
                    let rb = if v.len() == 5 {
                        [v[1] * sx, v[2] * sy, v[3] * sx, v[4] * sy, 0.0]
                    } else {
                        // a polygon (four corners of a turned box): the box it outlines
                        let pts: Vec<(f32, f32)> = v[1..].chunks_exact(2).map(|p| (p[0] * sx, p[1] * sy)).collect();
                        if pts.len() == 4 {
                            geom::from_points(&pts)
                        } else {
                            let e = geom::fit(&pts, 0.0);
                            [e[0], e[1], e[2], e[3], e[4]]
                        }
                    };
                    if let Some((b, _)) = geom::clip(&rb, 0.0, 0.0, sx, sy) {
                        if b[2] >= 1.0 && b[3] >= 1.0 {
                            boxes.push([v[0], b[0], b[1], b[2], b[3], b[4]]);
                        }
                    }
                }
            }
            Some(Sample { img: buf, boxes, name: p.file_name()?.to_string_lossy().into(), partial })
        })
        .collect();
    Ok(out.into_iter().flatten().collect())
}

pub fn load(data: &Path, size: usize) -> Result<Dataset, String> {
    let (names, tr, va) = locate(data)?;
    let nc = names.len();
    let train = load_split(&tr, size, nc)?;
    let mut val = load_split(&va, size, nc)?;
    if train.is_empty() {
        return Err(format!("no pictures in {}", tr.display()));
    }
    if val.is_empty() {
        // no test set: test on a tenth of the training pictures (seen ones)
        val = train.iter().step_by(10).map(|s| Sample { img: s.img.clone(), boxes: s.boxes.clone(), name: s.name.clone(), partial: s.partial }).collect();
    }
    Ok(Dataset { names, train, val, size })
}

// ------------------------------------------------------------------ augmentation

fn mosaic(set: &[Sample], idx: usize, rng: &mut Rng, s: usize) -> (Vec<u8>, Vec<Obj>) {
    // four pictures on a 2S x 2S canvas, an S x S window cut from it: the
    // parts keep their size, only their surroundings change
    // partners of the same kind: a fully labelled picture never gets an
    // unlabelled part from a partial one
    let kind = set[idx].partial;
    let mut partner = |rng: &mut Rng| {
        for _ in 0..16 {
            let k = rng.below(set.len());
            if set[k].partial == kind {
                return k;
            }
        }
        idx
    };
    let picks = [idx, partner(rng), partner(rng), partner(rng)];
    let cx = rng.range(0.5, 1.5) * s as f32;
    let cy = rng.range(0.5, 1.5) * s as f32;
    let (ox, oy) = ((cx - s as f32 / 2.0).round() as isize, (cy - s as f32 / 2.0).round() as isize);
    let mut out = vec![PAD; s * s * 3];
    let mut boxes = Vec::new();
    for (q, &k) in picks.iter().enumerate() {
        let (qx, qy) = ((q % 2 * s) as isize, (q / 2 * s) as isize);
        // the quadrant's part inside the window, in window coordinates
        let x0 = (qx - ox).max(0);
        let y0 = (qy - oy).max(0);
        let x1 = (qx + s as isize - ox).min(s as isize);
        let y1 = (qy + s as isize - oy).min(s as isize);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let img = &set[k].img;
        for y in y0..y1 {
            let sy = (y + oy - qy) as usize;
            let sx = (x0 + ox - qx) as usize;
            let n = (x1 - x0) as usize * 3;
            let d = (y as usize * s + x0 as usize) * 3;
            out[d..d + n].copy_from_slice(&img[(sy * s + sx) * 3..(sy * s + sx) * 3 + n]);
        }
        let (dx, dy) = ((qx - ox) as f32, (qy - oy) as f32);
        for b in &set[k].boxes {
            let moved = [b[1] + dx, b[2] + dy, b[3], b[4], b[5]];
            if let Some(o) = keep_inside(b[0], &moved, x0 as f32, y0 as f32, x1 as f32, y1 as f32) {
                boxes.push(o);
            }
        }
    }
    (out, boxes)
}

/// An object cut by a window: what is left of it, when enough is left.
fn keep_inside(c: f32, b: &[f32], x0: f32, y0: f32, x1: f32, y1: f32) -> Option<Obj> {
    let (r, kept) = geom::clip(b, x0, y0, x1, y1)?;
    (kept >= 0.4 && r[2] >= 2.0 && r[3] >= 2.0).then(|| [c, r[0], r[1], r[2], r[3], r[4]])
}

/// Scale, turn and shift about the centre; colour gains; CHW floats 0..1.
fn warp(img: &[u8], boxes: &[Obj], rng: &mut Rng, a: &Aug, s: usize, out: &mut [f32]) -> Vec<Obj> {
    let sc = rng.range(1.0 - a.scale, 1.0 + a.scale);
    let lim = if a.rot_p > 0.0 && rng.f() < a.rot_p { 180f32.max(a.degrees) } else { a.degrees };
    let ang = rng.range(-lim, lim).to_radians();
    let tx = rng.range(-a.translate, a.translate) * s as f32;
    let ty = rng.range(-a.translate, a.translate) * s as f32;
    let flip = rng.f() < a.fliplr;
    let flipv = rng.f() < a.flipud;
    let c = s as f32 / 2.0;
    let (cs, sn) = (ang.cos() * sc, ang.sin() * sc);
    // forward: p' = R*S*(p - c) + c + t ; x / y flipped first if asked
    let fwd = |x: f32, y: f32| -> (f32, f32) {
        let x = if flip { s as f32 - x } else { x };
        let y = if flipv { s as f32 - y } else { y };
        let (u, v) = (x - c, y - c);
        (cs * u - sn * v + c + tx, sn * u + cs * v + c + ty)
    };
    let det = cs * cs + sn * sn;
    let vg = rng.range(1.0 - a.hsv_v, 1.0 + a.hsv_v);
    let sg = rng.range(1.0 - a.hsv_s, 1.0 + a.hsv_s);
    let lw = (1.0 + a.wb.max(0.0)).ln();
    let (rg, bg) = (rng.range(-lw, lw).exp(), rng.range(-lw, lw).exp());
    let plane = s * s;
    let (r_out, rest) = out.split_at_mut(plane);
    let (g_out, b_out) = rest.split_at_mut(plane);
    let rows: Vec<(usize, (&mut [f32], (&mut [f32], &mut [f32])))> = r_out
        .chunks_mut(s)
        .zip(g_out.chunks_mut(s).zip(b_out.chunks_mut(s)))
        .enumerate()
        .collect();
    for (y, (rr, (gg, bb))) in rows {
        for x in 0..s {
            // inverse map
            let (u, v) = (x as f32 + 0.5 - c - tx, y as f32 + 0.5 - c - ty);
            let mut sx = (cs * u + sn * v) / det + c - 0.5;
            let mut sy = (-sn * u + cs * v) / det + c - 0.5;
            if flip {
                sx = s as f32 - 1.0 - sx;
            }
            if flipv {
                sy = s as f32 - 1.0 - sy;
            }
            let (mut pr, mut pg, mut pb) = (PAD as f32, PAD as f32, PAD as f32);
            if sx > -1.0 && sy > -1.0 && sx < s as f32 && sy < s as f32 {
                let x0 = sx.floor();
                let y0 = sy.floor();
                let (fx, fy) = (sx - x0, sy - y0);
                let (x0, y0) = (x0 as isize, y0 as isize);
                let mut acc = [0f32; 3];
                for (dy, wy) in [(0isize, 1.0 - fy), (1, fy)] {
                    for (dx, wx) in [(0isize, 1.0 - fx), (1, fx)] {
                        let (px, py) = (x0 + dx, y0 + dy);
                        let w = wx * wy;
                        if px < 0 || py < 0 || px >= s as isize || py >= s as isize {
                            for c in &mut acc {
                                *c += w * PAD as f32;
                            }
                        } else {
                            let o = (py as usize * s + px as usize) * 3;
                            acc[0] += w * img[o] as f32;
                            acc[1] += w * img[o + 1] as f32;
                            acc[2] += w * img[o + 2] as f32;
                        }
                    }
                }
                (pr, pg, pb) = (acc[0], acc[1], acc[2]);
            }
            let (pr, pb) = (pr * rg, pb * bg);
            let gray = 0.299 * pr + 0.587 * pg + 0.114 * pb;
            let f = |c: f32| ((gray + (c - gray) * sg) * vg).clamp(0.0, 255.0) / 255.0;
            rr[x] = f(pr);
            gg[x] = f(pg);
            bb[x] = f(pb);
        }
    }
    // a mirror turns an angle the other way; then the picture's turn adds to it
    let mirror = flip != flipv;
    let mut out_boxes = Vec::new();
    for b in boxes {
        let (cx, cy) = fwd(b[1], b[2]);
        let a0 = if mirror { -b[5] } else { b[5] };
        let nb = [cx, cy, b[3] * sc, b[4] * sc, a0 + ang];
        if let Some(o) = keep_inside(b[0], &nb, 0.0, 0.0, s as f32, s as f32) {
            out_boxes.push(o);
        }
    }
    out_boxes
}

fn overlap_share(a: &[f32], b: &[f32]) -> f32 {
    // share of b covered by a
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    iw * ih / ((b[2] - b[0]) * (b[3] - b[1])).max(1e-6)
}

/// Paint some objects out and forget their labels: as a flat colour from
/// around them, that colour with grain, or bare surface copied from a place
/// with no object.
fn erase(img: &mut [u8], boxes: &mut Vec<Obj>, rng: &mut Rng, share: f32, s: usize) {
    if share <= 0.0 || boxes.is_empty() {
        return;
    }
    let all: Vec<[f32; 4]> = boxes.iter().map(env).collect();
    let mut gone: Vec<[f32; 4]> = Vec::new();
    for e in &all {
        let b = [0.0, e[0], e[1], e[2], e[3]];
        if rng.f() >= share {
            continue;
        }
        let x0 = (b[1] - 2.0).max(0.0) as usize;
        let y0 = (b[2] - 2.0).max(0.0) as usize;
        let x1 = ((b[3] + 2.0).ceil() as usize).min(s);
        let y1 = ((b[4] + 2.0).ceil() as usize).min(s);
        if x1 <= x0 + 1 || y1 <= y0 + 1 {
            continue;
        }
        let (w, h) = (x1 - x0, y1 - y0);
        // the ring round it
        let m = (w.max(h) / 4).max(6);
        let (rx0, ry0, rx1, ry1) = (x0.saturating_sub(m), y0.saturating_sub(m), (x1 + m).min(s), (y1 + m).min(s));
        let mut ring: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                if x >= x0 && x < x1 && y >= y0 && y < y1 {
                    continue;
                }
                let o = (y * s + x) * 3;
                for c in 0..3 {
                    ring[c].push(img[o + c]);
                }
            }
        }
        if ring[0].is_empty() {
            continue;
        }
        let med: Vec<u8> = ring
            .iter_mut()
            .map(|v| {
                let k = v.len() / 2;
                *v.select_nth_unstable(k).1
            })
            .collect();
        let kind = rng.below(3);
        // bare surface: a same-sized patch touching no object
        let mut src = None;
        if kind == 2 && w < s && h < s {
            for _ in 0..12 {
                let sx = rng.below(s - w);
                let sy = rng.below(s - h);
                let r = [sx as f32, sy as f32, (sx + w) as f32, (sy + h) as f32];
                if all.iter().all(|o| overlap_share(&r, o) < 0.02 && overlap_share(o, &r) < 0.02) {
                    src = Some((sx, sy));
                    break;
                }
            }
        }
        let grain = if kind == 1 { rng.range(4.0, 14.0) } else { 0.0 };
        for y in 0..h {
            for x in 0..w {
                let o = ((y0 + y) * s + x0 + x) * 3;
                match src {
                    Some((sx, sy)) => {
                        let q = ((sy + y) * s + sx + x) * 3;
                        for c in 0..3 {
                            img[o + c] = img[q + c];
                        }
                    }
                    None => {
                        let n = if grain > 0.0 { (rng.f() + rng.f() + rng.f() - 1.5) * 2.0 * grain } else { 0.0 };
                        for c in 0..3 {
                            img[o + c] = (med[c] as f32 + n).clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
        gone.push([x0 as f32, y0 as f32, x1 as f32, y1 as f32]);
    }
    if !gone.is_empty() {
        // an object mostly under a painted area is gone too
        boxes.retain(|b| { let e = env(b); gone.iter().all(|g| overlap_share(g, &e) < 0.5) });
    }
}

/// One training example, augmented, into `out` (3*S*S floats).
pub fn example(set: &[Sample], idx: usize, seed: u64, a: &Aug, use_mosaic: bool, s: usize, out: &mut [f32]) -> Vec<Obj> {
    let mut rng = Rng::new(seed);
    let (mut img, mut boxes) = if use_mosaic && rng.f() < a.mosaic {
        mosaic(set, idx, &mut rng, s)
    } else {
        (set[idx].img.clone(), set[idx].boxes.clone())
    };
    erase(&mut img, &mut boxes, &mut rng, a.erase, s);
    warp(&img, &boxes, &mut rng, a, s, out)
}

/// A picture as it is, CHW floats 0..1.
pub fn plain(img: &[u8], s: usize, out: &mut [f32]) {
    let plane = s * s;
    for i in 0..plane {
        out[i] = img[3 * i] as f32 / 255.0;
        out[plane + i] = img[3 * i + 1] as f32 / 255.0;
        out[2 * plane + i] = img[3 * i + 2] as f32 / 255.0;
    }
}

pub struct Batch {
    pub x: Vec<f32>,
    pub boxes: Vec<Vec<Obj>>,
    pub n: usize,
    pub partial: Vec<bool>,
}

/// Make one batch's examples side by side on the processor's cores.
pub fn make_batch(set: &[Sample], ids: &[usize], seed: u64, a: &Aug, use_mosaic: bool, s: usize) -> Batch {
    let per = 3 * s * s;
    let mut x = vec![0f32; ids.len() * per];
    let boxes: Vec<Vec<Obj>> = x
        .par_chunks_mut(per)
        .zip(ids.par_iter().enumerate())
        .map(|(out, (j, &i))| example(set, i, seed.wrapping_add(j as u64 * 7919), a, use_mosaic, s, out))
        .collect();
    Batch { x, boxes, n: ids.len(), partial: ids.iter().map(|&i| set[i].partial).collect() }
}
