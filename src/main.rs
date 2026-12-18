mod assign;
mod data;
mod eval;
mod geom;
mod model;
mod onnx;
mod server;
mod train;
mod weights;

use std::collections::HashMap;
use std::path::PathBuf;

const HELP: &str = "vforge - train and run an own object detector

  vforge [ui] [--browser]        the window (no arguments: the window)
  vforge train --data <folder|data.yaml> --out <folder> [--size t|n|s|m|l] [--imgsz 640]
               [--epochs 60] [--batch 16] [--lr 0.002] [--patience 15] [--start model.vfm]
               [--obb] rotated boxes (labels: class x1 y1 x2 y2 x3 y3 x4 y4)
               [--reg_max 16] distance spread steps (0: one number per side)
               [--rot_p 0.5 --flipud 0.5 --fliplr 0.5 --mosaic 1 --scale 0.5 --wb 0.3]
  vforge val --model best.vfm --data <folder|data.yaml>
  vforge predict --model best.vfm --image pic.png [--conf 0.25]
  vforge export --model best.vfm [--out model.onnx]
  vforge bench [--size n] [--imgsz 640] [--batch 16]

VFORGE_DEVICE = vulkan (default) | wgpu | cpu";

fn args() -> (String, HashMap<String, String>) {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let cmd = a.first().cloned().unwrap_or_default();
    let mut m = HashMap::new();
    let mut i = 1;
    while i < a.len() {
        if let Some(k) = a[i].strip_prefix("--") {
            let v = a.get(i + 1).filter(|v| !v.starts_with("--")).cloned();
            i += if v.is_some() { 2 } else { 1 };
            m.insert(k.to_string(), v.unwrap_or_else(|| "1".into()));
        } else {
            i += 1;
        }
    }
    (cmd, m)
}

fn get<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str, d: T) -> T {
    m.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    // CUDA: NVRTC compiles the kernels and needs CUDA's headers. Without a CUDA
    // Toolkit, a `cuda\include` folder beside the exe (runtime + CCCL headers
    // from NVIDIA's PyPI wheels) stands in for it. Set before any thread starts.
    if std::env::var_os("CUDA_PATH").is_none() {
        let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("cuda")));
        if let Some(d) = beside.filter(|d| d.join("include").is_dir()) {
            unsafe { std::env::set_var("CUDA_PATH", d) };
        }
    }
    // VFORGE_LOG=warn (or debug, ...) shows burn/cubecl's own log on stderr,
    // e.g. why a kernel cache write was refused; stdout stays the JSON stream
    env_logger::Builder::from_env(env_logger::Env::new().filter_or("VFORGE_LOG", "off")).init();
    kernel_cache();
    let (cmd, m) = args();
    let r = match cmd.as_str() {
        "train" => cmd_train(&m),
        "val" => cmd_val(&m),
        "predict" => cmd_predict(&m),
        "bench" => cmd_bench(&m),
        "export" => cmd_export(&m),
        "augshow" => cmd_augshow(&m),
        "" | "ui" => server::run(m.contains_key("browser")),
        _ => {
            println!("{HELP}");
            Ok(())
        }
    };
    if let Err(e) = r {
        train::say(serde_json::json!({"t": "error", "message": e}));
        std::process::exit(1);
    }
}

/// Keep compiled GPU kernels and autotune results on disk
/// (%LOCALAPPDATA%\cubecl), so a run after the first starts in seconds: a
/// 12-step bench took 115 s cold and 9 s warm on Vulkan, 1186 s and 18 s on
/// CUDA. Vision Station starts vforge in the run's own folder, where no
/// cubecl.toml is found, so it is set here; a cubecl.toml / burn.toml found
/// the usual way (working folder and its parents) still wins.
fn kernel_cache() {
    use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
    let names: Vec<&str> = CubeClRuntimeConfig::file_names().iter().copied()
        .chain(CubeClRuntimeConfig::section_file_names().iter().map(|(f, _)| *f)).collect();
    let found = std::env::current_dir().ok()
        .is_some_and(|d| d.ancestors().any(|a| names.iter().any(|n| a.join(n).is_file())));
    if found {
        return;
    }
    let mut c = CubeClRuntimeConfig::default();
    c.compilation.cache = true;
    c.environment.path = CacheConfig::Global;
    CubeClRuntimeConfig::try_set(c.override_from_env());
}

fn cmd_train(m: &HashMap<String, String>) -> Result<(), String> {
    let mut aug = data::Aug::default();
    aug.mosaic = get(m, "mosaic", aug.mosaic);
    aug.scale = get(m, "scale", aug.scale);
    aug.degrees = get(m, "degrees", aug.degrees);
    aug.translate = get(m, "translate", aug.translate);
    aug.hsv_v = get(m, "hsv_v", aug.hsv_v);
    aug.hsv_s = get(m, "hsv_s", aug.hsv_s);
    aug.wb = get(m, "wb", aug.wb);
    aug.fliplr = get(m, "fliplr", aug.fliplr);
    aug.flipud = get(m, "flipud", aug.flipud);
    aug.erase = get(m, "erase", aug.erase);
    aug.rot_p = get(m, "rot_p", aug.rot_p);
    let epochs = get(m, "epochs", 60usize);
    let cfg = train::TrainCfg {
        data: PathBuf::from(m.get("data").ok_or("--data is needed")?),
        out: PathBuf::from(m.get("out").ok_or("--out is needed")?),
        size: get(m, "size", "n".to_string()),
        imgsz: get(m, "imgsz", 640usize),
        epochs,
        batch: get(m, "batch", 16usize),
        lr: get(m, "lr", 0.002f64),
        patience: get(m, "patience", 15usize),
        seed: get(m, "seed", 0u64),
        close_mosaic: get(m, "close_mosaic", (epochs / 5).clamp(1, 10)),
        aug,
        box_w: get(m, "box", 7.5f64),
        cls_w: get(m, "cls", 0.5f64),
        dfl_w: get(m, "dfl", 1.5f64),
        ang_w: get(m, "angle", 1.0f64),
        reg_max: get(m, "reg_max", 16usize),
        obb: get(m, "obb", 0u8) == 1,
        start: m.get("start").map(PathBuf::from),
        max_minutes: get(m, "max_minutes", 0f64),
    };
    if cfg.imgsz % 32 != 0 {
        return Err("--imgsz must be a multiple of 32".into());
    }
    let t = std::time::Instant::now();
    let best = train::train(&cfg)?;
    train::say(serde_json::json!({"t": "export", "path": ""}));
    let onnx = export_onnx(&cfg.out.join("best.vfm"), &cfg.out.join("best.onnx"))?;
    train::say(serde_json::json!({"t": "done", "metrics": best, "model": cfg.out.join("best.vfm"), "onnx": onnx,
                                  "seconds": (t.elapsed().as_secs_f64() * 10.0).round() / 10.0}));
    Ok(())
}

fn cmd_val(m: &HashMap<String, String>) -> Result<(), String> {
    let dev = train::device();
    let (h, net) = weights::load(&PathBuf::from(m.get("model").ok_or("--model is needed")?), &dev).map_err(|e| e.to_string())?;
    let ds = data::load(&PathBuf::from(m.get("data").ok_or("--data is needed")?), h.imgsz)?;
    let t = std::time::Instant::now();
    let met = train::validate(&net, &ds, &dev, 8);
    train::say(serde_json::json!({"t": "val", "metrics": met, "pictures": ds.val.len(), "seconds": t.elapsed().as_secs_f64()}));
    Ok(())
}

fn cmd_predict(m: &HashMap<String, String>) -> Result<(), String> {
    let dev = train::device();
    let (h, net) = weights::load(&PathBuf::from(m.get("model").ok_or("--model is needed")?), &dev).map_err(|e| e.to_string())?;
    let img = image::open(m.get("image").ok_or("--image is needed")?).map_err(|e| e.to_string())?.to_rgb8();
    let (buf, r) = data::letterbox(&img, h.imgsz);
    let conf = get(m, "conf", 0.25f32);
    let t = std::time::Instant::now();
    let dets = train::predict_set(&net, &[buf.as_slice()], h.imgsz, &dev, h.names.len(), conf, 1).remove(0);
    let out: Vec<_> = dets
        .iter()
        .map(|d| serde_json::json!({"cls": h.names[d.cls], "score": d.score,
                                    "box": [d.x1 / r, d.y1 / r, d.x2 / r, d.y2 / r],
                                    "rbox": [d.rb[0] / r, d.rb[1] / r, d.rb[2] / r, d.rb[3] / r, d.angle]}))
        .collect();
    train::say(serde_json::json!({"t": "predict", "found": out, "ms": t.elapsed().as_millis()}));
    Ok(())
}

fn cmd_bench(m: &HashMap<String, String>) -> Result<(), String> {
    use burn::prelude::*;
    let size: String = get(m, "size", "n".to_string());
    let s = get(m, "imgsz", 640usize);
    let b = get(m, "batch", 16usize);
    let base = train::device();
    let dev = base.clone().autodiff();
    let spec = model::NetSpec::new(&size, 2).with_head(get(m, "reg_max", 16usize), get(m, "obb", 0u8) == 1);
    let net = model::Net::new(&spec, &dev);
    println!("device {base:?}, size {size}, params {}", net.num_params());
    let mut optim = burn::optim::AdamWConfig::new().init();
    let mut net = net;
    for i in 0..12 {
        let t = std::time::Instant::now();
        let x = Tensor::<4>::random([b, 3, s, s], burn::tensor::Distribution::Uniform(0.0, 1.0), &dev);
        let o = net.forward(x);
        let loss = o.dist.mean() + o.logits.mean() + o.angle.map(|a| a.mean()).unwrap_or_else(|| Tensor::zeros([1], &dev));
        let g = burn::optim::GradientsParams::from_grads(loss.backward(), &net);
        net = optim.step(1e-3, net, g);
        let v: f32 = net.heads[0].co.weight.val().sum().into_scalar();
        println!("step {i}: {:.0} ms ({v:.3})", t.elapsed().as_secs_f64() * 1000.0);
    }
    let v = net.valid();
    for i in 0..5 {
        let t = std::time::Instant::now();
        let x = Tensor::<4>::random([1, 3, s, s], burn::tensor::Distribution::Uniform(0.0, 1.0), &base);
        let o = v.forward(x);
        let _ = o.dist.into_data();
        println!("infer {i}: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(())
}

fn export_onnx(model: &std::path::Path, out: &std::path::Path) -> Result<PathBuf, String> {
    let dev = burn::prelude::Device::ndarray();
    let (h, net) = weights::load(model, &dev).map_err(|e| e.to_string())?;
    onnx::export(&net, &h.spec, h.imgsz, &h.names, out).map_err(|e| e.to_string())?;
    Ok(out.to_path_buf())
}

fn cmd_export(m: &HashMap<String, String>) -> Result<(), String> {
    let model = PathBuf::from(m.get("model").ok_or("--model is needed")?);
    let out = m.get("out").map(PathBuf::from).unwrap_or_else(|| model.with_extension("onnx"));
    let p = export_onnx(&model, &out)?;
    train::say(serde_json::json!({"t": "export", "path": p}));
    Ok(())
}

/// Write a few augmented training pictures with their boxes drawn, to look at.
fn cmd_augshow(m: &HashMap<String, String>) -> Result<(), String> {
    let s = get(m, "imgsz", 640usize);
    let ds = data::load(&PathBuf::from(m.get("data").ok_or("--data is needed")?), s)?;
    let out = PathBuf::from(m.get("out").ok_or("--out is needed")?);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let mut a = data::Aug::default();
    a.erase = get(m, "erase", 0.5f32);
    a.rot_p = get(m, "rot_p", 0.5f32);
    a.flipud = get(m, "flipud", 0.5f32);
    a.fliplr = get(m, "fliplr", 0.5f32);
    a.mosaic = get(m, "mosaic", 1.0f32);
    let n = get(m, "n", 8usize);
    let mut buf = vec![0f32; 3 * s * s];
    for i in 0..n {
        let idx = (i * 7919) % ds.train.len();
        let boxes = data::example(&ds.train, idx, i as u64 + 1, &a, i % 2 == 0, s, &mut buf);
        let mut img = image::RgbImage::new(s as u32, s as u32);
        for (j, p) in img.pixels_mut().enumerate() {
            *p = image::Rgb([(buf[j] * 255.0) as u8, (buf[s * s + j] * 255.0) as u8, (buf[2 * s * s + j] * 255.0) as u8]);
        }
        for b in &boxes {
            let c = if b[0] as usize == 0 { image::Rgb([0, 255, 0]) } else { image::Rgb([255, 0, 255]) };
            // the turned box's four sides
            let p = geom::corners(&b[1..6]);
            for k in 0..4 {
                let (a, e) = (p[k], p[(k + 1) % 4]);
                let steps = ((e.0 - a.0).abs().max((e.1 - a.1).abs()) as usize).max(1);
                for i in 0..=steps {
                    let f = i as f32 / steps as f32;
                    let (x, y) = (a.0 + f * (e.0 - a.0), a.1 + f * (e.1 - a.1));
                    if x >= 0.0 && y >= 0.0 && (x as usize) < s && (y as usize) < s {
                        img.put_pixel(x as u32, y as u32, c);
                    }
                }
            }
        }
        img.save(out.join(format!("aug_{i}.png"))).map_err(|e| e.to_string())?;
    }
    Ok(())
}
