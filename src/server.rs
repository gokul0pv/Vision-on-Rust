//! The desktop window: a local HTTP server for the web page in ui/index.html,
//! shown in a WebView2 window (or the browser with --browser).
//!
//! Training and Vision Station checks run as child processes whose JSON
//! lines become events the page polls; pictures are tested in this process.

use crate::{data, eval, train, weights};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

const PAGE: &str = include_str!("../ui/index.html");
const BRIDGE: &str = include_str!("../tools/vs_bridge.py");

#[derive(Default)]
struct App {
    events: Vec<Value>,
    child: Option<Child>,
    job: String, // "train" | "prepare" | "vscheck" | ""
    settings: Value,
}

/// The model the Check view looks with: its own lock, so a slow first look
/// (the graphics card tunes its kernels) does not hold up progress polling.
type Predictor = Option<(PathBuf, std::time::SystemTime, weights::Header, crate::model::Net)>;
static PREDICTOR: Mutex<Predictor> = Mutex::new(None);

type Shared = Arc<Mutex<App>>;

fn settings_path() -> PathBuf {
    let base = std::env::var("APPDATA").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("."));
    base.join("VisionForge").join("settings.json")
}

fn default_settings() -> Value {
    let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    json!({
        "data": "",
        "runs": format!("{home}\\VisionForge\\runs"),
        "vs_root": format!("{home}\\Desktop\\vision-station-desktop"),
        "python": "python",
        "size": "n", "imgsz": 640, "epochs": 40, "batch": 16, "erase": 0.1, "mosaic": 0.5,
        "run": "",
    })
}

fn load_settings() -> Value {
    let mut s = default_settings();
    if let Ok(t) = std::fs::read_to_string(settings_path()) {
        if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&t) {
            for (k, v) in m {
                s[k] = v;
            }
        }
    }
    s
}

fn save_settings(s: &Value) {
    let p = settings_path();
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    let _ = std::fs::write(p, serde_json::to_string_pretty(s).unwrap());
}

fn push(app: &Shared, v: Value) {
    let mut a = app.lock().unwrap();
    // a batch tick only replaces the previous one: the list stays short
    if v["t"] == "batch" {
        if let Some(last) = a.events.last() {
            if last["t"] == "batch" {
                a.events.pop();
            }
        }
    }
    a.events.push(v);
}

#[cfg(windows)]
fn quiet(c: &mut Command) -> &mut Command {
    use std::os::windows::process::CommandExt;
    c.creation_flags(0x0800_0000) // no console window
}
#[cfg(not(windows))]
fn quiet(c: &mut Command) -> &mut Command {
    c
}

/// Start a child whose stdout JSON lines (or plain lines, as "log") become events.
fn spawn(app: &Shared, job: &str, mut cmd: Command) -> Result<(), String> {
    {
        let mut a = app.lock().unwrap();
        if let Some(c) = a.child.as_mut() {
            if c.try_wait().map(|s| s.is_none()).unwrap_or(false) {
                return Err(format!("{} is still running", a.job));
            }
        }
        a.events.clear();
        a.job = job.into();
    }
    let mut child = quiet(cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null()))
        .spawn()
        .map_err(|e| format!("could not start: {e}"))?;
    let out = child.stdout.take().unwrap();
    let err = child.stderr.take().unwrap();
    app.lock().unwrap().child = Some(child);
    push(app, json!({"t": "begin", "job": job}));
    let a2 = app.clone();
    let tail = Arc::new(Mutex::new(Vec::<String>::new()));
    let t2 = tail.clone();
    std::thread::spawn(move || {
        for l in BufReader::new(err).lines().map_while(Result::ok) {
            let mut t = t2.lock().unwrap();
            t.push(l);
            if t.len() > 30 {
                t.remove(0);
            }
        }
    });
    let job = job.to_string();
    std::thread::spawn(move || {
        let mut errored = false;
        for l in BufReader::new(out).lines().map_while(Result::ok) {
            let v = serde_json::from_str::<Value>(&l).unwrap_or_else(|_| json!({"t": "log", "text": l}));
            errored |= v["t"] == "error";
            push(&a2, v);
        }
        let code = {
            let mut a = a2.lock().unwrap();
            a.child.as_mut().and_then(|c| c.wait().ok()).and_then(|s| s.code())
        };
        if code != Some(0) && !errored {
            let t = tail.lock().unwrap().join("\n");
            push(&a2, json!({"t": "error", "message": if t.is_empty() { format!("stopped (code {code:?})") } else { t }}));
        }
        push(&a2, json!({"t": "end", "job": job, "code": code}));
        a2.lock().unwrap().job.clear();
    });
    Ok(())
}

// ------------------------------------------------------------------ helpers

fn is_image(p: &Path) -> bool {
    matches!(p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(), Some("png" | "jpg" | "jpeg" | "bmp"))
}

fn count_images(d: &Path) -> usize {
    std::fs::read_dir(d).map(|r| r.flatten().filter(|e| is_image(&e.path())).count()).unwrap_or(0)
}

fn dataset_info(path: &str) -> Value {
    let p = PathBuf::from(path);
    match data::locate(&p) {
        Ok((names, tr, va)) => {
            let labels = |d: &Path| -> (usize, Vec<usize>) {
                let s = d.to_string_lossy().replace('\\', "/");
                let ld = match s.rfind("/images") {
                    Some(i) => PathBuf::from(format!("{}/labels{}", &s[..i], &s[i + 7..])),
                    None => d.to_path_buf(),
                };
                let mut n = 0;
                let mut per = vec![0usize; names.len()];
                for f in std::fs::read_dir(ld).into_iter().flatten().flatten() {
                    if let Ok(t) = std::fs::read_to_string(f.path()) {
                        for l in t.lines() {
                            if let Some(c) = l.split_whitespace().next().and_then(|c| c.parse::<usize>().ok()) {
                                if c < per.len() {
                                    per[c] += 1;
                                    n += 1;
                                }
                            }
                        }
                    }
                }
                (n, per)
            };
            let (tn, tper) = labels(&tr);
            // the smallest objects, in picture pixels: they decide the network input
            let mut sides: Vec<f32> = Vec::new();
            let first = std::fs::read_dir(&tr).into_iter().flatten().flatten().map(|e| e.path()).find(|p| is_image(p));
            if let Some((w, h)) = first.and_then(|p| image::image_dimensions(p).ok()) {
                let s = tr.to_string_lossy().replace('\\', "/");
                let ld = match s.rfind("/images") {
                    Some(i) => PathBuf::from(format!("{}/labels{}", &s[..i], &s[i + 7..])),
                    None => tr.clone(),
                };
                for f in std::fs::read_dir(ld).into_iter().flatten().flatten().take(400) {
                    for l in std::fs::read_to_string(f.path()).unwrap_or_default().lines() {
                        let v: Vec<f32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                        if v.len() == 5 {
                            sides.push((v[3] * w as f32).min(v[4] * h as f32));
                        }
                    }
                }
                sides.sort_by(|a, b| a.partial_cmp(b).unwrap());
            }
            let pct = |q: f32| sides.get(((sides.len() as f32 - 1.0) * q) as usize).cloned().unwrap_or(0.0);
            let size = first_size(&tr);
            // smallest common network input keeping the smallest parts >= 8 px:
            // job B (parts 8-12 px at 640) learned 31/31 at 640. Bigger inputs
            // learn more slowly per pass (960: mAP 0.52 vs 0.69 at pass 6; 2.25x
            // the background points weigh on the class loss), so no bigger than needed.
            let small = pct(0.02);
            // nothing below 640 suggested: untested on real jobs
            let suggest = [640usize, 800, 960, 1280].into_iter()
                .find(|&n| size == 0 || small * n as f32 / size as f32 >= 8.0).unwrap_or(1280);
            let (vn, _) = labels(&va);
            let vs_job = p.join("..").join("state.pkl").exists() || p.parent().map(|q| q.join("state.pkl").exists()).unwrap_or(false);
            json!({"ok": true, "names": names, "train": count_images(&tr), "val": count_images(&va),
                   "train_boxes": tn, "val_boxes": vn, "per_class": tper, "train_dir": tr, "val_dir": va, "from_vs": vs_job,
                   "picture_size": size, "smallest": small, "median_side": pct(0.5), "suggest_imgsz": suggest})
        }
        Err(e) => json!({"ok": false, "error": e}),
    }
}

fn first_size(d: &Path) -> usize {
    std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).find(|p| is_image(p))
        .and_then(|p| image::image_dimensions(p).ok()).map(|(w, h)| w.max(h) as usize).unwrap_or(0)
}

fn read_header(p: &Path) -> Option<weights::Header> {
    let mut f = std::fs::File::open(p).ok()?;
    let mut b = [0u8; 8];
    f.read_exact(&mut b).ok()?;
    if &b[..4] != b"VFM1" {
        return None;
    }
    let n = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    let mut h = vec![0u8; n];
    f.read_exact(&mut h).ok()?;
    serde_json::from_slice(&h).ok()
}

fn runs(root: &str) -> Value {
    let mut out = Vec::new();
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let p = e.path();
        let best = p.join("best.vfm");
        if let Some(h) = read_header(&best) {
            let t = std::fs::metadata(&best).and_then(|m| m.modified()).ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
            let log: Vec<Value> = std::fs::read_to_string(p.join("train_log.jsonl")).unwrap_or_default()
                .lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
            let vs = std::fs::read_to_string(p.join("vs_check.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
            out.push(json!({"name": e.file_name().to_string_lossy(), "dir": p, "header": h, "time": t,
                            "onnx": p.join("best.onnx").exists(), "log": log, "vs": vs}));
        }
    }
    out.sort_by(|a, b| b["time"].as_u64().cmp(&a["time"].as_u64()));
    Value::Array(out)
}

fn bridge_path() -> PathBuf {
    let p = std::env::temp_dir().join("vision_forge_vs_bridge.py");
    let _ = std::fs::write(&p, BRIDGE);
    p
}

fn s(v: &Value, k: &str) -> String {
    match &v[k] {
        Value::String(x) => x.clone(),
        Value::Null => String::new(),
        x => x.to_string(),
    }
}

// ------------------------------------------------------------------ api

fn api(app: &Shared, method: &str, path: &str, query: &str, body: &Value) -> Result<Value, String> {
    let q = |k: &str| -> String {
        query.split('&').filter_map(|kv| kv.split_once('=')).find(|(a, _)| *a == k).map(|(_, v)| decode(v)).unwrap_or_default()
    };
    match (method, path) {
        ("GET", "/api/state") => {
            let a = app.lock().unwrap();
            Ok(json!({"settings": a.settings, "job": a.job, "events": a.events.len(),
                      "device": format!("{:?}", train::device()), "version": env!("CARGO_PKG_VERSION")}))
        }
        ("GET", "/api/events") => {
            let since: usize = q("since").parse().unwrap_or(0);
            let a = app.lock().unwrap();
            let ev: Vec<Value> = a.events.iter().skip(since).cloned().collect();
            Ok(json!({"events": ev, "next": a.events.len(), "job": a.job}))
        }
        ("POST", "/api/settings") => {
            let mut a = app.lock().unwrap();
            if let Value::Object(m) = body {
                for (k, v) in m {
                    a.settings[k] = v.clone();
                }
            }
            save_settings(&a.settings);
            Ok(a.settings.clone())
        }
        ("GET", "/api/dataset") => Ok(dataset_info(&q("path"))),
        ("GET", "/api/runs") => {
            let root = s(&app.lock().unwrap().settings, "runs");
            Ok(runs(&root))
        }
        ("GET", "/api/pictures") => {
            let info = dataset_info(&q("path"));
            let dir = PathBuf::from(s(&info, if q("split") == "train" { "train_dir" } else { "val_dir" }));
            let mut v: Vec<String> = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path())
                .filter(|p| is_image(p)).map(|p| p.to_string_lossy().into_owned()).collect();
            v.sort();
            Ok(json!(v))
        }
        ("POST", "/api/browse") => {
            let mut d = rfd::FileDialog::new();
            if body["filter"] == "image" {
                d = d.add_filter("Pictures", &["png", "jpg", "jpeg", "bmp"]);
            }
            let r = if body["kind"] == "file" { d.pick_file() } else { d.pick_folder() };
            Ok(json!({"path": r.map(|p| p.to_string_lossy().into_owned())}))
        }
        ("POST", "/api/train") => {
            let st = app.lock().unwrap().settings.clone();
            let data = s(body, "data");
            if !dataset_info(&data)["ok"].as_bool().unwrap_or(false) {
                return Err("choose a pictures folder first".into());
            }
            let name = {
                let base = s(body, "name");
                let base = if base.is_empty() { PathBuf::from(&data).file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or("run".into()) } else { base };
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
                format!("{base}_{}_{}", s(body, "size"), stamp % 100000)
            };
            let out = PathBuf::from(s(&st, "runs")).join(&name);
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.arg("train").arg("--data").arg(&data).arg("--out").arg(&out);
            for k in ["size", "imgsz", "epochs", "batch", "erase", "mosaic"] {
                if !body[k].is_null() {
                    cmd.arg(format!("--{k}")).arg(s(body, k));
                }
            }
            if !s(body, "start").is_empty() {
                cmd.arg("--start").arg(s(body, "start"));
            }
            {
                let mut a = app.lock().unwrap();
                a.settings["run"] = json!(out);
                a.settings["data"] = json!(data);
                save_settings(&a.settings);
            }
            spawn(app, "train", cmd)?;
            Ok(json!({"out": out}))
        }
        ("POST", "/api/stop") => {
            let mut a = app.lock().unwrap();
            if let Some(c) = a.child.as_mut() {
                let _ = c.kill();
            }
            Ok(json!({"stopped": true}))
        }
        ("POST", "/api/predict") => {
            let model = PathBuf::from(s(body, "model"));
            let image = s(body, "image");
            let conf = body["conf"].as_f64().unwrap_or(0.25) as f32;
            let t = std::time::Instant::now();
            let mtime = std::fs::metadata(&model).and_then(|m| m.modified()).map_err(|e| e.to_string())?;
            let mut pr = PREDICTOR.lock().unwrap();
            let fresh = matches!(&*pr, Some((p, m, _, _)) if *p == model && *m == mtime);
            if !fresh {
                let (h, net) = weights::load(&model, &train::device()).map_err(|e| e.to_string())?;
                *pr = Some((model.clone(), mtime, h, net));
            }
            let (_, _, h, net) = pr.as_ref().unwrap();
            let img = image::open(&image).map_err(|e| e.to_string())?.to_rgb8();
            let (w, hh) = img.dimensions();
            let (buf, r) = data::letterbox(&img, h.imgsz);
            let dets: Vec<eval::Det> = train::predict_set(net, &[buf.as_slice()], h.imgsz, &train::device(), h.names.len(), conf, 1).remove(0);
            let found: Vec<Value> = dets.iter().map(|d| json!({"cls": h.names[d.cls], "c": d.cls, "score": d.score,
                "box": [d.x1 / r, d.y1 / r, d.x2 / r, d.y2 / r]})).collect();
            // labels, when the picture has them
            let lp = {
                let s = image.replace('\\', "/");
                match s.rfind("/images/") {
                    Some(i) => Some(PathBuf::from(format!("{}/labels/{}", &s[..i], &s[i + 8..])).with_extension("txt")),
                    None => None,
                }
            };
            let labels: Vec<Value> = lp.and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default().lines().filter_map(|l| {
                let v: Vec<f32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                (v.len() >= 5).then(|| json!({"c": v[0] as usize, "box": [(v[1] - v[3] / 2.0) * w as f32, (v[2] - v[4] / 2.0) * hh as f32,
                                                                       (v[1] + v[3] / 2.0) * w as f32, (v[2] + v[4] / 2.0) * hh as f32]}))
            }).collect();
            Ok(json!({"found": found, "labels": labels, "w": w, "h": hh, "names": h.names, "ms": t.elapsed().as_millis()}))
        }
        ("POST", "/api/export") => {
            let model = PathBuf::from(s(body, "model"));
            let out = model.with_extension("onnx");
            let dev = burn::prelude::Device::ndarray();
            let (h, net) = weights::load(&model, &dev).map_err(|e| e.to_string())?;
            crate::onnx::export(&net, &h.spec, h.imgsz, &h.names, &out).map_err(|e| e.to_string())?;
            let meta = json!({"classes": h.names, "imgsz": h.imgsz, "producer": "vision-on-rust", "metrics": h.metrics});
            let _ = std::fs::write(out.with_extension("json"), serde_json::to_string_pretty(&meta).unwrap());
            Ok(json!({"onnx": out, "bytes": std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0)}))
        }
        ("POST", "/api/prepare") => {
            // a Vision Station job side -> its teaching pictures, as a teaching run makes them
            let st = app.lock().unwrap().settings.clone();
            let side = s(body, "side");
            if !Path::new(&side).join("project.json").exists() {
                return Err("that folder is not a Vision Station job side (no project.json)".into());
            }
            let name = Path::new(&side).ancestors().nth(2).and_then(|p| p.file_name()).map(|x| x.to_string_lossy().into_owned()).unwrap_or("job".into());
            let out = PathBuf::from(s(&st, "runs")).parent().unwrap().join("pictures").join(&name);
            let mut cmd = Command::new(s(&st, "python"));
            cmd.arg("-u").arg(bridge_path()).arg("prepare").arg(&side).arg(&out).env("VS_ROOT", s(&st, "vs_root"));
            spawn(app, "prepare", cmd)?;
            Ok(json!({"out": out.join("data")}))
        }
        ("POST", "/api/vscheck") => {
            let st = app.lock().unwrap().settings.clone();
            let run = PathBuf::from(s(body, "run"));
            let data = PathBuf::from(s(body, "data"));
            let state = data.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            if !state.join("state.pkl").exists() {
                return Err("the Vision Station check needs pictures made from a Vision Station job".into());
            }
            let h = read_header(&run.join("best.vfm")).ok_or("no trained model in that run")?;
            if !run.join("best.onnx").exists() {
                let (hh, net) = weights::load(&run.join("best.vfm"), &burn::prelude::Device::ndarray()).map_err(|e| e.to_string())?;
                crate::onnx::export(&net, &hh.spec, hh.imgsz, &hh.names, &run.join("best.onnx")).map_err(|e| e.to_string())?;
            }
            let mut cmd = Command::new(s(&st, "python"));
            cmd.arg("-u").arg(bridge_path()).arg("compare").arg(&state).arg(run.join("best.onnx")).arg(h.imgsz.to_string())
                .arg(run.join("vs_check.json")).env("VS_ROOT", s(&st, "vs_root"));
            spawn(app, "vscheck", cmd)?;
            Ok(json!({"started": true}))
        }
        _ => Err(format!("no such call {method} {path}")),
    }
}

fn decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    out.push(v);
                    i += 2;
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn handle(app: &Shared, mut req: tiny_http::Request) {
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    let method = req.method().as_str().to_string();
    let header = |ct: &str| tiny_http::Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap();
    if path == "/" || path == "/index.html" {
        let page = std::env::var("VFORGE_UI_DIR").ok().and_then(|d| std::fs::read_to_string(Path::new(&d).join("index.html")).ok()).unwrap_or_else(|| PAGE.to_string());
        let _ = req.respond(tiny_http::Response::from_string(page).with_header(header("text/html; charset=utf-8")));
        return;
    }
    if path == "/api/file" {
        let p = PathBuf::from(decode(query.strip_prefix("path=").unwrap_or("")));
        let ok = is_image(&p) || p.extension().map(|e| e == "json").unwrap_or(false);
        match (ok, std::fs::read(&p)) {
            (true, Ok(b)) => {
                let ct = match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
                    "png" => "image/png",
                    "json" => "application/json",
                    _ => "image/jpeg",
                };
                let _ = req.respond(tiny_http::Response::from_data(b).with_header(header(ct)));
            }
            _ => {
                let _ = req.respond(tiny_http::Response::from_string("not found").with_status_code(404));
            }
        }
        return;
    }
    let mut body = String::new();
    let _ = req.as_reader().read_to_string(&mut body);
    let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
    let (code, out) = match api(app, &method, path, query, &v) {
        Ok(v) => (200, v),
        Err(e) => (400, json!({"error": e})),
    };
    let _ = req.respond(tiny_http::Response::from_string(out.to_string()).with_status_code(code).with_header(header("application/json")));
}

pub fn run(browser: bool) -> Result<(), String> {
    let server = tiny_http::Server::http("127.0.0.1:0").map_err(|e| e.to_string())?;
    let port = server.server_addr().to_ip().map(|a| a.port()).unwrap_or(0);
    let url = format!("http://127.0.0.1:{port}/");
    let app: Shared = Arc::new(Mutex::new(App { settings: load_settings(), ..Default::default() }));
    let server = Arc::new(server);
    for _ in 0..4 {
        let (sv, ap) = (server.clone(), app.clone());
        std::thread::spawn(move || {
            for req in sv.incoming_requests() {
                handle(&ap, req);
            }
        });
    }
    println!("{url}");
    if browser {
        if std::env::var("VFORGE_NO_OPEN").is_err() {
            let _ = Command::new("cmd").args(["/C", "start", "", &url]).spawn();
        }
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    }
    window(&url, app)
}

fn window(url: &str, app: Shared) -> Result<(), String> {
    use tao::event::{Event, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoopBuilder};
    use tao::window::WindowBuilder;
    let el = EventLoopBuilder::new().build();
    let win = WindowBuilder::new()
        .with_title("Vision on Rust")
        .with_inner_size(tao::dpi::LogicalSize::new(1480.0, 920.0))
        .with_min_inner_size(tao::dpi::LogicalSize::new(980.0, 640.0))
        .build(&el)
        .map_err(|e| e.to_string())?;
    let data_dir = std::env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir()).join("VisionForge").join("webview");
    let mut ctx = wry::WebContext::new(Some(data_dir));
    let _wv = wry::WebViewBuilder::with_web_context(&mut ctx)
        .with_url(url)
        .with_background_color((13, 16, 21, 255))
        .build(&win)
        .map_err(|e| e.to_string())?;
    el.run(move |ev, _, cf| {
        *cf = ControlFlow::Wait;
        if let Event::WindowEvent { event: WindowEvent::CloseRequested, .. } = ev {
            // closing the window stops what it started
            if let Some(c) = app.lock().unwrap().child.as_mut() {
                let _ = c.kill();
            }
            *cf = ControlFlow::Exit;
        }
    });
}
