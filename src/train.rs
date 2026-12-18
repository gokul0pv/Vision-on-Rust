//! The training loop. Progress goes out as JSON lines (the same messages as
//! Vision Station's training worker: start, batch, epoch, export, done, error).

use crate::assign::assign;
use crate::data::{self, Aug, Batch, Dataset, Rng};
use crate::eval::{self, Det, Metrics};
use crate::model::{self, Net, NetSpec};
use crate::weights::{self, Ema, Header};
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, sigmoid, softplus};
use burn::tensor::Int;
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct TrainCfg {
    pub data: PathBuf,
    pub out: PathBuf,
    pub size: String,
    pub imgsz: usize,
    pub epochs: usize,
    pub batch: usize,
    pub lr: f64,
    pub patience: usize,
    pub seed: u64,
    pub close_mosaic: usize,
    pub aug: Aug,
    pub box_w: f64,
    pub cls_w: f64,
    pub dfl_w: f64,
    pub ang_w: f64,
    /// steps of the distance spread (0 = one number per side)
    pub reg_max: usize,
    /// rotated boxes
    pub obb: bool,
    pub start: Option<PathBuf>,
    pub max_minutes: f64,
}

pub fn say(v: serde_json::Value) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{v}");
    let _ = o.flush();
}

/// Say it, and keep it in the run's log (the window reads past runs from it).
fn note(out: &std::path::Path, v: serde_json::Value) {
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(out.join("train_log.jsonl")) {
        let _ = writeln!(f, "{v}");
    }
    say(v);
}

pub fn device() -> Device {
    match std::env::var("VFORGE_DEVICE").unwrap_or_default().to_lowercase().as_str() {
        "cpu" | "ndarray" => Device::ndarray(),
        "wgpu" => Device::wgpu(Default::default()),
        "cuda" => Device::cuda(0),
        _ => Device::vulkan(Default::default()),
    }
}

/// Run the network on pictures (no augmentation), batch by batch.
pub fn predict_set(net: &Net, imgs: &[&[u8]], s: usize, dev: &Device, nc: usize, conf: f32, bs: usize) -> Vec<Vec<Det>> {
    let anchors = model::anchors(s);
    let n = anchors.len();
    let mut out = Vec::with_capacity(imgs.len());
    for chunk in imgs.chunks(bs) {
        let per = 3 * s * s;
        let mut x = vec![0f32; chunk.len() * per];
        for (i, im) in chunk.iter().enumerate() {
            data::plain(im, s, &mut x[i * per..(i + 1) * per]);
        }
        let xt = Tensor::<4>::from_data(TensorData::new(x, [chunk.len(), 3, s, s]), dev);
        let o = net.forward(xt);
        let dist = o.dist.into_data().to_vec::<f32>().unwrap();
        let logits = o.logits.into_data().to_vec::<f32>().unwrap();
        let ang = o.angle.map(|a| a.into_data().to_vec::<f32>().unwrap());
        for i in 0..chunk.len() {
            let a = ang.as_ref().map(|v| &v[i * n..(i + 1) * n]);
            out.push(eval::decode(&dist[i * n * 4..(i + 1) * n * 4], &logits[i * n * nc..(i + 1) * n * nc], a, &anchors, nc, conf, 0.6, 300));
        }
    }
    out
}

pub fn validate(net: &Net, ds: &Dataset, dev: &Device, bs: usize) -> Metrics {
    let nc = ds.names.len();
    let imgs: Vec<&[u8]> = ds.val.iter().map(|s| s.img.as_slice()).collect();
    let preds = predict_set(net, &imgs, ds.size, dev, nc, 0.001, bs);
    let gts: Vec<Vec<data::Obj>> = ds.val.iter().map(|s| s.boxes.clone()).collect();
    eval::evaluate(&preds, &gts, nc, 0.35, net.heads[0].ang.is_some())
}

/// [.., 1] column `i` of a [F, k] tensor.
fn col(x: &Tensor<2>, i: usize) -> Tensor<2> {
    x.clone().narrow(1, i, 1)
}

/// Boxes cx, cy, w, h, angle [F, 5] from distances [F, 4] (along the box's
/// sides), grid points [F, 2] and angles [F, 1].
fn to_rbox(dist: Tensor<2>, pts: Tensor<2>, ang: Tensor<2>) -> Tensor<2> {
    let (l, t, r, b) = (col(&dist, 0), col(&dist, 1), col(&dist, 2), col(&dist, 3));
    let xf = (r.clone() - l.clone()).mul_scalar(0.5);
    let yf = (b.clone() - t.clone()).mul_scalar(0.5);
    let (c, s) = (ang.clone().cos(), ang.clone().sin());
    let cx = col(&pts, 0) + xf.clone() * c.clone() - yf.clone() * s.clone();
    let cy = col(&pts, 1) + xf * s + yf * c;
    Tensor::cat(vec![cx, cy, l + r, t + b, ang], 1)
}

/// ProbIoU of rotated boxes [F, 5] -> [F, 1] (see geom::probiou).
fn probiou_t(p: Tensor<2>, q: Tensor<2>) -> Tensor<2> {
    const EPS: f64 = 1e-7;
    let cov = |x: &Tensor<2>| {
        let w2 = col(x, 2).powi_scalar(2).div_scalar(12.0);
        let h2 = col(x, 3).powi_scalar(2).div_scalar(12.0);
        let (c, s) = (col(x, 4).cos(), col(x, 4).sin());
        let (c2, s2) = (c.clone().powi_scalar(2), s.clone().powi_scalar(2));
        (w2.clone() * c2.clone() + h2.clone() * s2.clone(), w2.clone() * s2 + h2.clone() * c2, (w2 - h2) * c * s)
    };
    let (a1, b1, c1) = cov(&p);
    let (a2, b2, c2) = cov(&q);
    let (a, b, c) = (a1.clone() + a2.clone(), b1.clone() + b2.clone(), c1.clone() + c2.clone());
    let det = a.clone() * b.clone() - c.clone().powi_scalar(2);
    let dx = col(&p, 0) - col(&q, 0);
    let dy = col(&p, 1) - col(&q, 1);
    let t1 = (a * dy.clone().powi_scalar(2) + b * dx.clone().powi_scalar(2)) / (det.clone() + EPS) * 0.25;
    let t2 = (c * dx.neg() * dy) / (det.clone() + EPS) * 0.5;
    let d1 = (a1 * b1 - c1.powi_scalar(2)).clamp_min(0.0);
    let d2 = (a2 * b2 - c2.powi_scalar(2)).clamp_min(0.0);
    let t3 = (det / ((d1 * d2).sqrt().mul_scalar(4.0) + EPS) + EPS).log() * 0.5;
    let bd = (t1 + t2 + t3).clamp(EPS, 100.0);
    let hd = (bd.neg().exp().neg() + (1.0 + EPS)).sqrt();
    hd.neg() + 1.0
}

/// Upright boxes [F, 5] (angle 0) as x1 y1 x2 y2 [F, 4].
fn xyxy(b: Tensor<2>) -> Tensor<2> {
    let (cx, cy) = (col(&b, 0), col(&b, 1));
    let (hw, hh) = (col(&b, 2).mul_scalar(0.5), col(&b, 3).mul_scalar(0.5));
    Tensor::cat(vec![cx.clone() - hw.clone(), cy.clone() - hh.clone(), cx + hw, cy + hh], 1)
}

fn giou(p: Tensor<2>, t: Tensor<2>) -> Tensor<2> {
    let c = |x: &Tensor<2>, i: usize| col(x, i);
    let (px1, py1, px2, py2) = (c(&p, 0), c(&p, 1), c(&p, 2), c(&p, 3));
    let (tx1, ty1, tx2, ty2) = (c(&t, 0), c(&t, 1), c(&t, 2), c(&t, 3));
    let iw = (px2.clone().min_pair(tx2.clone()) - px1.clone().max_pair(tx1.clone())).clamp_min(0.0);
    let ih = (py2.clone().min_pair(ty2.clone()) - py1.clone().max_pair(ty1.clone())).clamp_min(0.0);
    let inter = iw * ih;
    let ap = (px2.clone() - px1.clone()) * (py2.clone() - py1.clone());
    let at = (tx2.clone() - tx1.clone()) * (ty2.clone() - ty1.clone());
    let union = ap + at - inter.clone() + 1e-7;
    let cw = px2.max_pair(tx2) - px1.min_pair(tx1);
    let ch = py2.max_pair(ty2) - py1.min_pair(ty1);
    let carea = cw * ch + 1e-7;
    let iou = inter / union.clone();
    iou - (carea.clone() - union) / carea
}

pub fn train(cfg: &TrainCfg) -> Result<Metrics, String> {
    let t0 = Instant::now();
    std::fs::create_dir_all(&cfg.out).map_err(|e| e.to_string())?;
    let base = device();
    let dev = base.clone().autodiff();
    let s = cfg.imgsz;
    let ds = data::load(&cfg.data, s)?;
    let nc = ds.names.len();
    let mut spec = NetSpec::new(&cfg.size, nc).with_head(cfg.reg_max, cfg.obb);
    let mut start_epoch = 0;
    let mut start = None;
    if let Some(p) = &cfg.start {
        let (h, _) = weights::read(p).map_err(|e| e.to_string())?;
        // a warm start keeps the starting model's head (older models: no spread);
        // a model of other classes (a general parts model) gives everything
        // but its class outputs
        spec = spec.with_head(h.spec.reg_max, h.spec.obb);
        let (_, n, fresh) = weights::load_adapt(p, &spec, &dev).map_err(|e| e.to_string())?;
        if fresh > 0 {
            say(json!({"t": "note", "start": "classes differ: class outputs start fresh", "fresh": fresh}));
        }
        start = Some(n);
    }
    let (rmax, obb) = (spec.reg_max, spec.obb);
    let mut net = Net::new(&spec, &dev);
    if let Some(n) = start {
        net = n.train();
        start_epoch = 0;
    }
    let anchors = model::anchors(s);
    let n = anchors.len();

    let bs = cfg.batch;
    let train_set = Arc::new(ds.train);
    let ds = Dataset { names: ds.names, train: Vec::new(), val: ds.val, size: s };
    let steps_per = train_set.len().div_ceil(bs);
    let total = steps_per * cfg.epochs;
    let warm = (3 * steps_per).max(100).min(total / 3);
    let _ = std::fs::remove_file(cfg.out.join("train_log.jsonl"));
    note(&cfg.out, json!({"t": "start", "epochs": cfg.epochs, "batches": steps_per, "device": format!("{base:?}"),
               "train": train_set.len(), "val": ds.val.len(), "classes": ds.names, "params": net.num_params()}));

    // batches made on the processor ahead of the graphics card
    let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Batch)>(3);
    {
        let set = train_set.clone();
        let (epochs, seed, aug, close) = (cfg.epochs, cfg.seed, cfg.aug.clone(), cfg.close_mosaic);
        std::thread::spawn(move || {
            let mut rng = Rng::new(seed);
            for e in 0..epochs {
                let mut order: Vec<usize> = (0..set.len()).collect();
                rng.shuffle(&mut order);
                let mosaic = e + close < epochs;
                for ids in order.chunks(bs) {
                    let b = data::make_batch(&set, ids, rng.next(), &aug, mosaic, s);
                    if tx.send((e, b)).is_err() {
                        return;
                    }
                }
            }
        });
    }

    let mut optim = AdamWConfig::new()
        .with_weight_decay(0.01)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(10.0)))
        .init();
    let mut ema = Ema::new(&net);
    let mut best = (-1.0f64, Metrics::default(), 0usize);
    let mut step = 0usize;
    let mut last_epoch_t = Instant::now();
    let (mut sum_box, mut sum_cls, mut sum_dfl, mut cnt) = (0f64, 0f64, 0f64, 0usize);
    let header = |m: &Metrics, e: usize| Header {
        spec: spec.clone(),
        imgsz: s,
        names: ds.names.clone(),
        metrics: serde_json::to_value(m).unwrap(),
        epoch: e,
    };
    for e in start_epoch..cfg.epochs {
        for bi in 0..steps_per {
            let (_, b) = rx.recv().map_err(|_| "the picture maker stopped".to_string())?;
            let lr = if step < warm {
                cfg.lr * (step + 1) as f64 / warm as f64
            } else {
                let p = (step - warm) as f64 / (total - warm).max(1) as f64;
                cfg.lr * (0.02 + 0.98 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos()))
            };
            let bn = b.n;
            let x = Tensor::<4>::from_data(TensorData::new(b.x, [bn, 3, s, s]), &dev);
            let out = net.forward(x);
            let logits = out.logits;
            // every point's box now (cx, cy, w, h, angle), for the assignment
            let dist_cpu = out.dist.clone().detach().into_data().to_vec::<f32>().unwrap();
            let ang_cpu = out.angle.clone().map(|a| a.detach().into_data().to_vec::<f32>().unwrap());
            let mut p_cpu = vec![0f32; bn * n * 5];
            for i in 0..bn * n {
                let a = &anchors[i % n];
                let ang = ang_cpu.as_ref().map(|v| v[i]).unwrap_or(0.0);
                p_cpu[i * 5..i * 5 + 5].copy_from_slice(&eval::dist_to_rbox(a[0], a[1], &dist_cpu[i * 4..i * 4 + 4], ang));
            }
            let s_cpu = sigmoid(logits.clone().detach()).into_data().to_vec::<f32>().unwrap();
            let t = assign(&s_cpu, &p_cpu, &anchors, &b.boxes, nc, obb);
            let norm = t.weight.iter().map(|&w| w as f64).sum::<f64>().max(1.0);
            let tcls = Tensor::<3>::from_data(TensorData::new(t.cls.clone(), [bn, n, nc]), &dev);
            let bce = logits.clone().clamp_min(0.0) - logits.clone() * tcls + softplus(logits.abs().neg(), 1.0);
            // partially labelled pictures: only assigned points teach the classes
            let bce = if b.partial.iter().any(|&p| p) {
                let m: Vec<f32> = (0..bn * n)
                    .map(|i| if !b.partial[i / n] || t.assigned[i] { 1.0 } else { 0.0 })
                    .collect();
                bce * Tensor::<3>::from_data(TensorData::new(m, [bn, n, 1]), &dev)
            } else {
                bce
            };
            let cls_loss = bce.sum().div_scalar(norm);
            // the box terms on the assigned points only
            let fg: Vec<usize> = (0..bn * n).filter(|&i| t.assigned[i]).collect();
            let f = fg.len();
            let (box_loss, dfl_loss, loss) = if f == 0 {
                let z = cls_loss.clone().mul_scalar(0.0);
                (z.clone(), z, cls_loss.clone().mul_scalar(cfg.cls_w))
            } else {
                let idx = Tensor::<1, Int>::from_data(TensorData::new(fg.iter().map(|&i| i as i64).collect::<Vec<_>>(), [f]), &dev);
                let mut tb = Vec::with_capacity(f * 5);
                let mut pts = Vec::with_capacity(f * 2);
                let mut wv = Vec::with_capacity(f);
                for &i in &fg {
                    tb.extend_from_slice(&t.boxes[i * 5..i * 5 + 5]);
                    pts.extend_from_slice(&anchors[i % n][..2]);
                    wv.push(t.weight[i]);
                }
                let tbox = Tensor::<2>::from_data(TensorData::new(tb.clone(), [f, 5]), &dev);
                let pts_t = Tensor::<2>::from_data(TensorData::new(pts, [f, 2]), &dev);
                let w = Tensor::<2>::from_data(TensorData::new(wv, [f, 1]), &dev);
                let dist = out.dist.clone().reshape([bn * n, 4]).select(0, idx.clone());
                let ang = match &out.angle {
                    Some(a) => a.clone().reshape([bn * n, 1]).select(0, idx.clone()),
                    None => Tensor::<2>::zeros([f, 1], &dev),
                };
                let pr = to_rbox(dist, pts_t, ang.clone());
                let mut box_loss = if obb {
                    ((probiou_t(pr, tbox.clone()).neg() + 1.0) * w.clone()).sum().div_scalar(norm)
                } else {
                    ((giou(xyxy(pr), xyxy(tbox.clone())).neg() + 1.0) * w.clone()).sum().div_scalar(norm)
                };
                if obb && cfg.ang_w > 0.0 {
                    // the turn itself: ProbIoU cannot see it on a square part
                    let da = (ang - tbox.narrow(1, 4, 1)).mul_scalar(2.0).sin().powi_scalar(2);
                    box_loss = box_loss + (da * w.clone()).sum().div_scalar(norm).mul_scalar(cfg.ang_w / cfg.box_w.max(1e-9));
                }
                let mut loss = box_loss.clone().mul_scalar(cfg.box_w) + cls_loss.clone().mul_scalar(cfg.cls_w);
                let mut dfl_loss = cls_loss.clone().mul_scalar(0.0);
                if let Some(sp) = &out.spread {
                    // distances to the target's sides, along its own turn, in strides
                    let top = rmax as f32 - 1.01;
                    let mut tt = vec![0f32; f * 4 * rmax];
                    for (j, &i) in fg.iter().enumerate() {
                        let a = &anchors[i % n];
                        let g = &tb[j * 5..j * 5 + 5];
                        let (c, s) = (g[4].cos(), g[4].sin());
                        let (dx, dy) = (a[0] - g[0], a[1] - g[1]);
                        let u = dx * c + dy * s;
                        let v = -dx * s + dy * c;
                        let d = [g[2] / 2.0 + u, g[3] / 2.0 + v, g[2] / 2.0 - u, g[3] / 2.0 - v];
                        for (k, dk) in d.iter().enumerate() {
                            let x = (dk / a[2]).clamp(0.0, top);
                            let lo = x.floor() as usize;
                            let o = (j * 4 + k) * rmax;
                            tt[o + lo] = (lo + 1) as f32 - x;
                            tt[o + lo + 1] = x - lo as f32;
                        }
                    }
                    let tt = Tensor::<3>::from_data(TensorData::new(tt, [f, 4, rmax]), &dev);
                    let lp = log_softmax(sp.clone().reshape([bn * n, 4, rmax]).select(0, idx), 2);
                    let ce = (lp * tt).sum_dim(2).neg().mean_dim(1).reshape([f, 1]);
                    dfl_loss = (ce * w).sum().div_scalar(norm);
                    loss = loss + dfl_loss.clone().mul_scalar(cfg.dfl_w);
                }
                (box_loss, dfl_loss, loss)
            };
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &net);
            net = optim.step(lr, net, grads);
            ema.update(&net);
            step += 1;
            if bi % 10 == 0 || bi + 1 == steps_per {
                sum_box += box_loss.into_scalar::<f32>() as f64;
                sum_cls += cls_loss.into_scalar::<f32>() as f64;
                sum_dfl += dfl_loss.into_scalar::<f32>() as f64;
                cnt += 1;
            }
            if (bi + 1) % 5 == 0 || bi + 1 == steps_per {
                say(json!({"t": "batch", "epoch": e + 1, "batch": bi + 1, "batches": steps_per}));
            }
        }
        let m = validate(&ema.net, &ds, &base, bs.max(8));
        let f = m.fitness();
        let secs = last_epoch_t.elapsed().as_secs_f64();
        last_epoch_t = Instant::now();
        note(&cfg.out, json!({"t": "epoch", "epoch": e + 1, "epochs": cfg.epochs, "metrics": m, "loss": {"box": sum_box / cnt.max(1) as f64, "cls": sum_cls / cnt.max(1) as f64, "dfl": sum_dfl / cnt.max(1) as f64},
                   "seconds": (secs * 10.0).round() / 10.0}));
        (sum_box, sum_cls, sum_dfl, cnt) = (0.0, 0.0, 0.0, 0);
        weights::save(&cfg.out.join("last.vfm"), &ema.net, &header(&m, e + 1)).map_err(|e| e.to_string())?;
        if f > best.0 {
            best = (f, m.clone(), e + 1);
            weights::save(&cfg.out.join("best.vfm"), &ema.net, &header(&m, e + 1)).map_err(|e| e.to_string())?;
        }
        if e + 1 - best.2 >= cfg.patience && e + 1 > cfg.epochs / 3 {
            say(json!({"t": "stop", "why": "no better for patience epochs", "epoch": e + 1}));
            break;
        }
        if cfg.max_minutes > 0.0 && t0.elapsed().as_secs_f64() / 60.0 > cfg.max_minutes {
            say(json!({"t": "stop", "why": "time limit", "epoch": e + 1}));
            break;
        }
    }
    Ok(best.1)
}
