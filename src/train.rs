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
use burn::tensor::activation::{sigmoid, softplus};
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
        let (dist, logits) = net.forward(xt);
        let dist = dist.into_data().to_vec::<f32>().unwrap();
        let logits = logits.into_data().to_vec::<f32>().unwrap();
        for i in 0..chunk.len() {
            out.push(eval::decode(&dist[i * n * 4..(i + 1) * n * 4], &logits[i * n * nc..(i + 1) * n * nc], &anchors, nc, conf, 0.6, 300));
        }
    }
    out
}

pub fn validate(net: &Net, ds: &Dataset, dev: &Device, bs: usize) -> Metrics {
    let nc = ds.names.len();
    let imgs: Vec<&[u8]> = ds.val.iter().map(|s| s.img.as_slice()).collect();
    let preds = predict_set(net, &imgs, ds.size, dev, nc, 0.001, bs);
    let gts: Vec<Vec<[f32; 5]>> = ds.val.iter().map(|s| s.boxes.clone()).collect();
    eval::evaluate(&preds, &gts, nc, 0.35)
}

fn giou(p: Tensor<3>, t: Tensor<3>) -> Tensor<3> {
    let c = |x: &Tensor<3>, i: usize| x.clone().narrow(2, i, 1);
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
    let spec = NetSpec::new(&cfg.size, nc);
    let mut net = Net::new(&spec, &dev);
    let mut start_epoch = 0;
    if let Some(p) = &cfg.start {
        let (h, n) = weights::load(p, &dev).map_err(|e| e.to_string())?;
        if h.spec != spec {
            return Err("the starting model is a different network".into());
        }
        net = n.train();
        start_epoch = 0;
    }
    let anchors = model::anchors(s);
    let n = anchors.len();
    let a4: Vec<f32> = anchors.iter().flat_map(|a| [a[0], a[1], a[0], a[1]]).collect();
    let a4 = Tensor::<3>::from_data(TensorData::new(a4, [1, n, 4]), &dev);
    let sign = Tensor::<3>::from_data(TensorData::new(vec![-1f32, -1.0, 1.0, 1.0], [1, 1, 4]), &dev);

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
    let (mut sum_box, mut sum_cls, mut cnt) = (0f64, 0f64, 0usize);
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
            let (dist, logits) = net.forward(x);
            let pbox = a4.clone() + dist.clone() * sign.clone();
            let p_cpu = pbox.clone().detach().into_data().to_vec::<f32>().unwrap();
            let s_cpu = sigmoid(logits.clone().detach()).into_data().to_vec::<f32>().unwrap();
            let t = assign(&s_cpu, &p_cpu, &anchors, &b.boxes, nc);
            let norm = t.weight.iter().map(|&w| w as f64).sum::<f64>().max(1.0);
            let tcls = Tensor::<3>::from_data(TensorData::new(t.cls, [bn, n, nc]), &dev);
            let tbox = Tensor::<3>::from_data(TensorData::new(t.boxes, [bn, n, 4]), &dev);
            let tw = Tensor::<3>::from_data(TensorData::new(t.weight, [bn, n, 1]), &dev);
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
            let box_loss = ((giou(pbox, tbox).neg() + 1.0) * tw).sum().div_scalar(norm);
            let loss = box_loss.clone().mul_scalar(cfg.box_w) + cls_loss.clone().mul_scalar(cfg.cls_w);
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &net);
            net = optim.step(lr, net, grads);
            ema.update(&net);
            step += 1;
            if bi % 10 == 0 || bi + 1 == steps_per {
                sum_box += box_loss.into_scalar::<f32>() as f64;
                sum_cls += cls_loss.into_scalar::<f32>() as f64;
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
        note(&cfg.out, json!({"t": "epoch", "epoch": e + 1, "epochs": cfg.epochs, "metrics": m, "loss": {"box": sum_box / cnt.max(1) as f64, "cls": sum_cls / cnt.max(1) as f64},
                   "seconds": (secs * 10.0).round() / 10.0}));
        (sum_box, sum_cls, cnt) = (0.0, 0.0, 0);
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
