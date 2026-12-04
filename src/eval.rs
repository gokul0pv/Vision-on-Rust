//! Turning the network's output into boxes, and measuring them against labels
//! (precision, recall, mAP at IoU 0.5 and averaged over 0.5..0.95).

use crate::assign::iou;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Det {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub cls: usize,
}

/// One picture's detections from distances [N*4], logits [N*nc].
pub fn decode(dist: &[f32], logits: &[f32], anchors: &[[f32; 3]], nc: usize, conf: f32, iou_thr: f32, max_det: usize) -> Vec<Det> {
    let lc = -((1.0 / conf.max(1e-6)) - 1.0).ln(); // logit of conf
    let mut d = Vec::new();
    for (i, a) in anchors.iter().enumerate() {
        let row = &logits[i * nc..(i + 1) * nc];
        let (c, &l) = row.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap();
        if l < lc {
            continue;
        }
        let s = 1.0 / (1.0 + (-l).exp());
        let k = &dist[i * 4..i * 4 + 4];
        d.push(Det { x1: a[0] - k[0], y1: a[1] - k[1], x2: a[0] + k[2], y2: a[1] + k[3], score: s, cls: c });
    }
    nms(d, iou_thr, max_det)
}

pub fn nms(mut d: Vec<Det>, thr: f32, max_det: usize) -> Vec<Det> {
    d.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Det> = Vec::new();
    for x in d {
        if keep.len() >= max_det {
            break;
        }
        let bx = [x.x1, x.y1, x.x2, x.y2];
        if keep.iter().all(|k| k.cls != x.cls || iou(&[k.x1, k.y1, k.x2, k.y2], &bx) <= thr) {
            keep.push(x);
        }
    }
    keep
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Metrics {
    pub precision: f64,
    pub recall: f64,
    pub map50: f64,
    pub map: f64,
}

impl Metrics {
    pub fn fitness(&self) -> f64 {
        0.1 * self.map50 + 0.9 * self.map
    }
}

/// Area under a precision/recall curve, 101-point interpolation.
fn ap(recall: &[f64], precision: &[f64]) -> f64 {
    let mut mpre: Vec<f64> = std::iter::once(1.0).chain(precision.iter().cloned()).chain(std::iter::once(0.0)).collect();
    let mrec: Vec<f64> = std::iter::once(0.0).chain(recall.iter().cloned()).chain(std::iter::once(1.0)).collect();
    for i in (0..mpre.len() - 1).rev() {
        mpre[i] = mpre[i].max(mpre[i + 1]);
    }
    let mut s = 0.0;
    for k in 0..101 {
        let r = k as f64 / 100.0;
        // first point with recall >= r
        let j = mrec.iter().position(|&x| x >= r).unwrap_or(mrec.len() - 1);
        s += mpre[j];
    }
    s / 101.0
}

/// `preds` and `gts` per picture; precision / recall counted at `conf`.
pub fn evaluate(preds: &[Vec<Det>], gts: &[Vec<[f32; 5]>], nc: usize, conf: f32) -> Metrics {
    let thrs: Vec<f32> = (0..10).map(|i| 0.5 + 0.05 * i as f32).collect();
    let mut aps = vec![vec![0f64; thrs.len()]; nc];
    let mut present = vec![false; nc];
    let (mut tp_c, mut fp_c, mut n_gt_all) = (0usize, 0usize, 0usize);
    for c in 0..nc {
        let n_gt: usize = gts.iter().map(|g| g.iter().filter(|b| b[0] as usize == c).count()).sum();
        n_gt_all += n_gt;
        let mut dets: Vec<(f32, usize, [f32; 4])> = Vec::new();
        for (pi, p) in preds.iter().enumerate() {
            for d in p.iter().filter(|d| d.cls == c) {
                dets.push((d.score, pi, [d.x1, d.y1, d.x2, d.y2]));
            }
        }
        if n_gt == 0 {
            fp_c += dets.iter().filter(|d| d.0 >= conf).count();
            continue;
        }
        present[c] = true;
        dets.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (ti, &thr) in thrs.iter().enumerate() {
            let mut used: Vec<Vec<bool>> = gts.iter().map(|g| vec![false; g.len()]).collect();
            let (mut tp, mut fp) = (0f64, 0f64);
            let mut rec = Vec::with_capacity(dets.len());
            let mut pre = Vec::with_capacity(dets.len());
            for (score, pi, b) in &dets {
                let mut best = (thr, usize::MAX);
                for (gi, g) in gts[*pi].iter().enumerate() {
                    if g[0] as usize != c || used[*pi][gi] {
                        continue;
                    }
                    let o = iou(b, &g[1..5]);
                    if o >= best.0 {
                        best = (o, gi);
                    }
                }
                let hit = best.1 != usize::MAX;
                if hit {
                    used[*pi][best.1] = true;
                    tp += 1.0;
                } else {
                    fp += 1.0;
                }
                if ti == 0 && *score >= conf {
                    if hit { tp_c += 1 } else { fp_c += 1 }
                }
                rec.push(tp / n_gt as f64);
                pre.push(tp / (tp + fp));
            }
            aps[c][ti] = ap(&rec, &pre);
        }
    }
    let k = present.iter().filter(|&&p| p).count().max(1) as f64;
    let map50 = (0..nc).filter(|&c| present[c]).map(|c| aps[c][0]).sum::<f64>() / k;
    let map = (0..nc).filter(|&c| present[c]).map(|c| aps[c].iter().sum::<f64>() / thrs.len() as f64).sum::<f64>() / k;
    Metrics {
        precision: if tp_c + fp_c == 0 { 0.0 } else { tp_c as f64 / (tp_c + fp_c) as f64 },
        recall: if n_gt_all == 0 { 0.0 } else { tp_c as f64 / n_gt_all as f64 },
        map50,
        map,
    }
}
