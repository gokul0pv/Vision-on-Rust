//! Turning the network's output into boxes, and measuring them against labels
//! (precision, recall, mAP at IoU 0.5 and averaged over 0.5..0.95).
//! Rotated boxes are compared by ProbIoU.

use crate::assign::iou;
use crate::data::{Obj, env};
use crate::geom;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Det {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub cls: usize,
    /// radians, clockwise on screen (0 for an upright network)
    pub angle: f32,
    /// the box itself: cx, cy, w, h, angle (x1..y2 are its upright bounds)
    #[serde(skip)]
    pub rb: [f32; 5],
}

/// Distances l, t, r, b from a grid point, measured along a box turned by
/// `a`, as that box (cx, cy, w, h, a).
pub fn dist_to_rbox(ax: f32, ay: f32, k: &[f32], a: f32) -> [f32; 5] {
    let (xf, yf) = ((k[2] - k[0]) / 2.0, (k[3] - k[1]) / 2.0);
    let (c, s) = (a.cos(), a.sin());
    [ax + xf * c - yf * s, ay + xf * s + yf * c, k[0] + k[2], k[1] + k[3], a]
}

/// One picture's detections from distances [N*4], logits [N*nc] and, for a
/// rotated-box network, angles [N].
pub fn decode(dist: &[f32], logits: &[f32], angles: Option<&[f32]>, anchors: &[[f32; 3]], nc: usize, conf: f32, iou_thr: f32, max_det: usize) -> Vec<Det> {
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
        let ang = angles.map(|v| v[i]).unwrap_or(0.0);
        let rb = dist_to_rbox(a[0], a[1], k, ang);
        let e = geom::envelope(&rb);
        d.push(Det { x1: e[0], y1: e[1], x2: e[2], y2: e[3], score: s, cls: c, angle: ang, rb });
    }
    nms(d, iou_thr, max_det, angles.is_some())
}

fn overlap(a: &Det, b: &Det, obb: bool) -> f32 {
    if obb { geom::probiou(&a.rb, &b.rb) } else { iou(&[a.x1, a.y1, a.x2, a.y2], &[b.x1, b.y1, b.x2, b.y2]) }
}

pub fn nms(mut d: Vec<Det>, thr: f32, max_det: usize, obb: bool) -> Vec<Det> {
    d.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Det> = Vec::new();
    for x in d {
        if keep.len() >= max_det {
            break;
        }
        if keep.iter().all(|k| k.cls != x.cls || overlap(k, &x, obb) <= thr) {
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

/// `preds` and `gts` per picture; precision / recall counted at `conf`;
/// `obb`: rotated boxes, compared by ProbIoU.
pub fn evaluate(preds: &[Vec<Det>], gts: &[Vec<Obj>], nc: usize, conf: f32, obb: bool) -> Metrics {
    let thrs: Vec<f32> = (0..10).map(|i| 0.5 + 0.05 * i as f32).collect();
    let mut aps = vec![vec![0f64; thrs.len()]; nc];
    let mut present = vec![false; nc];
    let (mut tp_c, mut fp_c, mut n_gt_all) = (0usize, 0usize, 0usize);
    for c in 0..nc {
        let n_gt: usize = gts.iter().map(|g| g.iter().filter(|b| b[0] as usize == c).count()).sum();
        n_gt_all += n_gt;
        let mut dets: Vec<(f32, usize, Det)> = Vec::new();
        for (pi, p) in preds.iter().enumerate() {
            for d in p.iter().filter(|d| d.cls == c) {
                dets.push((d.score, pi, *d));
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
                    let o = if obb { geom::probiou(&b.rb, &g[1..6]) } else { iou(&[b.x1, b.y1, b.x2, b.y2], &env(g)) };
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
