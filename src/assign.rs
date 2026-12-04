//! Which grid points learn which object (task-aligned assignment, after
//! TOOD): a point inside an object is a candidate; its merit is
//! score^ALPHA * IoU^BETA of what it predicts now; each object takes its
//! TOPK best candidates, and their target scores are that merit scaled so
//! the object's best point aims at its best IoU. Run on the processor: the
//! batch's predictions are small.

use rayon::prelude::*;

const ALPHA: f32 = 1.0;
const BETA: f32 = 6.0;
const TOPK: usize = 10;

pub fn iou(a: &[f32], b: &[f32]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let ua = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0) + (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0) - inter;
    if ua <= 0.0 { 0.0 } else { inter / ua }
}

pub struct Targets {
    /// [B*N*nc] soft class targets
    pub cls: Vec<f32>,
    /// [B*N*4] boxes x1 y1 x2 y2 (a harmless dummy where there is no object)
    pub boxes: Vec<f32>,
    /// [B*N] weight of the box loss (the point's target score)
    pub weight: Vec<f32>,
    pub fg: usize,
    pub missed: usize,
    /// [B*N] the point was given to an object
    pub assigned: Vec<bool>,
}

/// `scores` [B*N*nc] probabilities, `pred` [B*N*4] boxes, `anchors` [N] (x, y, stride),
/// `gts` per picture (class, x1, y1, x2, y2).
pub fn assign(scores: &[f32], pred: &[f32], anchors: &[[f32; 3]], gts: &[Vec<[f32; 5]>], nc: usize) -> Targets {
    let n = anchors.len();
    let b = gts.len();
    let per: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, usize, usize, Vec<bool>)> = (0..b)
        .into_par_iter()
        .map(|bi| {
            let sc = &scores[bi * n * nc..(bi + 1) * n * nc];
            let pb = &pred[bi * n * 4..(bi + 1) * n * 4];
            let g = &gts[bi];
            // per point: (object, merit, iou) of the object it was given to
            let mut owner: Vec<(usize, f32, f32)> = vec![(usize::MAX, 0.0, 0.0); n];
            let mut missed = 0;
            for (gi, gt) in g.iter().enumerate() {
                let c = gt[0] as usize;
                let gb = &gt[1..5];
                let (gcx, gcy) = ((gb[0] + gb[2]) / 2.0, (gb[1] + gb[3]) / 2.0);
                let mut cand: Vec<(f32, usize, f32)> = Vec::new();
                for (ai, a) in anchors.iter().enumerate() {
                    let e = 0.01 * a[2];
                    if a[0] > gb[0] + e && a[0] < gb[2] - e && a[1] > gb[1] + e && a[1] < gb[3] - e {
                        let o = iou(&pb[ai * 4..ai * 4 + 4], gb);
                        let s = sc[ai * nc + c].max(1e-9);
                        // closeness breaks ties while nothing is predicted yet
                        let d = ((a[0] - gcx).powi(2) + (a[1] - gcy).powi(2)).sqrt() / a[2];
                        let m = s.powf(ALPHA) * o.powf(BETA) + 1e-12 / (1.0 + d);
                        cand.push((m, ai, o));
                    }
                }
                if cand.is_empty() {
                    // smaller than a grid cell: the nearest point of the finest scale
                    let best = anchors
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| a[2] == anchors[0][2])
                        .min_by(|x, y| {
                            let dx = (x.1[0] - gcx).powi(2) + (x.1[1] - gcy).powi(2);
                            let dy = (y.1[0] - gcx).powi(2) + (y.1[1] - gcy).powi(2);
                            dx.partial_cmp(&dy).unwrap()
                        });
                    match best {
                        Some((ai, _)) => {
                            let o = iou(&pb[ai * 4..ai * 4 + 4], gb);
                            cand.push((1e-12, ai, o));
                        }
                        None => {
                            missed += 1;
                            continue;
                        }
                    }
                }
                cand.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
                for &(m, ai, o) in cand.iter().take(TOPK) {
                    // a point wanted by two objects goes to the one it overlaps more
                    if owner[ai].0 == usize::MAX || o > owner[ai].2 {
                        owner[ai] = (gi, m, o);
                    }
                }
            }
            let mut best_m = vec![0f32; g.len()];
            let mut best_o = vec![0f32; g.len()];
            for &(gi, m, o) in &owner {
                if gi != usize::MAX {
                    best_m[gi] = best_m[gi].max(m);
                    best_o[gi] = best_o[gi].max(o);
                }
            }
            let mut cls = vec![0f32; n * nc];
            let mut boxes = vec![0f32; n * 4];
            let mut weight = vec![0f32; n];
            let mut fg = 0;
            let mut assigned = vec![false; n];
            for (ai, &(gi, m, _)) in owner.iter().enumerate() {
                if gi == usize::MAX {
                    boxes[ai * 4..ai * 4 + 4].copy_from_slice(&[0.0, 0.0, 1.0, 1.0]);
                    continue;
                }
                fg += 1;
                assigned[ai] = true;
                let t = (m / best_m[gi].max(1e-12) * best_o[gi]).clamp(0.0, 1.0);
                let gt = &g[gi];
                cls[ai * nc + gt[0] as usize] = t;
                boxes[ai * 4..ai * 4 + 4].copy_from_slice(&gt[1..5]);
                weight[ai] = t;
            }
            (cls, boxes, weight, fg, missed, assigned)
        })
        .collect();
    let mut t = Targets { cls: Vec::with_capacity(b * n * nc), boxes: Vec::with_capacity(b * n * 4), weight: Vec::with_capacity(b * n), fg: 0, missed: 0, assigned: Vec::with_capacity(b * n) };
    for (c, bx, w, fg, m, a) in per {
        t.assigned.extend(a);
        t.cls.extend(c);
        t.boxes.extend(bx);
        t.weight.extend(w);
        t.fg += fg;
        t.missed += m;
    }
    t
}
