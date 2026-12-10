//! Rotated boxes: centre x, centre y, width, height, angle (radians, turning
//! from the x axis towards the y axis -- clockwise on screen, y pointing
//! down). An upright box is one with angle 0.
//!
//! Overlap of two rotated boxes is measured as ProbIoU (Llerena et al.,
//! "Gaussian Bounding Boxes and Probabilistic Intersection-over-Union for
//! Object Detection", 2021): each box as a 2-D Gaussian, one minus their
//! Hellinger distance. Smooth, cheap, and the same measure the rotated-box
//! detectors this one is compared with report their mAP in.

pub type RBox = [f32; 5];

const PI: f32 = std::f32::consts::PI;

/// The four corners, in order round the box.
pub fn corners(b: &[f32]) -> [(f32, f32); 4] {
    let (c, s) = (b[4].cos(), b[4].sin());
    let (hw, hh) = (b[2] / 2.0, b[3] / 2.0);
    let p = |u: f32, v: f32| (b[0] + u * c - v * s, b[1] + u * s + v * c);
    [p(-hw, -hh), p(hw, -hh), p(hw, hh), p(-hw, hh)]
}

/// The upright box round a rotated one: x1, y1, x2, y2.
pub fn envelope(b: &[f32]) -> [f32; 4] {
    let (c, s) = (b[4].cos().abs(), b[4].sin().abs());
    let hw = (b[2] * c + b[3] * s) / 2.0;
    let hh = (b[2] * s + b[3] * c) / 2.0;
    [b[0] - hw, b[1] - hh, b[0] + hw, b[1] + hh]
}

/// Upright x1, y1, x2, y2 as a rotated box.
pub fn from_xyxy(x1: f32, y1: f32, x2: f32, y2: f32) -> RBox {
    [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1, 0.0]
}

/// The same box with width >= height and the angle in [0, pi): one name for
/// each box (a box turned half a turn, or a quarter turn with its sides
/// swapped, is the same box).
pub fn regular(b: RBox) -> RBox {
    let (w, h, a) = if b[2] >= b[3] { (b[2], b[3], b[4]) } else { (b[3], b[2], b[4] + PI / 2.0) };
    [b[0], b[1], w, h, a.rem_euclid(PI)]
}

/// The box round four corner points (a label's polygon): its sides follow
/// the first edge; the points are projected on that edge and its normal.
pub fn from_points(p: &[(f32, f32)]) -> RBox {
    if p.len() < 3 {
        return [0.0; 5];
    }
    // the longest of the first two edges sets the angle (labels may start anywhere)
    let e = |i: usize| (p[(i + 1) % p.len()].0 - p[i].0, p[(i + 1) % p.len()].1 - p[i].1);
    let (e0, e1) = (e(0), e(1));
    let d = if e0.0.hypot(e0.1) >= e1.0.hypot(e1.1) { e0 } else { e1 };
    let a = d.1.atan2(d.0);
    fit(p, a)
}

/// The smallest box at angle `a` holding all the points.
pub fn fit(p: &[(f32, f32)], a: f32) -> RBox {
    let (c, s) = (a.cos(), a.sin());
    let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for &(x, y) in p {
        let u = x * c + y * s;
        let v = -x * s + y * c;
        u0 = u0.min(u);
        u1 = u1.max(u);
        v0 = v0.min(v);
        v1 = v1.max(v);
    }
    let (um, vm) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
    regular([um * c - vm * s, um * s + vm * c, u1 - u0, v1 - v0, a])
}

/// Is the point inside the box (shrunk by `e` on every side)?
pub fn inside(b: &[f32], x: f32, y: f32, e: f32) -> bool {
    let (c, s) = (b[4].cos(), b[4].sin());
    let (dx, dy) = (x - b[0], y - b[1]);
    let u = dx * c + dy * s;
    let v = -dx * s + dy * c;
    u.abs() < b[2] / 2.0 - e && v.abs() < b[3] / 2.0 - e
}

/// The part of the box inside the upright window [x0, x1] x [y0, y1], as a
/// box at the same angle, and the share of the box's area kept; None when
/// nothing is left.
pub fn clip(b: &[f32], x0: f32, y0: f32, x1: f32, y1: f32) -> Option<(RBox, f32)> {
    let env = envelope(b);
    if env[0] >= x0 && env[1] >= y0 && env[2] <= x1 && env[3] <= y1 {
        return Some(([b[0], b[1], b[2], b[3], b[4]], 1.0));
    }
    let mut poly: Vec<(f32, f32)> = corners(b).to_vec();
    // Sutherland-Hodgman against the four sides
    let sides: [(f32, bool, bool); 4] = [(x0, true, true), (x1, true, false), (y0, false, true), (y1, false, false)];
    for (lim, is_x, keep_above) in sides {
        let inn = |p: &(f32, f32)| {
            let v = if is_x { p.0 } else { p.1 };
            if keep_above { v >= lim } else { v <= lim }
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (a, c) = (poly[i], poly[(i + 1) % poly.len()]);
            let (ia, ic) = (inn(&a), inn(&c));
            if ia {
                out.push(a);
            }
            if ia != ic {
                let (va, vc) = if is_x { (a.0, c.0) } else { (a.1, c.1) };
                let t = (lim - va) / (vc - va);
                out.push((a.0 + t * (c.0 - a.0), a.1 + t * (c.1 - a.1)));
            }
        }
        poly = out;
        if poly.is_empty() {
            return None;
        }
    }
    // area of the clipped polygon (shoelace) against the box's
    let mut area = 0.0;
    for i in 0..poly.len() {
        let (a, c) = (poly[i], poly[(i + 1) % poly.len()]);
        area += a.0 * c.1 - c.0 * a.1;
    }
    let kept = (area.abs() / 2.0) / (b[2] * b[3]).max(1e-6);
    let r = fit(&poly, b[4]);
    if r[2] < 1e-3 || r[3] < 1e-3 {
        return None;
    }
    Some((r, kept.min(1.0)))
}

/// The box as a Gaussian: covariance entries (a, b, c) = (var x, var y, cov).
fn cov(b: &[f32]) -> (f32, f32, f32) {
    let (w2, h2) = (b[2] * b[2] / 12.0, b[3] * b[3] / 12.0);
    let (c, s) = (b[4].cos(), b[4].sin());
    (w2 * c * c + h2 * s * s, w2 * s * s + h2 * c * c, (w2 - h2) * c * s)
}

/// ProbIoU of two rotated boxes, 0..1.
pub fn probiou(p: &[f32], q: &[f32]) -> f32 {
    const EPS: f32 = 1e-7;
    let (a1, b1, c1) = cov(p);
    let (a2, b2, c2) = cov(q);
    let (a, b, c) = (a1 + a2, b1 + b2, c1 + c2);
    let det = a * b - c * c + EPS;
    let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
    let t1 = (a * dy * dy + b * dx * dx) / det * 0.25;
    let t2 = (c * (-dx) * dy) / det * 0.5;
    let d1 = (a1 * b1 - c1 * c1).max(0.0);
    let d2 = (a2 * b2 - c2 * c2).max(0.0);
    let t3 = ((a * b - c * c) / (4.0 * (d1 * d2).sqrt() + EPS) + EPS).ln() * 0.5;
    let bd = (t1 + t2 + t3).clamp(EPS, 100.0);
    let hd = (1.0 - (-bd).exp() + EPS).sqrt();
    1.0 - hd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_box_is_one() {
        let b = [10.0, 20.0, 8.0, 4.0, 0.3];
        assert!((probiou(&b, &b) - 1.0).abs() < 1e-3);
        // a half turn and a quarter turn with sides swapped are the same box
        assert!((probiou(&b, &[10.0, 20.0, 8.0, 4.0, 0.3 + PI]) - 1.0).abs() < 1e-3);
        assert!((probiou(&b, &[10.0, 20.0, 4.0, 8.0, 0.3 + PI / 2.0]) - 1.0).abs() < 1e-3);
        assert!(probiou(&b, &[30.0, 20.0, 8.0, 4.0, 0.3]) < 0.05);
    }

    #[test]
    fn points_and_clip() {
        let b = regular([50.0, 50.0, 20.0, 10.0, 0.5]);
        let p = corners(&b);
        let r = from_points(&p);
        for i in 0..5 {
            assert!((r[i] - b[i]).abs() < 1e-3, "{r:?} {b:?}");
        }
        let (c, k) = clip(&[0.0, 0.0, 10.0, 10.0, 0.0], 0.0, 0.0, 100.0, 100.0).unwrap();
        assert!((k - 0.25).abs() < 1e-3 && (c[0] - 2.5).abs() < 1e-3 && (c[2] - 5.0).abs() < 1e-3);
        assert!(inside(&b, 50.0, 50.0, 0.0) && !inside(&b, 70.0, 50.0, 0.0));
    }
}
