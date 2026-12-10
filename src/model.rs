//! The detector network: a small convolutional backbone, a two-way feature
//! pyramid and a decoupled head on three scales (strides 8, 16, 32).
//!
//! Every box is predicted from a grid point as its distances to the four
//! sides (left, top, right, bottom); every class as an independent logit.
//! The distances are either one number each, or (reg_max > 0) a spread over
//! reg_max steps of one stride whose mean is the distance (Generalized Focal
//! Loss: sharper edges). A rotated-box network (obb) also gives each point
//! an angle, and its distances are measured along the box's own sides.
//! Written for this project from the published ideas (CSPNet, PANet, FCOS,
//! TOOD, GFL, ProbIoU); no code or weights from other detectors.

use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu, softmax, softplus};
use burn::tensor::module::interpolate;
use burn::tensor::ops::{InterpolateMode, InterpolateOptions};
use serde::{Deserialize, Serialize};

pub const STRIDES: [usize; 3] = [8, 16, 32];
/// Prior probability of a class at start: keeps the first steps' loss sane.
const PRIOR: f64 = 0.01;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NetSpec {
    pub size: String,
    pub nc: usize,
    pub widths: [usize; 5],
    pub depths: [usize; 4],
    pub head: usize,
    /// steps of the distance spread; 0 = one number per side (older models)
    #[serde(default)]
    pub reg_max: usize,
    /// rotated boxes: an angle per grid point
    #[serde(default)]
    pub obb: bool,
}

impl NetSpec {
    pub fn new(size: &str, nc: usize) -> Self {
        let (widths, depths, head) = match size {
            "t" => ([16, 24, 48, 96, 192], [1, 1, 1, 1], 48),
            "n" => ([16, 32, 64, 128, 256], [1, 2, 2, 1], 64),
            "s" => ([24, 48, 96, 192, 384], [1, 2, 2, 1], 96),
            "m" => ([32, 64, 128, 256, 512], [1, 3, 3, 1], 128),
            "l" => ([48, 96, 192, 384, 768], [2, 4, 4, 2], 160),
            other => panic!("unknown model size {other:?} (t, n, s, m, l)"),
        };
        NetSpec { size: size.into(), nc, widths, depths, head, reg_max: 0, obb: false }
    }
    pub fn with_head(mut self, reg_max: usize, obb: bool) -> Self {
        self.reg_max = reg_max;
        self.obb = obb;
        self
    }
    /// numbers per side the box branch gives
    pub fn bins(&self) -> usize {
        self.reg_max.max(1)
    }
}

/// An angle logit as radians: -pi/4 .. 3pi/4 (every box has a name in it).
pub fn angle_of(logit: Tensor<3>) -> Tensor<3> {
    (sigmoid(logit) - 0.25).mul_scalar(std::f64::consts::PI)
}

// ------------------------------------------------------------------ blocks

/// Convolution, batch norm, SiLU.
#[derive(Module, Debug)]
pub struct Cba {
    pub conv: Conv2d,
    pub bn: BatchNorm,
}

impl Cba {
    pub fn new(cin: usize, cout: usize, k: usize, s: usize, d: &Device) -> Self {
        let p = k / 2;
        Cba {
            conv: Conv2dConfig::new([cin, cout], [k, k])
                .with_stride([s, s])
                .with_padding(PaddingConfig2d::Explicit(p, p, p, p))
                .with_bias(false)
                .init(d),
            bn: BatchNormConfig::new(cout).with_epsilon(1e-3).with_momentum(0.03).init(d),
        }
    }
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        silu(self.bn.forward(self.conv.forward(x)))
    }
}

/// Two 3x3 convolutions, optionally added to their input.
#[derive(Module, Debug)]
pub struct Bottleneck {
    pub a: Cba,
    pub b: Cba,
    pub add: bool,
}

impl Bottleneck {
    fn new(c: usize, add: bool, d: &Device) -> Self {
        Bottleneck { a: Cba::new(c, c, 3, 1, d), b: Cba::new(c, c, 3, 1, d), add }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = self.b.forward(self.a.forward(x.clone()));
        if self.add { x + y } else { y }
    }
}

/// Cross-stage partial block: half the channels go through the bottlenecks,
/// half pass straight; both are joined by a 1x1 convolution.
#[derive(Module, Debug)]
pub struct Csp {
    pub a: Cba,
    pub b: Cba,
    pub m: Vec<Bottleneck>,
    pub out: Cba,
}

impl Csp {
    pub fn new(cin: usize, cout: usize, n: usize, add: bool, d: &Device) -> Self {
        let h = (cout / 2).max(8);
        Csp {
            a: Cba::new(cin, h, 1, 1, d),
            b: Cba::new(cin, h, 1, 1, d),
            m: (0..n).map(|_| Bottleneck::new(h, add, d)).collect(),
            out: Cba::new(2 * h, cout, 1, 1, d),
        }
    }
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let a = self.a.forward(x.clone());
        let mut b = self.b.forward(x);
        for m in &self.m {
            b = m.forward(b);
        }
        self.out.forward(Tensor::cat(vec![a, b], 1))
    }
}

/// Spatial pyramid pooling: three chained 5x5 max pools widen the view.
#[derive(Module, Debug)]
pub struct Spp {
    pub a: Cba,
    pub pool: MaxPool2d,
    pub out: Cba,
}

impl Spp {
    fn new(c: usize, d: &Device) -> Self {
        let h = c / 2;
        Spp {
            a: Cba::new(c, h, 1, 1, d),
            pool: MaxPool2dConfig::new([5, 5])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
                .init(),
            out: Cba::new(4 * h, c, 1, 1, d),
        }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.a.forward(x);
        let y1 = self.pool.forward(x.clone());
        let y2 = self.pool.forward(y1.clone());
        let y3 = self.pool.forward(y2.clone());
        self.out.forward(Tensor::cat(vec![x, y1, y2, y3], 1))
    }
}

/// The angle branch of a rotated-box head.
#[derive(Module, Debug)]
pub struct AngleBranch {
    pub a1: Cba,
    pub a2: Cba,
    pub ao: Conv2d,
}

/// One scale's head: a box branch and a class branch (and an angle branch).
#[derive(Module, Debug)]
pub struct Head {
    pub b1: Cba,
    pub b2: Cba,
    pub bo: Conv2d,
    pub c1: Cba,
    pub c2: Cba,
    pub co: Conv2d,
    pub ang: Option<AngleBranch>,
}

impl Head {
    fn new(cin: usize, h: usize, nc: usize, bins: usize, obb: bool, ha: usize, d: &Device) -> Self {
        let mut bo = Conv2dConfig::new([h, 4 * bins], [1, 1]).init(d);
        let mut co = Conv2dConfig::new([h, nc], [1, 1]).init(d);
        // distances start near one stride; classes near the prior
        bo.bias = Some(Param::from_tensor(Tensor::full([4 * bins], 1.0, d)));
        let b = -((1.0 - PRIOR) / PRIOR).ln();
        co.bias = Some(Param::from_tensor(Tensor::full([nc], b, d)));
        Head {
            b1: Cba::new(cin, h, 3, 1, d),
            b2: Cba::new(h, h, 3, 1, d),
            bo,
            c1: Cba::new(cin, h, 3, 1, d),
            c2: Cba::new(h, h, 3, 1, d),
            co,
            ang: obb.then(|| AngleBranch {
                a1: Cba::new(cin, ha, 3, 1, d),
                a2: Cba::new(ha, ha, 3, 1, d),
                ao: Conv2dConfig::new([ha, 1], [1, 1]).init(d),
            }),
        }
    }
    fn forward(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<4>, Option<Tensor<4>>) {
        let b = self.bo.forward(self.b2.forward(self.b1.forward(x.clone())));
        let a = self.ang.as_ref().map(|a| a.ao.forward(a.a2.forward(a.a1.forward(x.clone()))));
        let c = self.co.forward(self.c2.forward(self.c1.forward(x)));
        (b, c, a)
    }
}

/// What the network gives for every grid point.
pub struct Out {
    /// [B, N, 4] distances to the sides, input pixels
    pub dist: Tensor<3>,
    /// [B, N, nc] class logits
    pub logits: Tensor<3>,
    /// [B, N, 4, reg_max] the distance spreads' logits (reg_max > 0)
    pub spread: Option<Tensor<4>>,
    /// [B, N, 1] angle, radians (obb)
    pub angle: Option<Tensor<3>>,
}

// ------------------------------------------------------------------ network

#[derive(Module, Debug)]
pub struct Net {
    pub stem: Cba,
    pub d1: Cba,
    pub c1: Csp,
    pub d2: Cba,
    pub c2: Csp,
    pub d3: Cba,
    pub c3: Csp,
    pub d4: Cba,
    pub c4: Csp,
    pub spp: Spp,
    pub lat5: Cba,
    pub td4: Csp,
    pub lat4: Cba,
    pub out3: Csp,
    pub dn3: Cba,
    pub out4: Csp,
    pub dn4: Cba,
    pub out5: Csp,
    pub heads: Vec<Head>,
    pub reg_max: usize,
}

fn up2(x: Tensor<4>) -> Tensor<4> {
    interpolate(x, InterpolateOptions::new(InterpolateMode::Nearest).with_scale_factor([2.0, 2.0]))
}

impl Net {
    pub fn new(spec: &NetSpec, d: &Device) -> Self {
        let [w0, w1, w2, w3, w4] = spec.widths;
        let [n1, n2, n3, n4] = spec.depths;
        let n = n1.max(1);
        Net {
            stem: Cba::new(3, w0, 3, 2, d),
            d1: Cba::new(w0, w1, 3, 2, d),
            c1: Csp::new(w1, w1, n1, true, d),
            d2: Cba::new(w1, w2, 3, 2, d),
            c2: Csp::new(w2, w2, n2, true, d),
            d3: Cba::new(w2, w3, 3, 2, d),
            c3: Csp::new(w3, w3, n3, true, d),
            d4: Cba::new(w3, w4, 3, 2, d),
            c4: Csp::new(w4, w4, n4, true, d),
            spp: Spp::new(w4, d),
            lat5: Cba::new(w4, w3, 1, 1, d),
            td4: Csp::new(2 * w3, w3, n, false, d),
            lat4: Cba::new(w3, w2, 1, 1, d),
            out3: Csp::new(2 * w2, w2, n, false, d),
            dn3: Cba::new(w2, w2, 3, 2, d),
            out4: Csp::new(2 * w2, w3, n, false, d),
            dn4: Cba::new(w3, w3, 3, 2, d),
            out5: Csp::new(2 * w3, w4, n, false, d),
            heads: [w2, w3, w4]
                .iter()
                .map(|&c| Head::new(c, spec.head, spec.nc, spec.bins(), spec.obb, (w2 / 4).max(16), d))
                .collect(),
            reg_max: spec.reg_max,
        }
    }

    /// The three scales' feature maps.
    pub fn features(&self, x: Tensor<4>) -> [Tensor<4>; 3] {
        let x = self.c1.forward(self.d1.forward(self.stem.forward(x)));
        let p3 = self.c2.forward(self.d2.forward(x));
        let p4 = self.c3.forward(self.d3.forward(p3.clone()));
        let p5 = self.spp.forward(self.c4.forward(self.d4.forward(p4.clone())));
        let l5 = self.lat5.forward(p5);
        let t4 = self.td4.forward(Tensor::cat(vec![up2(l5.clone()), p4], 1));
        let l4 = self.lat4.forward(t4);
        let o3 = self.out3.forward(Tensor::cat(vec![up2(l4.clone()), p3], 1));
        let o4 = self.out4.forward(Tensor::cat(vec![self.dn3.forward(o3.clone()), l4], 1));
        let o5 = self.out5.forward(Tensor::cat(vec![self.dn4.forward(o4.clone()), l5], 1));
        [o3, o4, o5]
    }

    /// Every grid point's output; the N grid points run scale by scale, row
    /// by row, as `anchors` lists them.
    pub fn forward(&self, x: Tensor<4>) -> Out {
        let feats = self.features(x);
        let r = self.reg_max;
        let mut ds = Vec::with_capacity(3);
        let mut cs = Vec::with_capacity(3);
        let mut sp = Vec::with_capacity(3);
        let mut an = Vec::with_capacity(3);
        for ((f, head), s) in feats.into_iter().zip(self.heads.iter()).zip(STRIDES) {
            let (b, c, a) = head.forward(f);
            let [bn, _, h, w] = b.dims();
            let nc = c.dims()[1];
            let dev = b.device();
            if r > 0 {
                // [B, 4R, H, W] -> [B, 4, R, HW]; the spread's mean, in strides
                let l = b.reshape([bn, 4, r, h * w]);
                let steps: Vec<f32> = (0..r).map(|i| i as f32).collect();
                let proj = Tensor::<4>::from_data(TensorData::new(steps, [1, 1, r, 1]), &dev);
                let d = (softmax(l.clone(), 2) * proj).sum_dim(2).reshape([bn, 4, h * w]);
                ds.push(d.mul_scalar(s as f64));
                sp.push(l.permute([0, 3, 1, 2])); // [B, HW, 4, R]
            } else {
                ds.push(softplus(b, 1.0).mul_scalar(s as f64).reshape([bn, 4, h * w]));
            }
            cs.push(c.reshape([bn, nc, h * w]));
            if let Some(a) = a {
                an.push(a.reshape([bn, 1, h * w]));
            }
        }
        Out {
            dist: Tensor::cat(ds, 2).swap_dims(1, 2),
            logits: Tensor::cat(cs, 2).swap_dims(1, 2),
            spread: (r > 0).then(|| Tensor::cat(sp, 1)),
            angle: (!an.is_empty()).then(|| angle_of(Tensor::cat(an, 2).swap_dims(1, 2))),
        }
    }
}

/// Grid points (x, y, stride) for an input of `size` x `size`.
pub fn anchors(size: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for s in STRIDES {
        let n = size / s;
        for y in 0..n {
            for x in 0..n {
                out.push([(x as f32 + 0.5) * s as f32, (y as f32 + 0.5) * s as f32, s as f32]);
            }
        }
    }
    out
}
