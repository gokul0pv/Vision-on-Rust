//! Model files (.vfm) and weight averaging.
//!
//! A .vfm file is "VFM1", a little-endian u32 header length, a JSON header
//! (network spec, input size, class names, metrics) and then every float
//! tensor of the network -- parameters and batch-norm running statistics --
//! in the network's own visiting order: u32 rank, u32 dims, f32 values.

use crate::model::{Net, NetSpec};
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Header {
    pub spec: NetSpec,
    pub imgsz: usize,
    pub names: Vec<String>,
    #[serde(default)]
    pub metrics: serde_json::Value,
    #[serde(default)]
    pub epoch: usize,
}

/// Every float tensor, flattened, still on the device.
pub fn collect(net: &Net) -> Vec<Tensor<1>> {
    struct V(Vec<Tensor<1>>);
    impl ModuleVisitor for V {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            self.0.push(p.val().flatten::<1>(0, D - 1));
        }
    }
    let mut v = V(Vec::new());
    net.visit(&mut v);
    v.0
}

/// Shapes of every float tensor, in visiting order.
pub fn shapes(net: &Net) -> Vec<Vec<usize>> {
    struct V(Vec<Vec<usize>>);
    impl ModuleVisitor for V {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            self.0.push(p.val().dims().to_vec());
        }
    }
    let mut v = V(Vec::new());
    net.visit(&mut v);
    v.0
}

/// Replace every float tensor with `f(i, current)`.
pub fn map_floats<F: FnMut(usize, Tensor<1>) -> Tensor<1>>(net: Net, f: F) -> Net {
    struct M<F> {
        i: usize,
        f: F,
    }
    impl<F: FnMut(usize, Tensor<1>) -> Tensor<1>> ModuleMapper for M<F> {
        fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let i = self.i;
            self.i += 1;
            let f = &mut self.f;
            p.map(|t| {
                let shape = t.shape();
                let flat = t.flatten::<1>(0, D - 1);
                f(i, flat).reshape(shape)
            })
        }
    }
    net.map(&mut M { i: 0, f })
}

/// Exponential moving average of the training weights: steadier than the
/// last step's weights, and usually better.
pub struct Ema {
    pub net: Net,
    pub updates: usize,
    tau: f64,
}

impl Ema {
    pub fn new(net: &Net) -> Self {
        Ema { net: net.valid(), updates: 0, tau: 2000.0 }
    }
    pub fn update(&mut self, train_net: &Net) {
        self.updates += 1;
        let d = 0.9999 * (1.0 - (-(self.updates as f64) / self.tau).exp());
        let cur = collect(&train_net.valid());
        let net = std::mem::replace(&mut self.net, train_net.valid());
        self.net = map_floats(net, |i, t| t.mul_scalar(d) + cur[i].clone().mul_scalar(1.0 - d));
    }
}

pub fn save(path: &std::path::Path, net: &Net, header: &Header) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        let h = serde_json::to_vec(header).unwrap();
        f.write_all(b"VFM1")?;
        f.write_all(&(h.len() as u32).to_le_bytes())?;
        f.write_all(&h)?;
        for (t, shape) in collect(net).into_iter().zip(shapes(net)) {
            f.write_all(&(shape.len() as u32).to_le_bytes())?;
            for d in &shape {
                f.write_all(&(*d as u32).to_le_bytes())?;
            }
            let v = t.into_data().to_vec::<f32>().unwrap();
            let mut buf = Vec::with_capacity(v.len() * 4);
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            f.write_all(&buf)?;
        }
        f.flush()?;
    }
    std::fs::rename(&tmp, path)
}

/// (header, tensors as (shape, values)).
pub fn read(path: &std::path::Path) -> std::io::Result<(Header, Vec<(Vec<usize>, Vec<f32>)>)> {
    let mut b = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut b)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    if b.len() < 8 || &b[..4] != b"VFM1" {
        return Err(bad("not a Vision on Rust model (.vfm)"));
    }
    let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
    let hl = u32_at(4);
    let header: Header = serde_json::from_slice(&b[8..8 + hl]).map_err(|e| bad(&e.to_string()))?;
    let mut o = 8 + hl;
    let mut ts = Vec::new();
    while o < b.len() {
        let r = u32_at(o);
        o += 4;
        let shape: Vec<usize> = (0..r).map(|i| u32_at(o + 4 * i)).collect();
        o += 4 * r;
        let n: usize = shape.iter().product();
        let v = b[o..o + 4 * n]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        o += 4 * n;
        ts.push((shape, v));
    }
    Ok((header, ts))
}

/// A starting model for a network with other classes: every tensor taken
/// from the file except the class outputs, which start fresh (same network
/// otherwise). Returns the net and how many tensors started fresh.
pub fn load_adapt(path: &std::path::Path, spec: &NetSpec, device: &Device) -> std::io::Result<(Header, Net, usize)> {
    let (h, ts) = read(path)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let mut hs = h.spec.clone();
    hs.nc = spec.nc;
    if hs != *spec {
        return Err(bad("the starting model is a different network"));
    }
    let net = Net::new(spec, device);
    let want = shapes(&net);
    if want.len() != ts.len() {
        return Err(bad("model file does not fit its network"));
    }
    let fresh = want.iter().zip(&ts).filter(|(a, b)| **a != b.0).count();
    // only the class outputs (weight + bias per scale) may differ
    if fresh > 2 * net.heads.len() {
        return Err(bad("model file does not fit its network"));
    }
    let net = map_floats(net, |i, t| {
        if want[i] == ts[i].0 {
            Tensor::from_data(TensorData::new(ts[i].1.clone(), [ts[i].1.len()]), &t.device())
        } else {
            // its fresh start, as a plain (leaf) tensor like the loaded ones
            let d = t.device();
            Tensor::from_data(t.into_data(), &d)
        }
    });
    Ok((h, net.valid(), fresh))
}

pub fn load(path: &std::path::Path, device: &Device) -> std::io::Result<(Header, Net)> {
    let (h, ts) = read(path)?;
    let net = Net::new(&h.spec, device);
    let want = shapes(&net);
    if want.len() != ts.len() || want.iter().zip(&ts).any(|(a, b)| *a != b.0) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "model file does not fit its network"));
    }
    let net = map_floats(net, |i, t| {
        Tensor::from_data(TensorData::new(ts[i].1.clone(), [ts[i].1.len()]), &t.device())
    });
    Ok((h, net.valid()))
}
