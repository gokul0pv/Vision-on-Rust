//! ONNX export, written by hand (protobuf wire format; no other library).
//!
//! The graph mirrors `Net::forward` with batch norms folded into the
//! convolutions. Input "images" [1, 3, S, S] RGB 0..1; output "output0"
//! [1, 4 + nc, N]: centre x, centre y, width, height in input pixels, then
//! each class's probability -- the layout Vision Station's detector reads.
//! A rotated-box network adds a last row, the angle in radians (clockwise
//! on screen), and says "task: obb" in the file's metadata: [1, 4 + nc + 1, N].

use crate::model::{self, Bottleneck, Cba, Csp, Head, Net, NetSpec, STRIDES};
use burn::nn::conv::Conv2d;
use burn::prelude::*;

// ------------------------------------------------------------------ protobuf

#[derive(Default)]
struct Pb(Vec<u8>);

impl Pb {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn key(&mut self, field: u32, wire: u8) {
        self.varint(((field as u64) << 3) | wire as u64);
    }
    fn int(&mut self, field: u32, v: i64) {
        self.key(field, 0);
        self.varint(v as u64);
    }
    fn bytes(&mut self, field: u32, b: &[u8]) {
        self.key(field, 2);
        self.varint(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn str(&mut self, field: u32, s: &str) {
        self.bytes(field, s.as_bytes());
    }
    fn msg(&mut self, field: u32, m: Pb) {
        self.bytes(field, &m.0);
    }
    fn float(&mut self, field: u32, f: f32) {
        self.key(field, 5);
        self.0.extend_from_slice(&f.to_le_bytes());
    }
}

enum Attr {
    Int(i64),
    Ints(Vec<i64>),
    Float(f32),
    Str(&'static str),
}

fn attr(name: &str, a: &Attr) -> Pb {
    let mut p = Pb::default();
    p.str(1, name);
    match a {
        Attr::Float(f) => {
            p.float(2, *f);
            p.int(20, 1);
        }
        Attr::Int(i) => {
            p.int(3, *i);
            p.int(20, 2);
        }
        Attr::Str(s) => {
            p.bytes(4, s.as_bytes());
            p.int(20, 3);
        }
        Attr::Ints(v) => {
            for i in v {
                p.int(8, *i);
            }
            p.int(20, 7);
        }
    }
    p
}

fn value_info(name: &str, dims: &[usize]) -> Pb {
    let mut shape = Pb::default();
    for d in dims {
        let mut dim = Pb::default();
        dim.int(1, *d as i64);
        shape.msg(1, dim);
    }
    let mut tt = Pb::default();
    tt.int(1, 1); // float
    tt.msg(2, shape);
    let mut ty = Pb::default();
    ty.msg(1, tt);
    let mut v = Pb::default();
    v.str(1, name);
    v.msg(2, ty);
    v
}

// ------------------------------------------------------------------ graph

struct G {
    nodes: Vec<Pb>,
    inits: Vec<Pb>,
    n: usize,
}

impl G {
    fn name(&mut self, p: &str) -> String {
        self.n += 1;
        format!("{p}_{}", self.n)
    }
    fn init_f32(&mut self, p: &str, dims: &[usize], v: &[f32]) -> String {
        let name = self.name(p);
        let mut t = Pb::default();
        for d in dims {
            t.int(1, *d as i64);
        }
        t.int(2, 1);
        t.str(8, &name);
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        t.bytes(9, &raw);
        self.inits.push(t);
        name
    }
    fn init_i64(&mut self, p: &str, v: &[i64]) -> String {
        let name = self.name(p);
        let mut t = Pb::default();
        t.int(1, v.len() as i64);
        t.int(2, 7);
        t.str(8, &name);
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        t.bytes(9, &raw);
        self.inits.push(t);
        name
    }
    fn node(&mut self, op: &str, inputs: &[&str], attrs: &[(&str, Attr)], out: Option<&str>) -> String {
        let o = out.map(|s| s.to_string()).unwrap_or_else(|| self.name(op));
        let mut p = Pb::default();
        for i in inputs {
            p.str(1, i);
        }
        p.str(2, &o);
        p.str(3, &o);
        p.str(4, op);
        for (k, v) in attrs {
            p.msg(5, attr(k, v));
        }
        self.nodes.push(p);
        o
    }

    fn conv_raw(&mut self, c: &Conv2d, w: Vec<f32>, b: Vec<f32>, x: &str) -> String {
        let [co, ci, kh, kw] = c.weight.val().dims();
        let wn = self.init_f32("w", &[co, ci, kh, kw], &w);
        let bn = self.init_f32("b", &[co], &b);
        let p = (kh / 2) as i64;
        self.node(
            "Conv",
            &[x, &wn, &bn],
            &[
                ("kernel_shape", Attr::Ints(vec![kh as i64, kw as i64])),
                ("strides", Attr::Ints(vec![c.stride[0] as i64, c.stride[1] as i64])),
                ("pads", Attr::Ints(vec![p, p, p, p])),
            ],
            None,
        )
    }

    fn conv(&mut self, c: &Conv2d, x: &str) -> String {
        let w = vec_of(c.weight.val());
        let co = c.weight.val().dims()[0];
        let b = c.bias.as_ref().map(|b| vec_of(b.val())).unwrap_or_else(|| vec![0.0; co]);
        self.conv_raw(c, w, b, x)
    }

    fn cba(&mut self, m: &Cba, x: &str) -> String {
        let w = vec_of(m.conv.weight.val());
        let [co, _, _, _] = m.conv.weight.val().dims();
        let per = w.len() / co;
        let g = vec_of(m.bn.gamma.val());
        let be = vec_of(m.bn.beta.val());
        let mu = vec_of(m.bn.running_mean.value());
        let var = vec_of(m.bn.running_var.value());
        let eps = m.bn.epsilon as f32;
        let mut wf = w.clone();
        let mut bf = vec![0f32; co];
        for o in 0..co {
            let s = g[o] / (var[o] + eps).sqrt();
            for v in &mut wf[o * per..(o + 1) * per] {
                *v *= s;
            }
            bf[o] = be[o] - mu[o] * s;
        }
        let y = self.conv_raw(&m.conv, wf, bf, x);
        let s = self.node("Sigmoid", &[&y], &[], None);
        self.node("Mul", &[&y, &s], &[], None)
    }

    fn bottleneck(&mut self, m: &Bottleneck, x: &str) -> String {
        let a = self.cba(&m.a, x);
        let b = self.cba(&m.b, &a);
        if m.add { self.node("Add", &[x, &b], &[], None) } else { b }
    }

    fn csp(&mut self, m: &Csp, x: &str) -> String {
        let a = self.cba(&m.a, x);
        let mut b = self.cba(&m.b, x);
        for bt in &m.m {
            b = self.bottleneck(bt, &b);
        }
        let c = self.node("Concat", &[&a, &b], &[("axis", Attr::Int(1))], None);
        self.cba(&m.out, &c)
    }

    fn cat(&mut self, a: &str, b: &str) -> String {
        self.node("Concat", &[a, b], &[("axis", Attr::Int(1))], None)
    }

    fn up(&mut self, x: &str) -> String {
        let sc = self.init_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0]);
        self.node(
            "Resize",
            &[x, "", &sc],
            &[("mode", Attr::Str("nearest")), ("coordinate_transformation_mode", Attr::Str("asymmetric")), ("nearest_mode", Attr::Str("floor"))],
            None,
        )
    }

    fn head(&mut self, h: &Head, x: &str) -> (String, String, Option<String>) {
        let b = self.cba(&h.b1, x);
        let b = self.cba(&h.b2, &b);
        let b = self.conv(&h.bo, &b);
        let a = h.ang.as_ref().map(|a| {
            let y = self.cba(&a.a1, x);
            let y = self.cba(&a.a2, &y);
            self.conv(&a.ao, &y)
        });
        let c = self.cba(&h.c1, x);
        let c = self.cba(&h.c2, &c);
        let c = self.conv(&h.co, &c);
        (b, c, a)
    }

    /// Rows [from, to) of a [1, k, N] tensor.
    fn rows(&mut self, x: &str, from: i64, to: i64) -> String {
        let st = self.init_i64("starts", &[from]);
        let en = self.init_i64("ends", &[to]);
        let ax = self.init_i64("axes", &[1]);
        self.node("Slice", &[x, &st, &en, &ax], &[], None)
    }
}

fn vec_of<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

pub fn export(net: &Net, spec: &NetSpec, imgsz: usize, names: &[String], path: &std::path::Path) -> std::io::Result<()> {
    let nc = names.len();
    let r = spec.reg_max;
    let mut g = G { nodes: Vec::new(), inits: Vec::new(), n: 0 };
    let x = "images";
    let a = g.cba(&net.stem, x);
    let a = g.cba(&net.d1, &a);
    let a = g.csp(&net.c1, &a);
    let a = g.cba(&net.d2, &a);
    let p3 = g.csp(&net.c2, &a);
    let a = g.cba(&net.d3, &p3);
    let p4 = g.csp(&net.c3, &a);
    let a = g.cba(&net.d4, &p4);
    let a = g.csp(&net.c4, &a);
    // spp
    let s0 = g.cba(&net.spp.a, &a);
    let pool = [("kernel_shape", Attr::Ints(vec![5, 5])), ("strides", Attr::Ints(vec![1, 1])), ("pads", Attr::Ints(vec![2, 2, 2, 2]))];
    let y1 = g.node("MaxPool", &[&s0], &pool, None);
    let y2 = g.node("MaxPool", &[&y1], &pool, None);
    let y3 = g.node("MaxPool", &[&y2], &pool, None);
    let sc = g.node("Concat", &[&s0, &y1, &y2, &y3], &[("axis", Attr::Int(1))], None);
    let p5 = g.cba(&net.spp.out, &sc);
    // neck
    let l5 = g.cba(&net.lat5, &p5);
    let u = g.up(&l5);
    let c = g.cat(&u, &p4);
    let t4 = g.csp(&net.td4, &c);
    let l4 = g.cba(&net.lat4, &t4);
    let u = g.up(&l4);
    let c = g.cat(&u, &p3);
    let o3 = g.csp(&net.out3, &c);
    let d = g.cba(&net.dn3, &o3);
    let c = g.cat(&d, &l4);
    let o4 = g.csp(&net.out4, &c);
    let d = g.cba(&net.dn4, &o4);
    let c = g.cat(&d, &l5);
    let o5 = g.csp(&net.out5, &c);
    // heads
    let mut ds = Vec::new();
    let mut cs = Vec::new();
    let mut angs = Vec::new();
    for ((f, h), s) in [o3, o4, o5].iter().zip(net.heads.iter()).zip(STRIDES) {
        let (b, c, a) = g.head(h, f);
        let hw = (imgsz / s) * (imgsz / s);
        let b = if r > 0 {
            // the spread over r steps -> its mean
            let sh = g.init_i64("shape", &[1, 4, r as i64, hw as i64]);
            let b = g.node("Reshape", &[&b, &sh], &[], None);
            let b = g.node("Softmax", &[&b], &[("axis", Attr::Int(2))], None);
            let steps: Vec<f32> = (0..r).map(|i| i as f32).collect();
            let pj = g.init_f32("steps", &[1, 1, r, 1], &steps);
            let b = g.node("Mul", &[&b, &pj], &[], None);
            let axes = g.init_i64("axes", &[2]);
            g.node("ReduceSum", &[&b, &axes], &[("keepdims", Attr::Int(0))], None)
        } else {
            g.node("Softplus", &[&b], &[], None)
        };
        if let Some(a) = a {
            let sh = g.init_i64("shape", &[1, 1, hw as i64]);
            angs.push(g.node("Reshape", &[&a, &sh], &[], None));
        }
        let st = g.init_f32("stride", &[1], &[s as f32]);
        let b = g.node("Mul", &[&b, &st], &[], None);
        let sh = g.init_i64("shape", &[1, 4, hw as i64]);
        ds.push(g.node("Reshape", &[&b, &sh], &[], None));
        let sh = g.init_i64("shape", &[1, nc as i64, hw as i64]);
        cs.push(g.node("Reshape", &[&c, &sh], &[], None));
    }
    let dr: Vec<&str> = ds.iter().map(|s| s.as_str()).collect();
    let cr: Vec<&str> = cs.iter().map(|s| s.as_str()).collect();
    let dist = g.node("Concat", &dr, &[("axis", Attr::Int(2))], None);
    let logits = g.node("Concat", &cr, &[("axis", Attr::Int(2))], None);
    // l t r b -> cx cy w h
    let m = g.init_f32("ltrb_to_cxcywh", &[4, 4], &[-0.5, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.5, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
    let box4 = g.node("MatMul", &[&m, &dist], &[], None);
    let anchors = model::anchors(imgsz);
    let n = anchors.len();
    let mut av = vec![0f32; 4 * n];
    for (i, a) in anchors.iter().enumerate() {
        av[i] = a[0];
        av[n + i] = a[1];
    }
    let prob = g.node("Sigmoid", &[&logits], &[], None);
    let obb = !angs.is_empty();
    if obb {
        // offsets along the box's own sides, turned by its angle
        let ar: Vec<&str> = angs.iter().map(|s| s.as_str()).collect();
        let al = g.node("Concat", &ar, &[("axis", Attr::Int(2))], None);
        let al = g.node("Sigmoid", &[&al], &[], None);
        let q = g.init_f32("quarter", &[1], &[0.25]);
        let al = g.node("Sub", &[&al, &q], &[], None);
        let pi = g.init_f32("pi", &[1], &[std::f32::consts::PI]);
        let ang = g.node("Mul", &[&al, &pi], &[], None);
        let (cs, sn) = (g.node("Cos", &[&ang], &[], None), g.node("Sin", &[&ang], &[], None));
        let xf = g.rows(&box4, 0, 1);
        let yf = g.rows(&box4, 1, 2);
        let wh = g.rows(&box4, 2, 4);
        let (a1, a2) = (g.node("Mul", &[&xf, &cs], &[], None), g.node("Mul", &[&yf, &sn], &[], None));
        let x = g.node("Sub", &[&a1, &a2], &[], None);
        let (b1, b2) = (g.node("Mul", &[&xf, &sn], &[], None), g.node("Mul", &[&yf, &cs], &[], None));
        let y = g.node("Add", &[&b1, &b2], &[], None);
        let ax = g.init_f32("anchor_x", &[1, 1, n], &av[..n]);
        let ay = g.init_f32("anchor_y", &[1, 1, n], &av[n..2 * n]);
        let x = g.node("Add", &[&x, &ax], &[], None);
        let y = g.node("Add", &[&y, &ay], &[], None);
        g.node("Concat", &[&x, &y, &wh, &prob, &ang], &[("axis", Attr::Int(1))], Some("output0"));
    } else {
        let an = g.init_f32("anchors", &[1, 4, n], &av);
        let box4 = g.node("Add", &[&box4, &an], &[], None);
        g.node("Concat", &[&box4, &prob], &[("axis", Attr::Int(1))], Some("output0"));
    }

    let mut graph = Pb::default();
    for nd in g.nodes {
        graph.msg(1, nd);
    }
    graph.str(2, "vision_forge");
    for t in g.inits {
        graph.msg(5, t);
    }
    graph.msg(11, value_info("images", &[1, 3, imgsz, imgsz]));
    graph.msg(12, value_info("output0", &[1, 4 + nc + obb as usize, n]));
    let mut opset = Pb::default();
    opset.str(1, "");
    opset.int(2, 17);
    let mut model = Pb::default();
    model.int(1, 8);
    model.str(2, "vision-on-rust");
    model.str(3, env!("CARGO_PKG_VERSION"));
    model.msg(7, graph);
    model.msg(8, opset);
    // what the file holds, for the programs that read it
    let names_s = format!("{{{}}}", names.iter().enumerate().map(|(i, s)| format!("{i}: '{s}'")).collect::<Vec<_>>().join(", "));
    for (k, v) in [("task", if obb { "obb" } else { "detect" }.to_string()), ("imgsz", format!("[{imgsz}, {imgsz}]")),
                   ("names", names_s), ("stride", "32".to_string()), ("author", "Vision on Rust".to_string())] {
        let mut e = Pb::default();
        e.str(1, k);
        e.str(2, &v);
        model.msg(14, e);
    }
    std::fs::write(path, model.0)
}
