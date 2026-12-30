mod common;
use rusting_strata::{backend::{Backend, GpuTensor}, quant::GgmlType};

fn vals(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| (((i * 7919 + seed * 104729) % 2003) as f32 - 1001.0) / 1001.0 * scale).collect()
}

fn same(what: &str, a: &[f32], b: &[f32]) {
    let m = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits());
    assert!(m.is_none() && a.len() == b.len(), "{what}: first mismatch at {m:?}");
}

/// Vulkan's fused hyper-connection kernels (`hc_write_norm`: hc_write + per-stream norms + quantization for the GEMV; `hc_mix_q`)
/// must give the unfused sequence's results bit for bit: r, xn, the cleared out and its tickets, the
/// quantized xn (through the Q4_K GEMV that reads it) and the quantized mix. No model file needed.
#[test]
fn hc_fused_match_unfused() {
    let gpu = common::vk_new().expect("Vulkan device required for this regression test");
    let g: &dyn Backend = &gpu;
    let eps = 1e-6f32;
    for (n, hc, nt) in [(2048usize, 4usize, 1usize), (2048, 4, 3), (512, 4, 5), (256, 2, 2), (1024, 3, 1)] {
        let d = hc * n;
        let r0 = vals(nt * d, 1, 3.0);
        let o0 = vals(nt * n, 2, 0.5);
        let inj = common::up(g, &vals(nt * hc, 3, 2.0));
        let w = common::up(g, &vals(d, 4, 1.5));
        let rows = 64;
        let raw = include_bytes!("fixtures/Q4_K.raw");
        let wt: Vec<u8> = raw.iter().copied().cycle().take(GgmlType::Q4K.row_bytes(d as u64) * rows).collect();
        let wt = GpuTensor::new(GgmlType::Q4K, rows, d, common::up(g, &wt));
        for pre in [false, true] {
            for clear in [false, true] {
                if !pre && clear { continue; }
                // Unfused: hc_write, one rms_norm a stream, quant_xq, GEMV of the quantized norms.
                let (r, out) = (common::up(g, &r0), common::up(g, &o0));
                let xn = g.zeros::<f32>(nt * d).unwrap();
                if pre { g.hc_write(r.addr(), out.addr(), inj.addr(), n, hc, nt, clear).unwrap(); }
                for s in 0..hc {
                    let o = 4 * (s * n) as u64;
                    g.rms_norm(r.addr() + o, d, w.addr() + o, xn.addr() + o, d, n, nt, eps).unwrap();
                }
                let xq = g.zeros::<u8>(nt * d * 9 / 8).unwrap();
                g.quant_xq(xn.addr(), d, d, nt, xq.addr()).unwrap();
                let y = g.zeros::<f32>(nt * rows).unwrap();
                g.gemvq(&wt, xn.addr(), d, xq.addr(), y.addr(), rows, nt).unwrap();
                let want = (common::down::<f32>(g, &r), common::down::<f32>(g, &out), common::down::<f32>(g, &xn), common::down::<f32>(g, &y));
                // Fused, through each entry point.
                for entry in 0..2 {
                    let what = format!("n {n} hc {hc} nt {nt} pre {pre} clear {clear} entry {entry}");
                    let (r, out) = (common::up(g, &r0), common::up(g, &o0));
                    let xn = g.zeros::<f32>(nt * d).unwrap();
                    let cnt = g.zeros::<u32>(nt).unwrap();
                    // Entry 0 asks the norm for the quantized xn (where `hc_norm_xq` says it writes it), entry 1 does not.
                    let xqb = g.zeros::<u8>(nt * d * 9 / 8).unwrap();
                    let q = if entry == 0 && g.hc_norm_xq(n) { xqb.addr() } else { 0 };
                    if pre { g.hc_write_norm(r.addr(), out.addr(), inj.addr(), w.addr(), xn.addr(), n, hc, nt, clear, eps, cnt.addr(), q).unwrap(); }
                    else { g.rms_norm_streams(r.addr(), w.addr(), xn.addr(), n, hc, nt, eps, q).unwrap(); }
                    same(&format!("{what} r"), &common::down::<f32>(g, &r), &want.0);
                    same(&format!("{what} out"), &common::down::<f32>(g, &out), &want.1);
                    same(&format!("{what} xn"), &common::down::<f32>(g, &xn), &want.2);
                    assert!(common::down::<u32>(g, &cnt).iter().all(|&c| c == 0), "{what}: tickets not reset");
                    if entry == 0 && n % 256 == 0 {
                        assert!(q != 0, "{what}: not quantized");
                        let y = g.zeros::<f32>(nt * rows).unwrap();
                        g.gemvq(&wt, xn.addr(), d, q, y.addr(), rows, nt).unwrap();
                        same(&format!("{what} gemv of xq"), &common::down::<f32>(g, &y), &want.3);
                    }
                }
            }
        }
        // hc_mix_q against hc_mix + quant_xq.
        let xn = common::up(g, &vals(nt * d, 5, 1.0));
        let gg = common::up(g, &vals(nt * d, 6, 4.0));
        let (o1, o2) = (g.zeros::<f32>(nt * n).unwrap(), g.zeros::<f32>(nt * n).unwrap());
        let (q1, q2) = (g.zeros::<u8>(nt * n * 9 / 8).unwrap(), g.zeros::<u8>(nt * n * 9 / 8).unwrap());
        g.hc_mix(xn.addr(), gg.addr(), o1.addr(), n, hc, nt).unwrap();
        g.quant_xq(o1.addr(), n, n, nt, q1.addr()).unwrap();
        g.hc_mix_q(xn.addr(), gg.addr(), o2.addr(), n, hc, nt, q2.addr()).unwrap();
        same(&format!("hc_mix n {n} hc {hc} nt {nt}"), &common::down::<f32>(g, &o2), &common::down::<f32>(g, &o1));
        assert!(common::down::<u8>(g, &q2) == common::down::<u8>(g, &q1), "hc_mix_q n {n} hc {hc} nt {nt}: xq differs");
    }
}
