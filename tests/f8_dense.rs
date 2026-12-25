//! `GgmlType::MXFP8Tiles` against the MXFP8 kernels: the GEMV up to rounding, the GEMM within E4M3's rounding of x.
use rusting_strata::{backend::{Backend, Buf}, quant::{GgmlType, mxfp8_tiles}, weights::Tensor};
#[test]
fn tiles_match_the_rows() {
    let Ok(vk) = rusting_strata::vulkan::Vk::new(0) else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    if !g.mxfp8_tiles_ok() { return eprintln!("SKIP: no 8-bit float cooperative matrices"); }
    let mut s = 7u64; let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    for (rows, cols) in [(256usize, 3072usize), (4096, 3072), (3072, 12288), (128, 128)] {
        let mut mx = vec![0u8; rows * cols / 32 * 33];
        for b in mx.chunks_exact_mut(33) { b[0] = 112 + (rnd() % 4) as u8; for q in &mut b[1..] { *q = (rnd() % 120) as u8 | (rnd() as u8 & 0x80); } }
        let a = g.upload(&Tensor { ty: GgmlType::MXFP8, cols, rows, data: &mx, scale: 1.0 }).unwrap();
        let b = g.upload(&Tensor { ty: GgmlType::MXFP8Tiles, cols, rows, data: &mxfp8_tiles(&mx, rows, cols), scale: 1.0 }).unwrap();
        for n in [1usize, 4, 5, 300, 3000] {
            // Two inputs in the same buffer one after the other, then a second matrix call on the same: the kept rows of x.
            let x = g.alloc(4 * n * cols).unwrap();
            let run = |t, y: &Buf| if n <= 4 { g.gemvn(t, x.addr(), cols, y.addr(), rows, n).unwrap() } else { g.gemm_dense(t, n, x.addr(), cols, y.addr(), rows, 0).unwrap() };
            for pass in 0..2 {
                let xv: Vec<f32> = (0..n * cols).map(|_| (0..4).map(|_| (rnd() % 1001) as f32 / 500.0 - 1.0).sum::<f32>()).collect();
                g.put(&xv, &x, 0).unwrap();
                let (ya, yb, yc) = (g.alloc(4 * n * rows).unwrap(), g.alloc(4 * n * rows).unwrap(), g.alloc(4 * n * rows).unwrap());
                run(&a, &ya); run(&b, &yb); run(&b, &yc);
                let get = |y: &Buf| g.get::<f32>(y, 0, n * rows).unwrap();
                let (va, vb) = (get(&ya), get(&yb));
                assert!(vb.iter().all(|v| v.is_finite()) && vb == get(&yc), "{rows} x {cols}, {n}: second call");
                let e = (va.iter().zip(&vb).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / va.iter().map(|p| (*p as f64).powi(2)).sum::<f64>()).sqrt();
                println!("{rows} x {cols}, {n} rows, pass {pass}: {e:.2e}");
                assert!(e < if n <= 4 { 2e-3 } else { 4e-2 }, "{rows} x {cols}, {n} rows, pass {pass}: {e:.2e}");
            }
        }
    }
}
