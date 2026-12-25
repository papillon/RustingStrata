//! NemoChonk's down experts with the weights by column against by row on the Vulkan card: the values, and the time of a
//! decode token's picks and of a prompt chunk's tiles. Random experts from far more VRAM than the card caches.
use rusting_strata::backend::{Backend, Buf};

const ROWS: usize = 768;
const COLS: usize = 4096;
const SIZE: usize = ROWS * COLS / 32 * 17;

struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } }

fn to_cols(src: &[u8]) -> Vec<u8> {
    let (rb, ng) = (COLS / 32 * 17, COLS / 32);
    let mut out = vec![0u8; src.len()];
    for r in 0..ROWS { for g in 0..ng {
        let (b, o) = (&src[r * rb + g * 17..][..17], (r / 128 * ng + g) * 2176);
        let q = r % 128;
        out[o + q] = b[0];
        for c in 0..32 { let v = if c < 16 { b[1 + c] & 15 } else { b[1 + c - 16] >> 4 }; out[o + 128 + 64 * c + q % 64] |= v << (4 * (q / 64)); }
    } }
    out
}
fn up<T: Copy>(g: &dyn Backend, v: &[T]) -> Buf {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) };
    let d = g.alloc(b.len().next_multiple_of(256)).unwrap(); g.htod(b, &d, 0).unwrap(); d
}
fn act(r: &mut Rng, n: usize, keep: u64) -> Vec<f32> { (0..n).map(|_| if r.next() % 1000 < keep { let v = (r.next() % 1000 + 60) as f32 / 1000.0; v * v } else { 0.0 }).collect() }
fn diff(a: &[f32], b: &[f32]) -> (usize, f32) {
    let top = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    (a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count(), a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / top)
}

#[test]
#[ignore]
fn down_by_column_on_the_card() {
    let Ok(vk) = rusting_strata::vulkan::Vk::new(0) else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    println!("{}", g.device());
    let mut r = Rng(5);
    let bank = 512usize;
    let kinds: Vec<Vec<u8>> = (0..4).map(|_| { let mut v: Vec<u8> = (0..SIZE).map(|_| r.next() as u8).collect(); for b in v.chunks_mut(17) { b[0] = 105 + b[0] % 20; } v }).collect();
    let cols: Vec<Vec<u8>> = kinds.iter().map(|k| to_cols(k)).collect();
    let fill = |src: &[Vec<u8>]| { let d = g.alloc(bank * SIZE).unwrap(); for i in 0..bank { g.htod(&src[i % 4], &d, i * SIZE).unwrap(); } g.sync().unwrap(); d };
    let (br, bc) = (fill(&kinds), fill(&cols));
    let tab = |b: &Buf| up(g, &(0..bank).flat_map(|i| [0u64, b.addr() + (i * SIZE) as u64]).collect::<Vec<_>>());
    let (tr, tc) = (tab(&br), tab(&bc));
    let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    // A decode token: `k` picks, each with its own activation.
    for (k, keep) in [(4usize, 90u64), (4, 140), (10, 90), (10, 140), (20, 90), (20, 140)] {
        // E4M3 rows as `quant_f8` leaves them, made here so that a card without 8-bit float matrices runs this too.
        let rows: Vec<u8> = (0..k).flat_map(|_| { let mut v = vec![0u8; 2 * COLS]; for c in 0..COLS { if r.next() % 1000 < keep { v[c] = 0x30 + (r.next() % 0x4A) as u8; v[COLS + c] = (r.next() % 0x28) as u8 | ((r.next() as u8) & 0x80); } } v }).collect();
        let (q, s) = (up(g, &rows), up(g, &(0..k.max(64)).map(|i| 1.0 / (64 + i) as f32).collect::<Vec<_>>()));
        let (yr, yc) = (g.alloc(4 * k * ROWS).unwrap(), g.alloc(4 * k * ROWS).unwrap());
        let slots = up(g, &vec![0i32; k]);
        const N: usize = 64;
        let sets: Vec<Buf> = (0..N).map(|_| { let mut v: Vec<i32> = vec![]; while v.len() < k { let e = (r.next() as usize % bank) as i32; if !v.contains(&e) { v.push(e); } } up(g, &v) }).collect();
        g.sync().unwrap();
        let mut t: [Vec<f64>; 2] = Default::default();
        for rep in 0..24 { for way in [rep % 2, 1 - rep % 2] {
            let t0 = std::time::Instant::now();
            for ids in &sets {
                if way == 0 { g.nemo_experts_1_f8_dev(ROWS, COLS, tr.addr(), ids.addr(), slots.addr(), k, q.addr(), s.addr(), yr.addr(), 1, false, true, 0.0).unwrap(); }
                else { g.nemo_down_cols(ROWS, COLS, tc.addr(), ids.addr(), slots.addr(), k, q.addr(), s.addr(), yc.addr()).unwrap(); }
            }
            g.sync().unwrap();
            if rep >= 4 { t[way].push(t0.elapsed().as_secs_f64() * 1e6 / N as f64); }
        } }
        let (a, b): (Vec<f32>, Vec<f32>) = (g.get(&yc, 0, k * ROWS).unwrap(), g.get(&yr, 0, k * ROWS).unwrap());
        let (n, _) = diff(&a, &b);
        println!("decode, {k} experts, {} % not zero: by row {:.1} us, by column {:.1} us; {n} of {} values differ", keep / 10, med(&mut t[0]), med(&mut t[1]), a.len());
        assert!(n == 0 && b.iter().any(|v| *v != 0.0));
    }
    if !g.moe_f8_ok() { return println!("no 8-bit float matrices: no prompt part") }
    // A prompt chunk's down GEMM: one tile an expert of 128 or 256 rows.
    for big in [false, true] {
        let tb = if big { 256 } else { 128 };
        let n = 200usize;
        let rows = n * tb;
        let x = up(g, &act(&mut r, 1024 * COLS, 140));
        let (q, s, yr, yc) = (g.alloc(rows * 2 * COLS).unwrap(), g.alloc(4 * rows).unwrap(), g.alloc(4 * rows * ROWS).unwrap(), g.alloc(4 * rows * ROWS).unwrap());
        let idx = up(g, &(0..rows).map(|i| (i % 1024) as i32).collect::<Vec<_>>());
        g.quant_f8(x.addr(), COLS, false, idx.addr(), COLS, rows, q.addr(), 2 * COLS, s.addr()).unwrap();
        let tiles = |b: &Buf| up(g, &(0..n).flat_map(|i| [b.addr() + ((i * 7 % bank) * SIZE) as u64, (i * tb) as u64 | (tb as u64) << 32]).collect::<Vec<_>>());
        let (lr, lc) = (tiles(&br), tiles(&bc));
        g.sync().unwrap();
        let mut t: [Vec<f64>; 2] = Default::default();
        for rep in 0..24 { for way in [rep % 2, 1 - rep % 2] {
            let t0 = std::time::Instant::now();
            if way == 0 { g.moe_f8(lr.addr(), n, big, ROWS, COLS, q.addr(), 2 * COLS, s.addr(), 0, yr.addr(), ROWS, None).unwrap(); }
            else { g.moe_f8_cols(lc.addr(), n, big, ROWS, COLS, q.addr(), 2 * COLS, s.addr(), 0, yc.addr(), ROWS).unwrap(); }
            g.sync().unwrap();
            if rep >= 4 { t[way].push(t0.elapsed().as_secs_f64() * 1e3); }
        } }
        let (a, b): (Vec<f32>, Vec<f32>) = (g.get(&yc, 0, rows * ROWS).unwrap(), g.get(&yr, 0, rows * ROWS).unwrap());
        let (d, m) = diff(&a, &b);
        let tf = |ms: f64| (2 * 2 * rows * ROWS * COLS) as f64 / ms / 1e9;
        let (r0, c0) = (med(&mut t[0]), med(&mut t[1]));
        println!("prompt, {n} tiles of {tb} rows: by row {r0:.2} ms ({:.0} TFLOP/s), by column {c0:.2} ms ({:.0}), {:+.1} %; {d} of {} values differ, at most {m:.1e}", tf(r0), tf(c0), 100.0 * (c0 / r0 - 1.0), a.len());
        assert!(d == 0 && b.iter().any(|v| *v != 0.0));
    }
}
