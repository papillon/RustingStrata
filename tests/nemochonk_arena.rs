//! NemoChonk with `--arena` on Vulkan: the routed experts in host memory the GPU copies from, against the mapped file,
//! on a small synthetic model (4 blocks, F32) whose experts do not fit the VRAM budget. Every logit must be the same bit
//! for bit with no home, with room for one expert tensor only (host-visible memory that runs out) and with all of them.
//! With `STRATA_NEMO_FAST=1` a prompt borrows the expert cache once all experts have a home, and other experts are on the card
//! after it. A decode token then runs an expert on the card that the mapped file's run has on the CPU, and the two round
//! differently. The prompt's logits must still be the same bit for bit, those of the decode tokens up to `ROUNDED`.
//! Its own test binary: it opens the process-wide GPU path through the environment.
use rusting_strata::gguf::{Gguf, MoeOptions};
use rusting_strata::nemochonk::forward::{NemoModel, dev_chunk_lent};
#[path = "common/nemo_tiny.rs"]
mod nemo_tiny;
use nemo_tiny::{VOCAB, build};

/// How far the logits of a decode token may be apart (relative L2) when its experts run in other places. On an RX 9070 XT
/// all experts on the card against a quarter of them, without `--arena`, are 9e-7 apart on Vulkan and 5e-4 on HIP.
const ROUNDED: f64 = 2e-3;

fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (x, y)| (d + ((x - y) as f64).powi(2), n + (*y as f64).powi(2)));
    (d / n).sqrt()
}

#[test]
fn arena_keeps_every_bit() {
    let bk = if std::env::var("NEMO_TEST_BACKEND").as_deref() == Ok("hip") { "hip" } else { "vulkan" };
    let Ok(be) = rusting_strata::backend::open(Some(bk), 0) else { return eprintln!("SKIP: no {bk} device") };
    if !matches!(be.alloc_host_mapped(1 << 20), Ok(Some(_))) { return eprintln!("SKIP: no host memory the device copies from in place") }
    drop(be);
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_arena_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    build(&path);
    let g = Gguf::open(&path).unwrap();
    let (mut plain, mut exps, mut one) = (0usize, 0usize, 0usize);
    for t in g.tensors.values() {
        let n = g.bytes(t).len();
        if t.name.contains("_exps") { (exps, one) = (exps + n, n); } else { plain += n; }
    }
    // SAFETY: the only test of this binary; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        // A quarter of the experts fit in VRAM.
        std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9));
    }
    // Two chunks, the second one with experts used by few tokens (on the CPU unless fast), then decode, which swaps cache slots.
    let prompt: Vec<u32> = (0..1100u32).map(|i| (i * i + 7 * i) % VOCAB as u32).collect();
    // The logits after the prompt and after each decode token, and whether the prompt borrowed the expert cache.
    let run = |g: &Gguf, arena: Option<usize>| -> (usize, Vec<Vec<f32>>, bool) {
        let lent = dev_chunk_lent();
        let mut m = arena.map_or_else(|| NemoModel::new(g), |cap| NemoModel::with_arena(g, cap)).unwrap();
        let homes = m.arena_tensors();
        let mut logits = vec![m.prefill(&prompt).unwrap()];
        for t in 0..24 { logits.push(m.step(t * 5 % VOCAB as u32).unwrap()); }
        drop(m);
        rusting_strata::deepseek::mat::dev_free();
        (homes, logits, dev_chunk_lent() > lent)
    };
    for fast in [false, true] {
        // SAFETY: as above; no model is loaded. Fast, every expert of a prompt runs on the card: the CPU would round differently.
        unsafe {
            std::env::set_var("STRATA_NEMO_FAST", if fast { "1" } else { "0" });
            std::env::set_var("STRATA_NEMO_CPUMIN", if fast { "0" } else { "24" });
        }
        let (n, want, lent) = run(&g, None);
        assert!(n == 0 && !lent, "no --arena, no homes");
        assert!(want.iter().flatten().all(|v| v.is_finite()));
        let same = |got: &[Vec<f32>], lent: bool, what: &str| {
            assert!(got.len() == want.len());
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let bits = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(bits || lent && i > 0 && apart(a, b) <= ROUNDED, "{bk}, fast {fast}, {what}: the logits after decode token {i} (0: the prompt) are {:.1e} from the mapped file's", apart(a, b));
            }
            if lent { eprintln!("{bk}, {what}: decode up to {:.1e} from the mapped file's", got.iter().zip(&want).map(|(a, b)| apart(a, b)).fold(0.0, f64::max)); }
        };
        // Only all the homes together change what the fast mode does.
        for (cap, homes) in [(one - 1, 0), (one * 3 / 2, 1), (usize::MAX, 6)].into_iter().skip(if fast { 2 } else { 0 }) {
            let (n, got, lent) = run(&g, Some(cap));
            assert_eq!(n, homes, "expert tensors in host memory with a cap of {cap} bytes");
            assert_eq!(lent, fast && homes == 6, "{bk}, fast {fast}, {homes} homes: the prompt borrowed the expert cache");
            same(&got, lent, &format!("cap {cap}"));
        }
        if fast { break; }
        // `--arena` with the file in anonymous memory first, and as the engine opens it for such a card, the file only mapped. It
        // stays readable after the experts left it.
        for arena_moves in [false, true] {
            let ga = Gguf::open_with_moe_options(&path, MoeOptions { arena: true, arena_moves, ..Default::default() }).unwrap();
            if arena_moves { assert!(ga.anon_spans().is_empty(), "the file was read into RAM"); }
            let (n, got, lent) = run(&ga, None);
            if arena_moves || cfg!(target_os = "linux") { assert_eq!(n, 6); }
            same(&got, lent, &format!("--arena, arena_moves {arena_moves}"));
            for t in g.tensors.values() { assert!(g.bytes(t) == ga.bytes(&ga.tensors[&t.name]), "{}", t.name); }
        }
    }
    drop(g);
    let _ = std::fs::remove_dir_all(&dir);
}
