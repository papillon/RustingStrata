//! NemoChonk's decode on the card on synthetic GGUFs built in memory: stored MXFP8 tensors, MXFP4 experts over an address
//! table and with the experts chosen on the card (`STRATA_NEMO_DEVROUTE`), the MTP draft block on the host and on the
//! card, and a checkpoint with drafts. The prompt path has its tests in `nemochonk_forward.rs`.
//! The tests set process-wide environment variables: run them one at a time.
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::forward::NemoModel;
use std::collections::HashMap;
use std::io::Write;

const N: usize = 256;
const VOCAB: usize = 96;
/// Recurrent layers: heads, state width, value width (the shapes the loader insists on).
const NH_GDP: usize = 2;
const DK: usize = 128;
const DV: usize = 64;
/// Attention: query heads of `HD` on one K/V head; indexer heads of `ID`, top-k.
const NH: usize = 16;
const HD: usize = 64;
const IH: usize = 4;
const ID: usize = 128;
const TOP: usize = 2048;
/// Experts, used a token, expert width, latent width; the dense FFN width.
const NE: usize = 8;
const NUSED: usize = 2;
const NFE: usize = 128;
const LAT: usize = 64;
const NF: usize = 512;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// The routed experts' weight type of the synthetic models.
#[derive(Clone, Copy, PartialEq)]
enum Exps { F32, Mxfp4, Iq2Xxs }

/// The same model with MXFP4 routed experts (`nemo_experts_1_f8`'s weight type).
fn build_mxfp4(path: &std::path::Path) { build_impl(path, 7, Exps::Mxfp4, NE, NUSED, LAT, NFE, 0, false) }

/// `build_with` without a change to the weights.
#[allow(clippy::too_many_arguments)]
fn build_impl(path: &std::path::Path, seed0: u64, exps: Exps, ne: usize, nused: usize, lat: usize, nfe: usize, mx8_mode: u8, mtp: bool) {
    build_with(path, seed0, exps, ne, nused, lat, nfe, mx8_mode, mtp, &HashMap::new())
}

/// MXFP4 experts with the real NemoChonk shapes: latent 768, expert width 1024, 12 experts, 10 picks.
fn build_mxfp4_wide(path: &std::path::Path) { build_impl(path, 7, Exps::Mxfp4, 12, 10, 768, 1024, 0, false) }

/// A small model whose target matrices are stored MXFP8 (mode 1, type 141) or BF16 holding the same dequantized values
/// (mode 2, repacked at load by the exact grid check).
fn build_mx8(path: &std::path::Path, mode: u8) { build_impl(path, 7, Exps::F32, NE, NUSED, LAT, NFE, mode, false) }

/// The MXFP4 model with a fifth block after the trunk as its MTP draft block (`nextn_predict_layers = 1`).
fn build_mtp(path: &std::path::Path) { build_impl(path, 7, Exps::Mxfp4, NE, NUSED, LAT, NFE, 0, true) }

fn mx8_target(name: &str) -> bool {
    if name == "output.weight" { return true; }
    let Some(stem) = name.strip_prefix("blk.").and_then(|r| r.split_once('.').map(|x| x.1)) else { return false };
    matches!(stem, "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_gate.weight" | "attn_output.weight"
        | "indexer.attn_q_b.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" | "ffn_up.weight" | "ffn_down.weight")
}

/// Target bytes for `mode` 1 (stored MXFP8) or 2 (BF16 of the same dequantized values): (type, bytes).
fn mx8_bytes(vals: &[f32], dims: &[u64], mode: u8) -> (u32, Vec<u8>) {
    let bf: Vec<u8> = vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
    let mut q = vec![0u8; bf.len() / 64 * 33];
    assert!(rusting_strata::quant::bf16_blocks_to_mxfp8_lossy(&bf, &mut q), "target row width");
    if mode == 1 { return (141, q); }
    let (cols, rows) = (dims[0] as usize, vals.len() / dims[0] as usize);
    let rb = cols / 32 * 33;
    let mut out = Vec::with_capacity(vals.len() * 2);
    let mut row = vec![0f32; cols];
    for r in 0..rows {
        rusting_strata::quant::dequant_row(rusting_strata::quant::GgmlType::MXFP8, &q[r * rb..(r + 1) * rb], &mut row);
        for &v in &row { out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes()); }
    }
    (30, out)
}

/// IQ2_XXS bytes of `vals`: per 256-value block the f16 scale from the values' RMS, then 64 random bytes (grid
/// indexes, sign bits and per-sub-block scales; every grid point is finite).
fn iq2xxs(vals: &[f32]) -> Vec<u8> {
    let rms = (vals.iter().map(|v| v * v).sum::<f32>() / vals.len() as f32).sqrt().max(1e-2);
    let d = half::f16::from_f32(rms / 32.0).to_le_bytes();
    let mut s = 0x9e3779b97f4a7c15u64;
    (0..vals.len() / 256).flat_map(|_| {
        let mut b = [0u8; 66];
        b[0..2].copy_from_slice(&d);
        for x in &mut b[2..] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *x = s as u8; }
        b
    }).collect()
}

/// MXFP4 bytes of `vals`: per 32-value block the E8M0 exponent `e`, then 16 bytes with codes j (low) and j + 16 (high)
/// of the E2M1 grid times 2^(e - 127).
fn mxfp4(vals: &[f32]) -> Vec<u8> {
    let grid = [0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut out = Vec::with_capacity(vals.len() / 32 * 17);
    for blk in vals.chunks_exact(32) {
        let mx = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let e = (if mx == 0.0 { 0 } else { (mx / 6.0).log2().ceil() as i32 + 127 }).clamp(1, 254) as u32;
        let d = 2f32.powi(e as i32 - 127);
        out.push(e as u8);
        let mut b = [0u8; 16];
        for (i, &v) in blk.iter().enumerate() {
            let a = (v.abs() / d).min(6.0);
            let mut best = 0usize;
            for j in 1..8 { if (grid[j] - a).abs() < (grid[best] - a).abs() { best = j; } }
            let code = best as u8 | if v < 0.0 { 8 } else { 0 };
            if i < 16 { b[i] |= code; } else { b[i - 16] |= code << 4; }
        }
        out.extend_from_slice(&b);
    }
    out
}

fn build_with(path: &std::path::Path, seed0: u64, exps: Exps, ne: usize, nused: usize, lat: usize, nfe: usize, mx8_mode: u8, mtp: bool, add: &HashMap<String, Vec<f32>>) {
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut key = |buf: &mut Vec<u8>, k: &str, ty: u32| { write_str(buf, &format!("nemochonk.{k}")); buf.extend_from_slice(&ty.to_le_bytes()); n_kv += 1; };
    let n_block = 4 + mtp as usize;
    write_str(&mut kv, "general.architecture");
    kv.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut kv, "nemochonk");
    let mut n_kv0 = 1u64;
    for (k, v) in [("block_count", n_block as u32), ("context_length", 32768), ("embedding_length", N as u32), ("attention.head_count", NH as u32),
                   ("attention.key_length", HD as u32), ("expert_count", ne as u32), ("expert_used_count", nused as u32),
                   ("expert_shared_count", 1), ("expert_gating_func", 2), ("expert_weights_norm", 1), ("moe_latent_size", lat as u32),
                   ("attention.indexer.head_count", IH as u32), ("attention.indexer.key_length", ID as u32), ("attention.indexer.top_k", TOP as u32),
                   ("ssm.group_count", NH_GDP as u32), ("ssm.state_size", DK as u32), ("ssm.inner_size", (NH_GDP * DV) as u32),
                   ("ssm.conv_kernel", 4), ("ssm.time_step_rank", NH_GDP as u32), ("hyper_connection.count", 3)] {
        key(&mut kv, k, 4);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    if mtp {
        key(&mut kv, "nextn_predict_layers", 4);
        kv.extend_from_slice(&1u32.to_le_bytes());
    }
    for (k, v) in [("attention.layer_norm_rms_epsilon", 1e-5f32), ("attention.layer_norm_epsilon", 1e-6), ("expert_weights_scale", 2.5)] {
        key(&mut kv, k, 6);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    let mut kv_layers = vec![0u32, 1, 0, 1];
    let mut ff_layers = vec![NF as u32, 0, 0, 0];
    let mut fe_layers = vec![0u32, nfe as u32, nfe as u32, nfe as u32];
    if mtp { kv_layers.push(1); ff_layers.push(0); fe_layers.push(nfe as u32); }
    for (k, v) in [("attention.head_count_kv", kv_layers), ("feed_forward_length", ff_layers), ("expert_feed_forward_length", fe_layers)] {
        key(&mut kv, k, 9);
        kv.extend_from_slice(&(n_block as u32).to_le_bytes());
        kv.extend_from_slice(&(n_block as u64).to_le_bytes());
        for x in v { kv.extend_from_slice(&x.to_le_bytes()); }
    }
    key(&mut kv, "router_bias_space", 8);
    write_str(&mut kv, "score");
    n_kv0 += n_kv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut seed = seed0;
    // Uniform values of `scale` around `bias`.
    let mut t = |name: String, dims: &[usize], scale: f32, bias: f32| {
        let len: usize = dims.iter().product();
        let vals = (0..len).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            bias + scale * ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
        }).collect();
        tensors.push((name, dims.iter().map(|&d| d as u64).collect(), vals));
    };
    let w = |fan_in: usize| 1.7 / (fan_in as f32).sqrt();
    t("token_embd.weight".into(), &[N, VOCAB], 1.0, 0.0);
    t("output_norm.weight".into(), &[N], 0.1, 1.0);
    t("output.weight".into(), &[N, VOCAB], w(N), 0.0);
    t("hc_head_read.weight".into(), &[3], 1.0, 0.0);
    for il in 0..n_block {
        let b = |n: &str| format!("blk.{il}.{n}");
        let draft = il == 4;
        t(b("attn_norm.weight"), &[N], 0.1, 1.0);
        t(b("ffn_norm.weight"), &[N], 0.1, 1.0);
        if !draft {
            for site in ["attn", "ffn"] {
                t(b(&format!("hc_{site}_read.weight")), &[3], 1.0, 0.0);
                t(b(&format!("hc_{site}_write.weight")), &[3], 1.0, 0.0);
                t(b(&format!("hc_{site}_mix.weight")), &[3, 3], 0.5, 0.3);
            }
        }
        if draft || il % 2 == 1 {
            t(b("attn_q.weight"), &[N, NH * HD], w(N), 0.0);
            t(b("attn_k.weight"), &[N, HD], w(N), 0.0);
            t(b("attn_v.weight"), &[N, HD], w(N), 0.0);
            t(b("attn_output.weight"), &[NH * HD, N], w(NH * HD), 0.0);
            t(b("indexer.attn_k.weight"), &[N, ID], w(N), 0.0);
            t(b("indexer.attn_q_b.weight"), &[N, IH * ID], w(N), 0.0);
            t(b("indexer.proj.weight"), &[N, IH], w(N), 0.0);
            t(b("indexer.q_norm.weight"), &[N], 0.1, 1.0);
            t(b("indexer.q_norm.bias"), &[N], 0.1, 0.0);
            t(b("indexer.k_norm.weight"), &[ID], 0.1, 1.0);
            t(b("indexer.k_norm.bias"), &[ID], 0.1, 0.0);
        } else {
            // Block 2's q and k projections are so small that the conv's q and k have a norm of about 1e-3.
            let qk = if il == 2 { 1e-5 } else { w(N) };
            let ch = NH_GDP * (DK + 3 * (DK + DV));
            t(b("attn_q.weight"), &[N, NH_GDP * DK], qk, 0.0);
            t(b("attn_k.weight"), &[N, 3 * NH_GDP * DK], qk, 0.0);
            t(b("attn_v.weight"), &[N, 3 * NH_GDP * DV], w(N), 0.0);
            t(b("attn_gate.weight"), &[N, NH_GDP * DV], w(N), 0.0);
            t(b("attn_output.weight"), &[NH_GDP * DV, N], w(NH_GDP * DV), 0.0);
            t(b("ssm_alpha.weight"), &[N, NH_GDP], w(N), 0.0);
            t(b("ssm_beta.weight"), &[N, 3 * NH_GDP], w(N), 0.0);
            t(b("ssm_conv1d.weight"), &[4, ch], 0.5, 0.0);
            t(b("ssm_a.weight"), &[NH_GDP], 0.3, -1.0);
            t(b("ssm_dt.bias"), &[NH_GDP], 0.5, -2.0);
            t(b("ssm_norm.weight"), &[NH_GDP * DV], 0.1, 1.0);
        }
        if il == 0 {
            t(b("ffn_up.weight"), &[N, NF], w(N), 0.0);
            t(b("ffn_down.weight"), &[NF, N], w(NF), 0.0);
        } else {
            if !draft { t(b("hc_moe_read.weight"), &[3], 1.0, 0.0); }
            t(b("ffn_pre_exp_norm.weight"), &[N], 0.1, 1.0);
            t(b("ffn_gate_inp.weight"), &[N, ne], 3.0 * w(N), 0.0);
            t(b("exp_probs_b.bias"), &[ne], 0.05, 0.0);
            t(b("ffn_latent_down.weight"), &[N, lat], w(N), 0.0);
            t(b("ffn_latent_up.weight"), &[lat, N], w(lat), 0.0);
            t(b("ffn_routed_norm.weight"), &[lat], 0.1, 1.0);
            t(b("ffn_up_exps.weight"), &[lat, nfe, ne], w(lat), 0.0);
            t(b("ffn_down_exps.weight"), &[nfe, lat, ne], w(nfe), 0.0);
            t(b("ffn_up_shexp.weight"), &[N, nfe], w(N), 0.0);
            t(b("ffn_down_shexp.weight"), &[nfe, N], w(nfe), 0.0);
        }
    }
    if mtp {
        let b = |n: &str| format!("blk.4.{n}");
        t(b("nextn.eh_proj.weight"), &[2 * N, N], w(2 * N), 0.0);
        t(b("nextn.enorm.weight"), &[N], 0.1, 1.0);
        t(b("nextn.hnorm.weight"), &[N], 0.1, 1.0);
        t(b("nextn.shared_head_norm.weight"), &[N], 0.1, 1.0);
    }
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv0.to_le_bytes());
    hdr.extend_from_slice(&kv);
    let mut data = Vec::new();
    for (name, dims, vals) in &tensors {
        data.resize(data.len().next_multiple_of(32), 0);
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        let is_exps = name.contains("_exps");
        let target8 = mx8_mode != 0 && !is_exps && mx8_target(name);
        let (ty, raw): (u32, Vec<u8>) = if let Some(d) = add.get(name) {
            // The stored values plus the change, exact in F32.
            let mut v = vals.clone();
            if target8 {
                let (_, q) = mx8_bytes(vals, dims, 1);
                let cols = dims[0] as usize;
                for (r, o) in v.chunks_exact_mut(cols).enumerate() {
                    rusting_strata::quant::dequant_row(rusting_strata::quant::GgmlType::MXFP8, &q[r * (cols / 32 * 33)..(r + 1) * (cols / 32 * 33)], o);
                }
            }
            (0, v.iter().zip(d).flat_map(|(v, d)| (v + d).to_le_bytes()).collect())
        } else if exps == Exps::Iq2Xxs && is_exps {
            (16, iq2xxs(vals))
        } else if exps == Exps::Mxfp4 && is_exps {
            (39, mxfp4(vals))
        } else if target8 {
            mx8_bytes(vals, dims, mx8_mode)
        } else {
            (0, vals.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(&raw);
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

/// The tests set process-wide environment variables: run them one at a time.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn toks(n: usize, seed: usize) -> Vec<u32> { (0..n).map(|i| ((i * 37 + seed * 11 + i / 7) % VOCAB) as u32).collect() }

/// Stored MXFP8 tensors (type 141) load and run on the CPU and on Vulkan; the same dequantized values stored as BF16
/// and repacked at load by the exact grid check must produce bit-identical logits. The CPU run is a child process, so
/// it opens no GPU path in this binary.
#[test]
fn stored_mxfp8_loads_on_cpu_and_vulkan() {
    if std::env::var_os("NEMO_TEST_CPU_MXFP8").is_some() {
        // SAFETY: this child process sets these before any model or GPU path opens.
        unsafe {
            std::env::set_var("STRATA_DS_GPU", "0");
            std::env::remove_var("STRATA_DS_BACKEND");
            std::env::remove_var("STRATA_NEMO_NOFP8");
            std::env::remove_var("STRATA_NEMO_DEVROUTE");
            std::env::remove_var("STRATA_NEMO_EARLYMOE");
        }
        let dir = std::env::temp_dir().join(format!("strata_nemochonk_mx8_cpu_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (ps, pr) = (dir.join("stored.gguf"), dir.join("ref.gguf"));
        build_mx8(&ps, 1);
        build_mx8(&pr, 2);
        let gs = Gguf::open(&ps).unwrap();
        let gr = Gguf::open(&pr).unwrap();
        assert_eq!(gs.tensors["output.weight"].ty, 141);
        assert_eq!(gs.tensors["blk.0.attn_q.weight"].ty, 141);
        assert_eq!(gr.tensors["output.weight"].ty, 30);
        assert_eq!(gs.tensors["output.weight"].dims, gr.tensors["output.weight"].dims);
        let mut ms = NemoModel::new(&gs).unwrap();
        let mut mr = NemoModel::new(&gr).unwrap();
        assert!(rusting_strata::deepseek::mat::dev_info().is_none());
        ms.reset(); mr.reset();
        let a = ms.prefill(&toks(2300, 5)).unwrap();
        let b = mr.prefill(&toks(2300, 5)).unwrap();
        let diff = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("stored MXFP8 CPU prefill: {diff} of {} logits differ, max {max:e}", a.len());
        assert_eq!(diff, 0, "stored MXFP8 CPU prefill differs from the load-time repack");
        let (a, b) = (ms.step(11).unwrap(), mr.step(11).unwrap());
        assert_eq!(a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count(), 0, "stored MXFP8 CPU decode differs");
        eprintln!("stored MXFP8 CPU matches the load-time repack");
        drop(ms); drop(mr); drop(gs); drop(gr);
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "stored_mxfp8_loads_on_cpu_and_vulkan", "--nocapture"])
        .env("NEMO_TEST_CPU_MXFP8", "1").env("STRATA_DS_GPU", "0").env_remove("STRATA_DS_BACKEND")
        .output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    eprintln!("{err}");
    assert!(out.status.success() && err.contains("stored MXFP8 CPU matches the load-time repack"), "the CPU stored-MXFP8 run failed");
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    // SAFETY: before the GPU path opens in this process, ENV_LOCK held.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::remove_var("STRATA_NEMO_NOFP8");
        std::env::remove_var("STRATA_NEMO_DEVROUTE");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_mx8_gpu_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (ps, pr) = (dir.join("stored.gguf"), dir.join("ref.gguf"));
    build_mx8(&ps, 1);
    build_mx8(&pr, 2);
    let gs = Gguf::open(&ps).unwrap();
    let gr = Gguf::open(&pr).unwrap();
    assert_eq!(gs.tensors["output.weight"].ty, 141);
    let mut ms = NemoModel::new(&gs).unwrap();
    let mut mr = NemoModel::new(&gr).unwrap();
    ms.reset(); mr.reset();
    let a = ms.prefill(&toks(2300, 5)).unwrap();
    let b = mr.prefill(&toks(2300, 5)).unwrap();
    let diff = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    eprintln!("stored MXFP8 Vulkan prefill: {diff} of {} logits differ, max {max:e}", a.len());
    assert_eq!(diff, 0, "stored MXFP8 Vulkan prefill differs from the load-time repack");
    let (a, b) = (ms.step(11).unwrap(), mr.step(11).unwrap());
    assert_eq!(a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count(), 0, "stored MXFP8 Vulkan decode differs");
    let fell = rusting_strata::nemochonk::forward::cpu_fallbacks();
    assert!(fell.is_empty(), "stored MXFP8 Vulkan prefill ran {fell:?} on the CPU");
    eprintln!("stored MXFP8 Vulkan matches the load-time repack");
    drop(ms); drop(mr); drop(gs); drop(gr);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The MXFP4 decode experts over an address table (`STRATA_NEMO_EXPERT_GEMV`, `nemo_experts_1_f8`) and with the
/// experts chosen on the card (`STRATA_NEMO_DEVROUTE`) against the same token through `moe_f8` tiles
/// (`STRATA_NEMO_EARLYMOE` all): the logits must agree.
#[test]
fn mxfp4_experts_match_tiles() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_EARLYMOE", "1");
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_mx_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_mxfp4.gguf");
    build_mxfp4(&path);
    let g = Gguf::open(&path).unwrap();
    let child = std::env::var_os("NEMO_TEST_DEVROUTE").is_some();
    if child {
        // A tight expert budget (half the experts' bytes): some picks are resident, the others go through the mailbox
        // to the CPU worker, and the admission between tokens swaps slots and patches the tables.
        let (mut plain, mut exps) = (0usize, 0usize);
        for t in g.tensors.values() {
            if t.name.contains("_exps") { exps += g.bytes(t).len() }
            else if t.dims.len() == 2 && t.name != "token_embd.weight" { plain += g.bytes(t).len() }
        }
        eprintln!("tiny MXFP4: plain 2D {plain} bytes, experts {exps} bytes, budget {}", plain + exps / 2);
        // SAFETY: before the GPU path opens.
        unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) };
    }
    let mut m = NemoModel::new(&g).unwrap();
    let steps = |m: &mut NemoModel, dev: bool| {
        // In the child: budget and device set before the first model; the parent's model ran with the plain budget.
        unsafe {
            if dev { std::env::set_var("STRATA_NEMO_DEVROUTE", "1"); std::env::remove_var("STRATA_NEMO_NOADMIT"); std::env::remove_var("STRATA_NEMO_EXPERT_GEMV"); }
            else { std::env::remove_var("STRATA_NEMO_DEVROUTE"); std::env::set_var("STRATA_NEMO_NOADMIT", "1"); std::env::remove_var("STRATA_NEMO_EXPERT_GEMV"); }
        }
        m.reset();
        m.prefill(&toks(2300, 5)).unwrap();
        [m.step(11).unwrap(), m.step(12).unwrap(), m.step(13).unwrap(), m.step(14).unwrap()]
    };
    if !child {
        let step = |m: &mut NemoModel, gemv: bool, dev: bool| {
            unsafe {
                if gemv { std::env::set_var("STRATA_NEMO_EXPERT_GEMV", "1") } else { std::env::remove_var("STRATA_NEMO_EXPERT_GEMV") }
                if dev { std::env::set_var("STRATA_NEMO_DEVROUTE", "1") } else { std::env::remove_var("STRATA_NEMO_DEVROUTE") }
            }
            m.reset();
            m.prefill(&toks(2300, 5)).unwrap();
            m.step(11).unwrap()
        };
        let before = rusting_strata::deepseek::mat::EXPERT_GEMV.load(std::sync::atomic::Ordering::Relaxed);
        let gemv = step(&mut m, true, false);
        let calls = rusting_strata::deepseek::mat::EXPERT_GEMV.load(std::sync::atomic::Ordering::Relaxed) - before;
        assert!(calls > 0, "the address-table kernel did not run");
        let tiles = step(&mut m, false, false);
        let range = tiles.iter().cloned().fold(f32::MIN, f32::max) - tiles.iter().cloned().fold(f32::MAX, f32::min);
        let diff = gemv.iter().zip(&tiles).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("MXFP4 decode experts: GEMV against tiles max diff {diff:.8} of a logit range {range:.3} ({calls} calls)");
        assert!(diff <= 0.002 * range, "GEMV and tile paths differ by {diff} (range {range})");
        let before = rusting_strata::nemochonk::forward::devroute_layers();
        let dev = step(&mut m, false, true);
        let layers = rusting_strata::nemochonk::forward::devroute_layers() - before;
        assert!(layers > 0, "the device-route layers did not run");
        let diff = dev.iter().zip(&tiles).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("MXFP4 decode experts: device route against tiles max diff {diff:.8} of a logit range {range:.3} ({layers} layers)");
        assert!(diff <= 0.002 * range, "device route and tile paths differ by {diff} (range {range})");
        unsafe { std::env::remove_var("STRATA_NEMO_DEVROUTE") };
        // The mixed case in a child process (the budget is fixed when the GPU path opens).
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "mxfp4_experts_match_tiles", "--nocapture"]).env("NEMO_TEST_DEVROUTE", "1").output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        eprintln!("{err}");
        assert!(out.status.success() && err.contains("mixed"), "the mixed-budget run failed");
    } else {
        let tiles = steps(&mut m, false);
        let before = rusting_strata::nemochonk::forward::devroute_picks();
        let before_l = rusting_strata::nemochonk::forward::devroute_layers();
        let dev = steps(&mut m, true);
        let layers = rusting_strata::nemochonk::forward::devroute_layers() - before_l;
        let after = rusting_strata::nemochonk::forward::devroute_picks();
        let (cpu, all) = (after.0 - before.0, after.1 - before.1);
        eprintln!("MXFP4 decode experts: mixed device route: {layers} layers, {cpu} of {all} picks on the CPU");
        assert!(layers > 0 && all > 0, "the device route did not run");
        assert!(cpu > 0 && cpu < all, "the mixed run had {cpu} of {all} picks on the CPU");
        for (i, (a, b)) in dev.iter().zip(&tiles).enumerate() {
            let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
            let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            eprintln!("MXFP4 decode experts: mixed device route token {i}: max diff {diff:.8} of {range:.3}");
            assert!(diff <= 0.002 * range, "mixed device route and tiles differ on token {i} by {diff} (range {range})");
        }
        unsafe { std::env::set_var("STRATA_NEMO_NOADMIT", "1"); std::env::remove_var("STRATA_NEMO_DEVROUTE"); }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The device route with the real NemoChonk expert shapes (latent 768, expert width 1024, 12 experts, 10 picks) on the
/// small MXFP4 model, in a child process (its own expert budget): a mixed residency with the CPU worker and the
/// admission between tokens, against the `moe_f8` tile path.
#[test]
fn mxfp4_devroute_wide_shapes() {
    if std::env::var_os("NEMO_TEST_WIDE").is_none() {
        for mode in ["all", "tight"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "mxfp4_devroute_wide_shapes", "--nocapture"]).env("NEMO_TEST_WIDE", mode).output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{err}");
            assert!(out.status.success() && err.contains("wide shapes"), "the wide-shape device route run ({mode}) failed");
        }
        return;
    }
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_EARLYMOE", "1");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_wide_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_wide.gguf");
    build_mxfp4_wide(&path);
    let tight = std::env::var("NEMO_TEST_WIDE").is_ok_and(|v| v == "tight");
    // The tight run uses the host-visible arena (`--arena`), so the decode admission copies experts from their arena
    // homes (`dtod`) instead of through the staging ring.
    let g = if tight {
        Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap()
    } else { Gguf::open(&path).unwrap() };
    let (mut plain, mut exps) = (0usize, 0usize);
    for t in g.tensors.values() {
        if t.name.contains("_exps") { exps += g.bytes(t).len() }
        else if t.dims.len() == 2 && t.name != "token_embd.weight" { plain += g.bytes(t).len() }
    }
    // SAFETY: before the GPU path opens.
    if tight { unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) } }
    let mut m = NemoModel::new(&g).unwrap();
    if tight {
        let n = m.arena_tensors();
        eprintln!("wide shapes: arena holds {n} expert matrices");
        assert!(n > 0, "the arena holds no expert matrices");
    }
    let run = |m: &mut NemoModel, dev: bool| {
        unsafe {
            if dev { std::env::set_var("STRATA_NEMO_DEVROUTE", "1"); std::env::remove_var("STRATA_NEMO_NOADMIT"); }
            else { std::env::remove_var("STRATA_NEMO_DEVROUTE"); std::env::set_var("STRATA_NEMO_NOADMIT", "1"); }
            std::env::remove_var("STRATA_NEMO_EXPERT_GEMV");
        }
        m.reset();
        m.prefill(&toks(2300, 5)).unwrap();
        // Enough tokens that admissions evict experts of other layers (slots are shared across layers by shape) and
        // pick them again: a table entry left pointing at a new owner would show up here.
        (11..23u32).map(|t| m.step(t).unwrap()).collect::<Vec<_>>()
    };
    let tiles = run(&mut m, false);
    let (p0, l0) = rusting_strata::nemochonk::forward::devroute_picks();
    let before = rusting_strata::nemochonk::forward::devroute_layers();
    let dev = run(&mut m, true);
    let layers = rusting_strata::nemochonk::forward::devroute_layers() - before;
    let (p1, l1) = rusting_strata::nemochonk::forward::devroute_picks();
    let (cpu, all) = (p1 - p0, l1 - l0);
    eprintln!("wide shapes ({}): plain 2D {plain} bytes, experts {exps} bytes; {layers} layers, {cpu} of {all} picks on the CPU",
        if tight { "tight" } else { "all resident" });
    assert!(layers > 0 && all > 0, "wide shapes: {layers} layers, {cpu} of {all} picks on the CPU");
    if tight { assert!(cpu > 0 && cpu < all, "wide shapes: {layers} layers, {cpu} of {all} picks on the CPU"); }
    // An expert of the CPU worker rounds differently from the tiles, which moves these logits by up to 0.6 % at this prompt.
    for (i, (a, b)) in dev.iter().zip(&tiles).enumerate() {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("wide shapes token {i}: max diff {diff:.8} of {range:.3}");
        assert!(diff <= 0.01 * range, "wide shapes token {i}: the device route and tiles differ by {diff} (range {range})");
    }
    unsafe { std::env::remove_var("STRATA_NEMO_DEVROUTE"); std::env::set_var("STRATA_NEMO_NOADMIT", "1"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The down experts by column (`GgmlType::MXFP4Cols`, which `--arena` makes of them for the device route) against the same model
/// by row, half the experts in VRAM: prompts, decode tokens and drafts bit for bit, and every reader of them used.
/// The host's decode, forced here, runs a resident expert's rows on the card but its columns on the CPU, so it rounds differently.
#[test]
fn down_experts_by_column_match_the_rows() {
    const NAME: &str = "down_experts_by_column_match_the_rows";
    if std::env::var_os("NEMO_TEST_COLS").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"]).env("NEMO_TEST_COLS", "1").output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        eprintln!("{err}");
        return assert!(out.status.success() && (err.contains("by column: compared") || err.contains("SKIP")), "the comparison failed");
    }
    use rusting_strata::deepseek::mat::BY_COL;
    let Ok(vk) = rusting_strata::vulkan::Vk::new(0) else { return eprintln!("SKIP: no Vulkan device") };
    if !rusting_strata::backend::Backend::moe_f8_cols_ok(&vk) || !cfg!(target_feature = "avx2") { return eprintln!("SKIP: no 8-bit float matrices or no AVX2") }
    drop(vk);
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_cols_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_cols.gguf");
    build_impl(&path, 7, Exps::Mxfp4, 12, 10, 768, 1024, 0, true);
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (mut plain, mut exps) = (0usize, 0usize);
    for t in g.tensors.values() {
        if t.name.contains("_exps") { exps += g.bytes(t).len() }
        else if t.dims.len() == 2 && t.name != "token_embd.weight" { plain += g.bytes(t).len() }
    }
    // SAFETY: this process runs only this test; set before the GPU path opens.
    unsafe {
        for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_EARLYMOE", "1"),
                       ("STRATA_NEMO_DEVROUTE", "1"), ("STRATA_NEMO_MTP", "1"), ("STRATA_NEMO_CHUNK", "512")] { std::env::set_var(k, v); }
        std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9));
    }
    let count = || BY_COL.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    let run = |rows: bool| {
        // SAFETY: as above.
        unsafe { if rows { std::env::set_var("STRATA_NEMO_DOWN_ROWS", "1") } else { std::env::remove_var("STRATA_NEMO_DOWN_ROWS") } }
        let mut m = NemoModel::new(&g).unwrap();
        // A prompt over several chunks; a short one, whose rare experts run on the CPU; both with decode tokens after them.
        let mut out = vec![];
        for n in [2300, 40] {
            m.reset();
            out.push((true, m.prefill(&toks(n, 5)).unwrap()));
            for t in 11..23u32 { out.push((false, m.step(t).unwrap())); }
        }
        // Drafts: a step of two rows, whose experts the worker reads once for both.
        m.reset();
        let (ids, last) = greedy_spec(&mut m, &toks(2100, 3), 24);
        assert!(m.drafts.0 > 0, "no drafts");
        // The host's decode reads the experts through `matvec_rows`.
        // SAFETY: as above.
        unsafe { std::env::set_var("STRATA_NEMO_MTP_HOST", "1"); }
        drop(m);
        // As an unload does: the card's experts of the model before are found by their address, which the next one may get.
        rusting_strata::deepseek::mat::dev_free();
        let mut h = NemoModel::new(&g).unwrap();
        // The load above stored the downs as asked; the steps below take the host's paths.
        // SAFETY: as above.
        unsafe { std::env::remove_var("STRATA_NEMO_DEVROUTE"); }
        h.prefill(&toks(300, 9)).unwrap();
        let host = h.step(3).unwrap();
        // SAFETY: as above.
        unsafe { std::env::remove_var("STRATA_NEMO_MTP_HOST"); std::env::set_var("STRATA_NEMO_DEVROUTE", "1"); }
        drop(h);
        rusting_strata::deepseek::mat::dev_free();
        out.push((false, last));
        out.push((false, host));
        (out, ids)
    };
    let (a, ids_a) = run(true);
    assert_eq!(count(), [0; 4], "rows asked for");
    let (b, ids_b) = run(false);
    let c = count();
    eprintln!("by column: {} units of prompt chunks, {} decode calls on the card, {} experts of the CPU worker, {} other matrices", c[0], c[1], c[2], c[3]);
    assert!(c.iter().all(|&n| n > 0), "a path did not run by column: {c:?}");
    for (i, ((prompt, x), (_, y))) in a.iter().zip(&b).enumerate() {
        let n = x.iter().zip(y).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert!(x.len() == y.len() && x.iter().chain(y).all(|v| v.is_finite()), "output {i}: not finite");
        if i + 1 == a.len() {
            let range = x.iter().cloned().fold(f32::MIN, f32::max) - x.iter().cloned().fold(f32::MAX, f32::min);
            let diff = x.iter().zip(y).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            eprintln!("by column: the host's decode differs by at most {diff:.6} of a range of {range:.3}");
            assert!(diff <= 0.002 * range, "the host's decode differs by {diff} (range {range})");
        } else { assert_eq!(n, 0, "output {i} (prompt: {prompt}): {n} of {} logits differ", x.len()); }
    }
    assert_eq!(ids_a, ids_b, "the greedy tokens with drafts differ");
    eprintln!("by column: compared, {} outputs the same bits", a.len() - 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Greedy tokens after a prompt: the trunk alone.
fn greedy_plain(m: &mut NemoModel, prompt: &[u32], n: usize) -> (Vec<u32>, Vec<f32>) {
    let mut logits = m.prefill(prompt).unwrap();
    let mut out = vec![];
    for i in 0..n {
        let t = rusting_strata::ops::argmax(&logits) as u32;
        out.push(t);
        if i + 1 < n { logits = m.step(t).unwrap(); }
    }
    (out, logits)
}

/// Greedy tokens with the MTP block: each step drafts the token after its own and checks both in one trunk pass.
fn greedy_spec(m: &mut NemoModel, prompt: &[u32], n: usize) -> (Vec<u32>, Vec<f32>) {
    let mut logits = m.prefill(prompt).unwrap();
    let mut ahead: Option<u32> = None;
    let mut out = vec![];
    for i in 0..n {
        let (next, cached) = match ahead.take() {
            Some(d) => (d, true),
            None => (rusting_strata::ops::argmax(&logits) as u32, false),
        };
        out.push(next);
        if cached { continue; }
        if i + 2 < n {
            let d = m.mtp_draft(next).unwrap();
            let (ok, l) = m.mtp_verify(next, d).unwrap();
            logits = l;
            if ok { ahead = Some(d); }
            continue;
        }
        if i + 1 < n { logits = m.step(next).unwrap(); }
    }
    (out, logits)
}

/// Sampled replies with the MTP block (`mtp_verify_pick`) against the trunk alone: the sampler takes every token from the trunk's logits, so the
/// same seed gives the same tokens, whatever was drafted; over temperatures and samplers, with accepted and rejected drafts.
fn sampled_matches_plain(m: &mut NemoModel, prompt: &[u32]) {
    use rusting_strata::ops::Sampler;
    let before = m.drafts;
    for (k, (temp, top_k, min_p, repeat)) in [(0.05, 0, 0.0, 1.0), (0.3, 0, 0.005, 1.0), (0.7, 5, 0.0, 1.1), (1.0, 0, 0.005, 1.0), (2.0, 3, 0.0, 1.0)].into_iter().enumerate() {
        let sampler = || Sampler { temp, top_k, min_p, repeat, rng: 1234 + k as u64, ..Sampler::greedy() };
        let n = 24;
        m.reset();
        let (mut smp, mut want) = (sampler(), vec![]);
        let mut logits = m.prefill(prompt).unwrap();
        for _ in 0..n {
            let t = smp.pick(&logits).unwrap() as u32;
            want.push(t);
            logits = m.step(t).unwrap();
        }
        m.reset();
        let (mut smp, mut got) = (sampler(), vec![]);
        let mut logits = m.prefill(prompt).unwrap();
        let mut ahead = None;
        while got.len() < n {
            let t = ahead.take().unwrap_or_else(|| smp.pick(&logits).unwrap() as u32);
            got.push(t);
            let d = m.mtp_draft(t).unwrap();
            let (u, l) = m.mtp_verify_pick(t, d, |l| smp.pick(l).unwrap() as u32).unwrap();
            assert_eq!(m.toks.len(), prompt.len() + got.len() + (u == d) as usize, "the caches hold the draft only where it was taken");
            if u == d { got.push(u); logits = l; } else { ahead = Some(u); }
        }
        got.truncate(n);
        assert_eq!(got, want, "temperature {temp}, top-k {top_k}, min-p {min_p}, repeat {repeat}");
    }
    let (n, ok) = (m.drafts.0 - before.0, m.drafts.1 - before.1);
    eprintln!("MTP sampled: drafts accepted {ok}/{n}");
    assert!(ok > 0 && ok < n, "accepted and rejected drafts: {ok} of {n}");
}

/// The MTP draft block on the small MXFP4 model with a fifth block (`nextn_predict_layers = 1`): an accepted draft
/// keeps both rows, a rejected one rolls the trunk and the draft cache back and runs the anchor alone, and a greedy
/// draft loop emits the trunk's own tokens (one prompt chunk and several).
#[test]
fn mtp_draft_verify_matches_the_trunk() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_mtp_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_mtp.gguf");
    build_mtp(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the model opens.
    unsafe { std::env::set_var("STRATA_NEMO_MTP", "1"); std::env::set_var("STRATA_NEMO_CHUNK", "512"); }
    let g = Gguf::open(&path).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    assert_eq!(m.cfg.n_mtp, 1, "the file has an MTP block");
    assert!(m.mtp_ready(), "the draft block is on with STRATA_NEMO_MTP");
    let close = |a: &[f32], b: &[f32], what: &str| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(diff <= 0.002 * range.max(1e-6), "{what}: logits differ by {diff} of range {range}");
    };
    let prompt = toks(2100, 3);
    let next = 7u32;
    let x = 11u32;
    // Reference states from the trunk alone (the draft block is loaded but not called).
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let l_next = m.step(next).unwrap();
    let toks1 = m.toks.clone();
    let t_ok = rusting_strata::ops::argmax(&l_next) as u32;
    let l_ok = m.step(t_ok).unwrap();
    let toks2 = m.toks.clone();
    let l_x = m.step(x).unwrap();
    let toks3 = m.toks.clone();
    let l_nx = { m.reset(); let _ = m.prefill(&prompt).unwrap(); let _ = m.step(next).unwrap(); m.step(x).unwrap() };
    let toks_nx = m.toks.clone();
    // An accepted draft: both rows stay in the caches, the logits are those after the drafted token.
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let _ = m.mtp_draft(next).unwrap();
    let (ok, l) = m.mtp_verify(next, t_ok).unwrap();
    assert!(ok, "the trunk accepts its own greedy token {t_ok}");
    assert_eq!(m.toks, toks2, "an accepted verify keeps both tokens");
    close(&l, &l_ok, "accepted verify logits");
    let l_x_got = m.step(x).unwrap();
    assert_eq!(m.toks, toks3, "the state after an accepted verify continues with the drafted token");
    close(&l_x_got, &l_x, "step after accept");
    // A rejected draft: the trunk rolls back to the anchor and its logits are those after it.
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let _ = m.mtp_draft(next).unwrap();
    let d_bad = (t_ok + 1) % VOCAB as u32;
    let (ok, l) = m.mtp_verify(next, d_bad).unwrap();
    assert!(!ok, "the trunk rejects a token it did not pick");
    assert_eq!(m.toks, toks1, "a rejected verify rolls the drafted token back");
    close(&l, &l_next, "rejected verify logits");
    let l_nx_got = m.step(x).unwrap();
    assert_eq!(m.toks, toks_nx, "the state after a rejected verify continues as the anchor alone");
    close(&l_nx_got, &l_nx, "step after reject");
    sampled_matches_plain(&mut m, &prompt);
    // The greedy draft loop against the trunk alone, one chunk and several.
    for chunk in ["64", "7"] {
        // SAFETY: ENV_LOCK held.
        unsafe { std::env::set_var("STRATA_NEMO_CHUNK", chunk) };
        let before = m.drafts;
        m.reset();
        let (ids_s, l_s) = greedy_spec(&mut m, &prompt, 12);
        let drafts = (m.drafts.0 - before.0, m.drafts.1 - before.1);
        let toks_s = m.toks.clone();
        m.reset();
        let (ids_p, l_p) = greedy_plain(&mut m, &prompt, 12);
        let toks_p = m.toks.clone();
        eprintln!("MTP greedy (chunk {chunk}): drafts accepted {}/{}", drafts.1, drafts.0);
        assert!(drafts.0 > 0 && drafts.1 <= drafts.0, "chunk {chunk}: drafts {drafts:?}");
        assert_eq!(ids_s, ids_p, "chunk {chunk}: the drafted tokens match the trunk's");
        assert_eq!(toks_s, toks_p, "chunk {chunk}: the caches hold the same tokens");
        close(&l_s, &l_p, &format!("chunk {chunk}: final logits"));
    }
    // Run first, without `STRATA_DS_GPU`, this test opened the process without a card: the tests after it open it again.
    drop(m);
    rusting_strata::deepseek::mat::dev_free();
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_MTP"); std::env::remove_var("STRATA_NEMO_CHUNK"); }
    let _ = std::fs::remove_dir_all(&dir);
}


/// The card decode path with the MTP block (`Win`, the route with the draft layer): the verify window of two tokens
/// and the draft on the card against the host path, on the small MXFP4 model with a fifth draft block. Accepting a
/// draft, rejecting one (recurrent state snapshot, host caches and draft state restored) and a greedy draft loop must
/// give the trunk's tokens and logits.
#[test]
fn mtp_card_verify_matches_the_host() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_mtpc_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_mtp.gguf");
    build_mtp(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_MTP", "1");
        std::env::set_var("STRATA_NEMO_CHUNK", "512");
        std::env::remove_var("STRATA_NEMO_MTP_HOST");
        std::env::remove_var("STRATA_NEMO_NODRAFT");
    }
    let g = Gguf::open(&path).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    let close = |a: &[f32], b: &[f32], what: &str| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(diff <= 0.01 * range.max(1e-6), "{what}: logits differ by {diff} of range {range}");
    };
    let prompt = toks(2100, 3);
    let next = 7u32;
    let x = 11u32;
    // First card step: builds Win and the route with the draft layer.
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let l_next = m.step(next).unwrap();
    assert!(m.mtp_card_active(), "the card decode path did not build");
    // The card's single-token step against the host path after the same prompt.
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::set_var("STRATA_NEMO_MTP_HOST", "1") };
    let mut h = NemoModel::new(&g).unwrap();
    h.reset();
    let _ = h.prefill(&prompt).unwrap();
    let l_host = h.step(next).unwrap();
    unsafe { std::env::remove_var("STRATA_NEMO_MTP_HOST") };
    close(&l_next, &l_host, "card single step vs host");
    let t_ok = rusting_strata::ops::argmax(&l_next) as u32;
    let l_ok = m.step(t_ok).unwrap();
    // Accepted draft: both rows kept, the logits are those after the drafted token.
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let _ = m.mtp_draft(next).unwrap();
    let (ok, l) = m.mtp_verify(next, t_ok).unwrap();
    assert!(ok, "the card verify accepts the trunk's own greedy token {t_ok}");
    assert!(m.toks.len() == prompt.len() + 2 && m.toks[prompt.len()] == next && m.toks[prompt.len() + 1] == t_ok);
    close(&l, &l_ok, "card accepted verify logits");
    // The continuation after the accepted draft matches a single step of the drafted token.
    let l_x_got = m.step(x).unwrap();
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let _ = m.step(next).unwrap();
    let _ = m.step(t_ok).unwrap();
    let l_x_ref = m.step(x).unwrap();
    close(&l_x_got, &l_x_ref, "card step after accept");
    // Rejected draft: rolled back, the anchor runs alone.
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let l_anchor = m.step(next).unwrap();
    let t_bad = (rusting_strata::ops::argmax(&l_anchor) as u32 + 1) % VOCAB as u32;
    let l_after_bad = m.step(x).unwrap();
    m.reset();
    let _ = m.prefill(&prompt).unwrap();
    let _ = m.mtp_draft(next).unwrap();
    let (ok, l) = m.mtp_verify(next, t_bad).unwrap();
    assert!(!ok, "the card verify rejects a token the trunk did not pick");
    close(&l, &l_anchor, "card rejected verify logits");
    let l_after_bad_got = m.step(x).unwrap();
    close(&l_after_bad_got, &l_after_bad, "card step after reject");
    // The greedy draft loop against the card's own single-token steps (the same kernels: a near tie can flip between
    // the GPU and the host's expert path, as the device-route tests show).
    m.reset();
    let (ids_c, l_c) = greedy_spec(&mut m, &prompt, 12);
    sampled_matches_plain(&mut m, &prompt);
    let drafts = m.drafts;
    assert!(drafts.0 > 0 && drafts.1 <= drafts.0, "card drafts {drafts:?}");
    m.reset();
    let (ids_p, l_p) = greedy_plain(&mut m, &prompt, 12);
    eprintln!("card MTP greedy: drafts accepted {}/{}, tokens match the card's plain steps: {}", drafts.1, drafts.0, ids_c == ids_p);
    assert_eq!(ids_c, ids_p, "the card path's drafted tokens match its own steps");
    close(&l_c, &l_p, "card greedy vs plain logits");
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_MTP_HOST"); std::env::remove_var("STRATA_NEMO_MTP"); std::env::remove_var("STRATA_NEMO_CHUNK"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The card decode path with the MTP block where the expert cache stays as it is (`--fixed-experts`): half the experts are in
/// VRAM, the CPU worker runs the others, and no admission follows a step. Every step must still be one of its own for the
/// worker: one and two tokens at a time against the host path. In a child process, whose budget is set before the GPU opens.
#[test]
fn mtp_card_steps_without_admission_match_the_host() {
    const NAME: &str = "mtp_card_steps_without_admission_match_the_host";
    if std::env::var_os("NEMO_TEST_HELD").is_none() {
        let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
        let out = std::process::Command::new(std::env::current_exe().unwrap()).args([NAME, "--exact", "--nocapture"])
            .env("NEMO_TEST_HELD", "1").output().unwrap();
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "the child run failed");
        return;
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_held_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_mtp.gguf");
    build_mtp(&path);
    let g = Gguf::open(&path).unwrap();
    let (mut plain, mut exps) = (0usize, 0usize);
    for t in g.tensors.values() {
        if t.name.contains("_exps") { exps += g.bytes(t).len() }
        else if t.dims.len() == 2 && t.name != "token_embd.weight" { plain += g.bytes(t).len() }
    }
    // SAFETY: the only test of the child, before the GPU path opens.
    unsafe {
        for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_MTP", "1"), ("STRATA_NEMO_CHUNK", "512"), ("STRATA_NEMO_NOADMIT", "1")] {
            std::env::set_var(k, v);
        }
        std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9));
    }
    let prompt = toks(2100, 3);
    let mut m = NemoModel::new(&g).unwrap();
    m.reset();
    let (ids, l) = greedy_spec(&mut m, &prompt, 16);
    assert!(m.mtp_card_active(), "the card decode path did not build");
    m.reset();
    let (ids_1, l_1) = greedy_plain(&mut m, &prompt, 16);
    let (_, slots, _) = rusting_strata::deepseek::mat::dev_info().unwrap();
    // SAFETY: as above, no other thread reads the environment.
    unsafe { std::env::set_var("STRATA_NEMO_MTP_HOST", "1") };
    let mut h = NemoModel::new(&g).unwrap();
    h.reset();
    let (ids_h, l_h) = greedy_plain(&mut h, &prompt, 16);
    let close = |a: &[f32], b: &[f32], what: &str| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("{what}: logits differ by {diff} of range {range}");
        assert!(diff <= 0.01 * range.max(1e-6), "{what}: logits differ by {diff} of range {range}");
    };
    eprintln!("expert matrices in VRAM: {slots}; drafts {:?}; tokens {ids:?}, one at a time {ids_1:?}, host {ids_h:?}", m.drafts);
    assert_eq!((&ids, &ids_1), (&ids_h, &ids_h), "the tokens of the host path");
    close(&l_1, &l_h, "one token at a time");
    close(&l, &l_h, "two tokens at a time");
    // The host's tokens as the drafts: each is accepted, and the logits are those of the window's second row.
    // SAFETY: as above.
    unsafe { std::env::remove_var("STRATA_NEMO_MTP_HOST") };
    m.reset();
    m.prefill(&prompt).unwrap();
    for p in ids_h[..14].chunks(2) {
        let _ = m.mtp_draft(p[0]).unwrap();
        assert!(m.mtp_verify(p[0], p[1]).unwrap().0, "the card accepts the host's token");
    }
    close(&m.step(ids_h[14]).unwrap(), &l_h, "two accepted tokens at a time");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `serve` parks a conversation another request replaces: taken out, another one read and answered, put back, it goes on
/// as if nothing had come between, also from a checkpoint made while the rows were in the card's decode caches, and a
/// conversation forked at a checkpoint of a parked one equals one read afresh and leaves the parked one whole.
#[test]
fn a_parked_conversation_goes_on_as_if_never_replaced() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_park_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_park.gguf");
    build_mtp(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
    }
    let g = Gguf::open(&path).unwrap();
    let close = |what: &str, a: &[f32], b: &[f32]| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("{what}: max diff {max:.5} of a logit range {range:.3}");
        assert!(max <= 0.002 * range, "{what}: {max} of a range {range}");
    };
    for (mtp, n) in [(false, 1500), (false, 2300), (true, 1500), (true, 2300)] {
        // SAFETY: ENV_LOCK held.
        unsafe { if mtp { std::env::set_var("STRATA_NEMO_MTP", "1") } else { std::env::remove_var("STRATA_NEMO_MTP") } }
        let mut m = NemoModel::new(&g).unwrap();
        let (prompt, cont, other) = (toks(n, 5), toks(300, 9), toks(2600, 2));
        // One token drafted and verified where there is a draft block, else a plain step; returns the logits after it.
        let step = |m: &mut NemoModel, t: u32| if mtp { let d = m.mtp_draft(t).unwrap(); m.mtp_verify(t, d).unwrap().1 } else { m.step(t).unwrap() };
        let run = |m: &mut NemoModel, between: &mut dyn FnMut(&mut NemoModel)| {
            m.reset();
            m.prefill(&prompt).unwrap();
            m.step(3).unwrap();
            between(m);
            let a = m.step(4).unwrap();
            let b = m.prefill(&cont).unwrap();
            let c = step(m, 11);
            [a, b, c]
        };
        let plain = run(&mut m, &mut |_| ());
        let busy = |m: &mut NemoModel| { m.prefill(&other).unwrap(); m.step(7).unwrap(); m.step(8).unwrap(); };
        let parked = run(&mut m, &mut |m| { let p = m.park(); assert!(p.bytes() > 0 && m.toks.is_empty()); busy(m); m.unpark(p); });
        for (i, (a, b)) in parked.iter().zip(&plain).enumerate() { close(&format!("mtp {mtp}, {n} tokens, logits {i} after unpark"), a, b); }
        // A checkpoint after the prompt, tokens past it, parked; then a fork there, and the parked one itself.
        let ck = |m: &mut NemoModel| { m.reset(); m.prefill(&prompt).unwrap(); m.step(3).unwrap(); let mut c = m.checkpoint(); for t in 20..30 { m.step(t).unwrap(); } let p = m.park(); c.rows_to_host(); (c, p) };
        let (c, p) = ck(&mut m);
        busy(&mut m);
        m.fork(&p, &c);
        let f = [m.step(4).unwrap(), m.prefill(&cont).unwrap(), step(&mut m, 11)];
        for (i, (a, b)) in f.iter().zip(&plain).enumerate() { close(&format!("mtp {mtp}, {n} tokens, logits {i} after fork"), a, b); }
        m.unpark(p);
        let on = m.step(31).unwrap();
        m.reset();
        m.prefill(&prompt).unwrap();
        for t in std::iter::once(3).chain(20..30) { m.step(t).unwrap(); }
        close(&format!("mtp {mtp}, {n} tokens, the forked one itself"), &on, &m.step(31).unwrap());
    }
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_NOADMIT"); std::env::remove_var("STRATA_NEMO_MTP"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Several conversations in one model in a random order, each step after a park, an unpark, a fork or a restore, and every
/// logit against the same conversation in a model of its own, where nothing is ever parked.
#[test]
fn conversations_in_turn_stay_apart() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_turns_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_turns.gguf");
    build_mtp(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
        std::env::set_var("STRATA_NEMO_MTP", "1");
    }
    let g = Gguf::open(&path).unwrap();
    let (seeds, rounds) = (2u64, 12);
    let mut worst = 0f32;
    for seed in 0..seeds {
        let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed + 1);
        let mut rnd = |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % n as u64) as usize };
        let mut m = NemoModel::new(&g).unwrap();
        // What each conversation was fed: a prompt piece, or single tokens (drafted and verified, or plain steps).
        #[derive(Clone)]
        enum Fed { Prompt(Vec<u32>), Step(u32), Draft(u32) }
        fn feed(m: &mut NemoModel, f: &Fed) -> Vec<f32> {
            match f {
                Fed::Prompt(t) => m.prefill(t).unwrap(),
                Fed::Step(t) => m.step(*t).unwrap(),
                // A rejected draft leaves the state of the one token, as `Step`.
                Fed::Draft(t) => { let d = m.mtp_draft(*t).unwrap(); m.mtp_verify_pick(*t, d, |_| u32::MAX).unwrap().1 }
            }
        }
        let mut talks: Vec<(Vec<Fed>, Option<rusting_strata::nemochonk::forward::Parked>)> = vec![];
        let mut cur: Option<usize> = None;
        let mut log = vec![];
        for _ in 0..rounds {
            let to = if talks.len() < 2 || (talks.len() < 5 && rnd(4) == 0) { talks.push((vec![], None)); talks.len() - 1 } else { rnd(talks.len()) };
            if cur != Some(to) {
                if let Some(c) = cur { talks[c].1 = Some(m.park()); }
                match talks[to].1.take() { Some(p) => m.unpark(p), None => m.reset() }
                cur = Some(to);
            }
            let mut fork: Option<Vec<Fed>> = None;
            // The last thing of a turn is a step: the card keeps the logits of a draft it rejects.
            let mut last = vec![];
            for i in (0..2 + rnd(4)).rev() {
                let f = match if talks[to].0.is_empty() { 0 } else if i == 0 { 5 } else { rnd(6) } {
                    0 => { let (n, s) = ([3, 40, 300, 1900, 2300][rnd(5)], rnd(50)); Fed::Prompt(toks(n, s)) }
                    1 | 2 => Fed::Draft(rnd(VOCAB) as u32),
                    _ => Fed::Step(rnd(VOCAB) as u32),
                };
                last = feed(&mut m, &f);
                talks[to].0.push(f);
            }
            if rnd(3) == 0 && talks.len() < 6 {
                // A checkpoint here, more tokens, parked; a new conversation goes on from the checkpoint.
                let mut c = m.checkpoint();
                fork = Some(talks[to].0.clone());
                for _ in 0..1 + rnd(12) { let f = Fed::Step(rnd(VOCAB) as u32); feed(&mut m, &f); talks[to].0.push(f); }
                let p = m.park();
                c.rows_to_host();
                m.fork(&p, &c);
                talks[to].1 = Some(p);
            }
            log.push((to, talks[to].0.len(), last.len()));
            if let Some(mut f) = fork {
                let s = Fed::Step(rnd(VOCAB) as u32);
                last = feed(&mut m, &s);
                f.push(s);
                talks.push((f, None));
                cur = Some(talks.len() - 1);
            }
            let now = cur.unwrap();
            let fed = talks[now].0.clone();
            let kept = m.park();
            m.reset();
            let mut want = vec![];
            for f in &fed { want = feed(&mut m, f); }
            // After a fork or a plain turn, `last` is the logits after the last thing fed.
            let n = m.toks.len();
            assert_eq!(n, kept.toks.len(), "seed {seed}: {log:?}");
            assert_eq!(m.toks, kept.toks, "seed {seed}: {log:?}");
            m.reset();
            m.unpark(kept);
            let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
            let max = last.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            worst = worst.max(max / range);
            assert!(last.len() == want.len() && max <= 0.002 * range, "seed {seed}, conversation {now} of {n} tokens: {max} of a range {range}; {log:?}");
        }
    }
    eprintln!("{seeds} orders of {rounds} turns, worst difference {:.6} of the logit range", worst);
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_NOADMIT"); std::env::remove_var("STRATA_NEMO_MTP"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A checkpoint, decode tokens whose rows the card's caches take, a restore, and a continuation short enough to run
/// on the host (it puts no rows up): the next token on the card must read the continuation's rows there, not the
/// rows the dropped decode tokens left at the same positions. Against the same pieces read afresh.
#[test]
fn restore_drops_the_rows_the_card_holds_past_the_checkpoint() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_restore_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_restore.gguf");
    build_mtp(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
    }
    let g = Gguf::open(&path).unwrap();
    for mtp in [false, true] {
        // SAFETY: ENV_LOCK held.
        unsafe { if mtp { std::env::set_var("STRATA_NEMO_MTP", "1") } else { std::env::remove_var("STRATA_NEMO_MTP") } }
        let mut m = NemoModel::new(&g).unwrap();
        let (prompt, cont) = (toks(2300, 5), toks(40, 9));
        m.reset();
        m.prefill(&prompt).unwrap();
        let ck = m.checkpoint();
        for t in 0..44u32 { m.step((40 + 5 * t) % VOCAB as u32).unwrap(); }
        m.restore(&ck);
        m.prefill(&cont).unwrap();
        let got = [m.step(11).unwrap(), m.step(12).unwrap()];
        m.reset();
        m.prefill(&prompt).unwrap();
        m.prefill(&cont).unwrap();
        let fresh = [m.step(11).unwrap(), m.step(12).unwrap()];
        for (i, (a, b)) in got.iter().zip(&fresh).enumerate() {
            let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
            let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            eprintln!("mtp {mtp}, token {i} after the restored continuation: max diff {max:.5} of a logit range {range:.3}");
            assert!(max <= 0.002 * range, "mtp {mtp}, token {i}: after a restore the card reads rows of the dropped tokens ({max} of a range {range})");
        }
    }
    // A rejected draft drops its row the same way: the window wrote two rows on the card, the second is gone. With the
    // answer ending there and a short turn on the host, the next window reads the turn's row at that position.
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::set_var("STRATA_NEMO_MTP", "1"); std::env::set_var("STRATA_NEMO_CHUNK", "512"); }
    let mut m = NemoModel::new(&g).unwrap();
    let (prompt, cont, next) = (toks(2100, 3), toks(40, 9), 7u32);
    m.reset();
    m.prefill(&prompt).unwrap();
    let after = rusting_strata::ops::argmax(&m.step(next).unwrap()) as u32;
    m.reset();
    m.prefill(&prompt).unwrap();
    let _ = m.mtp_draft(next).unwrap();
    let (ok, _) = m.mtp_verify(next, (after + 1) % VOCAB as u32).unwrap();
    assert!(!ok && m.mtp_card_active(), "the card window rejects a token the trunk did not pick");
    m.prefill(&cont).unwrap();
    let got = [m.step(11).unwrap(), m.step(12).unwrap()];
    m.reset();
    m.prefill(&prompt).unwrap();
    m.step(next).unwrap();
    m.prefill(&cont).unwrap();
    let fresh = [m.step(11).unwrap(), m.step(12).unwrap()];
    for (i, (a, b)) in got.iter().zip(&fresh).enumerate() {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("token {i} after a rejected draft and a short turn: max diff {max:.5} of a logit range {range:.3}");
        assert!(max <= 0.002 * range, "token {i}: after a rejected draft the card reads the dropped row ({max} of a range {range})");
    }
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_NOADMIT"); std::env::remove_var("STRATA_NEMO_MTP"); std::env::remove_var("STRATA_NEMO_CHUNK"); }
    let _ = std::fs::remove_dir_all(&dir);
}


/// A LoRA in GGUF for the matrices `names` of `g`: random factors of rank `rank`, every change about `size` of the
/// matrix's values. Returns what each matrix becomes more, `scale * alpha / rank * B A`.
fn write_lora(path: &std::path::Path, g: &Gguf, names: &[String], rank: usize, size: f32, seed0: u64) -> HashMap<String, Vec<f32>> {
    const ALPHA: f32 = 3.0;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(2 * names.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    write_str(&mut hdr, "adapter.lora.alpha");
    hdr.extend_from_slice(&6u32.to_le_bytes());
    hdr.extend_from_slice(&ALPHA.to_le_bytes());
    let (mut data, mut deltas, mut seed) = (Vec::<u8>::new(), HashMap::new(), seed0);
    let mut rnd = |n: usize, s: f32| -> Vec<f32> {
        (0..n).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s * ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) }).collect()
    };
    for name in names {
        let t = &g.tensors[name];
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let w = rusting_strata::weights::Tensor { ty: rusting_strata::quant::GgmlType::from_u32(t.ty).unwrap(), cols, rows, data: g.bytes(t), scale: 1.0 }.to_f32();
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
        let (a, b) = (rnd(rank * cols, 1.0), rnd(rows * rank, 1.0));
        // The entries of B A have variance rank / 9.
        let m = size * rms * 3.0 / (rank as f32).sqrt();
        let b: Vec<f32> = b.iter().map(|v| v * m / (ALPHA / rank as f32)).collect();
        let d = (0..rows * cols).map(|i| ALPHA / rank as f32 * (0..rank).map(|k| b[i / cols * rank + k] * a[k * cols + i % cols]).sum::<f32>()).collect();
        deltas.insert(name.clone(), d);
        for (n, dims, v) in [("lora_a", [cols, rank], &a), ("lora_b", [rank, rows], &b)] {
            data.resize(data.len().next_multiple_of(32), 0);
            write_str(&mut hdr, &format!("{name}.{n}"));
            hdr.extend_from_slice(&2u32.to_le_bytes());
            for d in dims { hdr.extend_from_slice(&(d as u64).to_le_bytes()); }
            hdr.extend_from_slice(&0u32.to_le_bytes());
            hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for x in v { data.extend_from_slice(&x.to_le_bytes()); }
        }
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    hdr.extend_from_slice(&data);
    std::fs::write(path, hdr).unwrap();
    deltas
}

/// The logits after every kind of step the fast mode takes: a prompt of several chunks, a piece below the on-card minimum, single
/// tokens and, with `window`, drafts checked two rows at a time (one refused, one accepted), which without it are single tokens too.
/// `picks`: the tokens an accepted draft needs, the greedy ones of the reference.
fn lora_session(m: &mut NemoModel, window: bool, picks: Option<u32>) -> (Vec<(&'static str, Vec<f32>)>, u32) {
    m.reset();
    let mut out = vec![("prompt of 2300 tokens", m.prefill(&toks(2300, 5)).unwrap()), ("piece of 30 tokens", m.prefill(&toks(30, 8)).unwrap()),
        ("piece of 3 tokens", m.prefill(&toks(3, 7)).unwrap()), ("token", m.step(5).unwrap()), ("token", m.step(9).unwrap())];
    if !window {
        let l = m.step(7).unwrap();
        let t = rusting_strata::ops::argmax(&l) as u32;
        out.push(("window, draft refused", l));
        m.step(11).unwrap();
        // Back to the state after 7: afresh, a refused draft leaves no other.
        m.reset();
        m.prefill(&toks(2300, 5)).unwrap(); m.prefill(&toks(30, 8)).unwrap(); m.prefill(&toks(3, 7)).unwrap();
        for t in [5, 9] { m.step(t).unwrap(); }
        let l = m.step(7).unwrap();
        assert_eq!(rusting_strata::ops::argmax(&l) as u32, t);
        out.push(("window, draft accepted", m.step(t).unwrap()));
        out.push(("token after the window", m.step(3).unwrap()));
        return (out, t);
    }
    let t = picks.unwrap();
    m.mtp_draft(7).unwrap();
    let (ok, l) = m.mtp_verify(7, (t + 1) % VOCAB as u32).unwrap();
    assert!(!ok);
    out.push(("window, draft refused", l));
    m.reset();
    m.prefill(&toks(2300, 5)).unwrap(); m.prefill(&toks(30, 8)).unwrap(); m.prefill(&toks(3, 7)).unwrap();
    for t in [5, 9] { m.step(t).unwrap(); }
    m.mtp_draft(7).unwrap();
    let (ok, l) = m.mtp_verify(7, t).unwrap();
    assert!(ok, "the reference's greedy token {t} is refused");
    out.push(("window, draft accepted", l));
    out.push(("token after the window", m.step(3).unwrap()));
    (out, t)
}

/// `--lora` at run time on the card (`nemochonk::lora`) against the same change made in the weights (W + m B A in F32) and run on the
/// CPU: every dense matrix of the trunk has random factors, over the prompt chunks, a short piece, single tokens and the MTP window;
/// the dense matrices F32, and MXFP8 as in the real file. Two adapters add up, strength 0 gives the bits of no adapter, and what
/// cannot be applied is an error. The CPU runs are a child process that opens no GPU.
#[test]
fn lora_at_run_time_matches_changed_weights_on_the_cpu() {
    const NAME: &str = "lora_at_run_time_matches_changed_weights_on_the_cpu";
    use rusting_strata::nemochonk::lora::set_loras;
    let set = |vars: &[(&str, &str)]| for (k, v) in vars { unsafe { std::env::set_var(k, v) } };
    let open = |p: &std::path::Path| Gguf::open_with_moe_options(p, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    if let Some(dir) = std::env::var_os("NEMO_TEST_LORA_CPU") {
        // The reference: every model of the parent on the CPU, its logits into files.
        // SAFETY: this child runs only this test; set before a model opens.
        set(&[("STRATA_DS_GPU", "0"), ("STRATA_NEMO_MTP", "1"), ("STRATA_NEMO_CHUNK", "512")]);
        for f in ["f32", "f32-changed", "mxfp8", "mxfp8-changed"] {
            let path = std::path::Path::new(&dir).join(format!("{f}.gguf"));
            let g = Gguf::open(&path).unwrap();
            let mut m = NemoModel::new(&g).unwrap();
            assert!(rusting_strata::deepseek::mat::dev_info().is_none());
            let (out, t) = lora_session(&mut m, false, None);
            let mut b = t.to_le_bytes().to_vec();
            for v in out.iter().flat_map(|o| &o.1) { b.extend_from_slice(&v.to_le_bytes()); }
            std::fs::write(path.with_extension("logits"), b).unwrap();
        }
        return;
    }
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NEMO_TEST_LORA").is_none() {
        if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
        rusting_strata::deepseek::mat::dev_free();
        let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"]).env("NEMO_TEST_LORA", "1").output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        eprintln!("{err}");
        return assert!(out.status.success() && err.contains("lora: compared"), "the comparison failed");
    }
    // SAFETY: this child runs only this test; set before the GPU path opens.
    set(&[("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_EARLYMOE", "1"), ("STRATA_NEMO_DEVROUTE", "1"),
        ("STRATA_NEMO_MTP", "1"), ("STRATA_NEMO_CHUNK", "512")]);
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_lora_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = |n: &str| dir.join(n);
    let spec = |n: &str, s: f32| (file(n).to_str().unwrap().to_string(), s);
    for (f, mode) in [("f32", 0u8), ("mxfp8", 1)] {
        let base = file(&format!("{f}.gguf"));
        let make = |p: &std::path::Path, add: &HashMap<String, Vec<f32>>| build_with(p, 7, Exps::Mxfp4, NE, NUSED, LAT, NFE, mode, true, add);
        make(&base, &HashMap::new());
        let g = Gguf::open(&base).unwrap();
        let names: Vec<String> = { let mut v: Vec<_> = g.tensors.values().filter(|t| t.dims.len() == 2 && t.name.ends_with(".weight") && !t.name.contains("hc_")
            && !t.name.contains("conv1d") && !t.name.starts_with("blk.4.") && t.name != "token_embd.weight").map(|t| t.name.clone()).collect(); v.sort(); v };
        assert_eq!(names.len(), 46, "{names:?}");
        // Two adapters, one on every matrix and one on a few, of ranks that are no multiple of anything.
        let mut d = write_lora(&file(&format!("{f}-all.lora")), &g, &names, 5, 0.3, 11);
        let few: Vec<String> = names.iter().step_by(3).cloned().collect();
        for (n, e) in write_lora(&file(&format!("{f}-few.lora")), &g, &few, 70, 0.4, 12) { for (d, e) in d.get_mut(&n).unwrap().iter_mut().zip(e) { *d += 0.5 * e; } }
        make(&file(&format!("{f}-changed.gguf")), &d);
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"])
        .env("NEMO_TEST_LORA_CPU", &dir).env("STRATA_DS_GPU", "0").env_remove("STRATA_DS_BACKEND").output().unwrap();
    assert!(out.status.success(), "the CPU runs failed: {}", String::from_utf8_lossy(&out.stderr));
    let want = |n: &str| -> (Vec<Vec<f32>>, u32) {
        let b = std::fs::read(file(&format!("{n}.logits"))).unwrap();
        let v: Vec<f32> = b[4..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        (v.chunks_exact(VOCAB).map(|c| c.to_vec()).collect(), u32::from_le_bytes(b[..4].try_into().unwrap()))
    };
    let far = |a: &[f32], b: &[f32]| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
    };
    let run = |f: &str, loras: Vec<(String, f32)>, pick: u32| {
        set_loras(loras);
        let g = open(&file(&format!("{f}.gguf")));
        let mut m = NemoModel::new(&g).unwrap();
        let out = lora_session(&mut m, true, Some(pick)).0;
        assert!(m.mtp_card_active(), "the decode ran on the host");
        drop(m);
        rusting_strata::deepseek::mat::dev_free();
        out
    };
    let mut bad: Vec<String> = vec![];
    // F32 weights: the LoRA and the changed weights round alike. MXFP8: the prompt takes x in 8 bits, the changed weights in F32.
    for (f, most, most_card) in [("f32", 0.01, 0.002), ("mxfp8", 0.04, 0.04)] {
        let ((cpu, pick), (cpu_new, pick_new)) = (want(f), want(&format!("{f}-changed")));
        let plain = run(f, vec![], pick);
        let zero = run(f, vec![spec(&format!("{f}-all.lora"), 0.0)], pick);
        for ((what, a), (_, b)) in plain.iter().zip(&zero) { assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{f}, {what}: strength 0 changes the logits"); }
        // The changed weights on the card: what is left between it and the CPU is not the LoRA's.
        let card = run(&format!("{f}-changed"), vec![], pick_new);
        let got = run(f, vec![spec(&format!("{f}-all.lora"), 1.0), spec(&format!("{f}-few.lora"), 0.5)], pick_new);
        for (i, (what, l)) in got.iter().enumerate() {
            let (err, noise, moved) = (far(l, &cpu_new[i]), far(&card[i].1, &cpu_new[i]), far(&cpu_new[i], &cpu[i]));
            eprintln!("lora {f}, {what}: {err:.5} of the logits' range from the changed weights on the CPU, {:.5} from them on the card (card and CPU: {noise:.5}, without a LoRA {:.5}), which moved them by {moved:.3}",
                far(l, &card[i].1), far(&plain[i].1, &cpu[i]));
            if !(l.iter().all(|x| x.is_finite()) && err <= most && far(l, &card[i].1) <= most_card && moved > 10.0 * err) { bad.push(format!("{f}, {what}")); }
        }
    }
    assert!(bad.is_empty(), "too far from the changed weights: {bad:?}");
    let fell = (rusting_strata::nemochonk::forward::cpu_fallbacks(), rusting_strata::nemochonk::forward::dev_chunk_fallbacks());
    assert!(fell.0.is_empty() && fell.1.is_empty(), "stages off the card: {fell:?}");
    // What cannot be applied is refused, with its name.
    let g = open(&file("f32.gguf"));
    let refused = |loras: Vec<(String, f32)>| { set_loras(loras); let e = format!("{:#}", NemoModel::new(&g).err().expect("an adapter that cannot be applied loads")); eprintln!("lora: refused: {e}"); e };
    write_lora(&file("changed.lora"), &g, &["blk.1.ffn_up_shexp.weight".into()], 2, 0.1, 3);
    let bytes = std::fs::read(file("changed.lora")).unwrap();
    let renamed = |to: &str| {
        let from = b"blk.1.ffn_up_shexp.weight";
        assert_eq!(from.len(), to.len());
        let mut b = bytes.clone();
        for i in 0..b.len() - from.len() { if &b[i..i + from.len()] == from { b[i..i + from.len()].copy_from_slice(to.as_bytes()); } }
        std::fs::write(file("bad.lora"), b).unwrap();
    };
    renamed("blk.1.ffn_up_wrong.weight");
    assert!(refused(vec![spec("bad.lora", 1.0)]).contains("blk.1.ffn_up_wrong.weight"));
    renamed("blk.01.ffn_up_exps.weight");
    assert!(refused(vec![spec("bad.lora", 1.0)]).contains("routed experts"));
    renamed("blk.0.attn_output1.weight");
    assert!(refused(vec![spec("bad.lora", 1.0)]).contains("blk.0.attn_output1.weight"));
    // Something beside A and B: a magnitude, as DoRA has it.
    let mut b = bytes.clone();
    let at = b.windows(6).position(|w| w == b"lora_b").unwrap();
    b[at..at + 6].copy_from_slice(b"lora_m");
    std::fs::write(file("bad.lora"), b).unwrap();
    refused(vec![spec("bad.lora", 1.0)]);
    // SAFETY: as above.
    unsafe { std::env::remove_var("STRATA_NEMO_DEVROUTE") };
    assert!(refused(vec![spec("changed.lora", 1.0)]).contains("STRATA_NEMO_DEVROUTE=1"));
    set_loras(vec![]);
    drop(g);
    eprintln!("lora: compared");
    let _ = std::fs::remove_dir_all(&dir);
}
