//! NemoChonk forward, mirroring llama.cpp PR #35028 `src/models/nemochonk.cpp`. Trace names are its callback names
//! (`STRATA_DS_DUMP=dir` writes `l_out-N.f32` and friends in llama.cpp's layout, so they diff against
//! `llama-eval-callback` dumps). The pass is layer-major over a chunk of tokens: a weight row is read once for all of
//! them, and a routed expert once for every token that picked it.
//! Prompt chunks can offload projections, experts, recurrent state and sparse attention.
//! `forward_dev` runs one decode token with the streams on the GPU. The K/V and indexer caches
//! are f32 values rounded to f16, like llama.cpp's f16 cache.
use super::{HOUSEHOLDER, NemoConfig, RELU_CLAMP};
use crate::deepseek::mat::{Mat, matvec_rows, matvec_rows_many};
use crate::deepseek::ops::rms_norm_w;
use crate::backend::Buf;
use crate::gguf::Gguf;
use crate::hy4::forward::{sigmoid, silu};
use crate::ops::{grouped_attention, pack_heads, packed_dots};
use anyhow::{Context, Result, ensure};
use half::f16;
use rayon::prelude::*;

/// Weights of one residual-stream read and write.
struct Hc {
    read: Vec<f32>,
    write: Vec<f32>,
    /// `mix[out * 3 + in]`.
    mix: Vec<f32>,
}

enum Mixer<'a> {
    Gdp { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, gate: Mat<'a>, alpha: Mat<'a>, beta: Mat<'a>,
          /// `conv[channel * 4 + tap]`.
          conv: Vec<f32>, a: Vec<f32>, dt_b: Vec<f32>, norm: Vec<f32> },
    Attn { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>,
           idx_k: Mat<'a>, idx_q: Mat<'a>, idx_w: Mat<'a>,
           q_norm: (Vec<f32>, Vec<f32>), k_norm: (Vec<f32>, Vec<f32>) },
}

enum Ffn<'a> {
    Dense { up: Mat<'a>, down: Mat<'a> },
    Moe { read_route: Vec<f32>, pre_norm: Vec<f32>, gate_inp: Mat<'a>, bias: Vec<f32>, lat_down: Mat<'a>, lat_up: Mat<'a>,
          routed_norm: Vec<f32>, up_exps: Mat<'a>, down_exps: Mat<'a>, up_sh: Mat<'a>, down_sh: Mat<'a> },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    hc_attn: Hc,
    mixer: Mixer<'a>,
    /// FFN norm and stream weights; None on a layer without an FFN.
    ffn: Option<(Vec<f32>, Hc, Ffn<'a>)>,
}

/// Recurrent state of one layer: the last three inputs of the conv, and the delta-net state per head.
#[derive(Default, Clone)]
struct Rec {
    conv: Vec<f32>,
    state: Vec<f32>,
}

/// K, V and indexer keys of an attention layer, one row per position.
#[derive(Default, Clone)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
    idx: Vec<f32>,
    // Device mirror for sparse attention. Reset and device-to-host transitions
    // replace the whole Kv, so a new sequence cannot reuse stale rows.
    sparse: Option<crate::deepseek::mat::dev::NemoSparse>,
}

/// The MTP draft block of the file (`blk.{n_layer}.*`, `nextn_predict_layers = 1`), after llama.cpp's `build_mtp`
/// and Basalt's Mistral5 MTP: a plain attention layer with its own K/V and indexer rows and a latent MoE, fed per
/// position with the next token's embedding and the trunk's final hidden state there (`eh_proj`), and read out
/// through `shared_head_norm` and the trunk's `output.weight`. Row `r` of its cache holds the entry built from the
/// trunk hidden state at position `r` and the token at `r + 1`; its logits are the guess at the token after that.
pub(super) struct Mtp<'a> {
    layer: Layer<'a>,
    eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head_norm: Vec<f32>,
    kv: Kv,
    /// Trunk hidden states (after `head_read` and `out_norm`) of positions `m..` not yet put into `kv`.
    hs: Vec<Vec<f32>>,
    m: usize,
}

/// Device buffers of the card decode path with the draft block (`Win::new`): the head's hidden, logits and argmax
/// buffers of a 2-token window, scratch and device copies of the draft block's norm weights, the host-mapped row of its
/// K, V and indexer key, and snapshots of the recurrent layers' device states for a verify rollback.
struct Win {
    /// Up rows of the shared (or dense) expert for two tokens: the widest layer's rows per token.
    shup: Buf,
    hidden: Buf,
    /// Two rows of the trunk's output logits (`output.weight` rows).
    logits: Buf,
    amax: Buf,
    emb: Buf, hid: Buf, cat: Buf, x: Buf, t1: Buf, t2: Buf,
    q: Buf, k: Buf, v: Buf, ik: Buf, iq: Buf, iw: Buf, att1: Buf, res: Buf,
    ffn_in: Buf, rt_in: Buf, dsums: Buf, dshup: Buf,
    /// Host-mapped rows of the draft block's K, V and indexer key: two rows of `[hd, hd, id]` floats (a deferred
    /// `kv_only` row and the draft row).
    dr_kvh: Buf, dr_kvh_ptr: usize,
    /// Scratch word for the cache prefetch kernel's conditional store.
    pf_sink: Buf,
    /// Device norm weights of the draft block: enorm, hnorm, attn_norm, ffn_norm, pre_norm, routed_norm, head_norm,
    /// indexer k_norm (weight, bias), indexer q_norm (weight, bias), router bias.
    norms: Vec<Buf>,
    /// Per recurrent layer: its conv and delta-net state after the first row of a two-token window.
    mids: Vec<(usize, Buf)>,
}

impl Win {
    fn new(m: &NemoModel<'_>, d: &crate::deepseek::mat::dev::Dev) -> Option<Win> {
        use crate::deepseek::mat::dev::STAGED;
        let cfg = &m.cfg;
        let n = cfg.n_embd;
        let mt = m.mtp.as_ref()?;
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, k_norm } = &mt.layer.mixer else { return None };
        let Some((_, _, Ffn::Moe { gate_inp, bias, lat_down, lat_up, routed_norm, up_exps: _, down_exps: _, up_sh, down_sh, pre_norm, .. })) = &mt.layer.ffn else { return None };
        let ok = |x: &Mat| d.part_of(x) == Some(0) && x.gpu != Some(STAGED);
        if ![mt.eh_proj, *q, *k, *v, *o, *idx_k, *idx_q, *idx_w, *gate_inp, *lat_down, *lat_up, *up_sh, *down_sh, m.out_w].iter().all(|x| ok(x)) { return None; }
        let be = &*d.parts.first()?.be;
        let z = |floats: usize| be.alloc(4 * floats.max(1)).ok();
        let up = |v: &[f32]| -> Option<Buf> { let b = be.alloc(4 * v.len().max(1)).ok()?; be.put(v, &b, 0).ok()?; Some(b) };
        let shup_rows = m.layers.iter().filter_map(|l| l.ffn.as_ref().map(|(_, _, f)| match f {
            Ffn::Moe { up_sh, .. } => up_sh.rows, Ffn::Dense { up, .. } => up.rows })).chain([up_sh.rows]).max().unwrap_or(1);
        let (dr_kvh, dr_p) = be.alloc_host_mapped(4 * 2 * (2 * cfg.head_dim + cfg.idx_dim)).ok().flatten()?;
        let norms: Vec<Buf> = vec![
            up(&mt.enorm)?, up(&mt.hnorm)?, up(&mt.layer.attn_norm)?, up(&mt.layer.ffn.as_ref()?.0)?, up(pre_norm)?,
            up(routed_norm)?, up(&mt.head_norm)?, up(&k_norm.0)?, up(&k_norm.1)?, up(&q_norm.0)?, up(&q_norm.1)?, up(bias)?,
        ];
        let mut mids = vec![];
        for (il, g) in m.gdev.iter().enumerate() {
            if g.is_none() { continue; }
            let floats = m.rec[il].conv.len() + m.rec[il].state.len();
            mids.push((il, z(floats)?));
        }
        Some(Win {
            shup: z(2 * shup_rows)?, hidden: z(2 * n)?, logits: z(2 * m.out_w.rows)?, amax: be.alloc(8).ok()?,
            emb: z(n)?, hid: z(n)?, cat: z(2 * n)?, x: z(n)?, t1: z(n)?, t2: z(n)?,
            q: z(cfg.n_head * cfg.head_dim)?, k: z(cfg.head_dim)?, v: z(cfg.head_dim)?, ik: z(cfg.idx_dim)?,
            iq: z(cfg.idx_heads * cfg.idx_dim)?, iw: z(cfg.idx_heads)?, att1: z(cfg.n_head * cfg.head_dim)?, res: z(n)?,
            ffn_in: z(n)?, rt_in: z(n)?, dsums: z(cfg.latent)?, dshup: z(up_sh.rows)?,
            pf_sink: be.alloc(16).ok()?,
            dr_kvh, dr_kvh_ptr: dr_p as usize, norms, mids,
        })
    }
}

/// What the draft block's path on the card keeps beside its cache rows (`draft_rows`): a host-mapped staging buffer for
/// the CPU's f32 copy of a prompt chunk's rows, the block's norm weights and the buffer for one pending row's hidden
/// state and embedding.
struct MtpCard {
    stage: Buf,
    stage_ptr: usize,
    stage_rows: usize,
    /// enorm, hnorm, attn_norm, indexer k_norm weight and bias.
    norms: Vec<Buf>,
    hbuf: Buf,
}

/// The state of a `NemoModel` after `toks` (`NemoModel::checkpoint`), after Inkling 2's: the K, V and indexer rows of
/// the positions before `toks.len()` are never written again by later tokens (host, card and decode caches alike), so
/// only their count is kept; the recurrent layers' conv and delta-net states are overwritten by every token, so they
/// are copied (to the host, about 32 MB for the 32 recurrent layers of NemoChonk Nano). Valid until the model's `reset`.
#[derive(Clone)]
pub struct Checkpoint {
    pub toks: Vec<u32>,
    rec: Vec<Rec>,
    /// The decode caches on the device held the rows (`kv_dev`), not the host `kv`.
    kv_dev: bool,
    /// The draft block: rows in its cache and its pending hidden rows.
    mtp: Option<(usize, Vec<Vec<f32>>)>,
}

impl Checkpoint {
    /// The model's rows are in host memory now (`NemoModel::park`): what the device's decode caches held is there too.
    pub fn rows_to_host(&mut self) { self.kv_dev = false; }
    /// Host bytes of the recurrent states.
    pub fn bytes(&self) -> usize { rec_bytes(&self.rec) + 4 * self.toks.len() }
}

fn rec_bytes(rec: &[Rec]) -> usize { rec.iter().map(|r| 4 * (r.conv.len() + r.state.len())).sum() }

/// The rows of a `Kv` in a parked conversation, in half precision: every path rounds them to it (`round_f16`, `nemo_kv`).
struct Rows {
    k: Vec<f16>,
    v: Vec<f16>,
    idx: Vec<f16>,
}

impl Rows {
    fn of(kv: Kv) -> Rows {
        use half::slice::HalfFloatSliceExt;
        let half = |x: Vec<f32>| {
            let mut h = vec![f16::ZERO; x.len()];
            h.convert_from_f32_slice(&x);
            debug_assert!(h.iter().zip(&x).all(|(h, x)| h.to_f32() == *x), "nemochonk: a cache row not in half precision");
            h
        };
        Rows { k: half(kv.k), v: half(kv.v), idx: half(kv.idx) }
    }
    /// The first `n` rows, with `hd` values of K and of V and `id` of the indexer key each; none of a recurrent layer.
    fn first(&self, n: usize, hd: usize, id: usize) -> Kv {
        use half::slice::HalfFloatSliceExt;
        if self.k.is_empty() { return Kv::default(); }
        let full = |h: &[f16]| { let mut x = vec![0f32; h.len()]; h.convert_to_f32_slice(&mut x); x };
        Kv { k: full(&self.k[..n * hd]), v: full(&self.v[..n * hd]), idx: full(&self.idx[..n * id]), sparse: None }
    }
    fn bytes(&self) -> usize { 2 * (self.k.len() + self.v.len() + self.idx.len()) }
}

/// A conversation taken out of a `NemoModel` (`park`): all that `reset` drops, in host memory. The rows are the model's
/// own host copies; the card's go, and come up again with the next step there.
pub struct Parked {
    pub toks: Vec<u32>,
    rec: Vec<Rec>,
    kv: Vec<Rows>,
    /// The draft block's rows, pending hidden rows and row count.
    mtp: Option<(Rows, Vec<Vec<f32>>, usize)>,
}

impl Parked {
    pub fn bytes(&self) -> usize {
        4 * self.toks.len() + rec_bytes(&self.rec) + self.kv.iter().map(Rows::bytes).sum::<usize>()
            + self.mtp.as_ref().map_or(0, |(k, hs, _)| k.bytes() + hs.iter().map(|h| 4 * h.len()).sum::<usize>())
    }
}

/// Token ids from here on are rows of images, which no vocabulary has.
pub const IMAGE: u32 = 1 << 31;

/// The pseudo token ids of the `n` rows of the image whose source hashes to `hash`. They follow from the image alone, so
/// whatever compares token ids (the prefix kept across requests, checkpoints) tells images apart.
pub fn image_ids(hash: u64, n: usize) -> std::ops::Range<u32> {
    // Below the top by more rows than an image has.
    let first = IMAGE | ((hash ^ hash >> 32) as u32 % (IMAGE - (1 << 20)));
    first..first + n as u32
}

/// What goes into the model for a token: a row of the embedding table, or for a pseudo token of an image a row of the encoder's output.
struct Embd<'a> {
    table: Mat<'a>,
    /// The encoded images of the conversation, by the first of their pseudo token ids (`image_ids`).
    images: std::collections::BTreeMap<u32, std::sync::Arc<Vec<Vec<f32>>>>,
}

impl Embd<'_> {
    fn row_into(&self, t: usize, out: &mut [f32]) {
        if t < IMAGE as usize { return self.table.row_into(t, out); }
        let (first, rows) = self.images.range(..=t as u32).next_back().expect("nemochonk: an image row without its image");
        out.copy_from_slice(&rows[t - *first as usize]);
    }
}

pub struct NemoModel<'a> {
    pub cfg: NemoConfig,
    tok_embd: Embd<'a>,
    /// What `give_up` freed: the bytes, and of a cache without portions the expert matrices, the last used first
    /// (`Dev::unrelease`).
    #[allow(clippy::type_complexity)]
    away: Option<(usize, Vec<(u64, (usize, usize, crate::quant::GgmlType, usize, usize, f32))>)>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    head_read: Vec<f32>,
    layers: Vec<Layer<'a>>,
    rec: Vec<Rec>,
    kv: Vec<Kv>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// CUDA can keep the squared activation between GEMMs on device, with different
    /// rounding from the old host path. Choose once when loading the model.
    device_moe: bool,
    /// `--fixed-experts` (`STRATA_FIXED_EXPERTS`): no expert changes place once `held`, so a repeated prompt gives the same bits.
    fixed: bool,
    /// The experts in VRAM are final (`hold_experts`): lookups neither fill nor swap slots.
    held: bool,
    /// The experts (layer, expert) that were in VRAM then: the ones that come back when a prompt's loan of the slots ends.
    held_set: Vec<(usize, usize)>,
    /// Device copies of the recurrent layers (`Dev::nemo_gdp_new`), None for an attention layer; empty when a decode
    /// token cannot run them on the GPU (no GPU, or a matrix is not in VRAM).
    gdev: Vec<Option<crate::deepseek::mat::dev::NemoGdp>>,
    /// Where the recurrent state is current: the host `rec` (after a CPU forward) or the device copies (after GPU tokens).
    on_device: bool,
    /// The streams, norms and caches of the all-device decode (`dev.rs`); None when an attention layer or the head is not in VRAM.
    ndev: Option<super::dev::NemoDev>,
    /// The device route of a decode token (`STRATA_NEMO_DEVROUTE`): expert tables, layer mailboxes and the CPU worker.
    route: Option<super::route::DevRoute>,
    /// The file's MTP draft block (`nextn_predict_layers = 1`); None without one or with `--mtp 0`/off.
    mtp: Option<Mtp<'a>>,
    /// Trunk hidden rows (after `head_read` and `out_norm`) of the pass that just ran, for the draft block.
    cap: Vec<Vec<f32>>,
    /// Draft attempts and how many of them the trunk accepted.
    pub drafts: (u64, u64),
    /// The greedy token of the last card verify window's kept row (the logits stay on the card).
    last_argmax: Option<u32>,
    /// Device buffers of the card decode path with the draft block (`Win::new`).
    win: Option<Win>,
    /// Whether the card decode path was tried (its result: `win.is_some()` and route).
    card_ok: Option<bool>,
    /// The rows of the on-card prompt chunk (`forward_chunk_dev`), allocated by the first chunk that runs there.
    cdev: Option<super::dev::ChunkDev>,
    /// Host-mapped memory where an on-card chunk's attention layers leave their rounded K, V and indexer-key rows
    /// (f32, `cdev`'s capacity of each a layer) for `kv`, read once the chunk is through: (buffer, pointer, tokens).
    kvh: Option<(crate::backend::Buf, usize, usize)>,
    /// The chunk buffers on the card are those of a chunk that ran beside the expert cache, without a loan of it: they stay
    /// for the next such chunk until a loan or the rows of the context need their room (`drop_chunk`).
    chunk_stays: bool,
    /// The draft block's cache and scratch on the card once a card prompt feed or draft allocated them.
    mtp_card: Option<MtpCard>,
    /// The position where the prompt being prefilled ends (`prefill`): the loan leaves room for the rows up to it.
    prompt_end: usize,
    /// The end of a prompt read in several `prefill` calls (`expect_prompt`); 0: each call is a prompt.
    prompt_total: usize,
    /// The chunk size found for the prompt being read (`fit_chunk`) and that prompt's end; an end of 0: none yet.
    chunk_found: (usize, usize),
    /// The K/V and indexer caches are current on the device (rows `0..dev_rows`) instead of in `kv`.
    kv_dev: bool,
    dev_rows: usize,
    /// The caches the prompt path keeps on the card (`card_key`) hold rows `0..card_rows`, written by decode tokens past
    /// the indexer's `top_k` keys (`mix_attn_card`), and `kv` only the rows it has: the rest come back when the host path needs them.
    kv_card: bool,
    card_rows: usize,
    /// `STRATA_NEMO_CHECK_DEV`: the token that is running is the host-path reference run.
    force_host: bool,
    /// Streams after each layer of the host reference token (`STRATA_NEMO_CHECK_DEV`).
    chk: Vec<Vec<f32>>,
    /// The same, right after each layer's mixer.
    chk_mid: Vec<Vec<f32>>,
    /// This model's number among the ones opened in the process: the keys of its K/V and indexer rows on the card.
    id: usize,
    /// The expert slots lent to the prompt that is running and its staging (`lend_begin`); None outside a prompt.
    lend: std::sync::Mutex<Option<Lend>>,
    /// Every routed expert lies in host memory the card copies from (`expert_homes`): a prompt may borrow the cache.
    homed: bool,
    /// What the prompt chunks measured of the two ways to the experts off the card, and the chunk being read.
    ways: std::sync::Mutex<Pace>,
    /// For tests: the hidden rows of the chunks of a `prefill_all`.
    all: Option<Vec<Vec<f32>>>,
    /// Heap bytes of the MXFP8 matrices (`repack_fp8`) the `Mat`s point into: read through those `Mat`s only, never
    /// through this field. Declared last, so it drops after them; a `Mat` copied out of the model must not outlive it.
    _repacked: Vec<Box<[u8]>>,
    /// The host memory of the expert tensors `expert_homes` moved: the same rule.
    _homes: Vec<crate::backend::Buf>,
}

/// Whether prompt chunks take the path that keeps their streams and attention on the card: fast mode on Vulkan and HIP,
/// the backends with its kernels. Everywhere else a chunk runs stage by stage, as `forward_inner` has it. Without
/// host-mapped memory (HIP) the host still chooses the experts and keeps the cache rows (`attention_chunk_dev`).
pub(crate) fn card_prompt() -> bool { fast() && crate::deepseek::mat::dev_info().is_some_and(|d| matches!(d.0, "vulkan" | "hip")) }

/// The prompt chunk the user asked for (`--chunk`, `set_chunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chunk {
    /// No `--chunk`: `CARD_CHUNK` tokens on the card's path, halved where the card lacks the room, `MIN_CHUNK` elsewhere.
    Unset,
    /// `--chunk N`: N tokens, never halved.
    Fixed(usize),
    /// `--chunk dynamic`: on the card's path each prompt takes the largest chunk that fits, from this many tokens down.
    Dynamic(usize),
}

/// The prompt chunk on the card's path without `--chunk`, and the largest one a load with `--arena` reserves room for
/// (`reserved_chunk`): a larger one borrows its room from the expert cache (`lend_begin`).
const CARD_CHUNK: usize = 8192;
/// The prompt chunk off the card's path, and where halving ends on it.
const MIN_CHUNK: usize = 1024;
/// The most tokens one stream read or write launches.
const MAX_ROWS: usize = 65535;

static CHUNK: std::sync::Mutex<Chunk> = std::sync::Mutex::new(Chunk::Unset);
/// `--chunk` for the models loaded from now on. Before the GPU opens: the reserve follows it (`reserved_chunk`).
pub fn set_chunk(c: Chunk) { *CHUNK.lock().unwrap_or_else(|e| e.into_inner()) = c; }

/// `STRATA_NEMO_CHUNK` as a fixed chunk, else `set_chunk`'s.
fn chunk_asked() -> Chunk {
    std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse().ok())
        .map_or_else(|| *CHUNK.lock().unwrap_or_else(|e| e.into_inner()), Chunk::Fixed)
}

impl Chunk {
    /// The chunk a prompt starts with and the smallest it is halved to, on the card's path (`card`) or elsewhere.
    fn sizes(self, card: bool) -> (usize, usize) {
        match self {
            Chunk::Fixed(n) => (n.max(1), n.max(1)),
            Chunk::Unset if card => (CARD_CHUNK, MIN_CHUNK),
            Chunk::Dynamic(max) if card => (max.max(1), MIN_CHUNK.min(max.max(1))),
            _ => (MIN_CHUNK, MIN_CHUNK),
        }
    }

    /// The tokens of the chunk whose buffers a load with a context of `ctx` tokens keeps free of weights; `lends`: a
    /// prompt can borrow the expert cache. A dynamic chunk then borrows all but the smallest, and a fixed one what it
    /// takes past `CARD_CHUNK`.
    fn reserved(self, lends: bool, ctx: usize) -> usize {
        match (self, self.sizes(true)) {
            (Chunk::Dynamic(_), (_, min)) if lends => min,
            (Chunk::Fixed(_), (n, _)) if !lends => n.min(ctx.max(CARD_CHUNK)),
            (_, (n, _)) => n.min(CARD_CHUNK),
        }
    }
}

/// `Chunk::reserved` of the chunk asked for (`deepseek::mat::reserve_vulkan_for`).
pub(crate) fn reserved_chunk(lends: bool, ctx: usize) -> usize { chunk_asked().reserved(lends, ctx) }

/// A combine on the card gave up waiting for the CPU's experts (`nemo_moe_combine.comp`): the step's results are not its own.
const NO_ANSWER: &str = "nemochonk: the CPU expert worker did not answer the card in time, the token did not finish";
/// The models opened so far (`NemoModel::id`).
static MODELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The prompt-chunk stages that fell back to the CPU, each said once (`cpu_fallback`).
static FALLBACK: [std::sync::atomic::AtomicBool; 4] = [const { std::sync::atomic::AtomicBool::new(false) }; 4];
const STAGES: [&str; 4] = ["recurrent layers", "attention", "MoE input", "routed experts"];
const REC: usize = 0;
const ATT: usize = 1;
const MOE_IN: usize = 2;
const EXPERTS: usize = 3;

/// A prompt chunk that should have run stage `i` of `STAGES` on the GPU runs it on the CPU: say so, once a stage. Only
/// where the backend has the prompt-chunk kernels: Vulkan, and HIP in fast mode; elsewhere the CPU is the expected path.
fn cpu_fallback(i: usize) {
    let kernels = crate::deepseek::mat::dev::opened().is_some_and(|d| match d.lock().unwrap_or_else(|e| e.into_inner()).info().0 { "vulkan" => true, "hip" => fast(), _ => false });
    if kernels && !FALLBACK[i].swap(true, std::sync::atomic::Ordering::Relaxed) {
        crate::say!("warning: nemochonk: the GPU could not take a prompt chunk's {}; it runs on the CPU", STAGES[i]);
    }
}

/// The prompt-chunk stages that fell back to the CPU so far in this process (`cpu_fallback`).
pub fn cpu_fallbacks() -> Vec<&'static str> {
    STAGES.iter().zip(&FALLBACK).filter(|(_, f)| f.load(std::sync::atomic::Ordering::Relaxed)).map(|(s, _)| *s).collect()
}

/// The stages of an on-card prompt chunk (`forward_chunk_dev`) that read their input back and ran on the host path
/// instead, each said once; and the number of chunks that ran on the card.
static DEV_FALLBACK: [std::sync::atomic::AtomicBool; 5] = [const { std::sync::atomic::AtomicBool::new(false) }; 5];
const DEV_STAGES: [&str; 5] = ["recurrent layers", "attention", "MoE", "dense FFN", "attention key selection"];
static DEV_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn dev_fallback(i: usize) {
    if !DEV_FALLBACK[i].swap(true, std::sync::atomic::Ordering::Relaxed) {
        crate::say!("warning: nemochonk: an on-card prompt chunk's {} ran through the host", DEV_STAGES[i]);
    }
}

/// The stages of on-card prompt chunks that went through the host so far in this process (`dev_fallback`).
pub fn dev_chunk_fallbacks() -> Vec<&'static str> {
    DEV_STAGES.iter().zip(&DEV_FALLBACK).filter(|(_, f)| f.load(std::sync::atomic::Ordering::Relaxed)).map(|(s, _)| *s).collect()
}

/// The prompt chunks that ran on the card (`forward_chunk_dev`) so far in this process.
pub fn dev_chunks() -> usize { DEV_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) }

static DEV_ATT_KEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The attention layers of on-card prompt chunks whose queries and output stayed on the card (`idx_attn_rows_dev`)
/// so far in this process.
pub fn dev_attn_kept() -> usize { DEV_ATT_KEPT.load(std::sync::atomic::Ordering::Relaxed) }

/// A small tensor as f32 values, read from the host map (a GPU copy of it would never be used).
fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = Mat::load_host(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows { m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]); }
    Ok(v)
}

/// Whether weights of type `ty` can run on `backend`. A plain matrix of F16 is converted to F32 on upload; routed
/// experts (`expert`) are handed to the GPU in their own type (resident or staged), so F16 has no kernels there.
fn gpu_ok(ty: crate::quant::GgmlType, backend: &str, expert: bool) -> bool {
    ty.gpu(backend) || ty == crate::quant::GgmlType::F16 && !expert
}

/// Whether the prompt products of dense matrix `name` take x in 8 bits (E4M3) in fast mode: the shared experts, the dense FFN and
/// the projections into the recurrent layers, 87 % of the dense work. The outputs of the recurrent layers and the attention
/// with its indexer keep f16: for their share of the work they moved the output's probabilities the most, on two texts at 64K.
/// Development switch: `STRATA_NEMO_DENSE_F16=1` keeps all of them in f16 (A/B).
fn f8x(g: &Gguf, name: &str) -> bool {
    if !fast() || std::env::var_os("STRATA_NEMO_DENSE_F16").is_some() { return false; }
    let Some((layer, part)) = name.strip_prefix("blk.").and_then(|n| n.split_once('.')) else { return false };
    match part {
        "ffn_up_shexp.weight" | "ffn_down_shexp.weight" | "ffn_up.weight" | "ffn_down.weight" => true,
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_gate.weight" => g.tensors.contains_key(&format!("blk.{layer}.ssm_alpha.weight")),
        _ => false,
    }
}

/// `Mat::load`, but a weight whose GGUF shape has trailing 1-dims (`[3072, 24, 1, 1]`) goes to VRAM too.
/// A weight type without kernels on the open backend (for example, F16 experts) is an error: the expert paths
/// would hand it to the GPU anyway. A BF16 matrix on the FP8 grid (`repack_fp8`) is loaded as its MXFP8 repack, whose
/// bytes go to `packs`; a stored MXFP8 matrix (type 141 from the converter) is used as is.
fn load<'a>(g: &'a Gguf, name: &str, packs: &std::cell::RefCell<Packs>) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    let src = m.data;
    let heap = if let Some(b) = repack_fp8(name, &m) {
        let mut p = packs.borrow_mut();
        (p.bf16, p.fp8) = (p.bf16 + m.data.len(), p.fp8 + b.len());
        // SAFETY: the box's heap bytes stay put when it moves into `NemoModel::_repacked`, which drops after every Mat
        // of the model and is never written. Their pages are never dropped either (`Dev::upload_heap` below): the CPU
        // paths read `m.data` (a matvec without a VRAM copy, `STRATA_NEMO_CHECK`).
        (m.data, m.ty) = (unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }, crate::quant::GgmlType::MXFP8);
        p.boxes.push(b);
        true
    } else { false };
    if let Some((backend, ..)) = crate::deepseek::mat::dev_info() {
        anyhow::ensure!(gpu_ok(m.ty, backend, name.contains("_exps")),
            "{name} is {}, which has no {backend} kernels (STRATA_DS_GPU=0 runs the model on the CPU)", m.ty.name());
    }
    if !name.contains("_exps") {
        m.gpu = crate::deepseek::mat::dev::get().and_then(|d| {
            let mut d = d.lock().unwrap();
            if f8x(g, name) { return d.upload_f8x(src, m.data, m.ty, m.rows, m.cols, m.scale, heap); }
            if heap { d.upload_heap(src, m.data, m.ty, m.rows, m.cols, m.scale) } else { d.upload(m.data, m.ty, m.rows, m.cols, m.scale) }
        });
    }
    Ok(m)
}

/// The MXFP8 repacks of a model's load and their sizes (`load`).
#[derive(Default)]
struct Packs { boxes: Vec<Box<[u8]>>, bf16: usize, fp8: usize }

/// A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 along a row an E4M3
/// value times one power of two, as weights dequantised from block-scaled FP8 are) comes back as MXFP8: the same values
/// in 33 bytes a block instead of 64 (`quant::bf16_blocks_to_mxfp8`, exact to the bit or nothing: a matrix with a block off
/// the grid stays BF16, the check stopping at that block). Matrices already stored as MXFP8 in the file (type 141, from
/// `tools/convert_nemochonk_mxfp8.py`) are used as stored and not repacked. Which of a file's BF16 matrices qualify is
/// decided per matrix at load; the `detail` line says how many. Only on the CPU and on Vulkan: CUDA and HIP have no MXFP8
/// kernels, so a stored MXFP8 matrix is refused at load there and a BF16 matrix stays BF16. `STRATA_NEMO_NOFP8=1` turns
/// the load-time BF16 repack off; stored MXFP8 tensors are still read as MXFP8.
fn repack_fp8(name: &str, m: &Mat) -> Option<Box<[u8]>> {
    use crate::quant::GgmlType;
    if m.ty != GgmlType::BF16 || m.cols % 32 != 0 || name.contains("_exps") || std::env::var_os("STRATA_NEMO_NOFP8").is_some() { return None; }
    if let Some((be, ..)) = crate::deepseek::mat::dev_info() && !GgmlType::MXFP8.gpu(be) { return None; }
    repack_fp8_bytes(m.data)
}

/// `repack_fp8`'s bytes: the exact repack of `data` (BF16 rows, columns a multiple of 32), else nothing.
fn repack_fp8_bytes(data: &[u8]) -> Option<Box<[u8]>> {
    const CHUNK: usize = 1 << 16;  // values a task: 128 KiB of BF16
    let mut out = vec![0u8; data.len() / 64 * 33].into_boxed_slice();
    data.par_chunks(2 * CHUNK).zip(out.par_chunks_mut(CHUNK / 32 * 33)).all(|(s, d)| crate::quant::bf16_blocks_to_mxfp8(s, d)).then_some(out)
}

/// Says once when RADV offers no transfer queue: a prompt that borrows the expert cache then copies and computes in turn.
/// Mesa has the switch since 24.0 as `RADV_PERFTEST` and since 26.1 as `RADV_EXPERIMENTAL`, for GFX9 and newer cards.
fn note_no_transfer_queue() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let Some(d) = crate::deepseek::mat::dev::get() else { return };
    let d = d.lock().unwrap();
    let Some(p) = d.parts.first() else { return };
    if p.be.beside_overlaps() || !p.be.device().contains("RADV") || std::env::var_os("STRATA_VK_NO_TQ").is_some() { return; }
    let asked = ["RADV_EXPERIMENTAL", "RADV_PERFTEST"].into_iter().find(|k| std::env::var(k).is_ok_and(|v| v.contains("transfer_queue")));
    ONCE.call_once(|| match asked {
        None => crate::say!("note: RADV has no transfer queue here, so experts are not copied while the GPU computes and long prompts take \
            almost twice as long. Set RADV_EXPERIMENTAL=transfer_queue (Mesa before 26.1: RADV_PERFTEST=transfer_queue) to turn it on."),
        Some(k) => crate::say!("note: {k}=transfer_queue is set, but this driver offers no transfer queue, so long prompts take almost twice as \
            long. It needs Mesa 26.1 or newer, or RADV_PERFTEST=transfer_queue with Mesa 24.0 to 26.0, and a GFX9 or newer card."),
    });
}

/// `--arena` where the GPU copies from host memory in place (`Backend::alloc_host_mapped`, Vulkan on a discrete card):
/// the routed experts move there, tensor by tensor from the first layer on, at most `cap` bytes and as long as 6 GB of
/// RAM stay free. Staged experts and expert cache fills then skip the staging buffer, and the CPU experts read the same
/// copy. The tensors after that stay where the file is (mapped, or in RAM when `--arena` read all of it). The returned
/// buffers own the memory the `Mat`s of `layers` point into. When all of them moved, the down experts are stored by column
/// (`down_by_column`).
fn expert_homes<'a, 'b: 'a>(layers: impl Iterator<Item = (&'a Gguf, usize, &'a mut Layer<'b>)>, cap: usize, ne: usize) -> Vec<crate::backend::Buf> {
    let Some(d) = crate::deepseek::mat::dev::get() else { return vec![] };
    let d = d.lock().unwrap();
    let Some(p) = d.parts.first() else { return vec![] };
    let t0 = std::time::Instant::now();
    let offered = matches!(p.be.alloc_host_mapped(1 << 20), Ok(Some(_)));
    let (mut homes, mut bytes, mut all, mut full) = (vec![], 0usize, 0usize, false);
    let mut downs: Vec<(&mut Mat, *mut u8)> = vec![];
    for (g, il, l) in layers {
        let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &mut l.ffn else { continue };
        for (name, m) in [("ffn_up_exps", up_exps), ("ffn_down_exps", down_exps)] {
            let n = m.data.len();
            all += n;
            if full { continue; }
            let t = &g.tensors[&format!("blk.{il}.{name}.weight")];
            full = bytes + n > cap || crate::memory::available_ram().is_none_or(|r| (r as usize) < n + g.move_spare(t));
            let home = if full { None } else { p.be.alloc_host_mapped(n).unwrap_or_else(|e| { crate::say!("arena: {e:#}"); None }) };
            let Some((b, at)) = home else { full = true; continue };
            // SAFETY: `n` bytes of a live allocation nothing else uses yet. After the copy they are only read, and `b`
            // goes to `NemoModel::_homes`, which drops after every `Mat` of the model.
            let to = unsafe { std::slice::from_raw_parts_mut(at, n) };
            if let Err(e) = g.move_out(t, to) {
                crate::say!("arena: {e:#}");
                full = true;
                continue;
            }
            m.data = unsafe { std::slice::from_raw_parts(at, n) };
            bytes += n;
            homes.push(b);
            if name == "ffn_down_exps" { downs.push((m, at)); }
        }
    }
    if p.be.name() == "vulkan" {
        crate::say!("arena: {} of {} MB of NemoChonk's experts in host memory the GPU copies from, {:.1} s", bytes >> 20, all >> 20, t0.elapsed().as_secs_f64());
        if fast() && offered && bytes < all {
            crate::say!("note: a prompt borrows the expert cache only with all of them there, so long prompts are read more slowly; {} MB more free RAM \
                or driver memory (on AMD the GTT size, `ttm.pages_limit`) would hold them", (all - bytes) >> 20);
        }
    }
    if !full && d.parts.len() == 1 && p.be.moe_f8_cols_ok() && p.be.nemo_dev_route_ok() { down_by_column(downs, ne); }
    homes
}

/// The down experts stored by column in their host memory (`GgmlType::MXFP4Cols`), each in place: after the squared ReLU 85 to
/// 91 % of the activation is zero, and neither the CPU worker nor the card reads the columns of a zero while decoding. All of
/// them or none, and only for the paths that take them: fast mode with the device route. `at` is where a matrix lies.
/// Development switch: `STRATA_NEMO_DOWN_ROWS=1` keeps them by row (A/B).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn down_by_column(downs: Vec<(&mut Mat, *mut u8)>, ne: usize) {
    use crate::{cpu_moe::mxfp4_cols, quant::GgmlType};
    if !fast() || std::env::var_os("STRATA_NEMO_DEVROUTE").is_none() || std::env::var_os("STRATA_NEMO_DOWN_ROWS").is_some() { return; }
    if downs.is_empty() || downs.iter().any(|(m, _)| m.ty != GgmlType::MXFP4 || m.scale != 1.0 || m.rows % ne != 0 || !mxfp4_cols::takes(m.rows / ne, m.cols)) { return; }
    let t0 = std::time::Instant::now();
    let n = downs.len();
    for (m, at) in downs {
        let (len, one) = (m.data.len(), m.data.len() / ne);
        m.data = &[];
        // SAFETY: `len` bytes of the matrix's own allocation (`expert_homes`), which nothing reads yet: its only slice went
        // the line above, and nothing was copied to the card.
        unsafe { std::slice::from_raw_parts_mut(at, len) }.par_chunks_mut(one).for_each_init(Vec::new, |buf, e| mxfp4_cols::to_cols(e, m.cols, buf));
        m.data = unsafe { std::slice::from_raw_parts(at, len) };
        m.ty = GgmlType::MXFP4Cols;
    }
    crate::say!("arena: the {n} down expert tensors stored by column, {:.1} s", t0.elapsed().as_secs_f64());
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn down_by_column(_downs: Vec<(&mut Mat, *mut u8)>, _ne: usize) {}

static HITS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// The staged experts of on-card prompt chunks (`moe_chunk_dev`): streamed through the slots, run on the CPU.
static DEV_STAGED: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// The staged experts of on-card prompt chunks so far in this process: (streamed through the slots, run on the CPU).
pub fn dev_chunk_staged() -> (u64, u64) {
    (DEV_STAGED[0].load(std::sync::atomic::Ordering::Relaxed), DEV_STAGED[1].load(std::sync::atomic::Ordering::Relaxed))
}
static DEV_LENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// MoE layers of on-card chunks whose experts ran from the borrowed expert cache (`Lend`), for the tests.
pub fn dev_chunk_lent() -> u64 { DEV_LENT.load(std::sync::atomic::Ordering::Relaxed) }
static PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TAIL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WO_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static R2_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_UP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPUS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static JOIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Time a decode token waits for the router logits and latent readback (`STRATA_NEMO_EARLYMOE`).
static EARLY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Host time of the device route's between-token admission (`STRATA_NEMO_DEVROUTE`), its worker's busy time, and the
/// MoE layers it ran (tests).
static ADMIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WORKER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEVROUTE_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// CPU picks and all picks the device route's admission saw (tests).
static DEVROUTE_CPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEVROUTE_ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// MoE layers of decode tokens that ran the device route so far (tests).
pub fn devroute_layers() -> u64 { DEVROUTE_LAYERS.load(std::sync::atomic::Ordering::Relaxed) }
/// (CPU picks, all picks) of the device route so far (tests).
pub fn devroute_picks() -> (u64, u64) {
    (DEVROUTE_CPU.load(std::sync::atomic::Ordering::Relaxed), DEVROUTE_ALL.load(std::sync::atomic::Ordering::Relaxed))
}
static CORE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ATT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MTP_FILE: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);
/// The file the next model takes its MTP draft block from (`--mtp-model`); None: its own, with `STRATA_NEMO_MTP`.
pub fn set_mtp_file(p: Option<&std::path::Path>) { *MTP_FILE.lock().unwrap() = p.map(|p| p.to_path_buf()); }

/// Prompt chunks of at least this many tokens run their routed experts through `relu2_chunk`.
pub fn fast() -> bool { std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1") }

fn gpu_moe_min() -> usize { std::env::var("STRATA_NEMO_GPU_MOE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(48) }

/// The most tokens of a staged expert that runs on the CPU beside an on-card prompt chunk.
fn cpu_most() -> usize { std::env::var("STRATA_NEMO_CPUMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(24) }

/// The draft block's buffers on the card (`card`) with `stage_rows` rows of staging, and the rows of its cache that the
/// card lacks brought up from the host's f32 copy (`mt.kv`). `rows` (`draft_rows`) have their memory
/// (`ensure_positions`); on a device without memory in portions they are renewed here. False when an allocation fails.
#[allow(clippy::too_many_arguments)]
fn mtp_card_ready(card: &mut Option<MtpCard>, mt: &Mtp, d: &mut crate::deepseek::mat::dev::Dev, rows: &[crate::deepseek::mat::dev::RowsAt],
                  ikey: usize, kvkey: usize, cfg: &NemoConfig, stage_rows: usize) -> bool {
    let (n, hd, id) = (cfg.n_embd, cfg.head_dim, cfg.idx_dim);
    (|| -> Option<()> {
        let be = &*d.parts.first()?.be;
        if card.is_none() {
            let up = |v: &[f32]| -> Option<Buf> { let b = be.alloc(4 * v.len().max(1)).ok()?; be.put(v, &b, 0).ok()?; Some(b) };
            let Mixer::Attn { k_norm, .. } = &mt.layer.mixer else { return None };
            let norms = vec![up(&mt.enorm)?, up(&mt.hnorm)?, up(&mt.layer.attn_norm)?, up(&k_norm.0)?, up(&k_norm.1)?];
            let hbuf = be.alloc(4 * 2 * n).ok()?;
            let rows = stage_rows.max(1);
            let (stage, sp) = be.alloc_host_mapped(4 * rows * (2 * hd + id)).ok().flatten()?;
            *card = Some(MtpCard { stage, stage_ptr: sp as usize, stage_rows: rows, norms, hbuf });
        }
        let c = card.as_mut()?;
        if stage_rows > c.stage_rows {
            let rows = stage_rows.max(c.stage_rows + c.stage_rows / 4);
            let (stage, sp) = be.alloc_host_mapped(4 * rows * (2 * hd + id)).ok().flatten()?;
            c.stage = stage;
            c.stage_ptr = sp as usize;
            c.stage_rows = rows;
        }
        d.rows_renew(rows)?;
        // Rows the card lacks that the host copy has (a new buffer, or rows the host path wrote).
        d.rows_catch_up(ikey, kvkey, mt.m, &mt.kv.k, &mt.kv.v, &mt.kv.idx, hd, id)
    })().is_some()
}

fn hc(g: &Gguf, il: usize, what: &str) -> Result<Hc> {
    let v = |n: &str| vec_f32(g, &format!("blk.{il}.hc_{what}_{n}.weight"));
    Ok(Hc { read: v("read")?, write: v("write")?, mix: v("mix")? })
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, x), w), b) in out.iter_mut().zip(x).zip(w).zip(b) { *o = (x - mean) * inv * w + b; }
}

/// `x / sqrt(sum x^2 + eps)`, as llama.cpp's `build_gdn_l2_norm`.
fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x { *v *= inv; }
}

// Keep the exact routing order (including ties) without sorting unused experts.
fn top_experts(probs: &[f32], bias: &[f32], used: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..probs.len()).collect();
    let rank = |&a: &usize, &b: &usize| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])).then(a.cmp(&b));
    if used < ids.len() {
        ids.select_nth_unstable_by(used, rank);
        ids.truncate(used);
    }
    ids.sort_unstable_by(rank);
    ids
}

fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

fn relu_sqr(x: f32) -> f32 {
    let y = (RELU_CLAMP * (x / RELU_CLAMP).tanh()).max(0.0);
    y * y
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

// Keep independent recurrent rows side by side. Each lane still visits the
// state dimension in order, and the next token sees all three updates.
fn scan_rows<const W: usize>(
    state: &mut [f32], mixed: &[f32], q: &[f32], k: &[f32], decay: &[f32], beta: &[f32],
    h: usize, d: usize, dv: usize, scale: f32,
) -> Vec<Vec<f32>> {
    debug_assert_eq!(dv % W, 0);
    let nt = decay.len() / h;
    let r = HOUSEHOLDER;
    let channels = h * (d + r * (d + dv));
    let blocks: Vec<_> = state.par_chunks_mut(W * d).enumerate().map(|(index, block)| {
        let hd = index * W / dv;
        let j = index * W % dv;
        let mut packed = pack_heads::<W>(block, d);
        let mut result = vec![[0.0; W]; nt];
        for t in 0..nt {
            let e = decay[t * h + hd];
            for row in &mut packed { for x in row { *x *= e; } }
            for step in 0..r {
                let i = (t * r + step) * h + hd;
                let kh = &k[i * d..(i + 1) * d];
                let start = t * channels + h * d * (1 + r) + (step * h + hd) * dv + j;
                let mut delta = crate::ops::head_dots(&packed, kh);
                for lane in 0..W { delta[lane] = (mixed[start + lane] - delta[lane]) * beta[i]; }
                for (row, &v) in packed.iter_mut().zip(kh) {
                    for lane in 0..W { row[lane] += delta[lane] * v; }
                }
            }
            let i = (t * h + hd) * d;
            result[t] = crate::ops::head_dots(&packed, &q[i..i + d]).map(|v| v * scale);
        }
        for (i, row) in packed.iter().enumerate() {
            for lane in 0..W { block[lane * d + i] = row[lane]; }
        }
        result
    }).collect();
    (0..nt).map(|t| blocks.iter().flat_map(|b| b[t]).collect()).collect()
}

fn rows_of(v: &[Vec<f32>]) -> Vec<&[f32]> { v.iter().map(|x| x.as_slice()).collect() }

/// Several matrices, each on its own activations: one GPU round trip when they are all in VRAM. One flat,
/// token-major vector per matrix.
fn proj_x(jobs: &[(&Mat, &[&[f32]])]) -> Vec<Vec<f32>> {
    let detail = crate::deepseek::mat::prof_on();
    let t0 = std::time::Instant::now();
    let mut x = Vec::new();
    for (_, xs) in jobs { for r in *xs { x.extend_from_slice(r); } }
    let t_flat = t0.elapsed();
    let t1 = std::time::Instant::now();
    let y = matvec_rows_many(&jobs.iter().map(|(m, xs)| (**m, xs.len())).collect::<Vec<_>>(), &x);
    let t_mm = t1.elapsed();
    let t2 = std::time::Instant::now();
    let mut at = 0;
    let out: Vec<Vec<f32>> = jobs.iter().map(|(m, xs)| { at += xs.len() * m.rows; y[at - xs.len() * m.rows..at].to_vec() }).collect();
    if detail {
        eprintln!("  proj_x {} jobs: flatten {:.1} ms, matvec_rows_many {:.1} ms, split {:.1} ms", jobs.len(),
            t_flat.as_secs_f64() * 1e3, t_mm.as_secs_f64() * 1e3, t2.elapsed().as_secs_f64() * 1e3);
    }
    out
}

/// Several matrices applied to the same activations.
fn proj(ms: &[&Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() >= 16 && let Some(dev) = crate::deepseek::mat::dev::get()
        && let Some(y) = dev.lock().unwrap().nemo_projections(ms, xs) { return y; }
    proj_x(&ms.iter().map(|m| (*m, xs)).collect::<Vec<_>>())
}

/// The blocks of an on-card chunk's attention rows (`ChunkDev::att`), floats a token: q, k, v, indexer key, indexer
/// query, indexer weights (the projections), then the attention's output, which the output projection reads.
fn att_widths(cfg: &NemoConfig) -> [usize; 7] {
    let q = cfg.n_head * cfg.head_dim;
    [q, cfg.head_dim, cfg.head_dim, cfg.idx_dim, cfg.idx_heads * cfg.idx_dim, cfg.idx_heads, q]
}

fn round_f16(x: &[f32]) -> impl Iterator<Item = f32> + '_ { x.iter().map(|&v| f16::from_f32(v).to_f32()) }

/// The model's rows on the card go with it.
impl Drop for NemoModel<'_> {
    fn drop(&mut self) {
        self.flush_route();
        crate::deepseek::mat::forget_rows(&self.card_keys());
        let lend = self.lend.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        if lend.is_some() && let Some(d) = crate::deepseek::mat::dev::opened() {
            // After a panic (a lost device) the lock is poisoned: a second one here would abort the process.
            let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
            // The staging's slots go back to the arena without waiting for the card: its copies must have run.
            if let Some(p) = d.parts.first() { let _ = p.be.sync(); }
            drop(lend);
            d.forget_lent();
        }
    }
}

/// The choice between the copies ahead of the routing and after it (`Ways`), and the chunk it was made for.
#[derive(Default)]
struct Pace {
    ways: super::ways::Ways,
    /// The chunk's first position, its tokens, whether the prompt had the loan, and its plan (`plan_way`).
    plan: Option<(usize, usize, bool, super::ways::Plan)>,
    ran: super::ways::Ran,
    /// Seconds the loan took to plan.
    begun: f64,
    /// For tests: the way every chunk takes (`force_way`), and how the last one ran.
    forced: Option<bool>,
    last: ChunkRan,
}

/// How an on-card prompt chunk got its experts, for tests: after the routing or ahead of it, with a loan of the expert cache or
/// without; the experts off the card, those the router picked and, had or has the chunk run after the routing, those on the CPU.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChunkRan { pub routed: bool, pub lent: bool, pub off: usize, pub missed: usize, pub on_cpu: usize }

/// A prompt's hold on the expert cache, after Basalt's prompt path (src/models/mistral5/prompt.hpp): at the prompt's
/// start the cache lends the VRAM of its least recently used slots, evenly over the MoE layers, until two layers'
/// staging of the experts off the card fits; per chunk each MoE layer's off-card experts (all of them, whatever the
/// router picks; only the picked ones, once they are known, where `Ways` expects that to be faster) are copied from the arena into one half of the staging in one batch on the transfer queue, two layers
/// ahead; the experts of a layer wait for their layer's copy. When decode resumes, the slots come back and the room
/// left takes the experts the prompt used most (`lend_end`).
pub(super) struct Lend {
    /// The staging's slots and buffers, freed after the prompt.
    spare: Vec<crate::backend::Buf>,
    /// MoE layer index of each layer.
    moe: Vec<Option<usize>>,
    /// Per MoE layer and expert, the (up, down) weights' device addresses: its VRAM slots or its staging.
    at: Vec<Vec<(u64, u64)>>,
    /// Per MoE layer, its copies (address and bytes in the experts' host memory, staging, expert).
    copies: Vec<Vec<(usize, usize, u64, usize)>>,
    /// Per MoE layer, the transfer-queue mark of its copy; per staging half, the compute mark after its last reader.
    copied: Vec<usize>,
    done: [usize; 2],
    /// Per MoE layer and expert, the tokens routed to it in this prompt, and whether it was in VRAM before the loan.
    uses: Vec<Vec<u32>>,
    had: Vec<Vec<bool>>,
}

impl<'a> NemoModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> { Self::with_arena(g, if g.moe.arena { usize::MAX } else { 0 }) }

    /// `new` with at most `arena` bytes of routed experts in host memory the GPU copies from (`expert_homes`).
    pub fn with_arena(g: &'a Gguf, arena: usize) -> Result<Self> {
        let cfg = NemoConfig::from_gguf(g)?;
        // `Mat::load` puts a matrix in VRAM when the GPU path is open (STRATA_DS_GPU=1); the routed experts stay mapped.
        let packs = std::cell::RefCell::new(Packs::default());
        let t0 = std::time::Instant::now();
        let m = |il: usize, n: &str| load(g, &format!("blk.{il}.{n}.weight"), &packs);
        let v = |il: usize, n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let asked = chunk_asked();
        // Plain weights that do not fit beside the reserve of a chunk that may be halved take of it: without them in VRAM
        // no chunk runs on the card.
        if card_prompt() && !matches!(asked, Chunk::Fixed(_)) && let Some(d) = crate::deepseek::mat::dev::get() {
            let plain: usize = g.tensors.values().filter(|t| !t.name.contains("_exps") && t.name != "token_embd.weight").map(|t| g.bytes(t).len()).sum();
            let give = asked.reserved(g.moe.arena, cfg.n_ctx).saturating_sub(asked.sizes(true).1);
            d.lock().unwrap().reserve_give(plain, give * crate::deepseek::mat::CHUNK_TOKEN);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let mixer = if cfg.recurrent(il) {
                Mixer::Gdp {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?, gate: m(il, "attn_gate")?,
                    alpha: m(il, "ssm_alpha")?, beta: m(il, "ssm_beta")?,
                    conv: v(il, "ssm_conv1d.weight")?, a: v(il, "ssm_a.weight")?, dt_b: v(il, "ssm_dt.bias")?, norm: v(il, "ssm_norm.weight")?,
                }
            } else {
                Mixer::Attn {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?,
                    idx_k: m(il, "indexer.attn_k")?, idx_q: m(il, "indexer.attn_q_b")?, idx_w: m(il, "indexer.proj")?,
                    q_norm: (v(il, "indexer.q_norm.weight")?, v(il, "indexer.q_norm.bias")?),
                    k_norm: (v(il, "indexer.k_norm.weight")?, v(il, "indexer.k_norm.bias")?),
                }
            };
            let ffn = if cfg.n_ff_exp[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Moe {
                    read_route: v(il, "hc_moe_read.weight")?, pre_norm: v(il, "ffn_pre_exp_norm.weight")?,
                    gate_inp: m(il, "ffn_gate_inp")?, bias: v(il, "exp_probs_b.bias")?,
                    lat_down: m(il, "ffn_latent_down")?, lat_up: m(il, "ffn_latent_up")?, routed_norm: v(il, "ffn_routed_norm.weight")?,
                    up_exps: m(il, "ffn_up_exps")?, down_exps: m(il, "ffn_down_exps")?,
                    up_sh: m(il, "ffn_up_shexp")?, down_sh: m(il, "ffn_down_shexp")?,
                }))
            } else if cfg.n_ff[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Dense { up: m(il, "ffn_up")?, down: m(il, "ffn_down")? }))
            } else {
                None
            };
            layers.push(Layer { attn_norm: v(il, "attn_norm.weight")?, hc_attn: hc(g, il, "attn")?, mixer, ffn });
        }
        let mut head_il = cfg.n_layer;
        // Development switch: the draft block loads only on request until the draft/verify path is in (`--mtp`).
        // The block of `--mtp-model` (`set_mtp_file`) comes before the file's own.
        let head: Option<&'a Gguf> = match &*MTP_FILE.lock().unwrap() {
            // The model borrows its file for as long as it lives, which nothing bounds here: the head's map stays for the process.
            Some(p) => Some(Box::leak(Box::new(Gguf::open(p)?))),
            None => (cfg.n_mtp == 1 && std::env::var_os("STRATA_NEMO_MTP").is_some()).then_some(g),
        };
        let mut mtp = if let Some(h) = head {
            let il = h.tensors.keys().find_map(|k| k.strip_prefix("blk.")?.strip_suffix(".nextn.eh_proj.weight")?.parse::<usize>().ok()).context("nemochonk: the MTP file has no draft block")?;
            head_il = il;
            let m = |il: usize, n: &str| load(h, &format!("blk.{il}.{n}.weight"), &packs);
            let v = |il: usize, n: &str| vec_f32(h, &format!("blk.{il}.{n}"));
            let mixer = Mixer::Attn {
                q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?,
                idx_k: m(il, "indexer.attn_k")?, idx_q: m(il, "indexer.attn_q_b")?, idx_w: m(il, "indexer.proj")?,
                q_norm: (v(il, "indexer.q_norm.weight")?, v(il, "indexer.q_norm.bias")?),
                k_norm: (v(il, "indexer.k_norm.weight")?, v(il, "indexer.k_norm.bias")?),
            };
            let ffn = Some((v(il, "ffn_norm.weight")?, Hc { read: vec![], write: vec![], mix: vec![] }, Ffn::Moe {
                read_route: vec![], pre_norm: v(il, "ffn_pre_exp_norm.weight")?,
                gate_inp: m(il, "ffn_gate_inp")?, bias: v(il, "exp_probs_b.bias")?,
                lat_down: m(il, "ffn_latent_down")?, lat_up: m(il, "ffn_latent_up")?, routed_norm: v(il, "ffn_routed_norm.weight")?,
                up_exps: m(il, "ffn_up_exps")?, down_exps: m(il, "ffn_down_exps")?,
                up_sh: m(il, "ffn_up_shexp")?, down_sh: m(il, "ffn_down_shexp")?,
            }));
            Some(Mtp {
                layer: Layer { attn_norm: v(il, "attn_norm.weight")?, hc_attn: Hc { read: vec![], write: vec![], mix: vec![] }, mixer, ffn },
                eh_proj: m(il, "nextn.eh_proj")?, enorm: v(il, "nextn.enorm.weight")?, hnorm: v(il, "nextn.hnorm.weight")?,
                head_norm: v(il, "nextn.shared_head_norm.weight")?, kv: Kv::default(), hs: vec![], m: 0,
            })
        } else { None };
        if let Some(mt) = &mtp {
            let Some((_, _, Ffn::Moe { gate_inp, up_exps, down_exps, lat_down, lat_up, .. })) = &mt.layer.ffn else { unreachable!() };
            ensure!(mt.eh_proj.rows == cfg.n_embd && mt.eh_proj.cols == 2 * cfg.n_embd,
                "nemochonk: MTP eh_proj is {} x {}, expected {} x {}", mt.eh_proj.rows, mt.eh_proj.cols, cfg.n_embd, 2 * cfg.n_embd);
            let trunk = (0..cfg.n_layer).find_map(|il| match &layers[il].ffn {
                Some((_, _, Ffn::Moe { gate_inp: gi, up_exps: ue, down_exps: de, lat_down: ld, lat_up: lu, .. })) =>
                    Some((gi.rows, ue.rows, ue.cols, de.rows, de.cols, ld.rows, lu.rows)),
                _ => None,
            });
            if let Some(want) = trunk {
                let got = (gate_inp.rows, up_exps.rows, up_exps.cols, down_exps.rows, down_exps.cols, lat_down.rows, lat_up.rows);
                ensure!(got == want, "nemochonk: MTP block shapes {got:?} differ from the trunk MoE layer's {want:?}");
            }
        }
        let channels = cfg.n_group * (cfg.d_state + HOUSEHOLDER * (cfg.d_state + cfg.d_value));
        let rec = (0..cfg.n_layer).map(|il| if cfg.recurrent(il) {
            Rec { conv: vec![0.0; (cfg.d_conv - 1) * channels], state: vec![0.0; cfg.n_group * cfg.d_value * cfg.d_state] }
        } else { Rec::default() }).collect();
        let out_w = load(g, "output.weight", &packs)?;
        // Before the expert cache takes the room that is left.
        super::lora::attach(g)?;
        let homes = if arena > 0 { expert_homes(layers.iter_mut().enumerate().map(|(il, l)| (g, il, l)).chain(mtp.as_mut().map(|m| (head.unwrap_or(g), head_il, &mut m.layer))), arena, cfg.n_expert) } else { vec![] };
        // On the card's prompt path the expert cache's slots go in an arena (`Dev::tier_open`): the attention's rows take room
        // from its end, and with every expert in host memory the card copies from a prompt borrows it (`lend_begin`).
        let moe: Vec<_> = layers.iter().filter_map(|l| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((up_exps, down_exps)), _ => None }).collect();
        let homed = fast() && !moe.is_empty() && homes.len() >= 2 * moe.len();
        if homed && card_prompt() { note_no_transfer_queue(); }
        crate::deepseek::mat::dev::tier_plan(match moe.first() {
            Some((u, d)) if card_prompt() => {
                let size = |m: &Mat| (m.data.len() / cfg.n_expert).next_multiple_of(256);
                if size(u) == size(d) { size(u) } else { size(u) + size(d) }
            }
            _ => 0,
        }, homed);
        // The reserve was sized for a loan (`--arena`) there is not: the chunk's buffers need room of their own.
        let owed = asked.reserved(false, cfg.n_ctx).saturating_sub(asked.reserved(g.moe.arena, cfg.n_ctx));
        if card_prompt() && !homed && owed > 0 && let Some(d) = crate::deepseek::mat::dev::get() {
            d.lock().unwrap().reserve_take(owed * crate::deepseek::mat::CHUNK_TOKEN);
        }
        if let Chunk::Dynamic(max) = asked {
            if !card_prompt() {
                crate::say!("prefill chunk: dynamic needs STRATA_NEMO_FAST=1 on Vulkan or HIP, this load runs a {MIN_CHUNK} token chunk");
            } else if homed {
                crate::say!("prefill chunk: dynamic, up to {max} tokens for a prompt (STRATA_CHUNK_MAX bounds it)");
            } else {
                crate::say!("prefill chunk: dynamic, up to {max} tokens as far as the card has room; with --arena a prompt borrows it from the expert cache");
            }
        }
        let packs = packs.into_inner();
        if !packs.boxes.is_empty() {
            crate::detail!("nemochonk: {} BF16 matrices on the FP8 grid repacked as MXFP8: {:.2} GB -> {:.2} GB, load {:.1} s",
                packs.boxes.len(), packs.bf16 as f64 / 1e9, packs.fp8 as f64 / 1e9, t0.elapsed().as_secs_f64());
        }
        Ok(NemoModel {
            tok_embd: Embd { table: Mat::load_host(g, "token_embd.weight")?, images: Default::default() },
            away: None,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            head_read: vec_f32(g, "hc_head_read.weight")?,
            kv: vec![Kv::default(); cfg.n_layer],
            rec,
            layers,
            cfg,
            toks: vec![],
            trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            device_moe: crate::deepseek::mat::dev_info().is_some_and(|(backend, ..)| {
                backend != "cuda" || fast() || std::env::var("STRATA_NEMO_CUDA_MOE").as_deref() == Ok("1")
            }),
            fixed: std::env::var_os("STRATA_FIXED_EXPERTS").is_some(),
            held: false,
            held_set: vec![],
            gdev: vec![],
            on_device: false,
            ndev: None,
            route: None,
            mtp,
            cap: vec![],
            drafts: (0, 0), last_argmax: None,
            win: None,
            card_ok: None,
            cdev: None,
            kvh: None,
            chunk_stays: false,
            mtp_card: None,
            prompt_end: 0,
            prompt_total: 0,
            chunk_found: (0, 0),
            kv_dev: false,
            dev_rows: 0,
            kv_card: false,
            card_rows: 0,
            force_host: false,
            chk: vec![],
            chk_mid: vec![],
            id: MODELS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            lend: Default::default(),
            ways: Default::default(),
            all: None,
            _repacked: packs.boxes,
            homed,
            _homes: homes,
        })
    }

    /// The routed-expert tensors `--arena` moved to host memory the GPU copies from.
    pub fn arena_tensors(&self) -> usize { self._homes.len() }

    pub fn reset(&mut self) {
        self.clear();
        // The experts get the room of the rows back; with `--fixed-experts` none would come, and the next context takes it.
        if !self.held && let Some(d) = crate::deepseek::mat::dev::opened() { d.lock().unwrap().tier_grow(false); }
    }

    /// `reset` where another conversation follows at once (`park`): its rows take the room, and what they leave goes to
    /// the experts with its next prompt.
    fn clear(&mut self) {
        self.flush_route();
        self.cap.clear();
        for r in &mut self.rec { r.conv.fill(0.0); r.state.fill(0.0); }
        self.on_device = false;
        self.kv_dev = false;
        self.dev_rows = 0;
        self.kv_card = false;
        self.card_rows = 0;
        for k in &mut self.kv { *k = Kv::default(); }
        if let Some(mt) = &mut self.mtp { mt.kv = Kv::default(); mt.hs.clear(); mt.m = 0; }
        self.toks.clear();
        self.prompt_total = 0;
        self.chunk_found.1 = 0;
        crate::deepseek::mat::forget_rows(&self.card_keys());
        self.mtp_card = None;
    }

    /// Snapshot the state after `toks` for `restore` (see `Checkpoint`): the recurrent states come from where they
    /// are current, the device copies or the host's.
    pub fn checkpoint(&self) -> Checkpoint {
        let mut rec = self.rec.clone();
        if self.on_device {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            for (il, g) in self.gdev.iter().enumerate() {
                let Some(g) = g else { continue };
                (rec[il].conv, rec[il].state) = d.nemo_gdp_get(g, rec[il].conv.len(), rec[il].state.len()).expect("nemochonk: read back a recurrent state");
            }
        }
        let mtp = self.mtp.as_ref().map(|m| (m.m, m.hs.clone()));
        Checkpoint { toks: self.toks.clone(), rec, kv_dev: self.kv_dev, mtp }
    }

    /// Roll the model back to `c`, taken since its last `reset`: the cache rows past it are dropped (the card's count
    /// as not written from there on), the recurrent states go up again with the next GPU token.
    pub fn restore(&mut self, c: &Checkpoint) {
        let n = c.toks.len();
        assert!(n <= self.toks.len() && self.toks[..n] == c.toks[..], "nemochonk: a checkpoint of another sequence");
        // Decode tokens past `top_k` left their rows only in the card's caches: bring them to the host first, so the
        // cut below leaves `kv` with the checkpoint's rows and nothing reads the dropped ones back later.
        if self.kv_card { self.kv_to_host(); }
        self.toks.truncate(n);
        self.rec.clone_from(&c.rec);
        self.on_device = false;
        // With the rows on the device, `dev_rows` was `n` (`forward_dev`) and its rows below `n` are as they were; the
        // host's may be fewer. Otherwise the host held all `n`.
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        for kv in &mut self.kv { kv.k.truncate(n * hd); kv.v.truncate(n * hd); kv.idx.truncate(n * id); }
        self.kv_dev = c.kv_dev;
        if c.kv_dev { self.dev_rows = n; }
        if let (Some((m, hs)), Some(mt)) = (&c.mtp, &mut self.mtp) {
            mt.kv.k.truncate(m * hd);
            mt.kv.v.truncate(m * hd);
            mt.kv.idx.truncate(m * id);
            mt.hs.clone_from(hs);
            mt.m = *m;
        }
        // The card's caches count rows of the dropped tokens as written: a continuation on the host puts none up, and
        // the next token on the card would read theirs at its positions.
        self.cut_card_rows(n);
        // The prompt the loan was planned for ends here.
        (self.prompt_end, self.prompt_total) = (n, 0);
        self.chunk_found.1 = 0;
    }

    /// Host bytes a token's K, V and indexer rows take while its conversation is in the model.
    pub fn host_row_bytes(&self) -> usize {
        let attn = (0..self.cfg.n_layer).filter(|&il| !self.cfg.recurrent(il)).count() + self.mtp.is_some() as usize;
        4 * attn * (2 * self.cfg.head_dim + self.cfg.idx_dim)
    }

    /// Take the conversation out, for `unpark` or `fork` later; the model is empty.
    pub fn park(&mut self) -> Parked {
        self.flush_route();
        self.kv_to_host();
        self.rec_to_host();
        let kv = self.kv.par_iter_mut().map(|k| Rows::of(std::mem::take(k))).collect();
        let mtp = self.mtp.as_mut().map(|m| (Rows::of(std::mem::take(&mut m.kv)), std::mem::take(&mut m.hs), m.m));
        let p = Parked { toks: std::mem::take(&mut self.toks), rec: self.rec.clone(), kv, mtp };
        self.clear();
        p
    }

    /// Go on with a parked conversation in place of the model's own.
    pub fn unpark(&mut self, p: Parked) {
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        self.clear();
        self.kv = p.kv.par_iter().map(|k| k.first(p.toks.len(), hd, id)).collect();
        if let (Some(mt), Some((kv, hs, m))) = (&mut self.mtp, p.mtp) { (mt.kv, mt.hs, mt.m) = (kv.first(m, hd, id), hs, m); }
        (self.toks, self.rec) = (p.toks, p.rec);
    }

    /// Start a conversation from checkpoint `c` of the parked `p`, which stays: only the rows before it are copied.
    pub fn fork(&mut self, p: &Parked, c: &Checkpoint) {
        let n = c.toks.len();
        assert!(p.toks.starts_with(&c.toks), "nemochonk: a checkpoint of another sequence");
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        self.clear();
        self.toks = c.toks.clone();
        self.rec.clone_from(&c.rec);
        self.kv = p.kv.par_iter().map(|k| k.first(n, hd, id)).collect();
        if let (Some(mt), Some((kv, ..)), Some((m, hs))) = (&mut self.mtp, &p.mtp, &c.mtp) {
            (mt.kv, mt.hs, mt.m) = (kv.first(*m, hd, id), hs.clone(), *m);
        }
    }

    /// The card's caches count at most `n` rows of the trunk and the draft block's `mt.m` as written: the rows past
    /// them were dropped (`restore`, a rejected draft).
    fn cut_card_rows(&mut self, n: usize) {
        let keys = self.card_keys();
        let trunk = keys.len() - 3 * self.mtp.is_some() as usize;
        crate::deepseek::mat::rows_cut(&keys[..trunk], n);
        if let Some(mt) = &self.mtp { crate::deepseek::mat::rows_cut(&keys[trunk..], mt.m); }
        self.card_rows = self.card_rows.min(n);
    }

    /// Where attention layer `il` keeps its rows on the card (`attention_prompt`): K and V (`j` 0) and the indexer
    /// keys (`j` 1), apart from every other model's (`id`) and from the address-derived keys of other engines.
    fn card_key(&self, il: usize, j: usize) -> usize { 0x4e43 << 48 | self.id << 24 | il << 1 | j }

    /// The first `n` rows of attention layer `il` on the card (`Dev::rows_ensure`): its indexer keys, K and V. The draft
    /// block's K and V, of which its attention reads only the selected rows, lie in memory of the host (measured best
    /// of VRAM, host memory and this at 128K).
    fn layer_rows(&self, il: usize, n: usize) -> [crate::deepseek::mat::dev::RowsAt; 3] {
        let (cfg, k, host) = (&self.cfg, self.card_key(il, 0), il == self.cfg.n_layer);
        [(self.card_key(il, 1), 4 * cfg.idx_dim, false, n), (k, 2 * cfg.head_dim, host, n), (crate::deepseek::mat::dev::v_key(k), 2 * cfg.head_dim, host, n)]
    }
    fn trunk_rows(&self, n: usize) -> Vec<crate::deepseek::mat::dev::RowsAt> {
        (0..self.cfg.n_layer).filter(|&il| !self.cfg.recurrent(il)).flat_map(|il| self.layer_rows(il, n)).collect()
    }
    fn draft_rows(&self, n: usize) -> Vec<crate::deepseek::mat::dev::RowsAt> {
        if self.mtp.is_some() { self.layer_rows(self.cfg.n_layer, n).to_vec() } else { vec![] }
    }

    /// `Dev::chunk_scratch` of a prompt chunk of `nt` tokens that ends at key `keys`, for this model's indexer and experts.
    fn chunk_scratch(&self, d: &crate::deepseek::mat::dev::Dev, nt: usize, keys: usize) -> usize {
        let (cfg, ne) = (&self.cfg, self.cfg.n_expert);
        let scr = |e: Option<(&Mat, &Mat, usize, usize)>| d.chunk_scratch(nt, keys, cfg.idx_heads, cfg.idx_top_k, e);
        // The most of any layer: a file can mix the experts' types from layer to layer.
        self.layers.iter().filter_map(|l| match &l.ffn {
            Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some(scr(Some((&up_exps.expert_host(0, ne), &down_exps.expert_host(0, ne), ne, cfg.n_used)))),
            _ => None,
        }).max().unwrap_or_else(|| scr(None))
    }

    /// Before a prompt chunk (`nt` 0) or a decode step of `nt` tokens on the card changes anything, after Basalt's
    /// `ensure_positions`: memory for `trunk` rows of the trunk's caches and `draft` rows of the draft block's (0: not
    /// used), and for the step's attention scratch. Experts leave the cache for it where the card is full
    /// (`Dev::rows_ensure`); a prompt's loan ends first, and its chunk buffers go. An error when the card cannot hold the
    /// context: the model is as it was. On a device without memory in portions a decode step's buffers are renewed here,
    /// their rows coming up from the host again; a prompt's are where it uses them.
    fn ensure_positions(&mut self, trunk: usize, draft: usize, nt: usize) -> Result<()> {
        use crate::deepseek::mat::dev::{self, Dev};
        let mut rows = if trunk > 0 { self.trunk_rows(trunk) } else { vec![] };
        if draft > 0 { rows.extend(self.draft_rows(draft)); }
        let Some(dv) = dev::get().filter(|_| !rows.is_empty()) else { return Ok(()) };
        let (cfg, n) = (self.cfg.clone(), trunk.max(draft));
        let scr = if nt > 0 { Dev::attn_scratch(nt, cfg.n_ctx.max(n), cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_top_k) } else { 0 };
        let ensure = |m: &mut Self| {
            let mut rt = m.route.as_mut();
            dv.lock().unwrap().rows_ensure(&rows, cfg.n_ctx, scr, &mut |d| rt.as_mut().map_or(Some(()), |r| r.flush_pending(d)))
        };
        let mut done = ensure(self);
        if done.is_err() && (nt == 0 || self.chunk_stays || self.lend.lock().unwrap().is_some()) {
            let stays = self.chunk_stays;
            self.lend_end();
            // The chunk buffers and scratch of this prompt, or of one before it, make room for the rows too: a chunk they
            // no longer fit beside runs on the host path.
            if nt == 0 || stays { self.drop_chunk(); }
            done = ensure(self);
        }
        if done? || nt == 0 || !dv.lock().unwrap().rows_short(&rows) { return Ok(()); }
        self.kv_to_host();
        self.flush_route();
        dv.lock().unwrap().rows_renew(&rows).with_context(|| format!("the card has no room for a context of {n} tokens; use a smaller --ctx"))
    }

    /// `ensure_positions` before a window or a draft on the card, with the window buffers there (a prompt's loan ends).
    fn window_ready(&mut self, trunk: usize, draft: usize) -> Result<()> {
        ensure!(self.need_win(), "the card has no room for the decode buffers");
        self.ensure_positions(trunk, draft, 2)
    }

    /// Before `forward_chunk_dev` of `nt` tokens at `p0`: the loan of the expert cache, planned with room for the
    /// chunk's buffers and the rows, comes first, so the lent slots the staging does not take are free before
    /// anything is allocated.
    fn chunk_ready(&mut self, nt: usize, p0: usize) -> Result<()> {
        // A long prompt chunk's buffers need the room; the window buffers are rebuilt at the next decode step.
        if self.mtp_ready() {
            self.win = None;
            if let Some(dv) = crate::deepseek::mat::dev::get() { let d = dv.lock().unwrap(); let _ = d.parts[0].be.sync(); }
        }
        let routed = self.plan_way(nt, p0);
        // The loan is planned with the room of the buffers a short chunk left.
        if !routed && self.chunk_stays { self.drop_chunk(); }
        if !routed { self.lend_plan(nt); }
        let lent = self.lend.lock().unwrap().is_some();
        let trunk = if self.gpu_attention() && p0 + nt > self.cfg.idx_top_k { p0 + nt } else { 0 };
        let feed = self.mtp_ready() && std::env::var_os("STRATA_NEMO_MTP_HOST").is_none();
        self.ensure_positions(trunk, if feed { p0 + nt - 1 } else { 0 }, 0)?;
        // The rows found no room beside the loan, which ended: it is planned again with them there.
        if lent && self.lend.lock().unwrap().is_none() { self.lend_plan(nt); }
        // Without a loan the chunk's buffers and the slots its experts stream through take the card's own room, and what
        // it lacks from the least used experts.
        if routed && !lent && !self.chunk_ensure(nt, p0) {
            if self.chunk_stays { self.drop_chunk(); }
            if let Some(p) = &mut self.ways.lock().unwrap().plan { p.3.routed = false; }
            self.lend_plan(nt);
        }
        Ok(())
    }

    /// Whether the chunk of `nt` tokens at `p0` copies its experts after their layer's routing (`Ways::plan`); decided
    /// once a chunk. Without `--arena` nothing goes ahead, and there is nothing to choose.
    fn plan_way(&self, nt: usize, p0: usize) -> bool {
        if !self.homed || !card_prompt() || self.dumping() { return false; }
        let mut w = self.ways.lock().unwrap();
        if let Some((p, n, _, plan)) = w.plan && (p, n) == (p0, nt) { return plan.routed; }
        let lent = self.lend.lock().unwrap().as_ref().map(|l| l.copies.iter().flatten().map(|c| c.1).sum::<usize>());
        let mut plan = w.ways.plan(nt, lent.unwrap_or_else(|| self.off_card().1), lent.is_some());
        plan.routed = w.forced.unwrap_or(plan.routed);
        w.plan = Some((p0, nt, lent.is_some(), plan));
        plan.routed
    }

    /// The routed experts without both matrices in VRAM, and their bytes.
    fn off_card(&self) -> (usize, usize) {
        let (ne, Some(dv)) = (self.cfg.n_expert, crate::deepseek::mat::dev::get()) else { return (0, 0) };
        let d = dv.lock().unwrap();
        let moe = self.layers.iter().filter_map(|l| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((up_exps, down_exps)), _ => None });
        moe.flat_map(|(u, dn)| (0..ne).map(move |e| (u.expert_host(e, ne).data, dn.expert_host(e, ne).data))).filter(|(u, dn)| !(d.resident(u) && d.resident(dn)))
            .fold((0, 0), |(n, b), (u, dn)| (n + 1, b + u.len() + dn.len()))
    }

    /// Whether the card has room for the buffers of a chunk of `nt` tokens at `p0`.
    fn chunk_room(&self, nt: usize, p0: usize) -> bool {
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let (rows, floats, scr) = self.chunk_sizes(&d, nt, p0, false);
        d.chunk_fits(rows, floats, scr)
    }

    /// Room for those buffers and the slots of streamed experts in place of the least used experts (`Dev::chunk_ensure`); false where it is not to be had. A
    /// settled placement (`--fixed-experts`) keeps its experts.
    fn chunk_ensure(&mut self, nt: usize, p0: usize) -> bool {
        let mut d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let (rows, floats, scr) = self.chunk_sizes(&d, nt, p0, true);
        let (need, held) = (d.chunk_need(rows, floats, scr), self.held);
        let mut rt = self.route.as_mut();
        d.chunk_ensure(need, held, &mut |d| rt.as_mut().map_or(Some(()), |r| r.flush_pending(d)))
    }

    /// What `Dev::chunk_need` counts for a chunk of `nt` tokens at `p0`: the bytes of its rows and missing slots, the floats of
    /// the recurrent layers' scratch, the bytes of the part's.
    fn chunk_sizes(&self, dv: &crate::deepseek::mat::dev::Dev, nt: usize, p0: usize, slots: bool) -> (usize, usize, usize) {
        let cfg = &self.cfg;
        let rows = if self.cdev.as_ref().is_some_and(|c| c.cap >= nt) { 0 } else { super::dev::ChunkDev::bytes(cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used, nt) };
        let floats = nt * crate::deepseek::mat::nemo_gdp_floats(cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER).max(att_widths(cfg).iter().sum());
        // The scratch as the prompt's last chunk needs it, as in `lend_begin`: it grows with the keys.
        (rows + if slots { dv.stream_slots_missing() } else { 0 }, floats, self.chunk_scratch(dv, nt, self.prompt_end.max(p0 + nt)))
    }

    /// For tests: the address, the rows with memory and the rows written of each of the trunk's caches on the card.
    #[doc(hidden)]
    pub fn card_rows_at(&self) -> Vec<(u64, usize, usize)> {
        let Some(dv) = crate::deepseek::mat::dev::get() else { return vec![] };
        let d = dv.lock().unwrap();
        self.trunk_rows(0).iter().filter_map(|&(key, per, ..)| Some((d.rows_addr(key)?, d.rows_cap(key, per), d.rows_held(key)))).collect()
    }

    /// Whether the next `nt` tokens can run as one chunk on the card: its loan, rows and buffers are there then. If not,
    /// what they took is given back.
    fn chunk_fits(&mut self, nt: usize) -> Result<bool> {
        if nt > MAX_ROWS { return Ok(false); }
        let p0 = self.toks.len();
        self.chunk_ready(nt, p0)?;
        let fits = self.chunk_room(nt, p0);
        if fits && self.chunk_buffers(nt, p0).is_some() { return Ok(true); }
        self.lend_end();
        self.drop_chunk();
        Ok(false)
    }

    /// The chunk size for the next tokens of the prompt, `left` of them: `limit`, halved until the chunk fits on the card
    /// (`chunk_fits`) or it is `min` tokens. Where the weights keep every chunk off the card's path, `min`.
    fn fit_chunk(&mut self, left: usize, mut limit: usize, min: usize) -> Result<usize> {
        if limit <= min || left.min(limit) < gpu_moe_min().max(2) { return Ok(limit); }
        self.open_gdev();
        if self.gdev.is_empty() || self.ndev.is_none() { return Ok(min); }
        while limit > min && !self.chunk_fits(left.min(limit))? {
            let n = left.min(limit);
            while limit > min && limit >= n { limit = (limit / 2).max(min); }
            crate::detail!("nemochonk: no room on the card for a {n}-token prompt chunk");
        }
        Ok(limit)
    }

    /// For tests: the chunk size the last prompt was read with (`fit_chunk`).
    #[doc(hidden)]
    pub fn chunk_size(&self) -> usize { self.chunk_found.0 }

    /// The prompt that the next `prefill` calls read in pieces ends at `end` tokens (a server reads it up to each
    /// checkpoint): the loan of the expert cache leaves room for the rows of all of it, not of the first piece.
    pub fn expect_prompt(&mut self, end: usize) { self.prompt_total = end; }

    /// For tests: the end `expect_prompt` announced, 0 once the prompt is read.
    #[doc(hidden)]
    pub fn prompt_expected(&self) -> usize { self.prompt_total }

    fn card_keys(&self) -> Vec<usize> {
        (0..self.cfg.n_layer + self.mtp.is_some() as usize).filter(|&il| il == self.cfg.n_layer || !self.cfg.recurrent(il))
            .flat_map(|il| self.layer_rows(il, 0).map(|r| r.0)).collect()
    }

    /// Dump or print `v`, token-major (`llama.cpp` layout), when tracing is on.
    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP") {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    fn dumping(&self) -> bool { self.trace || std::env::var_os("STRATA_DS_DUMP").is_some() }

    /// A block's input: the streams weighted by `w`, then RMS-normed with `norm`.
    fn read(&self, xs: &[Vec<f32>], w: &[f32], norm: &[f32]) -> Vec<Vec<f32>> {
        let n = self.cfg.n_embd;
        xs.par_iter().map(|x| {
            let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[s * n + e]).sum()).collect();
            let mut out = vec![0f32; n];
            rms_norm_w(&sum, norm, self.cfg.eps, &mut out);
            out
        }).collect()
    }

    /// A block's output goes back: the streams are mixed, and each gets `write[s]` times the update.
    fn write(&self, xs: &mut [Vec<f32>], h: &Hc, upd: &[Vec<f32>]) {
        let n = self.cfg.n_embd;
        xs.par_iter_mut().zip(upd).for_each(|(x, u)| {
            let old = x.clone();
            for o in 0..3 {
                for e in 0..n {
                    x[o * n + e] = (0..3).map(|i| h.mix[o * 3 + i] * old[i * n + e]).sum::<f32>() + h.write[o] * u[e];
                }
            }
        });
    }

    /// The streams of every token in llama.cpp's layout: token, embedding, stream.
    fn streams_ref_layout(&self, xs: &[Vec<f32>]) -> Vec<f32> {
        let n = self.cfg.n_embd;
        xs.iter().flat_map(|x| (0..n).flat_map(move |e| (0..3).map(move |s| x[s * n + e]))).collect()
    }

    /// Open the device copies of the recurrent layers on the first call. Empty (and the CPU path for good) without a
    /// GPU, with `STRATA_NEMO_NOGDP` set, or when a recurrent layer's matrices are not all in VRAM.
    fn open_gdev(&mut self) {
        if !self.gdev.is_empty() || std::env::var_os("STRATA_NEMO_NOGDP").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let d = d.lock().unwrap();
        let cuda = d.info().0 == "cuda";
        if cuda {
            if !fast()
                || self.cfg.d_state != 128 || self.cfg.d_value != 64 || HOUSEHOLDER != 3 { return; }
        } else if !matches!(d.info().0, "vulkan" | "hip") { return; }  // the other backends keep the recurrent state on the host
        let cfg = &self.cfg;
        let (h, dv, r) = (cfg.n_group, cfg.d_value, HOUSEHOLDER);
        let ch = h * (cfg.d_state + r * (cfg.d_state + dv));
        // The last 16 h floats: the decode scan's records (`Dev::nemo_gdp_dev`).
        let work = cfg.n_embd + 2 * ch + h + r * h + 2 * h * dv + cfg.n_embd + 16 * h;
        let mut out = vec![];
        for (il, l) in self.layers.iter().enumerate() {
            let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &l.mixer else { out.push(None); continue };
            if [q, k, v, o, gate, alpha, beta].iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(crate::deepseek::mat::dev::STAGED)) { return; }
            match d.nemo_gdp_new(conv, a, dt_b, norm, self.rec[il].conv.len(), self.rec[il].state.len(), work) {
                Some(g) => out.push(Some(g)),
                None => return,
            }
        }
        self.gdev = out;
        // The attention and residual stream kernels are still Vulkan-only.
        if !cuda { self.ndev = self.build_ndev(&d); }
    }

    /// The device streams, norms and caches of the all-device decode; None unless every attention layer's matrices and the
    /// output head are in VRAM.
    fn build_ndev(&self, d: &crate::deepseek::mat::dev::Dev) -> Option<super::dev::NemoDev> {
        use super::dev::{self as nd, DevFfn, DevKv, DevLayer};
        if std::env::var_os("STRATA_NEMO_NODEV").is_some() { return None; }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let ok = |m: &Mat| m.gpu.is_some() && m.gpu != Some(crate::deepseek::mat::dev::STAGED);
        if !ok(&self.out_w) { return None; }
        let mut layers = vec![];
        for l in &self.layers {
            let kv = match &l.mixer {
                Mixer::Attn { q, k, v, o, idx_k, k_norm, q_norm, .. } => {
                    if ![q, k, v, o, idx_k].iter().all(|m| ok(m)) { return None; }
                    Some(DevKv { kc: nd::zeros(d, nd::CTX * cfg.head_dim)?, vc: nd::zeros(d, nd::CTX * cfg.head_dim)?, ic: nd::zeros(d, nd::CTX * cfg.idx_dim)?,
                                 nw: nd::upload(d, &k_norm.0)?, nb: nd::upload(d, &k_norm.1)?, qw: nd::upload(d, &q_norm.0)?, qb: nd::upload(d, &q_norm.1)? })
                }
                Mixer::Gdp { .. } => None,
            };
            let ffn = match &l.ffn {
                Some((norm, h, f)) => {
                    let route = match f { Ffn::Moe { read_route, pre_norm, .. } => Some((nd::upload(d, read_route)?, nd::upload(d, pre_norm)?)), _ => None };
                    let rnorm = match f { Ffn::Moe { routed_norm, .. } => Some(nd::upload(d, routed_norm)?), _ => None };
                    let bias = match f { Ffn::Moe { bias, .. } => Some(nd::upload(d, bias)?), _ => None };
                    Some(DevFfn { norm: nd::upload(d, norm)?, hc: nd::hc_buf(d, &h.read, &h.write, &h.mix)?, route, rnorm, bias })
                }
                None => None,
            };
            layers.push(DevLayer { attn_norm: nd::upload(d, &l.attn_norm)?, attn_hc: nd::hc_buf(d, &l.hc_attn.read, &l.hc_attn.write, &l.hc_attn.mix)?, ffn, kv });
        }
        Some(nd::NemoDev {
            n, xs: nd::zeros(d, 3 * n)?, cur: nd::zeros(d, n)?, fin: nd::zeros(d, 2 * n)?, upd: nd::zeros(d, n)?,
            hid: nd::zeros(d, self.layers.iter().map(|l| match &l.ffn { Some((_, _, Ffn::Dense { up, .. })) => up.rows, _ => 1 }).max().unwrap_or(1))?,
            sums: nd::zeros(d, cfg.latent)?, latent: nd::zeros(d, cfg.latent)?, shared: nd::zeros(d, n)?,
            moe_in: nd::zeros(d, cfg.n_expert + cfg.latent)?,
            shup: nd::zeros(d, self.layers.iter().map(|l| match &l.ffn { Some((_, _, Ffn::Moe { up_sh, .. })) => up_sh.rows, _ => 1 }).max().unwrap_or(1))?,
            moe_hm: d.parts[0].be.alloc_host_mapped(4 * (cfg.n_expert + cfg.latent)).ok().flatten().map(|(b, p)| (b, p as usize)),
            q: nd::zeros(d, cfg.n_head * cfg.head_dim)?, k: nd::zeros(d, cfg.head_dim)?, v: nd::zeros(d, cfg.head_dim)?, ik: nd::zeros(d, cfg.idx_dim)?,
            iq: nd::zeros(d, cfg.idx_heads * cfg.idx_dim)?, iw: nd::zeros(d, cfg.idx_heads)?,
            att: nd::zeros(d, cfg.n_head * cfg.head_dim)?, logits: nd::zeros(d, cfg.n_vocab)?,
            head_read: nd::upload(d, &self.head_read)?, out_norm: nd::upload(d, &self.out_norm)?, layers,
        })
    }

    fn attn_dims(&self) -> super::dev::AttnDims {
        super::dev::AttnDims { nh: self.cfg.n_head, hd: self.cfg.head_dim, id: self.cfg.idx_dim, ih: self.cfg.idx_heads, top: self.cfg.idx_top_k }
    }

    /// Whether the card's indexer attention (`Dev::idx_attn`) takes this model's shape: 4 heads of 128, top-k 2048.
    fn card_indexer(&self) -> bool { (self.cfg.idx_heads, self.cfg.idx_dim, self.cfg.idx_top_k) == (4, 128, 2048) }

    /// Whether a decode token past the indexer's `top_k` keys runs on the device streams with its attention over the
    /// caches on the card (`mix_attn_card`): on Vulkan with no dump, unless `STRATA_NEMO_DECODEHOST`
    /// is set (the host path, for comparisons).
    fn card_decode(&self) -> bool {
        !self.dumping() && self.card_indexer() && std::env::var_os("STRATA_NEMO_DECODEHOST").is_none()
            && crate::deepseek::mat::dev_info().is_some_and(|d| d.0 == "vulkan")
            && self.layers.iter().all(|l| match &l.mixer {
                Mixer::Attn { idx_q, idx_w, .. } => [idx_q, idx_w].iter().all(|m| m.gpu.is_some() && m.gpu != Some(crate::deepseek::mat::dev::STAGED)),
                Mixer::Gdp { .. } => true,
            })
    }

    /// Positions whose decode token attends every key before it in the device caches (`mix_attn`): below the caches'
    /// rows and the indexer's `top_k`.
    fn dev_ctx(&self) -> usize { super::dev::CTX.min(self.cfg.idx_top_k) }

    /// The host `kv` is current (rows `0..dev_rows` come back from the device, or the rows past its own from the card's
    /// caches after decode tokens there).
    fn kv_to_host(&mut self) {
        if self.kv_card {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
            for il in 0..self.layers.len() {
                if self.cfg.recurrent(il) { continue; }
                let (ikey, kvkey) = (self.card_key(il, 1), self.card_key(il, 0));
                let kv = &mut self.kv[il];
                let have = kv.k.len() / hd;
                let (k, v, idx) = d.kv_rows_back(ikey, kvkey, have, self.card_rows, hd, id).expect("nemochonk: read back the card's K/V rows");
                kv.k.extend(k);
                kv.v.extend(v);
                kv.idx.extend(idx);
            }
            self.kv_card = false;
        }
        if !self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let (k, v, idx) = nd.kv_down(&d, il, self.dev_rows, self.attn_dims()).expect("nemochonk: read back a K/V cache");
            self.kv[il] = Kv { k, v, idx, sparse: None };
        }
        self.kv_dev = false;
    }

    /// The device caches are current: `rows` rows of the host `kv` go up.
    fn kv_to_device(&mut self, rows: usize) {
        if self.kv_dev { return; }
        self.kv_to_host();
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let kv = &self.kv[il];
            assert_eq!(kv.k.len(), rows * self.cfg.head_dim, "nemochonk: host K cache rows");
            nd.kv_up(&d, il, &kv.k, &kv.v, &kv.idx).expect("nemochonk: upload a K/V cache");
        }
        self.kv_dev = true;
        self.dev_rows = rows;
    }

    /// Make the host `rec` current (a CPU forward follows a run of GPU tokens).
    fn rec_to_host(&mut self) {
        if !self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            let (c, s) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len()).expect("nemochonk: read back a recurrent state");
            self.rec[il].conv = c;
            self.rec[il].state = s;
        }
        self.on_device = false;
    }

    /// Make the device copies current (GPU tokens follow a CPU forward).
    fn rec_to_device(&mut self) {
        if self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            d.nemo_gdp_set(g, &self.rec[il].conv, &self.rec[il].state).expect("nemochonk: upload a recurrent state");
        }
        self.on_device = true;
    }

    /// `gdp_gpu` next to the CPU `gdp` on a copy of the same state: prints the relative error of the layer's output and of
    /// the state it leaves. Returns the GPU's output.
    fn gdp_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec).pop().unwrap();
        let got = self.gdp_gpu(il, &curs[0]);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp layer {il}: out {:.2e} state {:.2e} conv {:.2e}", rel(&got, &want), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        vec![got]
    }

    /// One token through recurrent layer `il` on the GPU, one round trip.
    fn gdp_gpu(&self, il: usize, cur: &[f32]) -> Vec<f32> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.nemo_gdp_step(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, cur, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, 1e-6, cfg.decay_min)
            .expect("nemochonk: recurrent layer on the GPU")
    }

    /// A chunk of tokens through recurrent layer `il` on the GPU, a round trip per `MIN_CHUNK` tokens (state and conv
    /// state stay on the device): a larger `--chunk` that did not fit on the card must not need its scratch here.
    fn gdp_chunk_gpu(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        curs.chunks(MIN_CHUNK).flat_map(|c| self.gdp_piece_gpu(il, c)).collect()
    }

    fn gdp_piece_gpu(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let x = curs.concat();
        let t0 = std::time::Instant::now();
        let Some(y) = d.nemo_gdp_chunk(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, &x, curs.len(), cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, cfg.decay_min) else {
            // The projections fit but their chunk scratch may not. Keep the device
            // state current for the next chunk or decode. CPU projections can lock d.
            let g = self.gdev[il].as_ref().unwrap();
            let (conv, state) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len())
                .expect("nemochonk: read recurrent state for host prefill");
            drop(d);
            let mut rec = Rec { conv, state };
            let out = self.gdp(il, curs, &mut rec);
            crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_set(g, &rec.conv, &rec.state)
                .expect("nemochonk: upload recurrent state after host prefill");
            return out;
        };
        CORE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// `gdp_chunk_gpu` next to the CPU `gdp` on a copy of the same state (`STRATA_NEMO_CHECK_GDP`): prints the relative errors.
    fn gdp_chunk_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec);
        let got = self.gdp_chunk_gpu(il, curs);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp chunk of {} layer {il}: out {:.2e} state {:.2e} conv {:.2e}", curs.len(), rel(&got.concat(), &want.concat()), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        got
    }

    /// The images the prompts from here on hold (`image_ids` gives their tokens), in place of the ones before.
    pub fn set_images(&mut self, images: impl IntoIterator<Item = (u64, std::sync::Arc<Vec<Vec<f32>>>)>) {
        self.tok_embd.images = images.into_iter().map(|(hash, rows)| (image_ids(hash, 1).start, rows)).collect();
    }

    /// An error when the card has no room for the token's rows (`ensure_positions`); the model is as before it.
    pub fn step(&mut self, tok: u32) -> Result<Vec<f32>> { self.forward(&[tok], true) }

    /// Whether the draft block runs: loaded (`STRATA_NEMO_MTP`), no tensor dump that would record other rows, and not
    /// turned off for an A/B (`STRATA_NEMO_NODRAFT`).
    pub fn mtp_ready(&self) -> bool {
        self.mtp_host() && std::env::var_os("STRATA_NEMO_NODRAFT").is_none()
    }

    /// Whether the draft block is loaded and running: single- and two-token trunk passes stay on the host (`mtp_verify`
    /// rolls them back there), and the trunk captures its hidden rows for the block.
    fn mtp_host(&self) -> bool { self.mtp.is_some() && !self.dumping() }

    /// Whether the decode path with the draft block runs on the card (built by the first `mtp_draft`/`mtp_verify`/step).
    pub fn mtp_card_active(&self) -> bool { self.card_ok == Some(true) }

    /// Logits of a normed hidden row through `output.weight`.
    fn head_logits(&self, h: &[f32]) -> Vec<f32> {
        let mut logits = vec![0f32; self.out_w.rows];
        self.out_w.matvec(h, &mut logits);
        logits
    }

    /// Only the rows' K, V and indexer keys into `kv` (after Qwen4's `kv_only` MTP rows): a row whose attention output
    /// and MoE are never read needs nothing else of the block.
    fn attention_kv_only_layer(&self, layer: &Layer<'a>, curs: &[Vec<f32>], kv: &mut Kv) {
        let Mixer::Attn { k, v, idx_k, .. } = &layer.mixer else { unreachable!() };
        let detail = crate::deepseek::mat::prof_on();
        let xs = rows_of(curs);
        let t0 = std::time::Instant::now();
        let mut p = proj(&[k, v, idx_k], &xs).into_iter();
        let (kp, vp, ik) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        let t_proj = t0.elapsed();
        let t1 = std::time::Instant::now();
        self.kv_extend_layer(layer, kv, &kp, &vp, &ik, curs.len());
        if detail {
            eprintln!("  kv_only {} rows: proj {:.1} ms, kv_extend {:.1} ms", curs.len(), t_proj.as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// The draft block over its rows `mt.m .. mt.m + toks.len()`: each row pairs hidden state `hs[i]` with the
    /// embedding of `toks[i]` at that position, runs the block's attention and MoE, and is read out through
    /// `shared_head_norm` and `output.weight`; the logits of the last row when `want`. Rows whose logits are not read
    /// only project their K, V and indexer keys into the draft cache: no later row reads their attention or MoE output
    /// (one layer, causal; after Qwen4's `kv_only` MTP rows).
    fn mtp_run(&mut self, hs: &[Vec<f32>], toks: &[u32], want: bool) -> Vec<f32> {
        assert_eq!(hs.len(), toks.len(), "nemochonk: MTP rows and tokens differ");
        let (n, eps) = (self.cfg.n_embd, self.cfg.eps);
        let Some(mut mt) = self.mtp.take() else { return vec![] };
        let il = self.cfg.n_layer;
        let prof = std::env::var_os("STRATA_DS_PROF").is_some();
        let detail = crate::deepseek::mat::prof_on();
        let p0_start = mt.m;
        let t0 = std::time::Instant::now();
        let cat: Vec<Vec<f32>> = hs.par_iter().zip(toks.par_iter()).map(|(h, &t)| {
            let mut e = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut e);
            let mut x = vec![0f32; n];
            rms_norm_w(&e, &mt.enorm, eps, &mut x);
            let mut hn = vec![0f32; n];
            rms_norm_w(h, &mt.hnorm, eps, &mut hn);
            x.extend(hn);
            x
        }).collect();
        let t_cat = t0.elapsed();
        let te = std::time::Instant::now();
        let eh_flat = matvec_rows(&mt.eh_proj, &rows_of(&cat));
        let t_eh_mm = te.elapsed();
        let ts = std::time::Instant::now();
        let xs: Vec<Vec<f32>> = eh_flat.chunks_exact(n).map(|r| r.to_vec()).collect();
        let t_eh_split = ts.elapsed();
        let t_eh = t0.elapsed();
        let nt = xs.len();
        let kv_n = if want { nt - 1 } else { nt };
        let (mut t_curs, mut t_kvstage) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        if kv_n > 0 {
            let tn = std::time::Instant::now();
            let curs: Vec<Vec<f32>> = xs[..kv_n].par_iter().map(|x| {
                let mut y = vec![0f32; n];
                rms_norm_w(x, &mt.layer.attn_norm, eps, &mut y);
                y
            }).collect();
            t_curs = tn.elapsed();
            let tk = std::time::Instant::now();
            self.attention_kv_only_layer(&mt.layer, &curs, &mut mt.kv);
            t_kvstage = tk.elapsed();
        }
        let t_att = t0.elapsed();
        if detail {
            eprintln!("  mtp_run {nt} rows: cat {:.1} ms (cpu emb+norm+alloc), eh matvec_rows {:.1} ms, eh split {:.1} ms, curs norm {:.1} ms, kv stage {:.1} ms, total to kv {:.1} ms",
                t_cat.as_secs_f64() * 1e3, t_eh_mm.as_secs_f64() * 1e3, t_eh_split.as_secs_f64() * 1e3,
                t_curs.as_secs_f64() * 1e3, t_kvstage.as_secs_f64() * 1e3, t_att.as_secs_f64() * 1e3);
        }
        let logits = if want {
            let x = &xs[nt - 1];
            let mut attn_in_rms = vec![0f32; n];
            rms_norm_w(x, &mt.layer.attn_norm, eps, &mut attn_in_rms);
            let p0 = p0_start + nt - 1;
            let att = self.attention_layer(il, &mt.layer, &[attn_in_rms], p0, &mut mt.kv);
            let res: Vec<f32> = x.iter().zip(&att[0]).map(|(x, a)| x + a).collect();
            let (ffn_in, routed): (Vec<Vec<f32>>, Vec<Vec<f32>>) = {
                let Some((ffn_norm, _, Ffn::Moe { pre_norm, .. })) = &mt.layer.ffn else { unreachable!() };
                let mut fi = vec![0f32; n];
                rms_norm_w(&res, ffn_norm, eps, &mut fi);
                let mut rt = vec![0f32; n];
                rms_norm_w(x, pre_norm, eps, &mut rt);
                (vec![fi], vec![rt])
            };
            let upd = self.moe_layer(&mt.layer, il, &ffn_in, &routed, None, false);
            let out: Vec<f32> = res.iter().zip(&upd[0]).map(|(r, u)| r + u).collect();
            let mut h = vec![0f32; n];
            rms_norm_w(&out, &mt.head_norm, eps, &mut h);
            self.head_logits(&h)
        } else { vec![] };
        let t_moe = t0.elapsed();
        mt.m += toks.len();
        self.mtp = Some(mt);
        if prof {
            eprintln!("  mtp {} rows at {p0_start}: eh {:.1} ms, kv {:.1} ms, last+head {:.1} ms, total {:.1} ms",
                nt, t_eh.as_secs_f64() * 1e3, (t_att - t_eh).as_secs_f64() * 1e3,
                (t_moe - t_att).as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3);
        }
        logits
    }

    /// Feed the draft block the pending hidden rows whose next token is known (`mt.m .. self.toks.len() - 1`): row r
    /// pairs hidden state `h_r` with the token at position `r + 1`. The last position waits for its token.
    fn mtp_feed(&mut self) {
        if !self.mtp_ready() { return; }
        let l = self.toks.len();
        let m = self.mtp.as_ref().unwrap().m;
        let k = (l - 1).saturating_sub(m);
        if k == 0 { return; }
        let hs: Vec<Vec<f32>> = self.mtp.as_mut().unwrap().hs.drain(..k).collect();
        let toks = self.toks[m + 1..m + 1 + k].to_vec();
        self.mtp_run(&hs, &toks, false);
    }

    /// Extend the draft block's pending hidden rows by the card pass's hidden rows, leaving their feeding to the card
    /// draft (`draft_card` projects the pending `kv_only` row and the draft row together).
    fn mtp_after_cap_card(&mut self) {
        if !self.mtp_ready() { self.cap.clear(); return; }
        let hn = std::mem::take(&mut self.cap);
        assert_eq!(self.mtp.as_ref().unwrap().hs.len() + hn.len(), self.toks.len() - self.mtp.as_ref().unwrap().m,
            "nemochonk: MTP pending hidden rows");
        self.mtp.as_mut().unwrap().hs.extend(hn);
    }

    /// The draft block's prompt rows projected on the card straight into its cache (`MtpCard`): the pending hidden
    /// row pairs with the chunk's first token, the chunk's hidden rows `0..nt-1` with the tokens after them; the
    /// block's `eh_proj`, `attn_norm`, K/V/indexer projections and the layer norm of the indexer keys run on the card
    /// over the chunk's rows, and only the chunk's last hidden row (and the CPU's f32 copy from the host-mapped
    /// staging buffer) comes back. Leaves that last hidden row pending in `mt.hs`; false (nothing changed in the host
    /// caches) when the matrices are not in VRAM, the chunk's buffers are too small or a launch fails, so the caller
    /// keeps the host feed (`chunk_hidden` + `mtp_feed`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_prompt_feed_card(&mut self, d: &mut crate::deepseek::mat::dev::Dev, c: &super::dev::ChunkDev, nt: usize,
                            p0: usize, head_read: u64, out_norm: u64) -> bool {
        use crate::deepseek::mat::dev::STAGED;
        if self.dumping() || self.force_host || std::env::var_os("STRATA_NEMO_MTP_HOST").is_some() || nt <= 1 { return false; }
        if self.toks.len() != p0 + nt { return false; }
        let cfg = self.cfg.clone();
        let (n, hd, id, il) = (cfg.n_embd, cfg.head_dim, cfg.idx_dim, cfg.n_layer);
        let (m, pend, pend_hid, mats) = {
            let Some(mt) = self.mtp.as_ref() else { return false };
            let (m, pend) = (mt.m, mt.hs.len());
            if pend > 1 || p0 < m || pend != p0 - m { return false; }
            let Mixer::Attn { k, v, idx_k, .. } = &mt.layer.mixer else { return false };
            let mats = [mt.eh_proj, *k, *v, *idx_k];
            if mats.iter().any(|x| d.part_of(x) != Some(0) || x.gpu == Some(STAGED)) { return false; }
            (m, pend, mt.hs.concat(), mats)
        };
        let total = pend + nt - 1;
        if total == 0 || pend_hid.len() != n * pend { return false; }
        let per_row = 2 * n + 2 * hd + id;
        if c.att.len() / 4 < per_row * (nt - 1).max(pend) { return false; }
        if c.upd.len() < 4 * n * (nt - 1) || c.routed.len() < 4 * n * (nt - 1) || c.shared.len() < 4 * n * (nt - 1) { return false; }
        if c.xs.len() < 4 * n * nt || c.cur.len() < 4 * n * nt { return false; }
        let ikey = self.card_key(il, 1);
        let kvkey = self.card_key(il, 0);
        let rows = self.draft_rows(m + total);
        if !mtp_card_ready(&mut self.mtp_card, self.mtp.as_ref().unwrap(), d, &rows, ikey, kvkey, &cfg, total) { return false; }
        // Token embeddings of the rows fed (the host table is BF16; its row dequantization runs in parallel).
        let pend_emb: Vec<f32> = {
            let mut e = vec![0f32; n * pend];
            let toks: Vec<u32> = self.toks[m + 1..p0 + 1].to_vec();
            e.par_chunks_exact_mut(n).zip(toks.par_iter()).for_each(|(dst, &t)| self.tok_embd.row_into(t as usize, dst));
            e
        };
        let chunk_emb: Vec<f32> = {
            let mut e = vec![0f32; n * (nt - 1)];
            let toks: Vec<u32> = self.toks[p0 + 1..p0 + nt].to_vec();
            e.par_chunks_exact_mut(n).zip(toks.par_iter()).for_each(|(dst, &t)| self.tok_embd.row_into(t as usize, dst));
            e
        };
        let (kv_base, v_base, idx_base, stage_k, stage_v, stage_i, stage_ptr, stage_rows, norms, hbuf, hbuf_addr) = {
            let card = self.mtp_card.as_ref().unwrap();
            let at = |key: usize| d.rows_addr(key).expect("nemochonk: draft block cache on the card");
            (at(kvkey), at(crate::deepseek::mat::dev::v_key(kvkey)), at(ikey),
             card.stage.addr(), card.stage.addr() + (card.stage_rows * hd * 4) as u64, card.stage.addr() + (card.stage_rows * 2 * hd * 4) as u64,
             card.stage_ptr as *const f32, card.stage_rows,
             [card.norms[0].addr(), card.norms[1].addr(), card.norms[2].addr(), card.norms[3].addr(), card.norms[4].addr()],
             card.hbuf.clone(), card.hbuf.addr())
        };
        let got = {
            let dd: &crate::deepseek::mat::dev::Dev = d;
            let be = &*dd.parts[0].be;
            (|| -> anyhow::Result<Vec<f32>> {
                let p = &dd.parts[0];
                let (owned, ts) = dd.tensors(p, &[&mats[..]]).ok_or_else(|| anyhow::anyhow!("MTP prompt matrices"))?;
                be.nemo_read_rows(c.xs.addr(), head_read, out_norm, c.cur.addr(), n, cfg.eps, nt)?;
                if pend > 0 {
                    be.put(&pend_hid, &hbuf, 0)?;
                    be.put(&pend_emb, &hbuf, n)?;
                }
                be.put(&chunk_emb, &c.shared, 0)?;
                let dense = |w: &crate::backend::GpuTensor, rows: usize, x: u64, xs: usize, y: u64, ys: usize| -> anyhow::Result<()> {
                    if rows <= 4 { be.gemvn(w, x, xs, y, ys, rows) } else { be.gemm_dense(w, rows, x, xs, y, ys, 0) }
                };
                let feed = |hid: u64, emb: u64, rows: usize, stage0: usize, cache0: usize| -> anyhow::Result<()> {
                    if rows == 0 { return Ok(()); }
                    let cat = c.att.addr();
                    let out = cat + (8 * n * rows) as u64;
                    let (k_at, v_at, ik_at) = (out, out + (4 * hd * rows) as u64, out + (8 * hd * rows) as u64);
                    be.rms_norm(emb, n, norms[0], cat, 2 * n, n, rows, cfg.eps)?;
                    be.rms_norm(hid, n, norms[1], cat + (4 * n) as u64, 2 * n, n, rows, cfg.eps)?;
                    dense(&ts[0], rows, cat, 2 * n, c.upd.addr(), n)?;
                    be.rms_norm(c.upd.addr(), n, norms[2], c.routed.addr(), n, n, rows, cfg.eps)?;
                    dense(&ts[1], rows, c.routed.addr(), n, k_at, hd)?;
                    dense(&ts[2], rows, c.routed.addr(), n, v_at, hd)?;
                    dense(&ts[3], rows, c.routed.addr(), n, ik_at, id)?;
                    let rb = 2 * hd;
                    let hk = [stage_k + (stage0 * 4 * hd) as u64, stage_v + (stage0 * 4 * hd) as u64, stage_i + (stage0 * 4 * id) as u64];
                    be.nemo_kv_rows(k_at, v_at, ik_at, norms[3], norms[4],
                        kv_base + (cache0 * rb) as u64, v_base + (cache0 * rb) as u64, idx_base + (cache0 * 4 * id) as u64,
                        0, 0, hk, rows, hd, id, 0, cfg.norm_eps, 1.0)
                };
                feed(hbuf_addr, hbuf_addr + (4 * n) as u64, pend, 0, m)?;
                feed(c.cur.addr(), c.shared.addr(), nt - 1, pend, m + pend)?;
                let last = be.get::<f32>(&c.cur, (nt - 1) * n, n)?;
                drop(owned);
                Ok(last)
            })()
        };
        let Ok(last) = got else { return false };
        let Some(mt) = self.mtp.as_mut() else { return false };
        // SAFETY: the card finished the row before the readback above returned, and nothing writes `stage` until the
        // next feed; the staging buffer holds K, V and indexer keys as `stage_rows` rows each.
        unsafe {
            let k = std::slice::from_raw_parts(stage_ptr, total * hd);
            let v = std::slice::from_raw_parts(stage_ptr.add(stage_rows * hd), total * hd);
            let ik = std::slice::from_raw_parts(stage_ptr.add(stage_rows * 2 * hd), total * id);
            mt.kv.k.extend_from_slice(k);
            mt.kv.v.extend_from_slice(v);
            mt.kv.idx.extend_from_slice(ik);
        }
        mt.m = m + total;
        mt.hs.clear();
        mt.hs.push(last);
        self.cap.clear();
        d.kv_rows_set(ikey, kvkey, m + total);
        true
    }

    /// Extend the draft block's pending hidden rows by the hidden rows of the trunk pass that just ran, then feed those
    /// whose next token is known.
    fn mtp_after_cap(&mut self) {
        if !self.mtp_ready() { self.cap.clear(); return; }
        let hn = std::mem::take(&mut self.cap);
        assert_eq!(self.mtp.as_ref().unwrap().hs.len() + hn.len(), self.toks.len() - self.mtp.as_ref().unwrap().m,
            "nemochonk: MTP pending hidden rows");
        self.mtp.as_mut().unwrap().hs.extend(hn);
        self.mtp_feed();
    }

    /// Build the device route with the draft block as a last MoE layer (Basalt's 1.9 slot weight in the tier table), so
    /// the verify window and the draft share the worker and the expert tables.
    fn route_with_mtp(&mut self, d: &crate::deepseek::mat::dev::Dev) -> bool {
        if self.route.is_some() { return true; }
        let cfg = &self.cfg;
        let mut moe: Vec<(usize, Mat, Mat)> = vec![];
        for il in 0..cfg.n_layer {
            if let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn { moe.push((il, *up_exps, *down_exps)); }
        }
        if let Some(mt) = &self.mtp
            && let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &mt.layer.ffn { moe.push((cfg.n_layer, *up_exps, *down_exps)); }
        if !d.parts.first().is_some_and(|p| p.be.nemo_dev_route_ok()) { return false; }
        self.route = super::route::DevRoute::new(cfg, &moe, d);
        self.route.is_some()
    }

    /// Whether the decode path with the draft block runs on the card: built once (`Win`, the route with the draft
    /// layer, the device decode buffers). False keeps the host path (`STRATA_NEMO_MTP_HOST=1` forces it).
    fn card_ready(&mut self) -> bool {
        if let Some(ok) = self.card_ok { return ok; }
        let ok = self.card_try();
        self.card_ok = Some(ok);
        if !ok { crate::detail!("nemochonk: the MTP decode stays on the host path (the card path did not build)"); }
        ok
    }

    fn card_try(&mut self) -> bool {
        if !self.mtp_ready() || !self.card_indexer() || self.force_host || self.dumping() || std::env::var_os("STRATA_NEMO_MTP_HOST").is_some() { return false; }
        if !crate::deepseek::mat::dev_info().is_some_and(|d| d.0 == "vulkan") { return false; }
        if self.lend.lock().unwrap().is_some() { self.lend_end(); }
        self.open_gdev();
        if self.gdev.is_empty() || self.ndev.is_none() { return false; }
        let Some(dv) = crate::deepseek::mat::dev::get() else { return false };
        let d = dv.lock().unwrap();
        // Every trunk attention layer's matrices must be in VRAM for the card attention path of the window.
        {
            use crate::deepseek::mat::dev::STAGED;
            let ok = |m: &Mat| d.part_of(m) == Some(0) && m.gpu != Some(STAGED);
            for l in &self.layers {
                if let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } = &l.mixer
                    && ![*q, *k, *v, *o, *idx_k, *idx_q, *idx_w].iter().all(|m| ok(m)) { return false; }
            }
        }
        if !self.route_with_mtp(&d) { return false; }
        let Some(win) = Win::new(self, &d) else { return false };
        self.win = Some(win);
        true
    }

    /// Build the window buffers when they were dropped for a long prompt chunk (or not built yet).
    fn need_win(&mut self) -> bool {
        if self.win.is_some() { return true; }
        // The prompt's chunk buffers (hundreds of MB) go before the window buffers come back.
        if self.cdev.as_ref().is_some_and(|c| c.cap > 2) || self.kvh.as_ref().is_some_and(|k| k.2 > 2) || self.lend.lock().unwrap().is_some() {
            self.lend_end();
        }
        let Some(dv) = crate::deepseek::mat::dev::get() else { return false };
        let w = { let d = dv.lock().unwrap(); Win::new(self, &d) };
        let ok = w.is_some();
        self.win = w;
        ok
    }

    /// Read one row of the last window's trunk logits from the card.
    fn win_logits_row(&self, row: usize) -> Vec<f32> {
        let win = self.win.as_ref().expect("nemochonk: window buffers");
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.parts[0].be.get::<f32>(&win.logits, row * self.out_w.rows, self.out_w.rows).expect("nemochonk: window logits readback")
    }

    /// Put the recurrent layers' device states after the first row of the last verify window back (a rejected draft:
    /// the window's first row is the token kept).
    fn restore_recurrent_mid(&self) {
        let win = self.win.as_ref().expect("nemochonk: window buffers");
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, buf) in &win.mids {
            let g = self.gdev[*il].as_ref().expect("nemochonk: recurrent device state");
            d.nemo_gdp_restore(g, buf).expect("nemochonk: recurrent state restore");
        }
    }

    /// One trunk pass of `toks` (1 or 2 tokens) on the card with the route's worker for the MoE layers: streams,
    /// recurrent layers, card attention and MoE in one submission, then the head of every row on the card, argmax on
    /// the card and only the hidden rows and argmax read back. Returns the argmax of the rows and leaves the full logits
    /// rows in `win.logits`. Host `kv` gains the rows of every attention layer; the route step is begun when none is
    /// active and its picks are admitted after the readback. The caller secured the rows (`window_ready`).
    fn run_window_step(&mut self, toks: &[u32], p0: usize) -> [u32; 2] {
        use crate::deepseek::mat::dev;
        assert!(self.need_win(), "nemochonk: window buffers unavailable");
        let cfg = self.cfg.clone();
        let (n, nt) = (cfg.n_embd, toks.len());
        assert!((1..=2).contains(&nt), "nemochonk: window of {nt} tokens");
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let lock = || dev::get().unwrap().lock().unwrap();
        let kick_every = Some(std::env::var("STRATA_NEMO_KICK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2)).filter(|&x| x > 0);
        let gdp = crate::deepseek::mat::nemo_gdp_floats(h, dk, dv, r);
        let scr = lock().chunk_scratch(nt, p0 + nt, cfg.idx_heads, cfg.idx_top_k, None);
        let att = lock().prepare_nemo_chunk(nt, gdp, att_widths(&cfg).iter().sum(), scr).expect("nemochonk: window scratch");
        if let Some(c) = self.cdev.as_mut().filter(|c| c.cap >= nt) { c.att = att; } else {
            self.cdev = None;
            self.cdev = Some(super::dev::ChunkDev::new(&lock(), n, cfg.n_expert, cfg.latent, cfg.n_used, nt, att)
                .expect("nemochonk: window buffers"));
            let na = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
            let cap = nt.max(2);
            self.kvh = lock().parts[0].be.alloc_host_mapped(4 * na * cap * (2 * cfg.head_dim + cfg.idx_dim)).ok().flatten()
                .map(|(b, p)| (b, p as usize, cap));
        }
        self.kv_to_host();
        self.rec_to_device();
        let (nd, c, mut rt) = (self.ndev.take().unwrap(), self.cdev.take().unwrap(), self.route.take().expect("nemochonk: device route"));
        {
            let d = lock();
            rt.sync_tables(&d).expect("nemochonk: route tables");
            if !rt.step_active() { rt.begin_step(&d); }
            for il in 0..cfg.n_layer {
                if let Some((_, _, Ffn::Moe { .. })) = &self.layers[il].ffn
                    && let Some(m) = rt.layer_of(il) { rt.set_rows(m, nt); }
            }
        }
        let seq = rt.seq();
        {
            let mut xs = vec![0f32; 3 * n * nt];
            let mut emb = vec![0f32; n];
            for (t, &tok) in toks.iter().enumerate() {
                self.tok_embd.row_into(tok as usize, &mut emb);
                for s in 0..3 { xs[(3 * t + s) * n..(3 * t + s + 1) * n].copy_from_slice(&emb); }
            }
            lock().parts[0].be.put(&xs, &c.xs, 0).expect("nemochonk: window embedding");
        }
        let mut pend: Vec<(usize, usize)> = vec![];
        for il in 0..cfg.n_layer {
            let is_attn = matches!(&self.layers[il].mixer, Mixer::Attn { .. });
            {
                let d = lock();
                let be = &d.parts[0].be;
                // Both block inputs read the same streams into disjoint buffers: one barrier-free batch.
                be.batch(&mut || -> anyhow::Result<()> {
                    nd.chunk_route_in(&d, &c, il, nt, cfg.eps).ok_or_else(|| anyhow::anyhow!("window router input"))?;
                    nd.chunk_mixer_in(&d, &c, il, nt, cfg.eps).ok_or_else(|| anyhow::anyhow!("window mixer input"))
                }).expect("nemochonk: window block inputs");
                // The router choice before the mixer, as in `forward_dev`: the worker runs while the card runs the mixer.
                if let Some((_, _, Ffn::Moe { gate_inp, lat_down, .. })) = &self.layers[il].ffn {
                    let m = rt.layer_of(il).expect("nemochonk: MoE layer of the route");
                    let bias = nd.layers[il].ffn.as_ref().and_then(|f| f.bias.as_ref()).expect("nemochonk: router bias").addr();
                    rt.route_gemvs_rows(&d, gate_inp, lat_down, c.routed.addr(), nt)
                        .expect("nemochonk: window router logits");
                    rt.lookup_rows(&d, m, nt, bias, cfg.weights_scale, seq).expect("nemochonk: window expert lookup");
                }
            }
            if is_attn {
                let mut kv = std::mem::take(&mut self.kv[il]);
                let done = self.attention_chunk_dev(il, &nd, &c, p0, nt, &mut kv, &mut pend);
                self.kv[il] = kv;
                assert!(done, "nemochonk: window attention layer {il}");
            } else {
                let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
                let d = lock();
                let mid = self.win.as_ref().and_then(|w| w.mids.iter().find(|(l, _)| *l == il).map(|(_, b)| b));
                let ok = d.nemo_gdp_chunk_dev(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o,
                    c.cur.addr(), c.upd.addr(), n, nt, h, dk, dv, r, cfg.eps, cfg.decay_min, mid).is_some();
                assert!(ok, "nemochonk: window recurrent layer {il}");
            }
            {
                let d = lock();
                nd.chunk_mixer_out(&d, &c, il, nt).expect("nemochonk: window stream write");
            }
            if let Some((_, _, ffn)) = &self.layers[il].ffn {
                let d = lock();
                nd.chunk_ffn_in(&d, &c, il, nt, cfg.eps).expect("nemochonk: window FFN input");
                drop(d);
                match ffn {
                    Ffn::Moe { lat_up, up_sh, down_sh, .. } => {
                        let m = rt.layer_of(il).expect("nemochonk: MoE layer of the route");
                        let rnorm = nd.layers[il].ffn.as_ref().and_then(|f| f.rnorm.as_ref()).expect("nemochonk: routed norm").addr();
                        {
                            let d = lock();
                            rt.experts_rows(&d, m, nt, RELU_CLAMP).expect("nemochonk: window routed experts");
                        }
                        rt.issue_pending(&lock(), m);
                        {
                            let d = lock();
                            let p = &d.parts[0];
                            let (owned, ts) = d.tensors(p, &[&[*up_sh, *down_sh][..]]).expect("nemochonk: window shared matrices");
                            let win = self.win.as_ref().unwrap();
                            // The shared expert's own width (the window buffer holds the widest layer's rows).
                            let w = up_sh.rows;
                            p.be.gemvn(&ts[0], c.cur.addr(), n, win.shup.addr(), w, nt).expect("nemochonk: window shared up");
                            p.be.relu_sqr(win.shup.addr(), nt * w, RELU_CLAMP).expect("nemochonk: window shared act");
                            p.be.gemvn(&ts[1], win.shup.addr(), w, c.shared.addr(), n, nt).expect("nemochonk: window shared down");
                            drop(owned);
                        }
                        {
                            let d = lock();
                            let be = &d.parts[0].be;
                            let sink = self.win.as_ref().unwrap().pf_sink.addr();
                            // The worker is still busy with this layer's experts: pull the exposed weights that run
                            // right after its combine (this layer's latent up, the next layer's router projections, or a
                            // non-MoE layer's GDP projections) into the card's large cache.
                            let mut mats: Vec<Mat> = vec![*lat_up];
                            if il + 1 < cfg.n_layer {
                                let nl = il + 1;
                                if let Some((_, _, Ffn::Moe { gate_inp, lat_down, .. })) = &self.layers[nl].ffn {
                                    mats.push(*gate_inp);
                                    mats.push(*lat_down);
                                } else if let Mixer::Gdp { q, k, v, gate, .. } = &self.layers[nl].mixer {
                                    mats.extend([*q, *k, *v, *gate]);
                                }
                            }
                            let ptrs: Vec<(u64, usize)> = mats.iter().filter_map(|m| d.mat_ptr(m)).collect();
                            let _ = be.batch(&mut || -> anyhow::Result<()> {
                                for &(a, len) in &ptrs { be.prefetch(a, len, sink)?; }
                                Ok(())
                            });
                            rt.combine_rows_norm(&d, c.sums.addr(), m, nt, seq, rnorm, c.lat.addr(), cfg.eps).expect("nemochonk: window combine");
                        }
                        {
                            let d = lock();
                            let p = &d.parts[0];
                            let (owned, ts) = d.tensors(p, &[&[*lat_up][..]]).expect("nemochonk: window MoE tail matrix");
                            p.be.gemvn(&ts[0], c.lat.addr(), cfg.latent, c.upd.addr(), n, nt).expect("nemochonk: window latent up");
                            p.be.add(c.upd.addr(), c.shared.addr(), nt * n).expect("nemochonk: window MoE add");
                            drop(owned);
                        }
                        {
                            let d = lock();
                            nd.chunk_ffn_out(&d, &c, il, nt).expect("nemochonk: window FFN stream write");
                        }
                    }
                    Ffn::Dense { up, down } => {
                        let d = lock();
                        let p = &d.parts[0];
                        let (owned, ts) = d.tensors(p, &[&[*up, *down][..]]).expect("nemochonk: window dense matrices");
                        let win = self.win.as_ref().unwrap();
                        p.be.gemvn(&ts[0], c.cur.addr(), n, win.shup.addr(), up.rows, nt).expect("nemochonk: window dense up");
                        p.be.relu_sqr(win.shup.addr(), nt * up.rows, RELU_CLAMP).expect("nemochonk: window dense act");
                        p.be.gemvn(&ts[1], win.shup.addr(), up.rows, c.upd.addr(), n, nt).expect("nemochonk: window dense down");
                        drop(owned);
                        nd.chunk_ffn_out(&d, &c, il, nt).expect("nemochonk: window FFN stream write");
                    }
                }
            }
            if let Some(kl) = kick_every && ((il + 1) % kl == 0 || il + 1 == cfg.n_layer) {
                let d = lock();
                d.parts[0].be.kick().expect("nemochonk: window kick");
            }
        }
        self.on_device = true;
        {
            let d = lock();
            let p = &d.parts[0];
            let win = self.win.as_ref().unwrap();
            let (owned, ts) = d.tensors(p, &[&[*&self.out_w][..]]).expect("nemochonk: head matrix");
            p.be.nemo_read_rows(c.xs.addr(), nd.head_read.addr(), nd.out_norm.addr(), win.hidden.addr(), n, cfg.eps, nt)
                .expect("nemochonk: window hidden rows");
            p.be.gemvn(&ts[0], win.hidden.addr(), n, win.logits.addr(), self.out_w.rows, nt).expect("nemochonk: window head");
            p.be.argmax_rows(win.logits.addr(), self.out_w.rows, nt, win.amax.addr()).expect("nemochonk: window argmax");
            if rt.step_active() { rt.copy_miss(&d).expect("nemochonk: window miss copy"); }
            drop(owned);
            crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (amax, hv) = {
            let mut d = lock();
            let win = self.win.as_ref().unwrap();
            let mut a = [0u32; 2];
            let av: Vec<i32> = d.parts[0].be.get::<i32>(&win.amax, 0, nt).expect("nemochonk: window argmax readback");
            for (x, &y) in a.iter_mut().zip(&av) { *x = y as u32; }
            let hv: Vec<f32> = d.parts[0].be.get::<f32>(&win.hidden, 0, nt * n).expect("nemochonk: window hidden readback");
            assert!(!d.parts[0].be.stalled(), "{NO_ANSWER}");
            if rt.step_active() && self.admits() {
                use std::sync::atomic::Ordering::Relaxed;
                let (miss, picks, adm) = rt.admit_after_token(&mut d);
                HITS[0].fetch_add(picks.saturating_sub(miss), Relaxed);
                HITS[1].fetch_add(picks, Relaxed);
                ADMITS.fetch_add(adm as u64, Relaxed);
            }
            rt.end_step();
            (a, hv)
        };
        self.ndev = Some(nd);
        self.cdev = Some(c);
        self.route = Some(rt);
        if !pend.is_empty() { self.kv_from_host_mapped(&pend, nt); }
        self.cap = hv.chunks_exact(n).map(|r| r.to_vec()).collect();
        amax
    }

    /// The draft block's row for `next` on the card: the block's layer through the route's worker for its MoE, its own
    /// K/V/indexer cache under the model's card keys (the row kept on the host from the host-mapped copy), and the
    /// trunk head's argmax for the drafted token. Leaves the route step active for the verify window of the same step.
    fn draft_card(&mut self, next: u32) -> u32 {
        use crate::deepseek::mat::dev;
        use std::sync::atomic::Ordering::Relaxed;
        let cfg = self.cfg.clone();
        let (n, eps, hd, id, nh, ih, nl) = (cfg.n_embd, cfg.eps, cfg.head_dim, cfg.idx_dim, cfg.n_head, cfg.idx_heads, cfg.latent);
        assert!(self.need_win(), "nemochonk: window buffers unavailable");
        let mut mt = self.mtp.take().expect("nemochonk: MTP draft without a block");
        let rows = self.layer_rows(cfg.n_layer, mt.m + mt.hs.len());
        let hs = std::mem::take(&mut mt.hs);
        let nrows = hs.len();
        assert!((1..=2).contains(&nrows), "nemochonk: draft hidden rows {nrows}");
        let pending = nrows - 1;
        let m0 = mt.m;
        let ptok = if pending > 0 { Some(self.toks[m0 + 1]) } else { None };
        let h = hs[nrows - 1].clone();
        let hp = if pending > 0 { Some(hs[0].clone()) } else { None };
        let p0 = m0 + pending;
        let mut emb = vec![0f32; n];
        self.tok_embd.row_into(next as usize, &mut emb);
        let mut embp = vec![0f32; n];
        if let Some(t) = ptok { self.tok_embd.row_into(t as usize, &mut embp); }
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } = mt.layer.mixer else { unreachable!() };
        let Some((_, _, Ffn::Moe { gate_inp, bias: _, lat_down, lat_up, routed_norm: _, up_sh, down_sh, .. })) = mt.layer.ffn.as_ref() else { unreachable!() };
        let (gate_inp, lat_down, lat_up, up_sh, down_sh) = (*gate_inp, *lat_down, *lat_up, *up_sh, *down_sh);
        let mut rt = self.route.take().expect("nemochonk: device route");
        let m_mtp = rt.layer_of(cfg.n_layer).expect("nemochonk: draft layer in the route");
        let token = loop {
            let mut d = dev::get().unwrap().lock().unwrap();
            let (ikey, kvkey) = (self.card_key(cfg.n_layer, 1), self.card_key(cfg.n_layer, 0));
            assert!(mtp_card_ready(&mut self.mtp_card, &mt, &mut d, &rows, ikey, kvkey, &cfg, 0),
                "nemochonk: draft block cache on the card");
            let seq;
            {
                rt.sync_tables(&d).expect("nemochonk: route tables");
                // The verify window goes on with this step; one left open by a draft without it is over.
                seq = rt.begin_step(&d);
                rt.set_rows(m_mtp, 1);
            }
            {
                let win = self.win.as_ref().expect("nemochonk: window buffers");
                let rs = 2 * hd + id;
                let dr0 = win.dr_kvh.addr();
                if pending > 0 {
                    // The pending `kv_only` row of the accepted row (its K, V and indexer key, no query or attention).
                    let (p0m, hp, embp) = (m0, hp.as_ref().unwrap(), &embp);
                    {
                        let be = &d.parts[0].be;
                        be.put(embp, &win.emb, 0).expect("nemochonk: draft kv embedding");
                        be.put(hp, &win.hid, 0).expect("nemochonk: draft kv hidden");
                        be.rms_norm(win.emb.addr(), n, win.norms[0].addr(), win.t1.addr(), n, n, 1, eps).expect("nemochonk: draft kv enorm");
                        be.rms_norm(win.hid.addr(), n, win.norms[1].addr(), win.t2.addr(), n, n, 1, eps).expect("nemochonk: draft kv hnorm");
                        be.dtod(&win.t1, 0, &win.cat, 0, 4 * n).expect("nemochonk: draft kv cat");
                        be.dtod(&win.t2, 0, &win.cat, 4 * n, 4 * n).expect("nemochonk: draft kv cat");
                    }
                    let (owned, ts) = d.tensors(&d.parts[0], &[&[mt.eh_proj][..], &[k, v, idx_k][..]]).expect("nemochonk: draft kv matrices");
                    {
                        let be = &d.parts[0].be;
                        be.gemv(&ts[0], win.cat.addr(), win.x.addr()).expect("nemochonk: draft kv eh_proj");
                        be.rms_norm(win.x.addr(), n, win.norms[2].addr(), win.t1.addr(), n, n, 1, eps).expect("nemochonk: draft kv attn_norm");
                        be.gemv(&ts[1], win.t1.addr(), win.k.addr()).expect("nemochonk: draft kv k");
                        be.gemv(&ts[2], win.t1.addr(), win.v.addr()).expect("nemochonk: draft kv v");
                        be.gemv(&ts[3], win.t1.addr(), win.ik.addr()).expect("nemochonk: draft kv idx_k");
                    }
                    drop(owned);
                    d.card_kv_row(self.card_key(cfg.n_layer, 1), self.card_key(cfg.n_layer, 0), p0m,
                        win.k.addr(), win.v.addr(), win.ik.addr(), win.norms[7].addr(), win.norms[8].addr(),
                        Some([dr0, dr0 + 4 * hd as u64, dr0 + 8 * hd as u64]), hd, id, cfg.norm_eps)
                        .expect("nemochonk: draft kv_only row on the card");
                }
                // The projections, then the draft block's attention (its own K/V/indexer cache under the model's card
                // keys; the row kept on the host from the host-mapped copy).
                let wscale = 1.0 / ((id * ih) as f32).sqrt();
                let dr = dr0 + (4 * rs * pending) as u64;
                let (owned, ts) = d.tensors(&d.parts[0], &[&[mt.eh_proj][..], &[q, k, v, o, idx_k, idx_q, idx_w][..]]).expect("nemochonk: draft matrices");
                let be = &d.parts[0].be;
                // ts: 0 eh_proj, 1 q, 2 k, 3 v, 4 o, 5 idx_k, 6 idx_q, 7 idx_w
                be.put(&emb, &win.emb, 0).expect("nemochonk: draft embedding");
                be.put(&h, &win.hid, 0).expect("nemochonk: draft hidden");
                be.batch(&mut || -> anyhow::Result<()> {
                    be.rms_norm(win.emb.addr(), n, win.norms[0].addr(), win.t1.addr(), n, n, 1, eps)?;
                    be.rms_norm(win.hid.addr(), n, win.norms[1].addr(), win.t2.addr(), n, n, 1, eps)
                }).expect("nemochonk: draft input norms");
                be.batch(&mut || -> anyhow::Result<()> {
                    be.dtod(&win.t1, 0, &win.cat, 0, 4 * n)?;
                    be.dtod(&win.t2, 0, &win.cat, 4 * n, 4 * n)
                }).expect("nemochonk: draft cat");
                be.gemv(&ts[0], win.cat.addr(), win.x.addr()).expect("nemochonk: draft eh_proj");
                be.rms_norm(win.x.addr(), n, win.norms[2].addr(), win.t1.addr(), n, n, 1, eps).expect("nemochonk: draft attn_norm");
                be.batch(&mut || -> anyhow::Result<()> {
                    be.gemv(&ts[1], win.t1.addr(), win.q.addr())?;
                    be.gemv(&ts[2], win.t1.addr(), win.k.addr())?;
                    be.gemv(&ts[3], win.t1.addr(), win.v.addr())?;
                    be.gemv(&ts[5], win.t1.addr(), win.ik.addr())?;
                    be.gemv(&ts[7], win.t1.addr(), win.iw.addr())?;
                    be.vit_norm(win.t1.addr(), win.t2.addr(), win.norms[9].addr(), win.norms[10].addr(), 1, n, cfg.norm_eps)
                }).expect("nemochonk: draft projections");
                be.gemv(&ts[6], win.t2.addr(), win.iq.addr()).expect("nemochonk: draft idx_q");
                drop(owned);
                let src = crate::deepseek::mat::dev::KvSrc {
                    k_at: win.k.addr(), v_at: win.v.addr(), ik_at: win.ik.addr(), iq_at: win.iq.addr(), w_at: win.iw.addr(),
                    nw: win.norms[7].addr(), nb: win.norms[8].addr(), eps: cfg.norm_eps, wscale,
                    k: &mt.kv.k, v: &mt.kv.v, ik: &mt.kv.idx,
                    host: Some([dr, dr + 4 * hd as u64, dr + 8 * hd as u64]),
                };
                d.idx_attn_card(self.card_key(cfg.n_layer, 1), self.card_key(cfg.n_layer, 0), p0, 1, &src,
                    win.q.addr(), win.att1.addr(), nh, hd, ih, id, cfg.idx_top_k).expect("nemochonk: draft attention");
            }
            let win;
            {
                let w = self.win.as_ref().expect("nemochonk: window buffers");
                win = w;
                let be = &d.parts[0].be;
                let (owned, ts) = d.tensors(&d.parts[0], &[&[o][..], &[gate_inp, lat_down, lat_up, up_sh, down_sh][..], &[self.out_w][..]])
                    .expect("nemochonk: draft matrices");
                // ts: 0 o, 1 gate, 2 lat_down, 3 lat_up, 4 up_sh, 5 down_sh, 6 out_w
                be.gemv(&ts[0], win.att1.addr(), win.t2.addr()).expect("nemochonk: draft attn output");
                be.batch(&mut || -> anyhow::Result<()> {
                    be.dtod(&win.x, 0, &win.res, 0, 4 * n)?;
                    be.rms_norm(win.x.addr(), n, win.norms[4].addr(), win.rt_in.addr(), n, n, 1, eps)
                }).expect("nemochonk: draft pre_norm");
                be.add(win.res.addr(), win.t2.addr(), n).expect("nemochonk: draft residual add");
                be.rms_norm(win.res.addr(), n, win.norms[3].addr(), win.ffn_in.addr(), n, n, 1, eps).expect("nemochonk: draft ffn_norm");
                rt.route_gemvs_rows(&*d, &gate_inp, &lat_down, win.rt_in.addr(), 1).expect("nemochonk: draft router logits");
                rt.lookup_rows(&*d, m_mtp, 1, win.norms[11].addr(), cfg.weights_scale, seq).expect("nemochonk: draft expert lookup");
                rt.experts_rows(&*d, m_mtp, 1, RELU_CLAMP).expect("nemochonk: draft routed experts");
                rt.issue_pending(&*d, m_mtp);
                be.gemvn(&ts[4], win.ffn_in.addr(), n, win.dshup.addr(), up_sh.rows, 1).expect("nemochonk: draft shared up");
                be.relu_sqr(win.dshup.addr(), up_sh.rows, RELU_CLAMP).expect("nemochonk: draft shared act");
                be.gemvn(&ts[5], win.dshup.addr(), up_sh.rows, win.t1.addr(), n, 1).expect("nemochonk: draft shared down");
                rt.combine_rows_norm(&*d, win.dsums.addr(), m_mtp, 1, seq, win.norms[5].addr(), win.t2.addr(), eps).expect("nemochonk: draft combine");
                be.gemvn(&ts[3], win.t2.addr(), nl, win.x.addr(), n, 1).expect("nemochonk: draft latent up");
                be.add(win.x.addr(), win.t1.addr(), n).expect("nemochonk: draft MoE add");
                be.add(win.res.addr(), win.x.addr(), n).expect("nemochonk: draft residual add");
                be.rms_norm(win.res.addr(), n, win.norms[6].addr(), win.t1.addr(), n, n, 1, eps).expect("nemochonk: draft head_norm");
                be.gemv(&ts[6], win.t1.addr(), win.logits.addr()).expect("nemochonk: draft head");
                be.argmax_rows(win.logits.addr(), self.out_w.rows, 1, win.amax.addr()).expect("nemochonk: draft argmax");
                drop(owned);
            }
            let tok: i32 = d.parts[0].be.get(&win.amax, 0, 1).expect("nemochonk: draft argmax readback")[0];
            assert!(!d.parts[0].be.stalled(), "{NO_ANSWER}");
            crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
            // The row's K, V and indexer key from the host-mapped copy into the host cache (`kv_extend_layer`'s layout).
            // SAFETY: the card wrote the row before the readback above and nothing writes until the next row.
            let rs = 2 * hd + id;
            let row = |off: usize, len: usize| -> Vec<f32> { unsafe { std::slice::from_raw_parts((win.dr_kvh_ptr as *const f32).add(off), len) }.to_vec() };
            for s in 0..nrows {
                let b = s * rs;
                let (krow, vrow, irow) = (row(b, hd), row(b + hd, hd), row(b + 2 * hd, id));
                mt.kv.k.extend(krow);
                mt.kv.v.extend(vrow);
                mt.kv.idx.extend(irow);
            }
            break tok as u32;
        };
        mt.m += nrows;
        mt.hs.clear();
        self.route = Some(rt);
        self.mtp = Some(mt);
        token
    }

    /// The verify on the card: the window `[next, d]` through `run_window_step`. `keep` says whether the token after
    /// `next` is `d`, from the greedy one (and the logits in `win.logits`): then both rows stay, otherwise the recurrent
    /// states, the host caches and the draft state go back to those after `next`. Returns `keep`'s answer; the greedy
    /// token after the kept row is in `last_argmax`.
    fn verify_card(&mut self, next: u32, d: u32, keep: impl FnOnce(&Self, u32) -> bool) -> Result<bool> {
        self.catch_up();
        let p = self.toks.len();
        self.window_ready(p + 2, 0)?;
        self.toks.extend_from_slice(&[next, d]);
        let amax = self.run_window_step(&[next, d], p);
        self.drafts.0 += 1;
        if keep(self, amax[0]) {
            self.drafts.1 += 1;
            self.last_argmax = Some(amax[1]);
            self.mtp_after_cap_card();
            return Ok(true);
        }
        // Rejected: keep the window's first row (`next`: its state after that row was snapshotted, its K/V/indexer rows
        // are the first of the two) and drop the draft's row; no second pass of the trunk.
        self.restore_recurrent_mid();
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        let keep = p + 1;
        for kv in &mut self.kv { kv.k.truncate(keep * hd); kv.v.truncate(keep * hd); kv.idx.truncate(keep * id); }
        self.toks.truncate(keep);
        if let Some(mt) = &mut self.mtp {
            mt.kv.k.truncate(p * hd);
            mt.kv.v.truncate(p * hd);
            mt.kv.idx.truncate(p * id);
            mt.hs.clear();
            mt.m = p;
        }
        // The window wrote both rows on the card: the draft's no longer counts there either (`restore`).
        self.cut_card_rows(keep);
        self.cap.truncate(1);
        self.last_argmax = Some(amax[0]);
        self.mtp_after_cap();
        Ok(false)
    }

    /// The draft block's greedy guess at the token after `next` (the token the trunk takes next). Call `mtp_verify` (or
    /// `step`) after it. An error, with nothing changed, when the card has no room for the rows of both.
    pub fn mtp_draft(&mut self, next: u32) -> Result<u32> {
        let end = self.mtp.as_ref().map_or(0, |mt| mt.m + mt.hs.len());
        if self.card_ready() {
            self.window_ready(self.toks.len() + 2, end)?;
            return Ok(self.draft_card(next));
        }
        if end > self.cfg.idx_top_k && !self.dumping() { self.ensure_positions(0, end, 0)?; }
        let (hs, m) = { let mt = self.mtp.as_mut().expect("nemochonk: MTP draft without a block"); (std::mem::take(&mut mt.hs), mt.m) };
        assert!(m + 1 <= self.toks.len() && hs.len() == self.toks.len() - m, "nemochonk: MTP draft state ({} rows, {} hidden, {} tokens)", m, hs.len(), self.toks.len());
        let mut toks = self.toks[m + 1..].to_vec();
        toks.push(next);
        assert_eq!(hs.len(), toks.len(), "nemochonk: MTP draft rows");
        let logits = self.mtp_run(&hs, &toks, true);
        Ok(crate::ops::argmax(&logits) as u32)
    }

    /// The greedy token left on the card by the last verify window (`logits` empty), consumed by a greedy loop.
    pub fn take_argmax(&mut self) -> Option<u32> { self.last_argmax.take() }
    pub fn clear_argmax(&mut self) { self.last_argmax = None; }

    /// The verify for a greedy loop: on the card, the kept row's token stays in `last_argmax` and no logits row comes
    /// back (the host path returns its logits).
    pub fn mtp_verify_top(&mut self, next: u32, d: u32) -> Result<(bool, Vec<f32>)> {
        if self.card_ready() { return Ok((self.verify_card(next, d, |_, top| top == d)?, Vec::new())); }
        self.mtp_verify(next, d)
    }

    /// `next` and the drafted `d` through the trunk at once. Returns whether `d` is the greedy token after `next`, and
    /// the logits after the token kept: `d` when it is (both rows stay in the caches), else `next` (`d` is rolled back
    /// and `next` runs alone).
    pub fn mtp_verify(&mut self, next: u32, d: u32) -> Result<(bool, Vec<f32>)> {
        if self.card_ready() {
            let ok = self.verify_card(next, d, |_, top| top == d)?;
            self.clear_argmax();
            return Ok((ok, self.win_logits_row(ok as usize)));
        }
        self.verify_host(next, d, |l| crate::ops::argmax(l) as u32 == d)
    }

    /// As `mtp_verify` for a sampled reply: `pick` takes the token after `next` from its logits, called once, as
    /// without a draft, so the reply keeps its distribution whatever was drafted. Returns that token and, when it is `d`
    /// (both rows stay in the caches), the logits after it; otherwise only `next` stays and there are no logits.
    pub fn mtp_verify_pick(&mut self, next: u32, d: u32, pick: impl FnOnce(&mut Vec<f32>) -> u32) -> Result<(u32, Vec<f32>)> {
        let mut t = d;
        if self.card_ready() {
            let ok = self.verify_card(next, d, |m, _| { t = pick(&mut m.win_logits_row(0)); t == d })?;
            self.clear_argmax();
            return Ok((t, if ok { self.win_logits_row(1) } else { Vec::new() }));
        }
        let (ok, l) = self.verify_host(next, d, |l| { t = pick(&mut l.to_vec()); t == d })?;
        Ok((t, if ok { l } else { Vec::new() }))
    }

    /// The verify on the host; `keep` says from the logits after `next` whether the token after it is `d`.
    fn verify_host(&mut self, next: u32, d: u32, keep: impl FnOnce(&[f32]) -> bool) -> Result<(bool, Vec<f32>)> {
        let ck = self.checkpoint();
        self.cap.clear();
        self.forward_inner(&[next, d], false)?;
        let hn = std::mem::take(&mut self.cap);
        assert_eq!(hn.len(), 2, "nemochonk: verify hidden rows");
        let l0 = self.head_logits(&hn[0]);
        let l1 = self.head_logits(&hn[1]);
        // Development check (`STRATA_NEMO_MTP_CHECK`): the same two tokens one at a time from the checkpoint, comparing
        // the logits and continuing on that state.
        if std::env::var_os("STRATA_NEMO_MTP_CHECK").is_some() {
            self.restore(&ck);
            let r0 = self.forward(&[next], true)?;
            let ok = keep(&r0);
            let r1 = if ok { self.forward(&[d], true)? } else { vec![] };
            let cmp = |a: &[f32], b: &[f32], what: &str| {
                let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
                let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let top = |v: &[f32]| crate::ops::argmax(v) as u32;
                let mut sorted: Vec<f32> = b.to_vec();
                sorted.sort_unstable_by(|x, y| y.total_cmp(x));
                eprintln!("CHECK mtp {what} at {}: max diff {:.3e} of range {range:.3}, argmax {} vs {} (margin {:.3e})",
                    self.toks.len(), diff, top(a), top(b), sorted[0] - sorted[1]);
            };
            cmp(&l0, &r0, "after anchor");
            if ok { cmp(&l1, &r1, "after draft"); }
            // A rejected draft: `r0`'s state has `next` alone; the two forwards above ran it already.
            self.drafts.0 += 1;
            if !ok { return Ok((false, r0)); }
            self.drafts.1 += 1;
            return Ok((true, r1));
        }
        self.drafts.0 += 1;
        if keep(&l0) {
            self.drafts.1 += 1;
            self.mtp.as_mut().unwrap().hs.extend(hn);
            self.mtp_feed();
            return Ok((true, l1));
        }
        self.restore(&ck);
        Ok((false, self.forward(&[next], true)?))
    }

    /// Run `toks` through the model; logits only for the last one. They go in chunks of the size asked for (`Chunk`; a
    /// tensor dump without a fixed one takes the prompt whole). On the card's path a size that is not fixed is halved for
    /// the rest of the prompt where the card has no room for it (`fit_chunk`).
    /// An error when the card has no room for the rows of a chunk: the model holds the chunks before it (`toks`).
    pub fn prefill(&mut self, toks: &[u32]) -> Result<Vec<f32>> {
        self.flush_route();
        let card = card_prompt() && !self.dumping() && !self.force_host;
        let asked = chunk_asked();
        let (mut limit, min) = if self.dumping() && !matches!(asked, Chunk::Fixed(_)) { (usize::MAX, usize::MAX) } else { asked.sizes(card) };
        let mut done = 0;
        self.prompt_end = (self.toks.len() + toks.len()).max(self.prompt_total);
        if self.toks.len() + toks.len() >= self.prompt_total { self.prompt_total = 0; }
        // Room that other programs gave back since the last prompt goes to the experts again.
        if !self.held && let Some(d) = crate::deepseek::mat::dev::opened() { d.lock().unwrap().tier_grow(false); }
        // A server's next piece of the same prompt keeps the size found for the one before.
        if self.chunk_found.1 == self.prompt_end { limit = limit.min(self.chunk_found.0); }
        while done < toks.len() {
            let mut n = (toks.len() - done).min(limit);
            // A loan taken for smaller chunks (a server's warm-up, an earlier prompt not followed by decode) was planned
            // without room for these chunk's buffers: it ends, and the loan is planned again.
            if self.cdev.as_ref().is_some_and(|c| c.cap < n) && self.lend.lock().unwrap().is_some() {
                self.lend_end();
            }
            if card {
                limit = self.fit_chunk(toks.len() - done, limit, min)?;
                n = (toks.len() - done).min(limit);
                if self.chunk_found != (limit, self.prompt_end) { crate::detail!("nemochonk: prompt chunks of {limit} tokens"); }
            }
            self.chunk_found = (limit, self.prompt_end);
            let last = done + n == toks.len();
            let out = self.forward(&toks[done..done + n], last)?;
            done += n;
            if last { self.hold_experts(); return Ok(out); }
            crate::term::prefilled(n);
        }
        Ok(vec![])
    }

    /// Settle a pending device-route admission before a path that uses the expert cache outside the device route.
    fn flush_route(&mut self) {
        if self.route.is_none() { return; }
        let Some(dv) = crate::deepseek::mat::dev::get() else { return };
        let mut d = dv.lock().unwrap();
        self.route.as_mut().unwrap().flush_pending(&mut d).expect("nemochonk: settle pending expert admission");
    }
    /// Whether decode moves the experts it misses into VRAM: not with `--fixed-experts` or `STRATA_NEMO_NOADMIT`.
    fn admits(&self) -> bool { !self.fixed && std::env::var_os("STRATA_NEMO_NOADMIT").is_none() }

    /// With `--fixed-experts`, settles which experts are in VRAM: fills the room the first prompt left, then keeps the
    /// placement for the life of the model. Runs after the first `prefill`; `serve` also calls it before its first
    /// request, for `STRATA_WARMUP=0`. Does nothing without the flag.
    pub fn hold_experts(&mut self) {
        if !self.fixed || self.held { return; }
        self.flush_route();
        // A prompt on the card may still hold the slots.
        self.lend_end();
        // The device copies of the recurrent layers come first, as in a prompt: the experts get what is left.
        self.open_gdev();
        // Fast mode's K/V rows on the card grow with the context, at the cost of experts: here all of it comes first.
        if card_prompt() && self.gpu_attention() && let Err(e) = self.ensure_positions(self.cfg.n_ctx, if self.mtp.is_some() { self.cfg.n_ctx } else { 0 }, 2) {
            crate::say!("--fixed-experts: a longer context can still take the room of experts: {e:#}");
        }
        // So do the buffers of a short chunk, which later finds them beside the experts that stay (`chunk_ensure`).
        let (nt, p0) = (MIN_CHUNK.min(self.cfg.n_ctx), self.cfg.n_ctx.saturating_sub(MIN_CHUNK));
        if self.homed && card_prompt() && self.chunk_ensure(nt, p0) { self.chunk_stays = self.chunk_buffers(nt, p0).is_some(); }
        let ne = self.cfg.n_expert;
        // Expert by expert across the layers, so that no layer is left without.
        'fill: for e in 0..ne {
            for l in &self.layers {
                let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &l.ffn else { continue };
                if crate::deepseek::mat::budget_left() < (up_exps.data.len() + down_exps.data.len()) / ne { break 'fill; }
                up_exps.expert_opt(e, ne, false);
                down_exps.expert_opt(e, ne, false);
            }
        }
        self.held = true;
        self.held_set = crate::deepseek::mat::dev::get().map_or(vec![], |d| {
            let d = d.lock().unwrap();
            let moe = self.layers.iter().enumerate().filter_map(|(il, l)| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((il, up_exps, down_exps)), _ => None });
            moe.flat_map(|(il, up, down)| (0..ne).map(move |e| (il, up, down, e))).filter(|&(_, up, down, e)| d.resident(up.expert_host(e, ne).data) && d.resident(down.expert_host(e, ne).data))
                .map(|(il, _, _, e)| (il, e)).collect()
        });
    }

    /// Expert `e`'s two matrices with their VRAM slots. A miss takes free room, and has no slot when there is none.
    /// Once `held`, a miss takes nothing, and an expert with one matrix in VRAM counts as a miss.
    fn cached_expert<'m>(&self, up_exps: &Mat<'m>, down_exps: &Mat<'m>, e: usize) -> (Mat<'m>, Mat<'m>) {
        let ne = self.cfg.n_expert;
        if self.held {
            let (up, down) = (up_exps.expert_host(e, ne), down_exps.expert_host(e, ne));
            let resident = crate::deepseek::mat::dev::get().is_some_and(|d| {
                let d = d.lock().unwrap();
                d.resident(up.data) && d.resident(down.data)
            });
            if !resident { return (up, down); }
        }
        (up_exps.expert_opt(e, ne, false), down_exps.expert_opt(e, ne, false))
    }

    /// `STRATA_NEMO_CHECK_DEV=1`: each all-device decode token is also run on the host path from the same state, and
    /// the logits are compared.
    fn forward(&mut self, toks: &[u32], want: bool) -> Result<Vec<f32>> {
        let p0 = self.toks.len();
        if self.mtp_host() && toks.len() == 1 && want && self.card_ready() {
            self.window_ready(p0 + 1, 0)?;
            self.toks.extend_from_slice(toks);
            let amax = self.run_window_step(toks, p0);
            let _ = amax;
            let l = self.win_logits_row(0);
            self.mtp_after_cap();
            return Ok(l);
        }
        if std::env::var_os("STRATA_NEMO_CHECK_DEV").is_some() && toks.len() == 1 && want && !self.dumping() && !self.force_host && !self.mtp_host() {
            self.open_gdev();
            if self.ndev.is_some() && (p0 < self.dev_ctx() || p0 >= self.cfg.idx_top_k && self.card_decode()) {
                self.rec_to_host();
                self.kv_to_host();
                let (rec, kv) = (self.rec.clone(), self.kv.clone());
                self.force_host = true;
                self.chk.clear();
                self.chk_mid.clear();
                let want_l = self.forward_inner(toks, want)?;
                self.force_host = false;
                self.rec = rec;
                self.kv = kv;
                self.toks.truncate(p0);
                self.on_device = false;
                self.kv_dev = false;
                let got = self.forward_inner(toks, want)?;
                let (num, den) = got.iter().zip(&want_l).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0).unwrap();
                eprintln!("CHECK dev token {p0}: logits rel err {:.2e}, argmax {} vs {}", (num / den.max(1e-30)).sqrt(), top(&got), top(&want_l));
                return Ok(got);
            }
        }
        let logits = self.forward_inner(toks, want)?;
        if self.mtp_host() { self.mtp_after_cap(); }
        Ok(logits)
    }

    /// `forward_at`; an error leaves `toks` as they were, like everything else.
    fn forward_inner(&mut self, toks: &[u32], want: bool) -> Result<Vec<f32>> {
        let p0 = self.toks.len();
        let out = self.forward_at(toks, want);
        if out.is_err() { self.toks.truncate(p0); }
        out
    }

    /// The expert cache takes the room that came back since the last token (`Dev::tier_catch_up`).
    fn catch_up(&self) { if let Some(d) = crate::deepseek::mat::dev::opened() { d.lock().unwrap().tier_catch_up(); } }

    fn forward_at(&mut self, toks: &[u32], want: bool) -> Result<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let p0 = self.toks.len();
        self.catch_up();
        self.toks.extend_from_slice(toks);
        let dump = self.dumping();
        // With the draft block on, the single- and few-token passes stay on the host (`mtp_verify` rolls them back
        // there); prompt chunks keep their on-card path when `forward_chunk_dev` can take them.
        let mtp = self.mtp_host();
        let chunk_dev = !mtp || nt >= gpu_moe_min();
        // One token with no dump: the recurrent layers run on the GPU. Anything else reads the host state.
        if nt == 1 && !dump && !self.force_host && !mtp { self.open_gdev(); }
        let gpu_gdp = nt == 1 && !dump && !self.force_host && !mtp && !self.gdev.is_empty();
        // A prompt chunk: the recurrent layers run on the GPU too, their state staying there.
        if nt > 1 && !dump && !self.force_host && chunk_dev && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none() { self.open_gdev(); }
        let gpu_chunk = nt > 1 && !dump && !self.force_host && chunk_dev && !self.gdev.is_empty() && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none();
        // A matrix not in VRAM, or no device state for a layer: the recurrent layers of the chunk run on the CPU.
        if nt >= gpu_moe_min() && !dump && !self.force_host && chunk_dev && self.gdev.is_empty()
            && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none() && std::env::var_os("STRATA_NEMO_NOGDP").is_none() { cpu_fallback(REC); }
        // Past the indexer's `top_k` keys the attention reads the caches the prompt path keeps on the card; rows they
        // lack (a prompt of the host path, decode tokens on the device caches) come up from `kv` (`Dev::idx_attn_card`).
        if gpu_gdp && self.ndev.is_some() && (p0 < self.dev_ctx() || p0 >= self.cfg.idx_top_k && self.card_decode()) {
            self.lend_end();
            self.chunk_found.1 = 0;
            if p0 >= self.dev_ctx() { self.ensure_positions(p0 + 1, 0, 1)?; }
            self.rec_to_device();
            if p0 < self.dev_ctx() { self.kv_to_device(p0); } else if self.kv_dev { self.kv_to_host(); }
            return Ok(self.forward_dev(toks[0], want, p0, t0));
        }
        // Any path other than the device route must see a settled expert cache.
        self.flush_route();
        // A prompt chunk with every dense matrix in VRAM: the streams and activations stay on the card.
        if gpu_chunk && self.ndev.is_some() && nt >= gpu_moe_min() && card_prompt() {
            self.chunk_ready(nt, p0)?;
            if let Some(l) = self.forward_chunk_dev(toks, want, p0, t0) { return Ok(l); }
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::say!("warning: nemochonk: the card has no room for a prompt chunk of {nt} tokens, its layers run one by one through host memory (a smaller --chunk or --ctx leaves room)"));
        }
        self.lend_end();
        self.kv_to_host();
        // The attention reads the rows on the card (`attention_prompt`), a decode token's too.
        if self.gpu_attention() && p0 + nt > self.cfg.idx_top_k { self.ensure_positions(p0 + nt, 0, if nt < gpu_moe_min() { nt } else { 0 })?; }
        if gpu_gdp || gpu_chunk { self.rec_to_device(); } else { self.rec_to_host(); }
        // The embedding goes into all three streams.
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| {
            let mut emb = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut emb);
            emb.repeat(3)
        }).collect();
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            let curs = self.read(&xs, &l.hc_attn.read, &l.attn_norm);
            // The router reads the streams as they are before the mixer, with its own weights.
            let routed = match &l.ffn { Some((_, _, Ffn::Moe { read_route, pre_norm, .. })) => Some(self.read(&xs, read_route, pre_norm)), _ => None };
            if dump { self.tr("attn_norm", il as i32, &curs.concat()); }
            let upd = match &l.mixer {
                Mixer::Gdp { .. } if gpu_gdp && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_gdp => vec![self.gdp_gpu(il, &curs[0])],
                Mixer::Gdp { .. } if gpu_chunk && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_chunk_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_chunk => self.gdp_chunk_gpu(il, &curs),
                Mixer::Gdp { .. } => {
                    let mut rec = std::mem::take(&mut self.rec[il]);
                    let upd = self.gdp(il, &curs, &mut rec);
                    self.rec[il] = rec;
                    upd
                }
                Mixer::Attn { .. } => {
                    let mut kv = std::mem::take(&mut self.kv[il]);
                    let upd = self.attention(il, &curs, p0, &mut kv);
                    self.kv[il] = kv;
                    upd
                }
            };
            if dump { self.tr("dbg_mixer_out", il as i32, &upd.concat()); }
            self.write(&mut xs, &l.hc_attn, &upd);
            if dump { self.tr("dbg_streams_mid", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk_mid.push(xs[0].clone()); }
            t_mix += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if let Some((norm, h, ffn)) = &l.ffn {
                let curs = self.read(&xs, &h.read, norm);
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, routed.as_ref().unwrap()),
                };
                if dump { self.tr("dbg_ffn_out", il as i32, &upd.concat()); }
                self.write(&mut xs, h, &upd);
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if dump { self.tr("l_out", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk.push(xs[0].clone()); }
        }
        let mut logits = vec![];
        if self.mtp_ready() {
            // Every position's hidden row, for the draft block; the head reads the last one.
            let hn = self.read(&xs, &self.head_read, &self.out_norm);
            if dump || want { self.tr("result_norm", -1, &hn[nt - 1]); }
            if want { logits = self.head_logits(&hn[nt - 1]); }
            self.cap = hn;
        } else if want {
            let last = &xs[nt - 1..];
            let mut cur = self.read(last, &self.head_read, &self.out_norm).pop().unwrap();
            self.tr("result_norm", -1, &cur);
            logits = vec![0f32; self.out_w.rows];
            self.out_w.matvec(&cur, &mut logits);
            cur.clear();
        }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            eprintln!("  gdp proj {:.0} tail {:.0} wo {:.0} ms", PROJ_NS.swap(0, Relaxed) as f64 / 1e6, TAIL_NS.swap(0, Relaxed) as f64 / 1e6, WO_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, cpu experts {:.0} ms, join {:.0} ms", R2_NS.swap(0, Relaxed) as f64 / 1e6, M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, JOIN_NS.swap(0, Relaxed) as f64 / 1e6);
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  recurrent cores {:.1} ms, attention {:.1} ms, experts in VRAM {} of {}, admitted {}", CORE_NS.swap(0, Relaxed) as f64 / 1e6, ATT_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        Ok(logits)
    }

    /// The buffers of an on-card chunk of `nt` tokens at `p0`: its scratch and rows, those there where they are large
    /// enough. None when they do not fit on the card or the chunk has more than `MAX_ROWS` tokens.
    fn chunk_buffers(&mut self, nt: usize, p0: usize) -> Option<()> {
        use crate::deepseek::mat::dev;
        use super::dev::ChunkDev;
        if nt > MAX_ROWS { return None; }
        let lock = || dev::get().unwrap().lock().unwrap();
        let cfg = &self.cfg;
        let gdp = crate::deepseek::mat::nemo_gdp_floats(cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let scr = self.chunk_scratch(&lock(), nt, p0 + nt);
        let att = lock().prepare_nemo_chunk(nt, gdp, att_widths(cfg).iter().sum(), scr)?;
        if let Some(c) = self.cdev.as_mut().filter(|c| c.cap >= nt) { c.att = att; } else {
            self.cdev = None;
            let cfg = &self.cfg;
            self.cdev = Some(ChunkDev::new(&lock(), cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used, nt, att)?);
            self.kvh = None;
            let na = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
            let cap = nt.max(2);
            self.kvh = lock().parts[0].be.alloc_host_mapped(4 * na * cap * (2 * cfg.head_dim + cfg.idx_dim)).ok().flatten().map(|(b, p)| (b, p as usize, cap));
        }
        Some(())
    }

    /// A prompt chunk with the streams on the card (`dev::ChunkDev`): every stream read and write runs there, and the
    /// recurrent layers run between them without a readback. The stages not on the card yet read their block input back,
    /// run on the host path and put their output up. None (nothing has run) without the chunk's buffers (`chunk_buffers`).
    fn forward_chunk_dev(&mut self, toks: &[u32], want: bool, p0: usize, t0: std::time::Instant) -> Option<Vec<f32>> {
        use crate::deepseek::mat::dev;
        use super::dev::ChunkDev;
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let lock = || dev::get().unwrap().lock().unwrap();
        // A MoE layer on the host path would skip the copy of the experts two layers on (`lend_issue`).
        let up = |m: &Mat| m.gpu.is_some_and(|g| g != dev::STAGED);
        if self.layers.iter().any(|l| matches!(&l.ffn, Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, .. })) if ![gate_inp, lat_down, up_sh, down_sh].into_iter().all(up))) { return None; }
        self.chunk_buffers(nt, p0)?;
        let routed = self.ways.lock().unwrap().plan.is_some_and(|(p, n, _, w)| (p, n) == (p0, nt) && w.routed);
        let t_way = std::time::Instant::now();
        self.way_begin(nt, p0);
        self.lend_issue(routed);
        self.kv_to_host();
        self.rec_to_device();
        DEV_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (nd, c) = (self.ndev.take().unwrap(), self.cdev.take().unwrap());
        let cfg = self.cfg.clone();
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        {
            let mut xs = vec![0f32; 3 * n * nt];
            let mut emb = vec![0f32; n];
            for (t, &tok) in toks.iter().enumerate() {
                self.tok_embd.row_into(tok as usize, &mut emb);
                for s in 0..3 { xs[(3 * t + s) * n..(3 * t + s + 1) * n].copy_from_slice(&emb); }
            }
            lock().parts[0].be.put(&xs, &c.xs, 0).expect("nemochonk: chunk embedding");
        }
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        // The attention layers whose cache rows wait in `kvh` (layer, slot).
        let mut pend: Vec<(usize, usize)> = vec![];
        for il in 0..cfg.n_layer {
            let t1 = std::time::Instant::now();
            // The router reads the streams before the mixer: its choice is queued first and comes back while the
            // mixer runs (`route_chunk_dev`).
            let mark = {
                let d = lock();
                nd.chunk_route_in(&d, &c, il, nt, cfg.eps).expect("nemochonk: chunk router input");
                let mark = self.route_chunk_dev(il, &d, &nd, &c, nt);
                nd.chunk_mixer_in(&d, &c, il, nt, cfg.eps).expect("nemochonk: chunk block input");
                mark
            };
            let on_card = match &self.layers[il].mixer {
                Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } => {
                    let d = lock();
                    d.nemo_gdp_chunk_dev(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, c.cur.addr(), c.upd.addr(), n, nt, h, dk, dv, r, cfg.eps, cfg.decay_min, None).is_some()
                }
                Mixer::Attn { .. } => {
                    let mut kv = std::mem::take(&mut self.kv[il]);
                    let done = self.attention_chunk_dev(il, &nd, &c, p0, nt, &mut kv, &mut pend);
                    self.kv[il] = kv;
                    done
                }
            };
            if !on_card {
                dev_fallback(if matches!(self.layers[il].mixer, Mixer::Gdp { .. }) { 0 } else { 1 });
                let curs = ChunkDev::down(&lock(), &c.cur, n, nt).expect("nemochonk: chunk block input readback");
                let upd = match &self.layers[il].mixer {
                    Mixer::Gdp { .. } => self.gdp_chunk_gpu(il, &curs),
                    Mixer::Attn { .. } => {
                        let mut kv = std::mem::take(&mut self.kv[il]);
                        let upd = self.attention(il, &curs, p0, &mut kv);
                        self.kv[il] = kv;
                        upd
                    }
                };
                ChunkDev::up(&lock(), &c.upd, &upd).expect("nemochonk: chunk mixer output");
            }
            nd.chunk_mixer_out(&lock(), &c, il, nt).expect("nemochonk: chunk stream write");
            t_mix += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if let Some((_, _, ffn)) = &self.layers[il].ffn {
                nd.chunk_ffn_in(&lock(), &c, il, nt, cfg.eps).expect("nemochonk: chunk FFN input");
                let on_card = match ffn {
                    Ffn::Moe { .. } => self.moe_chunk_dev(il, &nd, &c, nt, mark, routed),
                    Ffn::Dense { up, down } => lock().nemo_dense_chunk_dev(up, down, c.cur.addr(), c.upd.addr(), nt, RELU_CLAMP).is_some(),
                };
                if on_card {
                    nd.chunk_ffn_out(&lock(), &c, il, nt).expect("nemochonk: chunk FFN stream write");
                    t_ffn += t1.elapsed().as_secs_f64();
                    continue;
                }
                dev_fallback(if matches!(ffn, Ffn::Moe { .. }) { 2 } else { 3 });
                let (curs, routed) = {
                    let d = lock();
                    let curs = ChunkDev::down(&d, &c.cur, n, nt).expect("nemochonk: chunk FFN input readback");
                    let routed = matches!(ffn, Ffn::Moe { .. }).then(|| ChunkDev::down(&d, &c.routed, n, nt).expect("nemochonk: chunk router input readback"));
                    (curs, routed)
                };
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, routed.as_ref().unwrap()),
                };
                let d = lock();
                ChunkDev::up(&d, &c.upd, &upd).expect("nemochonk: chunk FFN output");
                nd.chunk_ffn_out(&d, &c, il, nt).expect("nemochonk: chunk FFN stream write");
            }
            t_ffn += t1.elapsed().as_secs_f64();
        }
        self.on_device = true;
        let logits = if want { nd.head_at(&lock(), &self.out_w, c.row(n, nt - 1), cfg.eps).expect("nemochonk: head") } else {
            // The chunk's work must finish before the next one reuses the rows: a wait without a readback is a 1-float read.
            let d = lock();
            d.parts[0].be.get::<f32>(&c.xs, 0, 1).expect("nemochonk: chunk wait");
            vec![]
        };
        if self.mtp_ready() {
            let fed = {
                let mut d = lock();
                self.mtp_prompt_feed_card(&mut d, &c, nt, p0, nd.head_read.addr(), nd.out_norm.addr())
            };
            if !fed {
                self.cap = nd.chunk_hidden(&lock(), &c, nt, cfg.eps).expect("nemochonk: chunk hidden rows");
            }
        }
        if let Some(all) = &mut self.all { all.extend(nd.chunk_hidden(&lock(), &c, nt, cfg.eps).expect("nemochonk: chunk hidden rows")); }
        self.ndev = Some(nd);
        self.cdev = Some(c);
        self.chunk_stays = routed && self.lend.lock().unwrap().is_none();
        if !pend.is_empty() { self.kv_from_host_mapped(&pend, nt); }
        self.way_end(p0, routed, t_way.elapsed().as_secs_f64());
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips [chunk on the card]", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            let (t, r2) = (&crate::deepseek::mat::RELU2_T, R2_NS.swap(0, Relaxed));
            eprintln!("  relu2_stream {:.0} ms (host setup {:.0}, queue {:.0}); staged {:.2} GB on the transfer queue",
                r2 as f64 / 1e6, t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, crate::backend::SIDE_BYTES.swap(0, Relaxed) as f64 / 1e9);
        }
        Some(logits)
    }

    /// For tests: every chunk copies its experts after the routing (true) or ahead of it (false); None: as `Ways` chooses.
    #[doc(hidden)]
    pub fn force_way(&self, routed: Option<bool>) { self.ways.lock().unwrap().forced = routed; }
    /// For tests: how the last on-card chunk ran.
    #[doc(hidden)]
    pub fn chunk_ran(&self) -> ChunkRan { self.ways.lock().unwrap().last }
    /// For tests: `prefill` that also returns the logits after every token of its on-card chunks.
    #[doc(hidden)]
    pub fn prefill_all(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.all = Some(vec![]);
        let last = self.prefill(toks);
        let hidden = self.all.take().unwrap_or_default();
        last.map(|_| hidden.iter().map(|h| self.head_logits(h)).collect())
    }

    /// The counts of the chunk that starts, for `way_end`.
    fn way_begin(&self, nt: usize, p0: usize) {
        if !self.homed { return; }
        let mut g = self.ways.lock().unwrap();
        let lent = g.plan.is_some_and(|(p, n, lent, _)| (p, n) == (p0, nt) && lent);
        let off = self.lend.lock().unwrap().as_ref().map(|l| if lent { l.copies.iter().map(|c| c.len() / 2).sum() } else { l.had.iter().flatten().filter(|h| !**h).count() });
        g.ran = super::ways::Ran { nt, lent, off: off.unwrap_or_else(|| self.off_card().0), ..Default::default() };
    }

    /// The chunk at `p0` ended after `secs`: what it measured goes into the next choice (`Ways`).
    fn way_end(&self, p0: usize, routed: bool, secs: f64) {
        if !self.homed { return; }
        let lent = self.lend.lock().unwrap().is_some();
        let mut g = self.ways.lock().unwrap();
        g.ran.secs = secs;
        let ahead = lent && !routed;
        if !ahead { g.ran.picked = g.ran.copied; }
        g.last = ChunkRan { routed, lent, off: g.ran.off, missed: g.ran.missed, on_cpu: if ahead { 0 } else { g.ran.on_cpu } };
        let (r, plan) = (g.ran, g.plan.take().map(|p| p.3).unwrap_or_default());
        if ahead { g.ways.ran_ahead(&r) } else { g.ways.ran_after(&r) }
        // By the experts it really used: what the other way would have taken. The way ahead also pays for its loan.
        let (after, before) = g.ways.hindsight(&r);
        let (own, other) = if ahead { (secs + if r.lent { 0.0 } else { g.ways.loan_secs() }, after) } else { (secs, before) };
        let ms = |s: f64| if s > 0.0 { format!("{:.0}", s * 1e3) } else { "?".into() };
        crate::detail!("nemochonk: {} prompt tokens at {p0} in {} ms, experts copied {} the routing{}: expected {} ms after it, {} ahead of it; {} of {} experts off the card used, {} of them on the CPU, {:.1} GB copied; by these counts the other way takes {} ms, the choice was {}",
            r.nt, ms(own), if ahead { "ahead of" } else { "after" }, if lent && routed { " into the loan" } else { "" }, ms(plan.after), ms(plan.ahead), r.missed, r.off, if ahead { 0 } else { r.on_cpu }, r.copied as f64 / 1e9,
            ms(other), if other == 0.0 { "not made yet" } else if own <= other { "right" } else { "wrong" });
    }

    /// The rounded cache rows of the chunk's attention layers `pend` (layer, slot in `kvh`) into `kv`, after the card
    /// is through with them.
    fn kv_from_host_mapped(&mut self, pend: &[(usize, usize)], nt: usize) {
        {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            let be = &d.parts[0].be;
            // Nothing pending: the caller's last readback waited already.
            match be.kick_signal() {
                Ok(Some(m)) => be.signal_waiter().expect("nemochonk: host signal")(m).expect("nemochonk: chunk cache rows"),
                _ => be.sync().expect("nemochonk: chunk cache rows"),
            }
        }
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        let (_, hp, cap) = *self.kvh.as_ref().unwrap();
        let per = cap * (2 * hd + id);
        let mut work: Vec<(&mut Kv, usize)> = self.kv.iter_mut().enumerate().filter_map(|(il, kv)| pend.iter().find(|p| p.0 == il).map(|p| (kv, p.1))).collect();
        work.par_iter_mut().for_each(|(kv, slot)| {
            // SAFETY: `kvh` holds `per` floats a slot, which the card wrote before the mark waited for, and nothing
            // writes until the next chunk.
            let at = |o: usize, n: usize| unsafe { std::slice::from_raw_parts((hp as *const f32).add(*slot * per + o), n) };
            kv.k.extend_from_slice(at(0, nt * hd));
            kv.v.extend_from_slice(at(cap * hd, nt * hd));
            kv.idx.extend_from_slice(at(2 * cap * hd, nt * id));
        });
    }

    /// Attention layer `il` of an on-card chunk: its block input in `c.cur`, its output into `c.upd`. The projections run
    /// on the card. Past `idx_top_k` keys with host-mapped memory (`kvh`) the cache rows go into the card's caches there and
    /// the layer queues without a readback (`idx_attn_card`; the host's copy in `pend`, read at the end of the chunk).
    /// Without it the cache rows and the indexer's inputs come back in one readback (the cache rows keep the host path's
    /// order and rounding: `kv_extend`), while the queries and the attention's output stay (`idx_attn_rows_dev`). Within
    /// `idx_top_k` keys, or when the card refuses, the queries come back as well, `attention_core` runs the attention and
    /// its output goes up once. False (nothing queued) when a matrix is not in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn attention_chunk_dev(&self, il: usize, nd: &super::dev::NemoDev, c: &super::dev::ChunkDev, p0: usize, nt: usize, kv: &mut Kv, pend: &mut Vec<(usize, usize)>) -> bool {
        use crate::deepseek::mat::dev::{self, STAGED};
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (n, nh, hd) = (cfg.n_embd, cfg.n_head, cfg.head_dim);
        let sel_on = p0 + nt > cfg.idx_top_k;
        // Small nt (the MTP verify window) keeps its queries on the card too, at any context: `idx_attn` keeps every key
        // while a query sees no more than `top_k`.
        let q_on_card = !self.dumping() && ((sel_on && self.gpu_attention()) || nt <= 4);
        let lock = || dev::get().unwrap().lock().unwrap();
        let Some(dkv) = nd.layers[il].kv.as_ref() else { return false };
        let widths = att_widths(cfg);
        let mut at = [0usize; 8];
        for i in 0..7 { at[i + 1] = at[i] + widths[i] * nt; }
        let addr = |i: usize| c.att.addr() + 4 * at[i] as u64;
        // The blocks read back: from k on (q too when the host runs the attention), up to the indexer's when it runs.
        let from = if q_on_card { at[1] } else { 0 };
        let all = [*q, *k, *v, *idx_k, *idx_q, *idx_w, *o];
        // With the key selection on the card and host-mapped memory for the rows, the cache rows go into the card's
        // caches there and come back to `kv` once the chunk is through (`kv_from_host_mapped`), as Basalt keeps its
        // attention cache on the card: nothing in the layer waits on the host.
        let slot = self.layers[..il].iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
        let card = q_on_card && self.kvh.as_ref().is_some_and(|h| h.2 >= nt);
        let queued = {
            let d = lock();
            if all.iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return false; }
            let p = &d.parts[0];
            let Some((owned, ts)) = d.tensors(p, &[&all[..]]) else { return false };
            let dense = |w: &crate::backend::GpuTensor, xs: u64, xw: usize, y: u64, yw: usize| -> anyhow::Result<()> {
                if nt <= 4 { p.be.gemvn(w, xs, xw, y, yw, nt) } else { p.be.gemm_dense(w, nt, xs, xw, y, yw, 0) }
            };
            let r = (|| -> anyhow::Result<()> {
                if nt <= 4 {
                    // The projections read `c.cur` into disjoint buffers; the indexer's q_norm and weight projection are
                    // independent of them: one batch, no barriers.
                    p.be.batch(&mut || -> anyhow::Result<()> {
                        for i in 0..4 { dense(&ts[i], c.cur.addr(), n, addr(i), widths[i])?; }
                        if sel_on {
                            p.be.vit_norm(c.cur.addr(), c.upd.addr(), dkv.qw.addr(), dkv.qb.addr(), nt, n, cfg.norm_eps)?;
                            dense(&ts[5], c.cur.addr(), n, addr(5), widths[5])?;
                        }
                        Ok(())
                    })?;
                    if sel_on { dense(&ts[4], c.upd.addr(), n, addr(4), widths[4])?; }
                } else {
                    p.be.adapters_after(&mut || {
                        for i in 0..4 { dense(&ts[i], c.cur.addr(), n, addr(i), widths[i])?; }
                        Ok(())
                    })?;
                    if sel_on {
                        p.be.vit_norm(c.cur.addr(), c.upd.addr(), dkv.qw.addr(), dkv.qb.addr(), nt, n, cfg.norm_eps)?;
                        dense(&ts[4], c.upd.addr(), n, addr(4), widths[4])?;
                        dense(&ts[5], c.cur.addr(), n, addr(5), widths[5])?;
                    }
                }
                Ok(())
            })();
            drop(owned);
            r.is_ok()
        };
        if !queued { return false; }
        let (ih, id) = (cfg.idx_heads, cfg.idx_dim);
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        if card {
            let (hb, _, cap) = self.kvh.as_ref().unwrap();
            let base = hb.addr() + (4 * slot * cap * (2 * hd + id)) as u64;
            let src = crate::deepseek::mat::dev::KvSrc { k_at: addr(1), v_at: addr(2), ik_at: addr(3), iq_at: addr(4), w_at: addr(5), nw: dkv.nw.addr(), nb: dkv.nb.addr(),
                eps: cfg.norm_eps, wscale, k: &kv.k, v: &kv.v, ik: &kv.idx, host: Some([base, base + (4 * cap * hd) as u64, base + (8 * cap * hd) as u64]) };
            let t_core = std::time::Instant::now();
            if crate::deepseek::mat::idx_attn_card(self.card_key(il, 1), self.card_key(il, 0), p0, nt, &src, addr(0), addr(6), nh, hd, ih, id, cfg.idx_top_k).is_some() {
                pend.push((il, slot));
                DEV_ATT_KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return self.chunk_attn_out(il, c, addr(6), nt);
            }
            // Refused: the host path below reads the projections back, which the card left as they were.
        }
        let host = {
            let d = lock();
            crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            d.parts[0].be.get::<f32>(&c.att, from, if sel_on { at[6] } else { at[4] } - from).expect("nemochonk: chunk projections readback")
        };
        let blk = |i: usize| &host[at[i] - from..at[i + 1] - from];
        self.kv_extend(il, kv, blk(1), blk(2), blk(3), nt);
        let (iq, iw) = if sel_on { (blk(4), blk(5)) } else { (&[][..], &[][..]) };
        let mut kept = false;
        if q_on_card && !card {
            let t_core = std::time::Instant::now();
            let w: Vec<f32> = iw.iter().map(|x| x * wscale).collect();
            kept = crate::deepseek::mat::idx_attn_rows_dev(self.card_key(il, 1), self.card_key(il, 0), p0, &kv.idx[..(p0 + nt) * id],
                &kv.k, &kv.v, addr(0), addr(6), iq, &w, nh, hd, ih, id, cfg.idx_top_k).is_some();
            if kept {
                DEV_ATT_KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            } else { dev_fallback(4); }
        }
        if !kept {
            let qb = if q_on_card {
                let d = lock();
                crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                d.parts[0].be.get::<f32>(&c.att, 0, at[1]).expect("nemochonk: chunk queries readback")
            } else { blk(0).to_vec() };
            // The card refused the key selection just now: the host picks (`attention_core` without it).
            let att = self.attention_core(il, &qb, iq, iw, p0, kv, nt, !q_on_card);
            lock().parts[0].be.put(&att, &c.att, at[6]).expect("nemochonk: chunk attention output");
        }
        self.chunk_attn_out(il, c, addr(6), nt)
    }

    /// The output projection of attention layer `il` of an on-card chunk: the attention at `att` into `c.upd`.
    fn chunk_attn_out(&self, il: usize, c: &super::dev::ChunkDev, att: u64, nt: usize) -> bool {
        let Mixer::Attn { o, .. } = &self.layers[il].mixer else { unreachable!() };
        let (n, nh, hd) = (self.cfg.n_embd, self.cfg.n_head, self.cfg.head_dim);
        {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            let p = &d.parts[0];
            let (owned, ts) = d.tensors(p, &[&[*o][..]]).expect("nemochonk: output projection");
            if nt <= 4 { p.be.gemvn(&ts[0], att, nh * hd, c.upd.addr(), n, nt).expect("nemochonk: chunk output projection"); }
            else { p.be.gemm_dense(&ts[0], nt, att, nh * hd, c.upd.addr(), n, 0).expect("nemochonk: chunk output projection"); }
            drop(owned);
        }
        true
    }

    /// MoE layer `il` of an on-card chunk: its block input in `c.cur` and router input in `c.routed`, its output into
    /// `c.upd`. The expert choice comes from the card when `mark` names it (`route_chunk_dev`), else the router logits
    /// come back for the choice on the host; the experts read the latent on the card
    /// and leave their sums there. False (nothing queued) when the layer's input matrices are not in VRAM; experts the
    /// GPU refuses run on the host path from the latent read back.
    fn moe_chunk_dev(&self, il: usize, nd: &super::dev::NemoDev, c: &super::dev::ChunkDev, nt: usize, mark: Option<crate::backend::HostSignal>, routed: bool) -> bool {
        use crate::deepseek::mat::dev::{self, STAGED};
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_exps, down_exps, up_sh, down_sh, .. })) = &self.layers[il].ffn else { unreachable!() };
        let cfg = &self.cfg;
        let (n, ne, nl, k) = (cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used);
        let lock = || dev::get().unwrap().lock().unwrap();
        let t_m = std::time::Instant::now();
        let (sels, by_e) = if let (Some(m), Some((_, hp))) = (mark, &c.host) {
            // The choice the card made before the mixer: the mixer is submitted, then only the router's part is waited for.
            let d = lock();
            let be = &d.parts[0].be;
            be.kick().expect("nemochonk: chunk submit");
            be.signal_waiter().expect("nemochonk: host signal")(m).expect("nemochonk: chunk router choice");
            if d.nemo_moe_chunk_in_dev(gate_inp, lat_down, up_sh, down_sh, c.routed.addr(), c.cur.addr(), nt, RELU_CLAMP, None, c.lat.addr(), c.shared.addr()).is_none() { return false; }
            be.kick().expect("nemochonk: chunk submit");
            // SAFETY: `host` holds `2 k cap` words that the card wrote before the mark and nothing writes until the
            // next layer's router, which is queued after this layer's work.
            let (ids, wts) = unsafe { (std::slice::from_raw_parts(*hp as *const i32, nt * k), std::slice::from_raw_parts((*hp as *const f32).add(k * c.cap), nt * k)) };
            let sels: Vec<Vec<(usize, f32)>> = ids.chunks_exact(k).zip(wts.chunks_exact(k)).map(|(i, w)| i.iter().map(|&e| e as usize).zip(w.iter().copied()).collect()).collect();
            drop(d);
            let by_e = Self::by_expert(&sels);
            (sels, by_e)
        } else {
            let logits = {
                let d = lock();
                if d.nemo_moe_chunk_in_dev(gate_inp, lat_down, up_sh, down_sh, c.routed.addr(), c.cur.addr(), nt, RELU_CLAMP, Some(c.logits.addr()), c.lat.addr(), c.shared.addr()).is_none() { return false; }
                crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                d.parts[0].be.get::<f32>(&c.logits, 0, nt * ne).expect("nemochonk: chunk router logits")
            };
            self.select(il, &logits)
        };
        M_PROJ_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // With the expert cache lent to the prompt (`Lend`), every expert has its weights on the card when its layer
        // runs: in its VRAM slot or in the staging its layer's copy filled. Otherwise the staged ones stream through
        // the three slots and the rarely used ones run on the CPU (`STRATA_NEMO_CPUMIN`).
        let lent = {
            let mut lg = self.lend.lock().unwrap();
            match lg.as_mut().and_then(|l| l.moe[il].map(|m| (l, m))) {
                Some((l, m)) => {
                    let ups: Vec<Mat> = by_e.keys().map(|&e| up_exps.expert_host(e, ne)).collect();
                    let downs: Vec<Mat> = by_e.keys().map(|&e| down_exps.expert_host(e, ne)).collect();
                    let at: Vec<(u64, u64)> = by_e.keys().map(|&e| l.at[m][e]).collect();
                    let pairs: Vec<Vec<(usize, usize, f32)>> = by_e.values().map(|uses| uses.iter().map(|&(t, kk)| (t, kk, sels[t][kk].1)).collect()).collect();
                    for (&e, u) in &by_e { l.uses[m][e] += u.len() as u32; }
                    DEV_LENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let d = lock();
                    let be = &d.parts[0].be;
                    let t_r2 = std::time::Instant::now();
                    {
                        // Also what the way after the routing would have copied: without the loan this chunk took, the experts it
                        // pushed out would still be on the card.
                        let w = &mut *self.ways.lock().unwrap();
                        let bytes = (up_exps.data.len() + down_exps.data.len()) / ne;
                        let used = l.copies[m].iter().filter(|x| by_e.contains_key(&x.3)).count() / 2;
                        w.ran.copied += if routed { used } else { l.copies[m].len() / 2 } * bytes;
                        let (missed, cpu) = if w.ran.lent { (used, 0) } else {
                            let mut n: Vec<usize> = by_e.iter().filter(|(e, _)| !l.had[m][**e]).map(|(_, u)| u.len()).collect();
                            n.sort_unstable();
                            (n.len(), w.ways.on_cpu(&n, bytes, if self.fixed { 0 } else { cpu_most() }))
                        };
                        w.ran.missed += missed;
                        w.ran.on_cpu += cpu;
                        w.ran.picked += (missed - cpu) * bytes;
                    }
                    // The mixer runs on the card meanwhile.
                    if routed { Self::issue(&**be, l, m, |e| by_e.contains_key(&e)).expect("nemochonk: chunk staging"); }
                    be.main_mark().expect("nemochonk: chunk submit");
                    be.main_waits(l.copied[m]).expect("nemochonk: chunk staging wait");
                    let ran = d.relu2_stream_at(&ups, &downs, &at, &pairs, c.lat.addr(), nt, k, RELU_CLAMP, &c.sums).is_some();
                    l.done[m & 1] = be.main_mark().expect("nemochonk: chunk submit");
                    if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                        // Each expert's weights where the kernels read them (a kept slot or the staging), against the file:
                        // the first and last 4 KB of each matrix, before the next copy into this half can overwrite them.
                        let mut bad = 0;
                        for ((u, dn), &(ua, da)) in ups.iter().zip(&downs).zip(&at) {
                            for (m8, a) in [(u.data, ua), (dn.data, da)] {
                                let n = m8.len().min(4096);
                                for off in [0, m8.len() - n] {
                                    let mut got = vec![0u8; n];
                                    be.dtoh(&crate::backend::Buf::new(a, m8.len(), ()), off, &mut got).expect("nemochonk: check read");
                                    if got[..] != m8[off..off + n] { bad += 1; }
                                }
                            }
                        }
                        eprintln!("CHECK lent experts layer {il}: {} experts, {bad} of {} pieces differ from the file", ups.len(), 4 * ups.len());
                    }
                    if !routed && m + 2 < l.copies.len() { Self::issue(&**be, l, m + 2, |_| true).expect("nemochonk: chunk staging"); }
                    R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    Some(ran)
                }
                None => None,
            }
        };
        let ran = if let Some(ran) = lent { ran } else {
            let exs: Vec<(Mat, Mat, Vec<(usize, usize, f32)>)> = by_e.iter().map(|(&e, uses)| {
                let (up, down) = self.cached_expert(up_exps, down_exps, e);
                let both = up.gpu.is_some_and(|g| g != STAGED) && down.gpu.is_some_and(|g| g != STAGED);
                let (up, down) = if both { (up, down) } else { (up_exps.expert_host(e, ne).staged(), down_exps.expert_host(e, ne).staged()) };
                (up, down, uses.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect())
            }).collect();
            HITS[0].fetch_add(exs.iter().filter(|x| x.0.gpu != Some(STAGED)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // Staged experts with at most `STRATA_NEMO_CPUMIN` uses run on the CPU from the latent read back, beside the
            // GPU call, as in `moe_experts_chunk`; their weighted sums go up into `c.lat` and are added to `c.sums`.
            let cpumin = cpu_most();
            // From the arena the card copies an expert faster than the CPU gets many tokens through it: of the staged ones,
            // fewest tokens first, the CPU takes what it is through with when the others are copied (`Ways::on_cpu`). None with
            // `--fixed-experts`: the split depends on measured times, and the two round differently.
            let most = if !self.homed { None } else {
                let mut uses: Vec<(usize, usize)> = by_e.iter().zip(&exs).filter(|(_, x)| x.0.gpu == Some(STAGED)).map(|((&e, u), _)| (u.len(), e)).collect();
                uses.sort_unstable();
                let bytes = (up_exps.data.len() + down_exps.data.len()) / ne;
                let n: Vec<usize> = uses.iter().map(|x| x.0).collect();
                let mut w = self.ways.lock().unwrap();
                let cpu = w.ways.on_cpu(&n, bytes, if self.fixed { 0 } else { cpumin });
                w.ran.missed += uses.len();
                w.ran.on_cpu += cpu;
                w.ran.copied += (uses.len() - cpu) * bytes;
                w.ran.host_bytes += (n[..cpu].iter().sum::<usize>() * bytes) as f64;
                Some(if cpu == 0 { (0, 0) } else { uses[cpu - 1] })
            };
            let few = |e: usize, n: usize| most.map_or(cpumin > 0 && n <= cpumin, |m| (n, e) <= m);
            let (cpu_exs, exs): (Vec<_>, Vec<_>) = by_e.keys().zip(exs).partition(|(e, x)| x.0.gpu == Some(STAGED) && few(**e, x.2.len()));
            DEV_STAGED[0].fetch_add(exs.iter().filter(|x| x.1.0.gpu == Some(STAGED)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            DEV_STAGED[1].fetch_add(cpu_exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let ups: Vec<Mat> = exs.iter().map(|x| x.1.0).collect();
            let downs: Vec<Mat> = exs.iter().map(|x| x.1.1).collect();
            let pairs: Vec<Vec<(usize, usize, f32)>> = exs.into_iter().map(|x| x.1.2).collect();
            let lat_host = (!cpu_exs.is_empty()).then(|| lock().parts[0].be.get::<f32>(&c.lat, 0, nt * nl).expect("nemochonk: chunk latent"));
            let cpu_sums = || -> Vec<f32> {
                let Some(lat) = &lat_host else { return vec![] };
                let t = std::time::Instant::now();
                let outs: Vec<Vec<f32>> = cpu_exs.par_iter().map(|&(&e, ref x)| {
                    let xs: Vec<&[f32]> = x.2.iter().map(|&(t, ..)| &lat[t * nl..(t + 1) * nl]).collect();
                    let (up, down) = (up_exps.expert_host(e, ne), down_exps.expert_host(e, ne));
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                let mut sums = vec![0f32; nt * nl];
                for ((_, x), dy) in cpu_exs.iter().zip(&outs) {
                    for (&(t, _, w), d) in x.2.iter().zip(dy.chunks_exact(nl)) { for (a, b) in sums[t * nl..(t + 1) * nl].iter_mut().zip(d) { *a += w * b; } }
                }
                CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                self.ways.lock().unwrap().ran.host_secs += t.elapsed().as_secs_f64();
                sums
            };
            let t_r2 = std::time::Instant::now();
            let (ran, cpu) = std::thread::scope(|sc| {
                let h = sc.spawn(cpu_sums);
                let ran = if ups.is_empty() {
                    lock().parts[0].be.memset(&crate::backend::Buf::new(c.sums.addr(), 4 * nt * nl, c.sums.clone())).is_ok()
                } else {
                    lock().relu2_stream_dev(&ups, &downs, &pairs, c.lat.addr(), nt, cfg.n_used, RELU_CLAMP, &c.sums).is_some()
                };
                (ran, h.join().expect("nemochonk: CPU experts"))
            });
            R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if ran && !cpu.is_empty() {
                let d = lock();
                let p = &d.parts[0];
                p.be.put(&cpu, &c.lat, 0).expect("nemochonk: chunk CPU expert sums");
                const STEP: usize = 65535 * 256;
                for at in (0..nt * nl).step_by(STEP) {
                    p.be.add(c.sums.addr() + 4 * at as u64, c.lat.addr() + 4 * at as u64, (nt * nl - at).min(STEP)).expect("nemochonk: chunk CPU expert sums");
                }
            }
            ran
        };
        // The sums normed, projected up, and the shared expert's rows added, on the card.
        let finish = |d: &dev::Dev| -> Option<()> {
            let p = &d.parts[0];
            let rnorm = nd.layers[il].ffn.as_ref()?.rnorm.as_ref()?;
            if d.part_of(lat_up) != Some(0) || lat_up.gpu == Some(STAGED) { return None; }
            let (owned, ts) = d.tensors(p, &[&[*lat_up][..]])?;
            p.be.rms_norm(c.sums.addr(), nl, rnorm.addr(), c.lat.addr(), nl, nl, nt, cfg.eps).ok()?;
            p.be.gemm_dense(&ts[0], nt, c.lat.addr(), nl, c.upd.addr(), n, 0).ok()?;
            drop(owned);
            const STEP: usize = 65535 * 256;
            for at in (0..nt * n).step_by(STEP) { p.be.add(c.upd.addr() + 4 * at as u64, c.shared.addr() + 4 * at as u64, (nt * n - at).min(STEP)).ok()?; }
            Some(())
        };
        if ran && finish(&lock()).is_some() { return true; }
        // The host path from the latent and the shared rows on the card.
        dev_fallback(2);
        let (lat, shared) = {
            let d = lock();
            let b = &d.parts[0].be;
            (b.get::<f32>(&c.lat, 0, nt * nl).expect("nemochonk: chunk latent"), b.get::<f32>(&c.shared, 0, nt * n).expect("nemochonk: chunk shared rows"))
        };
        let (sums, shared) = if ran {
            (super::dev::ChunkDev::down(&lock(), &c.sums, nl, nt).expect("nemochonk: chunk sums"), shared)
        } else {
            self.moe_experts_chunk(&by_e, &sels, &lat, &[], up_exps, down_exps, down_sh, Some(shared))
        };
        let upd = self.moe_finish(il, sums, shared, nt);
        super::dev::ChunkDev::up(&lock(), &c.upd, &upd).expect("nemochonk: chunk MoE output");
        true
    }

    /// Whether decode layer `il` can run the early MoE path (`STRATA_NEMO_EARLYMOE`): its FFN matrices are in VRAM on
    /// the first GPU and its device FFN buffers exist.
    fn moe_early_ok(&self, nd: &super::dev::NemoDev, il: usize) -> bool {
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })) = &self.layers[il].ffn else { return false };
        let Some(d) = crate::deepseek::mat::dev::get() else { return false };
        let d = d.lock().unwrap();
        let card = |m: &Mat| d.part_of(m) == Some(0) && m.gpu != Some(crate::deepseek::mat::dev::STAGED);
        nd.has_ffn(il) && [gate_inp, lat_down, lat_up, up_sh, down_sh].iter().all(|m| card(m))
    }

    /// One token with the streams on the GPU (`dev.rs`): the mixers queue without a readback; each layer's FFN runs on the host
    /// from one readback of its block input and router input.
    fn forward_dev(&mut self, tok: u32, want: bool, p0: usize, t0: std::time::Instant) -> Vec<f32> {
        use crate::deepseek::mat::dev;
        let cfg = &self.cfg;
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let mut emb = vec![0f32; cfg.n_embd];
        self.tok_embd.row_into(tok as usize, &mut emb);
        let nd = self.ndev.as_ref().unwrap();
        let lock = || dev::get().unwrap().lock().unwrap();
        nd.embed(&lock(), &emb).expect("nemochonk: embed");
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        // `STRATA_NEMO_NOMOEIN_DEV=1`: the MoE input comes back and goes up again (`ffn_in`, `nemo_moe_in`).
        // `STRATA_NEMO_NODENSE_DEV=1`: the dense FFN runs from a readback (`dense`).
        let moe_dev = std::env::var_os("STRATA_NEMO_NOMOEIN_DEV").is_none() && std::env::var_os("STRATA_NEMO_NOFUSE").is_none() && 1 < gpu_moe_min();
        let dense_dev = std::env::var_os("STRATA_NEMO_NODENSE_DEV").is_none();
        // `STRATA_NEMO_EARLYMOE=1`: a MoE layer routes and projects the latent from the pre-mixer streams, reads them back
        // before the mixer is queued, so the CPU experts run while the card runs the mixer, its GPU experts beside them.
        let early_sw = std::env::var_os("STRATA_NEMO_EARLYMOE").is_some() && std::env::var_os("STRATA_NEMO_NOTAIL_DEV").is_none()
            && !self.dumping() && self.chk.is_empty() && self.chk_mid.is_empty();
        // `STRATA_NEMO_MARK_READ=1`: the router logits and latent come back through host-visible memory after a
        // submit mark, so the mixer is queued and kicked before the host waits for them.
        let mark_sw = std::env::var_os("STRATA_NEMO_MARK_READ").is_some() && nd.moe_hm.is_some();
        // `STRATA_NEMO_DEVROUTE=1`: the router and the experts' choice stay on the card, a mailbox hands the CPU
        // experts to a worker thread, and the token is one submission (A/B against the early path).
        let devroute_want = std::env::var_os("STRATA_NEMO_DEVROUTE").is_some() && std::env::var_os("STRATA_NEMO_NOTAIL_DEV").is_none()
            && !self.dumping() && self.chk.is_empty() && self.chk_mid.is_empty() && cfg.weights_norm
            && crate::deepseek::mat::dev_info().is_some_and(|d| d.0 == "vulkan")
            && (0..cfg.n_layer).all(|il| match &self.layers[il].ffn {
                Some((_, _, Ffn::Moe { .. })) => self.moe_early_ok(nd, il) && nd.layers[il].ffn.as_ref().is_some_and(|f| f.bias.is_some()),
                _ => true,
            });
        if !devroute_want && self.route.is_some() {
            let mut d = lock();
            self.route.as_mut().unwrap().flush_pending(&mut d).expect("nemochonk: settle pending expert admission");
        }
        let mut dev_seq: Option<u32> = None;
        if devroute_want {
            if self.route.is_none() {
                let mut moe: Vec<(usize, Mat, Mat)> = vec![];
                for il in 0..cfg.n_layer {
                    if let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn { moe.push((il, *up_exps, *down_exps)); }
                }
                let d = lock();
                if d.parts.first().is_some_and(|p| p.be.nemo_dev_route_ok()) {
                    self.route = super::route::DevRoute::new(cfg, &moe, &d);
                }
            }
            if let Some(rt) = self.route.as_mut() {
                let d = lock();
                if rt.sync_tables(&d).is_some() {
                    dev_seq = Some(rt.begin_step(&d));
                    for m in 0..rt.moe_len() { rt.set_rows(m, 1); }
                }
            }
        }
        enum FfnIn { Host((Vec<f32>, Option<Vec<f32>>)), Moe((Vec<f32>, Vec<f32>, Vec<f32>)), Done }
        for il in 0..cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            if let Some(seq) = dev_seq && moe_dev && self.moe_early_ok(nd, il) {
                let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })) = &l.ffn else { unreachable!() };
                let Some(rt) = self.route.as_ref() else { unreachable!() };
                let m = rt.layer_of(il).expect("nemochonk: MoE layer of the device route");
                let mut d = lock();
                nd.route_read(&d, il, cfg.eps).expect("nemochonk: router input");
                let xr = nd.fin.addr() + 4 * cfg.n_embd as u64;
                rt.route_gemvs_rows(&d, gate_inp, lat_down, xr, 1).expect("nemochonk: router logits and latent on the card");
                let bias = nd.layers[il].ffn.as_ref().and_then(|f| f.bias.as_ref()).expect("nemochonk: router bias");
                rt.lookup_rows(&d, m, 1, bias.addr(), cfg.weights_scale, seq).expect("nemochonk: expert table lookup");
                match &l.mixer {
                    Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                        nd.mix_gdp(&d, il, self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, (h, dk, dv, r), cfg.eps, cfg.decay_min),
                    Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } if p0 >= cfg.idx_top_k => {
                        let kv = &self.kv[il];
                        nd.mix_attn_card(&mut d, il, [q, k, v, o, idx_k, idx_q, idx_w], (self.card_key(il, 1), self.card_key(il, 0)), (&kv.k, &kv.v, &kv.idx),
                            cfg.norm_eps, self.attn_dims(), p0, cfg.eps)
                    }
                    Mixer::Attn { q, k, v, o, idx_k, .. } =>
                        nd.mix_attn(&d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, cfg.eps),
                }.expect("nemochonk: mixer on the GPU");
                let (xc, _) = nd.ffn_read(&d, il, cfg.eps).expect("nemochonk: FFN input");
                nd.moe_shared(&d, up_sh, down_sh, xc, RELU_CLAMP).expect("nemochonk: shared expert on the card");
                rt.experts_rows(&d, m, 1, RELU_CLAMP).expect("nemochonk: routed experts on the card");
                rt.issue_pending(&d, m);
                rt.combine_rows(&d, nd.sums.addr(), m, 1, seq).expect("nemochonk: MoE combine");
                nd.ffn_moe_tail_card_pre(&d, il, lat_up, cfg.eps).expect("nemochonk: MoE tail on the card");
                DEVROUTE_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                t_ffn += t1.elapsed().as_secs_f64();
                continue;
            }
            if early_sw && moe_dev && self.moe_early_ok(nd, il) {
                let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, up_exps, down_exps, .. })) = &l.ffn else { unreachable!() };
                let nl = cfg.latent;
                // The router input is the streams before the mixer: the logits and the latent come back before the
                // mixer is queued, so the host picks the experts while the card runs it.
                let (logits, latent) = {
                    let mut d = lock();
                    nd.route_read(&d, il, cfg.eps).expect("nemochonk: router input");
                    let t = std::time::Instant::now();
                    let mk = mark_sw.then(|| nd.moe_route_lat_mark(&d, gate_inp, lat_down).expect("nemochonk: router logits and latent"));
                    let direct = if mk.is_none() { Some(nd.moe_route_lat(&d, gate_inp, lat_down).expect("nemochonk: router logits and latent")) } else { None };
                    match &l.mixer {
                        Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                            nd.mix_gdp(&d, il, self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, (h, dk, dv, r), cfg.eps, cfg.decay_min),
                        Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } if p0 >= cfg.idx_top_k => {
                            let kv = &self.kv[il];
                            nd.mix_attn_card(&mut d, il, [q, k, v, o, idx_k, idx_q, idx_w], (self.card_key(il, 1), self.card_key(il, 0)), (&kv.k, &kv.v, &kv.idx),
                                cfg.norm_eps, self.attn_dims(), p0, cfg.eps)
                        }
                        Mixer::Attn { q, k, v, o, idx_k, .. } =>
                            nd.mix_attn(&d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, cfg.eps),
                    }.expect("nemochonk: mixer on the GPU");
                    if let Some(m) = mk {
                        nd.kick(&d).expect("nemochonk: kick");
                        let got = nd.moe_route_lat_take(&d, gate_inp.rows, lat_down.rows, m).expect("nemochonk: router logits and latent");
                        EARLY_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        got
                    } else {
                        EARLY_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        direct.unwrap()
                    }
                };
                t_mix += t1.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                let (sels, by_e) = self.select(il, &logits);
                // Where each expert runs: the ones in VRAM on the GPU (one queued call from the latent on the card), the
                // others on the CPU from the latent read back, beside the mixer and the GPU experts.
                let mut exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter()
                    .map(|(&e, uses)| { let (up, down) = self.cached_expert(up_exps, down_exps, e); (e, uses, up, down) }).collect();
                let resident = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu.is_some() && x.3.gpu.is_some();
                let on_card = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| resident(x) && x.2.scale == 1.0 && x.3.scale == 1.0;
                HITS[0].fetch_add(exs.iter().filter(|x| resident(x)).count() as u64, std::sync::atomic::Ordering::Relaxed);
                HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
                let t_joint = std::time::Instant::now();
                let gpu_refused = {
                    let mut d = lock();
                    // The readback above drained the queue and the mixer reads plain weights only: the slots are free.
                    if self.admits() {
                        let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
                        let miss: Vec<usize> = (0..exs.len()).filter(|&i| !resident(&exs[i])).collect();
                        let cands: Vec<_> = miss.iter().map(|&i| [mat(exs[i].2), mat(exs[i].3)]).collect();
                        if let Some(c) = d.admit(&cands) {
                            let x = &mut exs[miss[c]];
                            for m in [&mut x.2, &mut x.3] { m.gpu = d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0); }
                            ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    // After the mixer: the block input, the shared expert's down row kept on the card, the GPU experts.
                    let (xc, _) = nd.ffn_read(&d, il, cfg.eps).expect("nemochonk: FFN input");
                    nd.moe_shared(&d, up_sh, down_sh, xc, RELU_CLAMP).expect("nemochonk: shared expert on the card");
                    let gv: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| on_card(x)).collect();
                    let t = std::time::Instant::now();
                    let refused = if gv.is_empty() {
                        nd.moe_sums_zero(&d).is_none()
                    } else {
                        let (ups, downs): (Vec<Mat>, Vec<Mat>) = gv.iter().map(|x| (x.2, x.3)).unzip();
                        let pairs: Vec<Vec<(usize, usize, f32)>> = gv.iter().map(|x| x.1.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                        let r = d.relu2_stream_dev(&ups, &downs, &pairs, nd.moe_lat_at(gate_inp.rows), 1, cfg.n_used, RELU_CLAMP, &nd.sums).is_none();
                        if r { nd.moe_sums_zero(&d).expect("nemochonk: routed sums"); }
                        r
                    };
                    GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    refused
                };
                // The experts not in VRAM, and all of them when the card refused the grouped call, on the CPU.
                let locals: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| gpu_refused || !on_card(x)).collect();
                let t_cpu = std::time::Instant::now();
                let outs: Vec<Vec<f32>> = locals.par_iter().map(|x| {
                    let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &latent[t * nl..(t + 1) * nl]).collect();
                    let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                CPU_NS.fetch_add(t_cpu.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                // The CPU experts of the token are summed in its selection order; the tail on the card adds them.
                let mut add: Vec<(usize, &[f32])> = vec![];
                for (x, dy) in locals.iter().zip(&outs) {
                    for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { debug_assert_eq!(t, 0); add.push((k, d)); }
                }
                add.sort_by_key(|x| x.0);
                let mut cpu_sum = vec![0f32; nl];
                for &(k, d) in &add { let w = sels[0][k].1; for j in 0..nl { cpu_sum[j] += w * d[j]; } }
                JOIN_NS.fetch_add(t_joint.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                nd.ffn_moe_tail_card(&lock(), il, lat_up, &cpu_sum, cfg.eps).expect("nemochonk: MoE tail on the card");
                t_ffn += t1.elapsed().as_secs_f64();
                continue;
            }
            // The device lock is held for the queued ops and the readback only: the host FFN takes it for its own GPU work.
            let fin = {
                let mut d = lock();
                if matches!(&l.ffn, Some((_, _, Ffn::Moe { .. }))) { nd.route_read(&d, il, cfg.eps).expect("nemochonk: router input"); }
                match &l.mixer {
                    Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                        nd.mix_gdp(&d, il, self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, (h, dk, dv, r), cfg.eps, cfg.decay_min),
                    Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } if p0 >= cfg.idx_top_k => {
                        let kv = &self.kv[il];
                        nd.mix_attn_card(&mut d, il, [q, k, v, o, idx_k, idx_q, idx_w], (self.card_key(il, 1), self.card_key(il, 0)), (&kv.k, &kv.v, &kv.idx),
                            cfg.norm_eps, self.attn_dims(), p0, cfg.eps)
                    }
                    Mixer::Attn { q, k, v, o, idx_k, .. } =>
                        nd.mix_attn(&d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, cfg.eps),
                }.expect("nemochonk: mixer on the GPU");
                t_mix += t1.elapsed().as_secs_f64();
                match &l.ffn {
                    None => None,
                    // Dense FFN with both matrices in VRAM: wholly on the card, no readback.
                    Some((_, _, Ffn::Dense { up, down })) if dense_dev && nd.ffn_dense(&d, il, up, down, cfg.eps).is_some() => Some(FfnIn::Done),
                    // MoE: router, latent and shared expert read the block input and router input where they are; one readback.
                    Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, .. })) if moe_dev && let Some(pre) = nd.ffn_read(&d, il, cfg.eps)
                        .and_then(|(xc, xr)| d.nemo_moe_in_dev(gate_inp, lat_down, up_sh, down_sh, xr, xc, RELU_CLAMP)) => Some(FfnIn::Moe(pre)),
                    Some(_) => Some(FfnIn::Host(nd.ffn_in(&d, il, cfg.eps).expect("nemochonk: FFN input"))),
                }
            };
            if let Some(want) = self.chk_mid.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} mixer: streams rel err {:.2e}", (num / den.max(1e-30)).sqrt());
            }
            let t1 = std::time::Instant::now();
            let upd = match (&l.ffn, fin) {
                (Some((_, _, ffn)), Some(FfnIn::Host((curs, routed)))) => {
                    let curs = vec![curs];
                    Some(match ffn {
                        Ffn::Dense { up, down } => self.dense(up, down, &curs),
                        Ffn::Moe { .. } => self.moe(il, &curs, &[routed.unwrap()]),
                    })
                }
                // The host needs neither row: the fused projections are done, the experts run on the latent.
                (Some(_), Some(FfnIn::Moe(pre))) => Some(self.moe_pre(il, &[vec![]], &[vec![]], Some(pre), true)),
                _ => None,
            };
            if let Some(upd) = upd && !upd.is_empty() { nd.ffn_out(&lock(), il, &upd[0]).expect("nemochonk: FFN output"); }
            t_ffn += t1.elapsed().as_secs_f64();
            if let Some(want) = self.chk.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} ({}): streams rel err {:.2e}", if matches!(l.mixer, Mixer::Gdp { .. }) { "gdp" } else { "attn" }, (num / den.max(1e-30)).sqrt());
            }
        }
        if p0 >= cfg.idx_top_k { (self.kv_card, self.card_rows) = (true, p0 + 1); } else { self.dev_rows = p0 + 1; }
        if dev_seq.is_some() {
            let d = lock();
            self.route.as_ref().unwrap().copy_miss(&d).expect("nemochonk: miss counters to host");
        }
        let logits = if want { nd.head(&lock(), &self.out_w, cfg.eps).expect("nemochonk: head") } else {
            if dev_seq.is_some() { lock().parts[0].be.sync().expect("nemochonk: token sync"); }
            vec![]
        };
        if dev_seq.is_some() {
            let t_adm = std::time::Instant::now();
            let mut d = lock();
            assert!(!d.parts[0].be.stalled(), "{NO_ANSWER}");
            if self.admits() {
                let (miss, picks, adm) = self.route.as_mut().unwrap().admit_after_token(&mut d);
                use std::sync::atomic::Ordering::Relaxed;
                HITS[0].fetch_add(picks.saturating_sub(miss), Relaxed);
                HITS[1].fetch_add(picks, Relaxed);
                ADMITS.fetch_add(adm as u64, Relaxed);
                DEVROUTE_CPU.fetch_add(miss, Relaxed);
                DEVROUTE_ALL.fetch_add(picks, Relaxed);
            }
            self.route.as_mut().unwrap().end_step();
            ADMIT_NS.fetch_add(t_adm.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            WORKER_NS.store(self.route.as_ref().unwrap().busy_ns(), std::sync::atomic::Ordering::Relaxed);
        }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF 1 at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips [device streams]", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  moe: join {:.1} ms (cpu experts {:.1}, gpu side {:.1}), host routing {:.1} ms, early readback {:.1} ms", JOIN_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, GPUS_NS.swap(0, Relaxed) as f64 / 1e6, ROUTE_NS.swap(0, Relaxed) as f64 / 1e6, EARLY_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, experts in VRAM {} of {}, admitted {}", R2_NS.swap(0, Relaxed) as f64 / 1e6,
                M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
            if dev_seq.is_some() {
                eprintln!("  device route: worker busy {:.1} ms, admission {:.1} ms", WORKER_NS.load(Relaxed) as f64 / 1e6, ADMIT_NS.swap(0, Relaxed) as f64 / 1e6);
            }
        }
        logits
    }

    /// Whether the attention over more than `idx_top_k` keys runs over the rows on the card (`attention_prompt`): on the
    /// card's prompt path (`card_prompt`; its softmax and dot sums round differently from the host path's), with no dump.
    fn gpu_attention(&self) -> bool {
        !self.dumping() && !self.force_host && card_prompt() && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
    }


    /// The indexer and the attention of a prompt chunk or a decode token on the GPU, its K/V rows already in `kv`
    /// (`idx_attn_rows`): the scores, the pick with the CPU path's order and tie-break (the higher score, then the lower
    /// position) and the attention over the picked keys. The GPU sums in its own order, so scores can differ from the CPU
    /// path's in the last bits and a near tie at the top-k border can pick another key. The K, V and indexer rows stay on
    /// the card under `card_key`, as f16 and f32 whatever `--kv` says. Returns [token][head][hd]; None without the kernels.
    fn attention_prompt(&self, il: usize, qp: &[f32], iq: &[f32], iw: &[f32], p0: usize, kv: &Kv) -> Option<Vec<f32>> {
        let cfg = &self.cfg;
        let (nh, hd, ih, id) = (cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_dim);
        let (nt, wscale) = (qp.len() / (nh * hd), 1.0 / ((id * ih) as f32).sqrt());
        let w: Vec<f32> = iw.iter().map(|x| x * wscale).collect();
        crate::deepseek::mat::idx_attn_rows(self.card_key(il, 1), self.card_key(il, 0), p0, &kv.idx[..(p0 + nt) * id],
            &kv.k, &kv.v, qp, iq, &w, nh, hd, ih, id, cfg.idx_top_k)
    }

    fn dense(&self, up: &Mat, down: &Mat, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut y = matvec_rows(up, &rows_of(curs));
        y.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
        let out = matvec_rows(down, &y.chunks_exact(up.rows).collect::<Vec<_>>());
        out.chunks_exact(down.rows).map(|c| c.to_vec()).collect()
    }

    /// Recurrent layer: conv over time, three Householder updates of a delta-net state per token, gated output.
    fn gdp(&self, il: usize, curs: &[Vec<f32>], rec: &mut Rec) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (h, d, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let channels = h * (d + r * (d + dv));
        let xs = rows_of(curs);
        let nt = curs.len();
        let t_proj = std::time::Instant::now();
        let mut p = proj(&[q, k, v, alpha, beta, gate], &xs).into_iter();
        let (qp, kp, vp, al, be, gt) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        PROJ_NS.fetch_add(t_proj.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let scale = 1.0 / (d as f32).sqrt();
        let t_core = std::time::Instant::now();
        // Conv input: the three rows before this chunk, then the chunk's q, k and v.
        let mut inp = std::mem::take(&mut rec.conv);
        inp.reserve(nt * channels);
        for t in 0..nt {
            inp.extend_from_slice(&qp[t * h * d..(t + 1) * h * d]);
            inp.extend_from_slice(&kp[t * h * d * r..(t + 1) * h * d * r]);
            inp.extend_from_slice(&vp[t * h * dv * r..(t + 1) * h * dv * r]);
        }
        // out[c] = sum_j w[c][j] * input[t - 3 + j], then silu.
        let mut mixed = vec![0f32; nt * channels];
        mixed.par_chunks_mut(channels).enumerate().for_each(|(t, m)| {
            for (c, m) in m.iter_mut().enumerate() {
                let w = &conv[c * 4..c * 4 + 4];
                *m = silu(w[0] * inp[t * channels + c] + w[1] * inp[(t + 1) * channels + c] + w[2] * inp[(t + 2) * channels + c] + w[3] * inp[(t + 3) * channels + c]);
            }
        });
        rec.conv = inp[nt * channels..].to_vec();
        // Per token and head: the normalized q and k of each update, the decay and the update strengths.
        let mut qn = vec![0f32; nt * h * d];
        qn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, hd) = (i / h, i % h);
            x.copy_from_slice(&mixed[t * channels + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let mut kn = vec![0f32; nt * r * h * d];
        kn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, step, hd) = (i / (r * h), i / h % r, i % h);
            x.copy_from_slice(&mixed[t * channels + h * d + step * h * d + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let gs: Vec<f32> = (0..nt * h).map(|i| {
            let g = softplus(al[i] + dt_b[i % h]) * a[i % h];
            cfg.decay_min.map_or(g, |m| g.clamp(m, 0.0)).exp()
        }).collect();
        let bs: Vec<f32> = be.iter().map(|&x| sigmoid(x)).collect();
        let outs = if nt >= 16 && dv % 32 == 0 {
            scan_rows::<32>(&mut rec.state, &mixed, &qn, &kn, &gs, &bs, h, d, dv, scale)
        } else {
            // Every row of a head's state evolves on its own, so a task takes one row through all the tokens: the row stays
            // in cache, and a head's 64 rows run on different threads.
            let rows: Vec<Vec<f32>> = rec.state.par_chunks_mut(d).enumerate().map(|(idx, row)| {
                let (hd, j) = (idx / dv, idx % dv);
                let mut res = vec![0f32; nt];
                for t in 0..nt {
                    // The decay is applied on the first update only.
                    let e = gs[t * h + hd];
                    for x in row.iter_mut() { *x *= e; }
                    for step in 0..r {
                        let kh = &kn[((t * r + step) * h + hd) * d..][..d];
                        let vv = mixed[t * channels + h * d * (1 + r) + step * h * dv + hd * dv + j];
                        let delta = (vv - dot(row, kh)) * bs[(t * r + step) * h + hd];
                        for (x, kk) in row.iter_mut().zip(kh) { *x += delta * kk; }
                    }
                    // The state is read after the last update.
                    res[t] = dot(row, &qn[(t * h + hd) * d..][..d]) * scale;
                }
                res
            }).collect();
            (0..nt).map(|t| rows.iter().map(|r| r[t]).collect()).collect()
        };
        CORE_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() {
            // llama.cpp's `attn_output` holds the read of every update ([128, heads, 3 * tokens]); only the last update of
            // a token carries the output, and `new_state` pads the value width to 128.
            let mut o3 = vec![0f32; nt * r * h * d];
            for (t, out) in outs.iter().enumerate() {
                for hd in 0..h { o3[(((t * r + r - 1) * h) + hd) * d..][..dv].copy_from_slice(&out[hd * dv..(hd + 1) * dv]); }
            }
            self.tr("attn_output", il as i32, &o3);
            let mut st = vec![0f32; h * d * d];
            for hd in 0..h { st[hd * d * d..][..dv * d].copy_from_slice(&rec.state[hd * dv * d..(hd + 1) * dv * d]); }
            self.tr("new_state", il as i32, &st);
        }
        let t_tail = std::time::Instant::now();
        // Gate, per-head RMS norm over the value width, then the output projection.
        let mut act: Vec<Vec<f32>> = outs;
        for (t, out) in act.iter_mut().enumerate() {
            for (j, x) in out.iter_mut().enumerate() { *x *= silu(gt[t * h * dv + j]); }
            if self.dumping() { self.tr("dbg_gated", il as i32, out); }
            let mut tmp = vec![0f32; dv];
            for (c, ch) in out.chunks_exact_mut(dv).enumerate() {
                let ones = vec![1f32; dv];
                rms_norm_w(ch, &ones, cfg.eps, &mut tmp);
                for (j, x) in ch.iter_mut().enumerate() { *x = tmp[j] * norm[c * dv + j]; }
            }
            if self.dumping() { self.tr("dbg_normed", il as i32, out); }
        }
        TAIL_NS.fetch_add(t_tail.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_wo = std::time::Instant::now();
        let y = matvec_rows(o, &rows_of(&act));
        WO_NS.fetch_add(t_wo.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// Attention layer: one K/V head, no positions, over the keys the indexer picks (all of them while the context is
    /// no longer than `top_k`).
    fn attention(&self, il: usize, curs: &[Vec<f32>], p0: usize, kv: &mut Kv) -> Vec<Vec<f32>> {
        self.attention_layer(il, &self.layers[il], curs, p0, kv)
    }

    /// `attention` on `layer`: the trunk's `self.layers[il]`, or the MTP draft block at `il = cfg.n_layer`.
    fn attention_layer(&self, il: usize, layer: &Layer<'a>, curs: &[Vec<f32>], p0: usize, kv: &mut Kv) -> Vec<Vec<f32>> {
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, .. } = &layer.mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (nh, hd, nt) = (cfg.n_head, cfg.head_dim, curs.len());
        let xs = rows_of(curs);
        let mut p = proj(&[q, k, v, idx_k], &xs).into_iter();
        let (qp, kp, vp, ik) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        self.kv_extend_layer(layer, kv, &kp, &vp, &ik, nt);
        // The indexer is skipped while no query can see more than `top_k` keys.
        let sel_on = p0 + nt > cfg.idx_top_k;
        let (iq, iw) = if sel_on {
            let normed: Vec<Vec<f32>> = curs.iter().map(|c| { let mut y = vec![0f32; c.len()]; layer_norm(c, &q_norm.0, &q_norm.1, cfg.norm_eps, &mut y); y }).collect();
            (matvec_rows(idx_q, &rows_of(&normed)), matvec_rows(idx_w, &xs))
        } else { (vec![], vec![]) };
        let att = self.attention_core(il, &qp, &iq, &iw, p0, kv, nt, true);
        let y = matvec_rows(o, &att.chunks_exact(nh * hd).collect::<Vec<_>>());
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// The chunk's K, V and indexer-key rows (the keys layer-normed) into the cache `kv`, rounded to f16.
    fn kv_extend(&self, il: usize, kv: &mut Kv, kp: &[f32], vp: &[f32], ik: &[f32], nt: usize) {
        self.kv_extend_layer(&self.layers[il], kv, kp, vp, ik, nt)
    }

    fn kv_extend_layer(&self, layer: &Layer<'a>, kv: &mut Kv, kp: &[f32], vp: &[f32], ik: &[f32], nt: usize) {
        let Mixer::Attn { k_norm, .. } = &layer.mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (hd, id) = (cfg.head_dim, cfg.idx_dim);
        let mut nk = vec![0f32; id];
        if crate::deepseek::mat::prof_on() {
            let (mut t_norm, mut t_ext) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
            for t in 0..nt {
                let t0 = std::time::Instant::now();
                layer_norm(&ik[t * id..(t + 1) * id], &k_norm.0, &k_norm.1, cfg.norm_eps, &mut nk);
                t_norm += t0.elapsed();
                let t1 = std::time::Instant::now();
                kv.idx.extend(round_f16(&nk));
                kv.k.extend(round_f16(&kp[t * hd..(t + 1) * hd]));
                kv.v.extend(round_f16(&vp[t * hd..(t + 1) * hd]));
                t_ext += t1.elapsed();
            }
            eprintln!("  kv_extend {} rows: idx norm {:.1} ms, f16 round+extend {:.1} ms", nt,
                t_norm.as_secs_f64() * 1e3, t_ext.as_secs_f64() * 1e3);
            return;
        }
        for t in 0..nt {
            layer_norm(&ik[t * id..(t + 1) * id], &k_norm.0, &k_norm.1, cfg.norm_eps, &mut nk);
            kv.idx.extend(round_f16(&nk));
            kv.k.extend(round_f16(&kp[t * hd..(t + 1) * hd]));
            kv.v.extend(round_f16(&vp[t * hd..(t + 1) * hd]));
        }
    }

    /// The attention of a chunk of `nt` queries `qp` at `p0` over the cache `kv` (the chunk's rows in it), the indexer
    /// queries `iq` and weights `iw` given when some query sees more than `idx_top_k` keys; `try_sel` false skips the key
    /// selection on the card (`attention_prompt`). Returns [token][head][hd] before the output projection.
    #[allow(clippy::too_many_arguments)]
    fn attention_core(&self, il: usize, qp: &[f32], iq: &[f32], iw: &[f32], p0: usize, kv: &mut Kv, nt: usize, try_sel: bool) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, hd) = (cfg.n_head, cfg.head_dim);
        let (ih, id) = (cfg.idx_heads, cfg.idx_dim);
        let sel_on = p0 + nt > cfg.idx_top_k;
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        let scale = 1.0 / (hd as f32).sqrt();
        let t_core = std::time::Instant::now();
        // The prompt path on the card: the indexer and the attention over the rows it keeps there.
        // The draft block (one row a draft) takes it too (like Qwen4's MTP head QSA): at depth the host pick over every key
        // costs milliseconds a draft.
        if sel_on && (self.gpu_attention() || il == cfg.n_layer && !self.dumping()) {
            if try_sel && let Some(a) = self.attention_prompt(il, qp, iq, iw, p0, kv) {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return a;
            }
            cpu_fallback(ATT);
        }
        if sel_on && fast() && !self.force_host && !self.dumping()
            && (ih, id, cfg.idx_top_k, nh, hd) == (4, 128, 2048, 16, 256)
            && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let got = d.lock().unwrap().nemo_sparse(&mut kv.sparse, &kv.k, &kv.v, &kv.idx, qp, iq, iw, nt, p0 + nt);
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return a;
            }
            kv.sparse = None;
        }
        let (kc, vc, ic) = (&kv.k, &kv.v, &kv.idx);
        // The keys each query attends, ascending (None: all that precede it).
        let picks: Vec<Option<Vec<u32>>> = (0..nt).into_par_iter().map(|t| {
            let valid = p0 + t + 1;
            (sel_on && valid > cfg.idx_top_k).then(|| {
                let qs = &iq[t * ih * id..(t + 1) * ih * id];
                let ws = &iw[t * ih..(t + 1) * ih];
                let packed = (ih == 4).then(|| pack_heads::<4>(qs, id));
                let key = |p: usize| &ic[p * id..(p + 1) * id];
                let weight = |dots: [f32; 4]| -> f32 {
                    dots.into_iter().zip(ws).map(|(v, &w)| v.max(0.0) * w * wscale).sum()
                };
                let fill = |base: usize, out: &mut [(f32, u32)]| {
                    if let Some(q) = &packed {
                        packed_dots(q, out.len(), |i| key(base + i), |i, row| {
                            out[i] = (weight(row), (base + i) as u32);
                        });
                    } else {
                        for (i, dst) in out.iter_mut().enumerate() {
                            let p = base + i;
                            let s = (0..ih).map(|h| dot(&qs[h * id..(h + 1) * id], key(p)).max(0.0) * ws[h] * wscale).sum();
                            *dst = (s, p as u32);
                        }
                    }
                };
                let mut scored = vec![(0.0, 0); valid];
                if nt >= 4 {
                    fill(0, &mut scored);
                } else {
                    scored.par_chunks_mut(64).enumerate().for_each(|(i, out)| fill(i * 64, out));
                }
                scored.select_nth_unstable_by(cfg.idx_top_k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                scored.truncate(cfg.idx_top_k);
                let mut p: Vec<u32> = scored.into_iter().map(|s| s.1).collect();
                p.sort_unstable();
                p
            })
        }).collect();
        if self.dumping() && sel_on {
            // llama.cpp's `indexer_top_k` layout: a row of `top_k` ids a token; -1 where a token has fewer keys.
            let mut rows = vec![-1i32; nt * cfg.idx_top_k];
            for (t, p) in picks.iter().enumerate() {
                let all: Vec<u32>;
                let p = match p { Some(p) => p, None => { all = (0..(p0 + t + 1) as u32).collect(); &all } };
                for (d, &k) in rows[t * cfg.idx_top_k..].iter_mut().zip(p) { *d = k as i32; }
            }
            self.tr("indexer_top_k", il as i32, &rows.iter().map(|&x| f32::from_bits(x as u32)).collect::<Vec<_>>());
        }
        let mut att = vec![0f32; nt * nh * hd];
        if !sel_on && !self.dumping() && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let got = { let d = d.lock().unwrap(); d.nemo_attn_chunk(qp, &kv.k, &kv.v, p0, nt, nh, hd, scale) };
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return a;
            }
            if nt >= gpu_moe_min() { cpu_fallback(ATT); }
        }
        att.par_chunks_mut(nh * hd).zip(picks.into_par_iter()).enumerate().for_each(|(t, (out, picked))| {
            let keys = picked.unwrap_or_else(|| (0..(p0 + t + 1) as u32).collect());
            let n = keys.len();
            let query = &qp[t * nh * hd..(t + 1) * nh * hd];
            let normalize = |p: &mut [f32]| {
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for s in p.iter_mut() { *s /= z; }
            };
            if nh == 16 && n > 0 {
                let offset = |i: usize| keys[i] as usize * hd;
                if nt >= 4 {
                    grouped_attention::<16>(query, out, kc, vc, n, scale, offset, normalize);
                } else {
                    // For short chunks, parallelize across groups of heads sharing the same KV rows.
                    out.par_chunks_mut(4 * hd).zip(query.par_chunks(4 * hd)).for_each(|(rows, q)| {
                        grouped_attention::<4>(q, rows, kc, vc, n, scale, offset, normalize);
                    });
                }
                return;
            }
            if nt >= 4 {
                let mut sc = vec![0f32; nh * n];
                for (i, &k) in keys.iter().enumerate() {
                    let key = &kc[k as usize * hd..(k as usize + 1) * hd];
                    for h in 0..nh { sc[h * n + i] = dot(&query[h * hd..(h + 1) * hd], key) * scale; }
                }
                for p in sc.chunks_exact_mut(n) { normalize(p); }
                for (i, &k) in keys.iter().enumerate() {
                    let vr = &vc[k as usize * hd..(k as usize + 1) * hd];
                    for h in 0..nh {
                        let w = sc[h * n + i];
                        for (x, vv) in out[h * hd..(h + 1) * hd].iter_mut().zip(vr) { *x += w * vv; }
                    }
                }
                return;
            }
            out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
                let qh = &qp[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = keys.iter().map(|&k| dot(qh, &kc[k as usize * hd..(k as usize + 1) * hd]) * scale).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for (s, &k) in p.iter().zip(&keys) {
                    let w = s / z;
                    for (x, vv) in o.iter_mut().zip(&vc[k as usize * hd..(k as usize + 1) * hd]) { *x += w * vv; }
                }
            });
        });
        ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        att
    }

    /// The routed experts of a prompt chunk on the GPU: every expert in VRAM or streamed up (`staged`), in groups that
    /// bound the temporary VRAM, each group one `relu2_chunk` call; a group the GPU cannot take runs on the CPU. Fast
    /// mode runs all of them in one `relu2_stream` call.
    /// Returns the weighted sums of the experts' down rows per token, and the shared expert's down rows (`shared`
    /// when the device path already produced them, else computed from `sh_act`).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_chunk(&self, by_e: &std::collections::BTreeMap<usize, Vec<(usize, usize)>>, sels: &[Vec<(usize, f32)>], lat: &[f32],
                         sh_act: &[f32], up_exps: &Mat, down_exps: &Mat, down_sh: &Mat, shared: Option<Vec<f32>>) -> (Vec<Vec<f32>>, Vec<f32>) {
        let cfg = &self.cfg;
        let (ne, nl, nt, k) = (cfg.n_expert, cfg.latent, sels.len(), cfg.n_used);
        let speed = fast() && self.device_moe;
        let cpumin: usize = std::env::var("STRATA_NEMO_CPUMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if speed { 4 } else { 24 });
        let exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter().map(|(&e, uses)| {
            // Reserve cache space for hot experts across the model. Otherwise the
            // first few layers can fill it with experts used only once in the prompt.
            if speed && uses.len() <= cpumin {
                let up = up_exps.expert_host(e, ne);
                let down = down_exps.expert_host(e, ne);
                let cached = crate::deepseek::mat::dev::get().is_some_and(|d| {
                    let d = d.lock().unwrap();
                    d.resident(up.data) && d.resident(down.data)
                });
                if !cached { return (e, uses, up.staged(), down.staged()); }
            }
            let (up, down) = self.cached_expert(up_exps, down_exps, e);
            // An expert with only one matrix in VRAM streams both: the call needs them on one device.
            let both = up.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED) && down.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED);
            if both { (e, uses, up, down) } else { (e, uses, up_exps.expert_host(e, ne).staged(), down_exps.expert_host(e, ne).staged()) }
        }).collect();
        let resident = exs.iter().filter(|x| x.2.gpu != Some(crate::deepseek::mat::dev::STAGED)).count();
        HITS[0].fetch_add(resident as u64, std::sync::atomic::Ordering::Relaxed);
        HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            const NB: usize = 6;
            let edges = [1usize, 5, 9, 17, 33, usize::MAX];
            let mut cnt = [0usize; NB];
            let mut bts = [0usize; NB];
            let mut tot = 0usize;
            for x in &exs {
                if x.2.gpu != Some(crate::deepseek::mat::dev::STAGED) { continue; }
                let n = x.1.len();
                let b = edges.iter().position(|&e| n < e).unwrap_or(NB - 1);
                cnt[b] += 1;
                bts[b] += x.2.data.len() + x.3.data.len();
                tot += x.2.data.len() + x.3.data.len();
            }
            let names = ["1", "2..4", "5..8", "9..16", "17..32", "33+"];
            let line: Vec<String> = (0..NB).map(|i| format!("{}: {} ({:.1}%)", names[i], cnt[i], if tot > 0 { 100.0 * bts[i] as f64 / tot as f64 } else { 0.0 })).collect();
            eprintln!("CHUNK HIST staged experts {} ({} MiB): {}", cnt.iter().sum::<usize>(), tot >> 20, line.join("  "));
        }
        // Staged experts with at most `STRATA_NEMO_CPUMIN` token uses run on the CPU concurrently with the GPU groups.
        let staged = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu == Some(crate::deepseek::mat::dev::STAGED);
        let (cpu_exs, gpu_exs): (Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>, Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>) =
            exs.iter().partition(|x| cpumin > 0 && staged(x) && x.1.len() <= cpumin);
        // Fast mode takes every expert in one call: `relu2_stream` moves the staged ones through its slots. The default
        // runs groups that bound the temporary VRAM. A token's experts are summed by those groups in both.
        let one_call = speed && nt > 1;
        let budget = 192usize << 20;
        // Match the AVX2 Q8_K dots. Keep the CPU activation and combine, including
        // the original order of small staged experts at the end of the sum.
        use crate::quant::GgmlType::{IQ1S, IQ2S, IQ2XS, IQ2XXS};
        let supported = |m: &Mat| matches!(m.ty, IQ1S | IQ2S | IQ2XS | IQ2XXS);
        let exact_iq = !self.device_moe && supported(up_exps) && supported(down_exps)
            && cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))
            && ["STRATA_SCALAR", "STRATA_AVX512", "STRATA_CPU_REF", "STRATA_NEMO_CUDA_MOE"]
                .iter().all(|name| std::env::var_os(name).is_none());
        let sums_gpu = || {
            let mut sums = vec![vec![0f32; nl]; nt];
            let exs = &gpu_exs;
            // The end of the group that starts at expert i.
            let group_end = |i: usize| {
                let (mut j, mut bytes) = (i, 0usize);
                while j < exs.len() && (j == i || bytes + exs[j].2.data.len() + exs[j].3.data.len() <= budget) {
                    if exs[j].2.gpu == Some(crate::deepseek::mat::dev::STAGED) { bytes += exs[j].2.data.len() + exs[j].3.data.len(); }
                    j += 1;
                }
                j
            };
            let mut i = 0;
            while i < exs.len() {
                let j = if one_call { exs.len() } else { group_end(i) };
                let g = &exs[i..j];
                let ups: Vec<Mat> = g.iter().map(|x| x.2).collect();
                let downs: Vec<Mat> = g.iter().map(|x| x.3).collect();
                let t_r2 = std::time::Instant::now();
                let got = if self.device_moe {
                    let pairs: Vec<Vec<_>> = g.iter().map(|x| x.1.iter().map(|&(t, kk)| (t, kk, sels[t][kk].1)).collect()).collect();
                    if one_call {
                        let mut sums = Vec::with_capacity(exs.len());
                        for s in 0.. {
                            if sums.len() == exs.len() { break; }
                            sums.resize(group_end(sums.len()), s);
                        }
                        crate::deepseek::mat::relu2_stream(&ups, &downs, &pairs, &sums, lat, k, RELU_CLAMP)
                    } else { crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, lat, k, RELU_CLAMP) }
                } else { None };
                let iq_rows = || {
                    let dev = crate::deepseek::mat::dev::get()?;
                    let counts: Vec<_> = g.iter().map(|x| x.1.len()).collect();
                    let ids: Vec<_> = g.iter().flat_map(|x| x.1.iter().map(|&(t, _)| t as i32)).collect();
                    let mut h = dev.lock().unwrap().nemo_iq_rows(&ups, &counts, Some(&ids), lat)?;
                    h.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    dev.lock().unwrap().nemo_iq_rows(&downs, &counts, None, &h)
                };
                let rows = exact_iq.then(iq_rows).flatten();
                R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                if let Some(y) = rows {
                    let uses = g.iter().flat_map(|x| x.1.iter());
                    for (&(t, kk), row) in uses.zip(y.chunks_exact(nl)) {
                        let w = sels[t][kk].1;
                        for (a, b) in sums[t].iter_mut().zip(row) { *a += w * b; }
                    }
                    i = j;
                    continue;
                }
                match got {
                    Some(y) => {
                        if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                            // The same group on the CPU, to compare the GPU kernel with.
                            let mut want = vec![0f32; nt * nl];
                            for x in g {
                                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                                let mut h = matvec_rows(&up, &xs);
                                h.iter_mut().for_each(|v| *v = relu_sqr(*v));
                                let o = matvec_rows(&down, &h.chunks_exact(up.rows).collect::<Vec<_>>());
                                for (&(t, kk), d) in x.1.iter().zip(o.chunks_exact(nl)) { for (a, b) in want[t * nl..(t + 1) * nl].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                            }
                            let num: f32 = want.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
                            let den: f32 = want.iter().map(|a| a * a).sum();
                            eprintln!("CHECK group of {} experts: relu2_chunk vs CPU rel err {:.3e}", g.len(), (num / den).sqrt());
                        }
                        for (s, y) in sums.iter_mut().zip(y.chunks_exact(nl)) { for (a, b) in s.iter_mut().zip(y) { *a += b; } }
                    }
                    None => {
                        if self.device_moe { cpu_fallback(EXPERTS); }
                        let outs: Vec<Vec<f32>> = g.par_iter().map(|x| {
                            let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                            let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                            let mut y = matvec_rows(&up, &xs);
                            y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                            matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                        }).collect();
                        for (x, dy) in g.iter().zip(&outs) {
                            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) { for (a, b) in sums[t].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                        }
                    }
                }
                i = j;
            }
            sums
        };
        let cpu_outs = || -> Vec<Vec<f32>> {
            let t = std::time::Instant::now();
            let r: Vec<Vec<f32>> = cpu_exs.par_iter().map(|x| {
                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                let mut y = matvec_rows(&up, &xs);
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
            }).collect();
            CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            r
        };
        let t_join = std::time::Instant::now();
        // The GPU loop stays on this thread (its staging memcpy is the bottleneck and ran 10% slower on a pool worker);
        // the CPU experts run on the pool from a helper thread.
        let (mut sums, cpu_outs) = std::thread::scope(|sc| {
            let h = sc.spawn(cpu_outs);
            let sums = sums_gpu();
            (sums, h.join().expect("nemochonk: CPU experts"))
        });
        JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // The CPU experts' contributions are added after the GPU groups.
        for (x, dy) in cpu_exs.iter().zip(&cpu_outs) {
            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) {
                let w = sels[t][kk].1;
                for (a, b) in sums[t].iter_mut().zip(d) { *a += w * b; }
            }
        }
        let shared = shared.unwrap_or_else(|| matvec_rows(down_sh, &sh_act.chunks_exact(down_sh.cols).collect::<Vec<_>>()));
        (sums, shared)
    }

    /// Latent MoE: routing on `routed`, experts on its 768-wide projection, the shared expert on `curs`.
    fn moe(&self, il: usize, curs: &[Vec<f32>], routed: &[Vec<f32>]) -> Vec<Vec<f32>> { self.moe_pre(il, curs, routed, None, false) }

    /// `moe` with the fused projections (logits, latent, shared down rows) already done on the device when `pre` is given.
    fn moe_pre(&self, il: usize, curs: &[Vec<f32>], routed: &[Vec<f32>], pre: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>, tail: bool) -> Vec<Vec<f32>> {
        self.moe_layer(&self.layers[il], il, curs, routed, pre, tail)
    }

    /// `moe_pre` on `layer`: the trunk's `self.layers[il]`, or the MTP draft block at `il = cfg.n_layer`.
    fn moe_layer(&self, layer: &Layer<'a>, il: usize, curs: &[Vec<f32>], routed: &[Vec<f32>], pre: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>, tail: bool) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_exps, down_exps, up_sh, down_sh, .. })) = &layer.ffn else { unreachable!() };
        let cfg = &self.cfg;
        let (nl, nt) = (cfg.latent, curs.len());
        let rs = rows_of(routed);
        // The router, the latent projection and the shared expert's up read inputs that are all ready: one round trip.
        let t_m = std::time::Instant::now();
        let cs = rows_of(curs);
        // One token (decode, no dump): the shared expert's down joins the same round trip, so the grouped expert call below
        // is the only other one. A prompt chunk (no dump) does the same for the whole chunk (`nemo_moe_chunk_in`).
        // `STRATA_NEMO_NOFUSE=1` keeps the separate trips.
        let flat = |v: &[Vec<f32>]| v.iter().flat_map(|r| r.iter().copied()).collect::<Vec<f32>>();
        let fused: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = if pre.is_some() { pre } else if self.device_moe && !self.dumping() && std::env::var_os("STRATA_NEMO_NOFUSE").is_none() {
            let dev = || crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap());
            if nt == 1 && nt < gpu_moe_min() {
                dev().and_then(|d| d.nemo_moe_in(gate_inp, lat_down, up_sh, down_sh, &routed[0], &curs[0], RELU_CLAMP))
            } else if nt > 1 {
                let (xr, xc) = (flat(routed), flat(curs));
                let got = dev().and_then(|d| d.nemo_moe_chunk_in(gate_inp, lat_down, up_sh, down_sh, &xr, &xc, nt, RELU_CLAMP));
                if got.is_none() { cpu_fallback(MOE_IN); }
                got
            } else { None }
        } else { None };
        let (logits, lat, sh_act, pre_shared) = match fused {
            Some((lg, la, sh)) => {
                if nt > 1 && std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                    // The same inputs through the host path, to compare the device chunk with.
                    let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                    let (wl, wla, want_sh) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                    let mut ha = want_sh;
                    ha.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    let wsh = matvec_rows(down_sh, &ha.chunks_exact(down_sh.cols).collect::<Vec<_>>());
                    let rel = |a: &[f32], b: &[f32]| {
                        let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
                        (n / d.max(1e-30)).sqrt()
                    };
                    eprintln!("CHECK shared expert layer {il}: rel err {:.3e}", rel(&sh, &wsh));
                    eprintln!("CHECK moe proj layer {il}: logits {:.3e} latent {:.3e}", rel(&lg, &wl), rel(&la, &wla));
                }
                (lg, la, Vec::new(), Some(sh))
            }
            None => {
                let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                let (logits, lat, mut sh_act) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                sh_act.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                (logits, lat, sh_act, None)
            }
        };
        M_PROJ_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() && nt == 1 { self.tr("ffn_moe_logits", il as i32, &logits); }
        let (sels, by_e) = self.select_layer(layer, il, &logits);
        let big = nt >= gpu_moe_min() && crate::deepseek::mat::dev_info().is_some();
        let (sums, shared): (Vec<Vec<f32>>, Vec<f32>) = if big {
            self.moe_experts_chunk(&by_e, &sels, &lat, &sh_act, up_exps, down_exps, down_sh, pre_shared)
        } else {
            // Where each expert runs: the ones in VRAM on the GPU (one round trip for the ups, one for the downs), the
            // others on the CPU from the mapped file, both at once. `cached_expert` fills free expert-cache room
            // and never evicts.
            let mut exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter()
                .map(|(&e, uses)| { let (up, down) = self.cached_expert(up_exps, down_exps, e); (e, uses, up, down) }).collect();
            let resident = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu.is_some() && x.3.gpu.is_some();
            HITS[0].fetch_add(exs.iter().filter(|x| resident(x)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // The cache follows what the text routes to: the most used of the experts that missed may take the slots of
            // a less used resident one (`Dev::admit`, one expert a layer at most). `STRATA_NEMO_NOADMIT=1` and
            // `--fixed-experts` turn it off.
            if self.admits() && let Some(d) = crate::deepseek::mat::dev::get() {
                let mut d = d.lock().unwrap();
                let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
                let miss: Vec<usize> = (0..exs.len()).filter(|&i| !resident(&exs[i])).collect();
                let cands: Vec<_> = miss.iter().map(|&i| [mat(exs[i].2), mat(exs[i].3)]).collect();
                if let Some(c) = d.admit(&cands) {
                    let x = &mut exs[miss[c]];
                    for m in [&mut x.2, &mut x.3] { m.gpu = d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0); }
                    ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let gather = |uses: &Vec<(usize, usize)>| -> Vec<f32> { uses.iter().flat_map(|&(t, _)| lat[t * nl..(t + 1) * nl].iter().copied()).collect() };
            if let Some(shared) = pre_shared {
                // The experts in VRAM run as one grouped pair of GEMMs, the others on the CPU at the same time.
                let g: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| resident(x)).collect();
                let c: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| !resident(x)).collect();
                let cpu_run = |list: &[&(usize, &Vec<(usize, usize)>, Mat, Mat)]| -> Vec<Vec<f32>> {
                    list.par_iter().map(|x| {
                        let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                        let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                        let mut y = matvec_rows(&up, &xs);
                        y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                        matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                    }).collect()
                };
                let (ups, downs): (Vec<Mat>, Vec<Mat>) = g.iter().map(|x| (x.2, x.3)).unzip();
                let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                let tail_dev = tail && nt == 1 && !g.is_empty() && std::env::var_os("STRATA_NEMO_NOTAIL_DEV").is_none()
                    && self.ndev.is_some() && lat_up.gpu.is_some() && lat_up.gpu != Some(crate::deepseek::mat::dev::STAGED);
                let t_join = std::time::Instant::now();
                let (gsum, cpu_out) = rayon::join(|| {
                    let t = std::time::Instant::now();
                    let r = if g.is_empty() { Some(vec![0f32; nt * nl]) } else if tail_dev && let Some(d) = crate::deepseek::mat::dev::get()
                        && d.lock().unwrap().relu2_stream_host_out(&ups, &downs, &pairs, &lat, cfg.n_used, RELU_CLAMP, &self.ndev.as_ref().unwrap().sums).is_some() {
                        Some(vec![]) // sum queued on the device; CPU experts will be added there
                    } else {
                        if card_prompt() { crate::deepseek::mat::relu2_stream(&ups, &downs, &pairs, &vec![0; ups.len()], &lat, cfg.n_used, RELU_CLAMP) }
                        else { crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, &lat, cfg.n_used, RELU_CLAMP) }
                    };
                    GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    r
                }, || { let t = std::time::Instant::now(); let r = cpu_run(&c); CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); r });
                JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                // A grouped call the GPU refused (a scaled matrix, no room): those experts run on the CPU after all.
                let on_card = tail_dev && gsum.as_ref().is_some_and(Vec::is_empty);
                let (mut sums, extra): (Vec<Vec<f32>>, Vec<Vec<f32>>) = match gsum {
                    Some(v) if on_card => { debug_assert!(v.is_empty()); (vec![vec![0f32; nl]; nt], vec![]) },
                    Some(v) => (v.chunks_exact(nl).map(|c| c.to_vec()).collect(), vec![]),
                    None => (vec![vec![0f32; nl]; nt], cpu_run(&g)),
                };
                // The CPU experts of a token are added in its selection order.
                let mut add: Vec<Vec<(usize, &[f32])>> = vec![vec![]; nt];
                let cpu_list: Vec<&&(usize, &Vec<(usize, usize)>, Mat, Mat)> = if extra.is_empty() { c.iter().collect() } else { c.iter().chain(g.iter()).collect() };
                let outs = cpu_out.iter().chain(extra.iter());
                for (x, dy) in cpu_list.iter().zip(outs) {
                    for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { add[t].push((k, d)); }
                }
                for (t, a) in add.iter_mut().enumerate() {
                    a.sort_by_key(|x| x.0);
                    for &(k, d) in a.iter() { let w = sels[t][k].1; for j in 0..nl { sums[t][j] += w * d[j]; } }
                }
                if on_card {
                    self.ndev.as_ref().unwrap().ffn_moe_tail(&crate::deepseek::mat::dev::get().unwrap().lock().unwrap(), il, lat_up, &sums[0], &shared, cfg.eps)
                        .expect("nemochonk: MoE tail on the card");
                    return vec![]; // the stream write is already queued
                }
                return self.moe_finish_layer(layer, sums, shared, nt);
            }
            // The shared expert's down rides in the round trip of the routed downs.
            let gpu_side = || -> (Vec<Vec<f32>>, Vec<f32>) {
                let t = std::time::Instant::now();
                let r = (|| {
                let g: Vec<_> = exs.iter().filter(|x| resident(x)).collect();
                let x: Vec<f32> = g.iter().flat_map(|x| gather(x.1)).collect();
                let mut y = if g.is_empty() { vec![] } else { matvec_rows_many(&g.iter().map(|x| (x.2, x.1.len())).collect::<Vec<_>>(), &x) };
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                y.extend_from_slice(&sh_act);
                let mut jobs: Vec<(Mat, usize)> = g.iter().map(|x| (x.3, x.1.len())).collect();
                jobs.push((*down_sh, nt));
                let d = matvec_rows_many(&jobs, &y);
                let mut at = 0;
                let outs = g.iter().map(|x| { at += x.1.len() * nl; d[at - x.1.len() * nl..at].to_vec() }).collect();
                (outs, d[at..].to_vec())
                })();
                GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let cpu_side = || -> Vec<Vec<f32>> {
                let t = std::time::Instant::now();
                let c: Vec<_> = exs.iter().filter(|x| !resident(x)).collect();
                let r = c.par_iter().map(|x| {
                    let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                    // An expert with only one matrix in VRAM runs wholly on the CPU: its GPU half would cost a round trip.
                    let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let t_join = std::time::Instant::now();
            let ((mut a, shared), mut b) = rayon::join(gpu_side, cpu_side);
            JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let (mut a, mut b) = (a.drain(..), b.drain(..));
            let res: Vec<Vec<f32>> = exs.iter().map(|x| if resident(x) { a.next().unwrap() } else { b.next().unwrap() }).collect();
            let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
            for (x, dy) in exs.iter().zip(&res) {
                for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
            }
        // The experts of a token are summed in its selection order.
        let sums: Vec<Vec<f32>> = (0..nt).map(|t| {
            let mut sum = vec![0f32; nl];
            for (d, &(_, w)) in ds[t].iter().zip(&sels[t]) { for j in 0..nl { sum[j] += w * d[j]; } }
            sum
        }).collect();
        (sums, shared)
        };
        self.moe_finish_layer(layer, sums, shared, nt)
    }

    /// Per token of MoE layer `il`: the experts with the best sigmoid score plus bias, weighted by the plain score; and
    /// per expert its (token, slot) uses.
    #[allow(clippy::type_complexity)]
    fn select(&self, il: usize, logits: &[f32]) -> (Vec<Vec<(usize, f32)>>, std::collections::BTreeMap<usize, Vec<(usize, usize)>>) {
        self.select_layer(&self.layers[il], il, logits)
    }

    /// `select` on `layer`: the trunk's `self.layers[il]`, or the MTP draft block at `il = cfg.n_layer`.
    fn select_layer(&self, layer: &Layer<'a>, il: usize, logits: &[f32]) -> (Vec<Vec<(usize, f32)>>, std::collections::BTreeMap<usize, Vec<(usize, usize)>>) {
        let Some((_, _, Ffn::Moe { bias, .. })) = &layer.ffn else { unreachable!() };
        let cfg = &self.cfg;
        let ne = cfg.n_expert;
        let t_route = std::time::Instant::now();
        let sels: Vec<Vec<(usize, f32)>> = logits.par_chunks_exact(ne).map(|lg| {
            let probs: Vec<f32> = lg.iter().map(|&x| sigmoid(x)).collect();
            let idx = top_experts(&probs, bias, cfg.n_used);
            let mut w: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
            if cfg.weights_norm {
                let sum = w.iter().sum::<f32>().max(6.103515625e-5);
                for x in &mut w { *x /= sum; }
            }
            for x in &mut w { *x *= cfg.weights_scale; }
            idx.into_iter().zip(w).collect()
        }).collect();
        if self.dumping() {
            // Expert ids as i32, like llama.cpp's `ffn_moe_topk`.
            let ids: Vec<f32> = sels.iter().flat_map(|s| s.iter().map(|x| f32::from_bits(x.0 as u32))).collect();
            self.tr("ffn_moe_topk", il as i32, &ids);
        }
        let by_e = Self::by_expert(&sels);
        ROUTE_NS.fetch_add(t_route.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        (sels, by_e)
    }

    /// Per expert its (token, slot) uses, in token order.
    fn by_expert(sels: &[Vec<(usize, f32)>]) -> std::collections::BTreeMap<usize, Vec<(usize, usize)>> {
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() {
            for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
        }
        by_e
    }

    /// The router of MoE layer `il` for a prompt chunk on the card, queued before the mixer (its input, `c.routed`, is
    /// ready then): the choice (`select`'s) goes to `c.ids` and on to `c.host`, submitted with a mark the FFN waits for
    /// (`moe_chunk_dev`). None (the FFN reads the logits back and the host chooses) on a layer without experts, without
    /// host-mapped memory, or when the router is not in VRAM.
    fn route_chunk_dev(&self, il: usize, d: &crate::deepseek::mat::dev::Dev, nd: &super::dev::NemoDev, c: &super::dev::ChunkDev, nt: usize) -> Option<crate::backend::HostSignal> {
        let Some((_, _, Ffn::Moe { gate_inp, .. })) = &self.layers[il].ffn else { return None };
        let cfg = &self.cfg;
        if !cfg.weights_norm || self.dumping() { return None; }
        let (host, _) = c.host.as_ref()?;
        let bias = nd.layers[il].ffn.as_ref()?.bias.as_ref()?;
        let k = cfg.n_used;
        let (ids, wts) = (c.ids.addr(), c.ids.addr() + 4 * (k * c.cap) as u64);
        d.nemo_route_chunk_dev(gate_inp, bias.addr(), c.routed.addr(), nt, k, cfg.weights_scale, c.logits.addr(), ids, wts)?;
        let be = &d.parts[0].be;
        be.dtod(&c.ids, 0, host, 0, 4 * nt * k).ok()?;
        be.dtod(&c.ids, 4 * k * c.cap, host, 4 * k * c.cap, 4 * nt * k).ok()?;
        be.kick_signal().ok()?
    }

    /// The prompt's hold on the expert cache (`Lend`), taken by its first on-card chunk. Each MoE layer keeps the
    /// same number of its most recently used experts whose two matrices have VRAM slots, as many as leave room for
    /// two layers' staging of the experts off the card; the other slots are lent (`Dev::lend`). None (the experts
    /// stream through the three slots) with more than one GPU, when that room cannot be found,
    /// or when an off-card expert has no home in the arena (`--arena`) to copy from.
    fn lend_begin(&self, nt: usize) -> Option<Lend> {
        use crate::deepseek::mat::dev;
        if self.dumping() { return None; }
        let (cfg, ne) = (&self.cfg, self.cfg.n_expert);
        let mut d = dev::get()?.lock().unwrap();
        if d.parts.len() != 1 { return None; }
        let mut moe = vec![None; cfg.n_layer];
        let mut mats: Vec<Vec<(Mat, Mat)>> = vec![];
        for il in 0..cfg.n_layer {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn else { continue };
            moe[il] = Some(mats.len());
            mats.push((0..ne).map(|e| (up_exps.expert_host(e, ne), down_exps.expert_host(e, ne))).collect());
        }
        if mats.is_empty() { return None; }
        // The staging's places serve every layer in turn, so they are as large as the largest layer's experts: a file can
        // mix types from layer to layer.
        let size = |f: fn(&(Mat, Mat)) -> usize| mats.iter().map(|l| f(&l[0]).next_multiple_of(256)).max().unwrap_or(0);
        let (ub, db) = (size(|e| e.0.data.len()), size(|e| e.1.data.len()));
        let slot = ub + db;
        // The cache's slots live in an arena whose end the prompt borrows; without one (no --arena, an expert without
        // a home in it, another backend, a device without memory in portions) nothing is lent.
        if !self.homed || !crate::deepseek::mat::dev::tier_planned() || !d.tier_open(if ub == db { ub } else { slot }) { return None; }
        // A chunk before may have streamed its experts through slots: their room goes to the loan.
        d.free_stream_slots();
        // Per MoE layer its experts with both matrices in VRAM, most recently used first.
        let res: Vec<Vec<(u64, usize, u64, u64)>> = mats.iter().map(|l| {
            let mut v: Vec<_> = l.iter().enumerate().filter_map(|(e, (u, dn))| {
                let ((a, pu), (b, pd)) = (d.slot_of(u.data)?, d.slot_of(dn.data)?);
                Some((a.max(b), e, pu, pd))
            }).collect();
            v.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            v
        }).collect();
        // The staging (two places a layer for each of the most experts off the card in a layer) takes the lent slots
        // first, and the lent slots it does not take are freed. The new staging and the prompt's buffers must fit in
        // the room this process has left with that: the chunk's rows (`ChunkDev`, unless they are there), the
        // scratch of the recurrent layers and the one the indexer and the routed experts share
        // (`Dev::prepare_nemo_chunk`), what the K/V and indexer
        // rows on the card grow by to the prompt's end (the rows they hold, such as a follow-up turn's, count in the
        // heap's usage already), and a margin.
        const MARGIN: usize = 256 << 20;
        let room = d.room_left();
        let (tier_free, edge) = (d.tier_free(), d.tier_portion());
        let gdp = 4 * nt * crate::deepseek::mat::nemo_gdp_floats(cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let rows = if self.cdev.as_ref().is_some_and(|c| c.cap >= nt) { 0 } else {
            super::dev::ChunkDev::bytes(cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used, nt)
        };
        let scr = self.chunk_scratch(&d, nt, self.prompt_end);
        let mut cards = self.trunk_rows(self.prompt_end);
        cards.extend(self.draft_rows(self.prompt_end));
        let kv = d.rows_growth(&cards);
        let need = rows + gdp + scr + kv + MARGIN;
        let maxr = res.iter().map(|v| v.len()).max().unwrap_or(0);
        let mut nearest = (usize::MAX, 0usize);  // the smallest shortfall, at which number of kept experts
        let plan = (0..=maxr).rev().find_map(|keep| {
            let most = ne - res.iter().map(|v| v.len().min(keep)).min().unwrap_or(0);
            let lent: usize = res.iter().zip(&mats).map(|(v, l)| v.len().saturating_sub(keep) * (l[0].0.data.len() + l[0].1.data.len())).sum();
            // The staging takes arena slots; the prompt's buffers take the card's own room and that of the arena's end,
            // which goes back to the driver in whole portions (`edge`).
            // What the arena cannot hold of the staging (a cache smaller than two layers' experts) comes from the card.
            let (free, stage) = (tier_free + lent, 2 * most * slot);
            let short = (stage.saturating_sub(free) + need).saturating_sub(room + free.saturating_sub(stage + edge));
            if short < nearest.0 { nearest = (short, keep); }
            (short == 0).then_some((keep, most))
        });
        let Some((keep, most)) = plan else {
            crate::detail!("nemochonk: {nt}-token prompt chunks need {} MiB more than the {} MiB left beside the expert cache's staging ({} experts a layer kept)",
                nearest.0 >> 20, room >> 20, nearest.1);
            return None;
        };
        // The matrices the staging takes, per layer the experts not kept in ascending order.
        let ms: Vec<&[u8]> = res.iter().zip(&mats).flat_map(|(v, l)| {
            let kept: std::collections::HashSet<usize> = v.iter().take(keep).map(|x| x.1).collect();
            (0..ne).filter(move |e| !kept.contains(e)).flat_map(move |e| [l[e].0.data, l[e].1.data])
        }).collect();
        let lend: Vec<&[u8]> = res.iter().zip(&mats).flat_map(|(v, l)| v.iter().skip(keep).flat_map(move |x| [l[x.1].0.data, l[x.1].1.data])).collect();
        let lent = d.lend(&lend);
        let lent_bytes: usize = lent.iter().map(|x| x.0).sum();
        // The lent slots go back to the arena and the kept experts move to its start, so the staging takes the
        // lowest slots after them and the portions behind go back to the driver, for the prompt's buffers.
        d.lent_free();
        let moved = d.compact();
        let mut spare = vec![];
        let mut place = |n: usize, d: &dev::Dev| -> Option<u64> {
            let b = d.slot_alloc(n).or_else(|| d.parts[0].be.alloc(n).ok())?;
            let a = b.addr();
            spare.push(b);
            Some(a)
        };
        let places: Option<Vec<(u64, u64)>> = (0..2 * most).map(|_| Some((place(ub, &d)?, place(db, &d)?))).collect();
        let back = |d: &mut dev::Dev| { unsafe { d.restore(&[], false) }; };
        let Some(places) = places else { drop(spare); back(&mut d); return None };
        let end = d.tier_give_back(usize::MAX);
        // Per layer: the kept experts' slots, the others' places in the staging half of the layer, filled from the arena.
        let mut at = vec![vec![(0u64, 0u64); ne]; mats.len()];
        let mut want: Vec<(usize, usize, u64, usize)> = vec![];  // (layer, expert, staging address, side)
        for m in 0..mats.len() {
            let kept: std::collections::HashMap<usize, (u64, u64)> = res[m].iter().take(keep)
                .map(|x| (x.1, (d.slot_of(mats[m][x.1].0.data).map_or(x.2, |s| s.1), d.slot_of(mats[m][x.1].1.data).map_or(x.3, |s| s.1)))).collect();
            let mut k = 0;
            for e in 0..ne {
                if let Some(&a) = kept.get(&e) { at[m][e] = a; continue; }
                let a = places[(m & 1) * most + k];
                at[m][e] = a;
                want.push((m, e, a.0, 0));
                want.push((m, e, a.1, 1));
                k += 1;
            }
        }
        let mut copies = vec![vec![]; mats.len()];
        for (&(m, e, dst, _), mm) in want.iter().zip(&ms) { copies[m].push((mm.as_ptr() as usize, mm.len(), dst, e)); }
        crate::detail!("nemochonk: the prompt borrows {:.2} GiB of the expert cache ({:.2} GiB of kept experts moved to the arena's start): {keep} experts a layer stay in VRAM, the staging holds 2 x {most} ({:.2} GiB), the arena's end leaves {:.2} GiB for the prompt's buffers",
            lent_bytes as f64 / (1u64 << 30) as f64, moved as f64 / (1u64 << 30) as f64, (2 * most * slot) as f64 / (1u64 << 30) as f64, end as f64 / (1u64 << 30) as f64);
        let n = mats.len();
        let mut had = vec![vec![false; ne]; n];
        for (h, v) in had.iter_mut().zip(&res) { for x in v { h[x.1] = true; } }
        Some(Lend { spare, moe, at, copies, copied: vec![0; n], done: [0; 2], uses: vec![vec![0; ne]; n], had })
    }

    /// The prompt's hold on the expert cache (`lend_begin`), unless it has one.
    fn lend_plan(&self, nt: usize) {
        let mut g = self.lend.lock().unwrap();
        if g.is_none() {
            let t = std::time::Instant::now();
            *g = self.lend_begin(nt);
            self.ways.lock().unwrap().begun = t.elapsed().as_secs_f64();
        }
    }

    /// The start of an on-card prompt chunk: with the expert cache on loan, the copies of the first two MoE layers (none
    /// where a layer's follow its routing, `routed`). The
    /// chunk before ended with a wait for the card, so both staging halves are free.
    fn lend_issue(&self, routed: bool) {
        let mut g = self.lend.lock().unwrap();
        let Some(l) = g.as_mut() else { return };
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let be = &d.parts[0].be;
        let m = be.main_mark().expect("nemochonk: chunk submit");
        l.done = [m, m];
        for i in 0..if routed { 0 } else { l.copies.len().min(2) } { Self::issue(&**be, l, i, |_| true).expect("nemochonk: chunk staging"); }
    }

    /// The copy of MoE layer `m`'s off-card experts that `take` names into its staging half, on the transfer queue after the last
    /// reader of that half (Basalt's `issue`).
    fn issue(be: &dyn crate::backend::Backend, l: &mut Lend, m: usize, take: impl Fn(usize) -> bool) -> anyhow::Result<()> {
        be.side_waits(l.done[m & 1])?;
        // SAFETY: slices of the model's experts in `_homes`, which outlive its loan.
        let copies: Vec<(&[u8], u64)> = l.copies[m].iter().filter(|x| take(x.3)).map(|&(p, n, to, _)| (unsafe { std::slice::from_raw_parts(p as *const u8, n) }, to)).collect();
        be.htod_side_many(&copies)?;
        l.copied[m] = be.side_mark()?;
        Ok(())
    }

    /// Free the buffers of a prompt's chunks (`ChunkDev`, `Dev::prepare_nemo_chunk`).
    fn drop_chunk(&mut self) {
        self.chunk_stays = false;
        let Some(dv) = crate::deepseek::mat::dev::get() else { return };
        let d = dv.lock().unwrap();
        let _ = d.parts[0].be.sync();
        self.cdev = None;
        self.kvh = None;
        d.finish_nemo_chunk();
        if self.homed { d.free_stream_slots(); }
    }

    /// The end of a prompt, when decode resumes: the prompt's buffers are freed (`drop_chunk`; those of a chunk without a
    /// loan stay, `chunk_stays`), the lent slots get their experts back, then the budget's room that is left takes the experts the prompt
    /// routed most tokens to (`Dev::restore`).
    fn lend_end(&mut self) {
        let l = self.lend.lock().unwrap().take();
        if l.is_some() || self.cdev.is_some() && !self.chunk_stays { self.drop_chunk(); }
        let Some(l) = l else { return };
        let Some(dv) = crate::deepseek::mat::dev::get() else { return };
        let t = std::time::Instant::now();
        let mut d = dv.lock().unwrap();
        let Lend { spare, moe, uses, .. } = l;
        let mut order: Vec<(u32, usize, usize)> = vec![];
        for (il, m) in moe.iter().enumerate() {
            let Some(m) = *m else { continue };
            order.extend(uses[m].iter().enumerate().filter(|x| *x.1 > 0).map(|(e, &u)| (u, il, e)));
        }
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        // `--fixed-experts`: the placement stays the one `hold_experts` settled, whatever this prompt used.
        if self.held { order = self.held_set.iter().map(|&(il, e)| (0, il, e)).collect(); }
        let ne = self.cfg.n_expert;
        let mut fill = vec![];
        for &(_, il, e) in &order {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn else { continue };
            for m in [up_exps.expert_host(e, ne), down_exps.expert_host(e, ne)] { fill.push((m.data.as_ptr() as usize, m.data.len(), m.ty, m.rows, m.cols, m.scale)); }
        }
        // The staging's slots go back to the arena first: the lent experts and the fill take the lowest free ones.
        let _ = d.parts[0].be.sync();
        drop(spare);
        // SAFETY: the lent and the listed matrices are this model's, whose file stays mapped while it lives.
        let mut n = unsafe { d.restore(&fill, self.held) };
        // Experts of several sizes leave gaps that some no longer fit in. A settled placement is then packed anew: all of it
        // out of the arena and in again, one after the other.
        if self.held {
            // SAFETY: as above.
            let ms: Vec<&[u8]> = fill.iter().map(|f| unsafe { std::slice::from_raw_parts(f.0 as *const u8, f.1) }).collect();
            if ms.iter().any(|m| !d.resident(m)) {
                d.lend(&ms);
                d.lent_free();
                n += unsafe { d.restore(&fill, self.held) };
            }
        }
        drop(d);
        let mut w = self.ways.lock().unwrap();
        let took = w.begun + t.elapsed().as_secs_f64();
        w.ways.loan_took(took);
        crate::detail!("nemochonk: the expert cache takes back its slots after the prompt: {:.2} GiB copied in, {:.0} ms", n as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f64() * 1e3);
    }

    /// Leave `bytes` of the card to something beside the model for a while (the image encoder): the least recently used
    /// experts go until the room is there. `take_back` ends that; no prompt or token may run before.
    pub fn make_way(&mut self, bytes: usize) {
        self.lend_end();
        let Some(room) = crate::deepseek::mat::dev::opened().map(|d| d.lock().unwrap().room_left()) else { return };
        if room < bytes { self.give_up(bytes - room); }
    }

    /// The matrices of the routed experts with a slot on the card: last use, and what `Dev::restore` takes.
    fn matrices_on_card(&self, d: &crate::deepseek::mat::dev::Dev) -> Vec<(u64, (usize, usize, crate::quant::GgmlType, usize, usize, f32))> {
        let ne = self.cfg.n_expert;
        self.layers.iter().filter_map(|l| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some([up_exps, down_exps]), _ => None }).flatten()
            .flat_map(|m| (0..ne).map(move |e| m.expert_host(e, ne)))
            .filter_map(|m| Some((d.slot_of(m.data)?.0, (m.data.as_ptr() as usize, m.data.len(), m.ty, m.rows, m.cols, m.scale)))).collect()
    }

    /// Which expert matrices are on the card, by address, for tests.
    #[doc(hidden)]
    pub fn experts_on_card(&self) -> std::collections::BTreeSet<usize> {
        crate::deepseek::mat::dev::opened().map_or_else(Default::default, |d| self.matrices_on_card(&d.lock().unwrap()).iter().map(|x| x.1.0).collect())
    }

    /// Free at least `bytes` of the expert cache on the card, as a prompt borrows it (`Lend`), until `take_back`.
    #[doc(hidden)]
    pub fn give_up(&mut self, bytes: usize) {
        self.flush_route();
        let Some(dv) = crate::deepseek::mat::dev::opened() else { return };
        let mut d = dv.lock().unwrap();
        if d.parts.len() != 1 { return; }
        d.free_stream_slots();
        let mut old = self.matrices_on_card(&d);
        // SAFETY: matrices of this model, whose file stays mapped while it lives.
        let data = |x: &(usize, usize, crate::quant::GgmlType, usize, usize, f32)| unsafe { std::slice::from_raw_parts(x.0 as *const u8, x.1) };
        old.sort_unstable_by_key(|x| x.0);
        let edge = d.tier_portion();
        self.away = Some(if edge > 0 {
            // The arena's end goes back to the driver in whole portions.
            let want = (bytes + edge).saturating_sub(d.tier_free());
            let mut sum = 0;
            let lend: Vec<&[u8]> = old.iter().map(|x| data(&x.1)).take_while(|m| { let more = sum < want; sum += m.len(); more }).collect();
            d.lend(&lend);
            d.lent_free();
            d.compact();
            (d.tier_give_back(usize::MAX), vec![])
        } else {
            // A buffer a matrix, or a few chunks of them: they are freed, and the budget with them until `take_back`.
            let freed = d.release(0, bytes);
            (freed, old.iter().rev().filter(|x| !d.resident(data(&x.1))).copied().collect())
        });
    }

    /// The experts `make_way` moved out come back.
    pub fn take_back(&mut self) {
        let Some(dv) = crate::deepseek::mat::dev::opened() else { return };
        let Some((freed, gone)) = self.away.take() else { return };
        let mut d = dv.lock().unwrap();
        // SAFETY: the matrices are this model's, whose file stays mapped while it lives.
        unsafe { if d.tier_portion() > 0 { d.restore(&[], self.held); } else { d.unrelease(freed, &gone); } }
    }

    /// The latent sums of a MoE layer: normed, projected back up, and the shared expert's rows added.
    fn moe_finish(&self, il: usize, sums: Vec<Vec<f32>>, shared: Vec<f32>, nt: usize) -> Vec<Vec<f32>> {
        self.moe_finish_layer(&self.layers[il], sums, shared, nt)
    }

    /// `moe_finish` on `layer`: the trunk's `self.layers[il]`, or the MTP draft block at `il = cfg.n_layer`.
    fn moe_finish_layer(&self, layer: &Layer<'a>, sums: Vec<Vec<f32>>, shared: Vec<f32>, nt: usize) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { lat_up, routed_norm, down_sh, .. })) = &layer.ffn else { unreachable!() };
        let (cfg, nl) = (&self.cfg, self.cfg.latent);
        debug_assert_eq!(sums.len(), nt);
        let mut latent: Vec<Vec<f32>> = sums.iter().map(|sum| {
            let mut out = vec![0f32; nl];
            rms_norm_w(sum, routed_norm, cfg.eps, &mut out);
            out
        }).collect();
        let t_m = std::time::Instant::now();
        let up = matvec_rows(lat_up, &rows_of(&latent));
        M_UP_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        latent.clear();
        up.chunks_exact(lat_up.rows).zip(shared.chunks_exact(down_sh.rows)).map(|(u, s)| u.iter().zip(s).map(|(a, b)| a + b).collect()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_sizes_and_reserves_follow_the_option() {
        let (auto, dynamic, fixed) = (Chunk::Unset, Chunk::Dynamic(16384), Chunk::Fixed);
        // (first size, smallest size) on the card's path, and elsewhere: without `--chunk N` always 1024 there.
        assert_eq!([auto, dynamic, fixed(4096), fixed(16384), fixed(0), Chunk::Dynamic(512)].map(|c| c.sizes(true)),
            [(8192, 1024), (16384, 1024), (4096, 4096), (16384, 16384), (1, 1), (512, 512)]);
        assert_eq!([auto, dynamic, fixed(4096)].map(|c| c.sizes(false)), [(1024, 1024), (1024, 1024), (4096, 4096)]);
        // What a load reserves where a prompt can borrow the expert cache, and where it cannot.
        let all = [auto, dynamic, Chunk::Dynamic(512), fixed(2048), fixed(16384), fixed(1 << 20)];
        assert_eq!(all.map(|c| c.reserved(true, 65536)), [8192, 1024, 512, 2048, 8192, 8192]);
        assert_eq!(all.map(|c| c.reserved(false, 65536)), [8192, 8192, 512, 2048, 16384, 65536]);
    }

    #[test]
    fn recurrent_prompt_groups_match_single_rows() {
        let (h, d, dv, nt) = (2, 128, 64, 37);
        let make = |n, f: f32| (0..n).map(|i| (i as f32 * f).sin() * 0.05).collect::<Vec<_>>();
        let mut a = make(h * d * dv, 0.012);
        let mut b = a.clone();
        let mixed = make(nt * h * (d + HOUSEHOLDER * (d + dv)), 0.01);
        let q = make(nt * h * d, 0.029);
        let k = make(nt * HOUSEHOLDER * h * d, 0.047);
        let decay = vec![0.95; nt * h];
        let beta = make(nt * HOUSEHOLDER * h, 0.031);
        let scale = 1.0 / (d as f32).sqrt();
        let want = scan_rows::<1>(&mut a, &mixed, &q, &k, &decay, &beta, h, d, dv, scale);
        let got = scan_rows::<32>(&mut b, &mixed, &q, &k, &decay, &beta, h, d, dv, scale);
        assert_eq!(got, want);
        assert_eq!(a, b);
    }

    #[test]
    fn router_matches_full_sort_at_ties() {
        let p: Vec<_> = (0..256).map(|i| (i * 13 % 16) as f32 / 16.0).collect();
        let b: Vec<_> = (0..256).map(|i| (i % 3) as f32 / 8.0).collect();
        let mut ids: Vec<usize> = (0..256).collect();
        ids.sort_by(|&i, &j| (p[j] + b[j]).total_cmp(&(p[i] + b[i])));
        for n in [0, 1, 8, 24, 255, 256] {
            assert_eq!(top_experts(&p, &b, n), ids[..n]);
        }
    }

    #[test]
    fn exact_fp8_repack_and_stored_mxfp8() {
        use crate::quant::GgmlType::*;
        let bf16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect() };
        let mut v = vec![1.0f32; 128];
        for i in 0..128 { v[i] = if i % 4 == 2 { 0.9 } else { 1.0 }; }
        let bytes = bf16(&v);  // two rows of 64 values
        assert_eq!(bytes.len(), 256);
        assert!(repack_fp8_bytes(&bytes).is_none(), "off the grid stays BF16");
        let mut on_grid = vec![1.0f32; 64];
        on_grid[3] = 0.5;
        let q = repack_fp8_bytes(&bf16(&on_grid)).expect("exact grid");
        assert_eq!(q.len(), 2 * 33);
        let mut y = vec![0f32; 64];
        crate::quant::dequant_row(MXFP8, &q, &mut y);
        assert_eq!(y, on_grid);
        let mut bad = vec![1.0f32; 128];
        bad[5] = f32::NAN;
        assert!(repack_fp8_bytes(&bf16(&bad)).is_none(), "a non-finite matrix stays BF16");
        // A stored MXFP8 matrix is not repacked (nor treated as BF16): it is used as stored.
        let stored = Mat { data: &q, ty: MXFP8, rows: 1, cols: 64, cpu: false, gpu: None, scale: 1.0 };
        assert!(repack_fp8("blk.0.attn_q.weight", &stored).is_none());
        assert!(MXFP8.gpu("vulkan") && !MXFP8.gpu("cuda") && !MXFP8.gpu("hip"));
        assert!(!gpu_ok(MXFP8, "cuda", false) && !gpu_ok(MXFP8, "hip", false) && gpu_ok(MXFP8, "vulkan", false));
    }

    #[test]
    fn f16_runs_as_a_plain_matrix_only() {
        use crate::quant::GgmlType::*;
        assert!(gpu_ok(F16, "vulkan", false) && gpu_ok(F16, "cuda", false));
        assert!(!gpu_ok(F16, "vulkan", true) && !gpu_ok(F16, "cuda", true), "F16 experts have no kernels");
        assert!(gpu_ok(MXFP4, "vulkan", true) && gpu_ok(MXFP4, "hip", true) && gpu_ok(MXFP4, "cuda", true));
        assert!(gpu_ok(BF16, "vulkan", true) && gpu_ok(Q4K, "cuda", true));
    }

    #[test]
    fn relu_clamp_squares_the_clamped_value() {
        assert_eq!(relu_sqr(-3.0), 0.0);
        assert!((relu_sqr(2.0) - (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2)).abs() < 1e-6);
        assert!(relu_sqr(1000.0) < 256.0 + 1e-3);
    }

    #[test]
    fn l2_norm_matches_llama_cpp() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn softplus_is_stable() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0);
        assert!(softplus(-50.0) > 0.0);
    }
}
