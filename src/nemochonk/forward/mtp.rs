//! The MTP head of NemoChonk (llama.cpp `llama_model_nemochonk::graph::build_mtp`). A row of the head joins the
//! embedding of token t+1 and the normed trunk row of token t (`eh_proj`), runs one attention layer with its own K/V and
//! indexer cache and one MoE FFN, and its logits guess token t+2. It has no stream mixing and no recurrent layer.
//!
//! The head's cache holds one row per trunk position. A row is added once the token after its position is known, so the
//! trunk row of the last fed token waits in `hs` until `draft` gets that token.
//!
//! A draft is checked by feeding the trunk the token and the draft together (`verify`). The recurrent state cannot be
//! cut back, so a copy of it after the token is kept, on the device when the trunk runs there. `rollback` goes back to
//! that copy, drops the draft's cache rows (`NemoModel::rows_drop`) and feeds the token that takes the draft's place.
use super::*;

/// Weights and cache of the head, a layer index after the trunk's last.
pub(super) struct Head<'a> {
    /// Attention and MoE FFN of the head, with no stream weights (`Hc` empty).
    pub layer: Layer<'a>,
    eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_norm: Vec<f32>,
    kv: Kv,
    /// Rows in `kv`: the head has run positions `0..done`.
    done: usize,
    /// Trunk rows of positions `done..` (the last fed token's is the last).
    hs: Vec<Vec<f32>>,
    /// The trunk row `draft` ran last, for `head_unrun`.
    last: Option<Vec<f32>>,
    snap: Option<Snap>,
    /// Drafts checked and accepted.
    pub drafts: (usize, usize),
    /// Trunk tokens seen before drafting starts (`STRATA_NEMO_MTP_MIN_CTX`, default 0).
    min_ctx: usize,
    /// The least probability of a draft worth checking (`STRATA_NEMO_MTP_MIN_P`, default 0.7).
    min_p: f32,
    /// Heap bytes of MXFP8 repacks the head's `Mat`s point into.
    _repacked: Vec<Box<[u8]>>,
}

/// The trunk after the first token of a `verify`: its position, and the recurrent layers unless the device keeps them.
struct Snap { p: usize, rec: Option<Vec<Rec>> }

/// The head's place in the sequence (`Checkpoint`): the rows of its cache and the trunk rows it has yet to run.
#[derive(Clone)]
pub(super) struct HeadAt { done: usize, hs: Vec<Vec<f32>> }

impl Head<'_> {
    pub fn reset(&mut self) {
        self.kv = Kv::default();
        (self.done, self.snap, self.last) = (0, None, None);
        self.hs.clear();
    }

    pub fn at(&self) -> HeadAt { HeadAt { done: self.done, hs: self.hs.clone() } }

    /// Back to `at`, taken since the last `reset`: the rows below `at.done` are as they were.
    pub fn restore(&mut self, at: &HeadAt, hd: usize, id: usize) {
        self.kv.truncate(at.done, hd, id);
        (self.done, self.snap, self.last) = (at.done, None, None);
        self.hs.clone_from(&at.hs);
    }
}

fn empty_hc() -> Hc { Hc { read: vec![], write: vec![], mix: vec![] } }

impl<'a> NemoModel<'a> {
    /// Load the head from `g`, the file of `--mtp-model` (or a main file that holds it): its block is `blk.{n_layer}`.
    pub fn attach_mtp(&mut self, g: &'a Gguf) -> Result<()> {
        let il = self.cfg.n_layer;
        anyhow::ensure!(g.tensors.contains_key(&format!("blk.{il}.nextn.eh_proj.weight")), "no MTP head (blk.{il}.nextn.eh_proj) in the file");
        let packs = std::cell::RefCell::new(Packs::default());
        let m = |n: &str| load(g, &format!("blk.{il}.{n}.weight"), &packs);
        let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let layer = Layer {
            attn_norm: v("attn_norm.weight")?,
            hc_attn: empty_hc(),
            mixer: Mixer::Attn {
                q: m("attn_q")?, k: m("attn_k")?, v: m("attn_v")?, o: m("attn_output")?,
                idx_k: m("indexer.attn_k")?, idx_q: m("indexer.attn_q_b")?, idx_w: m("indexer.proj")?,
                q_norm: (v("indexer.q_norm.weight")?, v("indexer.q_norm.bias")?),
                k_norm: (v("indexer.k_norm.weight")?, v("indexer.k_norm.bias")?),
            },
            ffn: Some((v("ffn_norm.weight")?, empty_hc(), Ffn::Moe {
                read_route: vec![], pre_norm: v("ffn_pre_exp_norm.weight")?,
                gate_inp: m("ffn_gate_inp")?, bias: v("exp_probs_b.bias")?,
                lat_down: m("ffn_latent_down")?, lat_up: m("ffn_latent_up")?, routed_norm: v("ffn_routed_norm.weight")?,
                up_exps: m("ffn_up_exps")?, down_exps: m("ffn_down_exps")?,
                up_sh: m("ffn_up_shexp")?, down_sh: m("ffn_down_shexp")?,
            })),
        };
        let min_ctx = std::env::var("STRATA_NEMO_MTP_MIN_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let min_p = std::env::var("STRATA_NEMO_MTP_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.7);
        let head = Head {
            layer,
            eh_proj: m("nextn.eh_proj")?,
            enorm: v("nextn.enorm.weight")?,
            hnorm: v("nextn.hnorm.weight")?,
            shared_norm: v("nextn.shared_head_norm.weight")?,
            kv: Kv::default(), done: 0, hs: vec![], last: None, snap: None, drafts: (0, 0),
            min_ctx, min_p,
            _repacked: packs.into_inner().boxes,
        };
        anyhow::ensure!(head.eh_proj.cols == 2 * self.cfg.n_embd && head.eh_proj.rows == self.cfg.n_embd, "MTP eh_proj is {}x{}", head.eh_proj.rows, head.eh_proj.cols);
        self.mtp = Some(head);
        // The head starts from whatever the trunk has seen: its cache is empty, so the trunk must too.
        anyhow::ensure!(self.toks.is_empty(), "attach_mtp: the model has run already");
        Ok(())
    }

    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    /// Whether the trunk has seen enough tokens for the head to draft (`STRATA_NEMO_MTP_MIN_CTX`).
    pub fn mtp_ready(&self) -> bool {
        self.mtp.as_ref().is_some_and(|h| self.toks.len() >= h.min_ctx)
    }

    /// Drafts checked and accepted so far.
    pub fn drafts(&self) -> (usize, usize) { self.mtp.as_ref().map_or((0, 0), |h| h.drafts) }

    /// Run the head over its first `rows` pending rows with the tokens that follow them (`next` after the last fed one).
    /// Logits of the last row when `want`.
    fn head_run(&mut self, rows: usize, next: u32, want: bool) -> Vec<f32> {
        let il = self.cfg.n_layer;
        let (n, eps) = (self.cfg.n_embd, self.cfg.eps);
        let norm = |ys: &[Vec<f32>], w: &[f32]| -> Vec<Vec<f32>> {
            ys.iter().map(|y| { let mut o = vec![0f32; n]; rms_norm_w(y, w, eps, &mut o); o }).collect()
        };
        let mt = self.mtp.as_ref().unwrap();
        let done = mt.done;
        debug_assert!(done + rows <= self.toks.len() + 1);
        // The token of row q is the one at position q + 1.
        let joined: Vec<Vec<f32>> = mt.hs[..rows].iter().enumerate().map(|(i, h)| {
            let t = self.toks.get(done + i + 1).copied().unwrap_or(next);
            let mut e = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut e);
            let mut x = vec![0f32; 2 * n];
            rms_norm_w(&e, &mt.enorm, eps, &mut x[..n]);
            rms_norm_w(h, &mt.hnorm, eps, &mut x[n..]);
            x
        }).collect();
        let xs: Vec<Vec<f32>> = matvec_rows(&mt.eh_proj, &rows_of(&joined)).chunks_exact(n).map(|c| c.to_vec()).collect();
        let curs = norm(&xs, &mt.layer.attn_norm);
        let mut kv = std::mem::take(&mut self.mtp.as_mut().unwrap().kv);
        let upd = self.attention(il, &curs, done, &mut kv);
        self.mtp.as_mut().unwrap().kv = kv;
        let res: Vec<Vec<f32>> = xs.iter().zip(&upd).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect()).collect();
        let mt = self.mtp.as_ref().unwrap();
        let Some((ffn_norm, _, Ffn::Moe { pre_norm, .. })) = &mt.layer.ffn else { unreachable!() };
        let f = self.moe(il, &norm(&res, ffn_norm), &norm(&xs, pre_norm));
        let mt = self.mtp.as_mut().unwrap();
        mt.done += rows;
        mt.last = mt.hs.drain(..rows).next_back();
        if !want { return vec![]; }
        let last: Vec<f32> = res[rows - 1].iter().zip(&f[rows - 1]).map(|(a, b)| a + b).collect();
        let mut cur = vec![0f32; n];
        rms_norm_w(&last, &mt.shared_norm, eps, &mut cur);
        let mut logits = vec![0f32; self.out_w.rows];
        self.out_w.matvec(&cur, &mut logits);
        logits
    }

    /// Hand the head the trunk rows of the last forward.
    fn head_take_rows(&mut self) {
        if let Some(mt) = &mut self.mtp { mt.hs.append(&mut self.rows); }
    }

    /// Take the trunk rows of the last forward and run the head over every pending row but the last, whose next token
    /// is not known yet. At most `MIN_CHUNK` rows at once: its layers run through the host, where a larger prompt chunk on
    /// the card must not need their scratch.
    pub(super) fn head_catch_up(&mut self) {
        self.head_take_rows();
        while let Some(rows) = self.mtp.as_ref().map(|mt| mt.hs.len().saturating_sub(1).min(MIN_CHUNK)).filter(|&n| n > 0) {
            self.head_run(rows, 0, false);
        }
    }

    /// The token the head's last row was joined with is not fed after all (the card has no room for it): the row waits again.
    pub(super) fn head_unrun(&mut self) {
        let Some(mt) = self.mtp.as_mut().filter(|mt| mt.done > 0 && mt.done == self.toks.len()) else { return };
        let Some(h) = mt.last.take() else { return };
        mt.done -= 1;
        mt.kv.truncate(mt.done, self.cfg.head_dim, self.cfg.idx_dim);
        mt.hs = vec![h];
    }

    /// The head's greedy guess at the token after `next`, which the trunk has not been fed. None without a head, or
    /// when the head gives its guess less than `min_p`: checking a draft that fails costs most of a step.
    pub fn draft(&mut self, next: u32) -> Option<u32> {
        let rows = self.mtp.as_ref()?.hs.len();
        // Decode resumes: a prompt's loan of the expert cache ends before the head looks its experts up there.
        self.lend_end();
        let logits = self.head_run(rows, next, true);
        let best = crate::ops::argmax(&logits);
        // The probability of the guess, by the head's own logits.
        let p = 1.0 / logits.iter().map(|&x| (x - logits[best]).exp()).sum::<f32>();
        (p >= self.mtp.as_ref()?.min_p).then_some(best as u32)
    }

    /// Feed the trunk `first` and the draft `d` together, remembering the state after `first`. Returns the logits after
    /// `first` and after `d`. `accept` or `rollback` must follow. An error when the card has no room for their rows: the
    /// model is as before the draft, and neither follows.
    pub fn verify(&mut self, first: u32, d: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let p0 = self.toks.len();
        // `STRATA_NEMO_CHECK_MTP`: the same two tokens one at a time from this state, to compare the pair with.
        let want = if std::env::var_os("STRATA_NEMO_CHECK_MTP").is_some() {
            self.rec_to_host();
            self.kv_to_host();
            let pre = self.rec.clone();
            let one = self.forward_inner(&[first], true).and_then(|a| Ok((a, self.forward_inner(&[d], true)?)));
            self.rows.clear();
            // The host caches still hold the rows before the pair: nothing on the device is needed.
            self.kv_dev = false;
            self.cut_back(p0, Some(pre));
            if one.is_err() { self.head_unrun(); }
            Some(one?)
        } else { None };
        self.all_logits = true;
        let mut mid = vec![Rec::default(); self.cfg.n_layer];
        let both = self.forward_pair(&[first, d], true, &mut mid);
        self.all_logits = false;
        let mut both = both?;
        self.head_take_rows();
        let rec = (!self.on_device).then_some(mid);
        let mt = self.mtp.as_mut().unwrap();
        mt.snap = Some(Snap { p: p0 + 1, rec });
        mt.drafts.0 += 1;
        let l1 = both.split_off(self.out_w.rows);
        if let Some((a, b)) = want {
            let rel = |x: &[f32], y: &[f32]| {
                let (n, d) = x.iter().zip(y).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*q as f64).powi(2)));
                (n / d.max(1e-30)).sqrt()
            };
            let am = crate::ops::argmax;
            eprintln!("CHECK verify at {p0}: rel err {:.2e} (argmax {} vs {}), {:.2e} (argmax {} vs {})", rel(&both, &a), am(&both), am(&a), rel(&l1, &b), am(&l1), am(&b));
        }
        Ok((both, l1))
    }

    /// The trunk goes back to its first `p` tokens: the token list, the attention caches where they are, and the recurrent
    /// state to `rec`, or to the device's copy.
    fn cut_back(&mut self, p: usize, rec: Option<Vec<Rec>>) {
        match rec {
            Some(rec) => (self.rec, self.on_device) = (rec, false),
            None => self.rec_restore(),
        }
        self.toks.truncate(p);
        self.rows_drop(p);
    }

    /// The draft was the token taken.
    pub fn accept(&mut self) {
        if let Some(mt) = &mut self.mtp { mt.snap = None; mt.drafts.1 += 1; }
    }

    /// The draft was wrong, or the reply ends: the trunk goes back to after `verify`'s first token and is fed `then` instead
    /// of the draft. Returns the logits after `then` (none without it). An error when the card has no room for its row: the
    /// model is as after `verify`'s first token.
    pub fn rollback(&mut self, then: Option<u32>) -> Result<Vec<f32>> {
        let mt = self.mtp.as_mut().unwrap();
        let snap = mt.snap.take().expect("nemochonk: rollback without verify");
        // The head has run nothing since: its last pending row is the draft's.
        mt.hs.pop();
        self.cut_back(snap.p, snap.rec);
        let Some(t) = then else { return Ok(vec![]) };
        let logits = self.forward_inner(&[t], true)?;
        self.head_take_rows();
        Ok(logits)
    }
}
