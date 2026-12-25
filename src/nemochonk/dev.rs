//! NemoChonk decode with the residual streams on the GPU: one token at a time, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it.
//! Up to the indexer's `top_k` keys (at most `CTX`, NemoChonk's `top_k`) the indexer keeps every key, so the attention
//! needs no selection and reads the caches here (`mix_attn`). Past it the attention reads the caches the prompt path
//! keeps on the card (`mix_attn_card`): the indexer scores every key, picks the top ones and the attention runs over
//! them, all queued.
use crate::backend::Buf;
use crate::deepseek::mat::{Mat, dev::{Dev, KvSrc, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// Rows of the device K/V and indexer caches of an attention layer.
pub(super) const CTX: usize = 2048;

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

/// `nw`, `nb`: the indexer keys' norm; `qw`, `qb`: the indexer queries' norm (prompt chunks).
pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf, pub qw: Buf, pub qb: Buf }

/// `route`: the router's stream read weights and norm; `rnorm`: the norm of the routed sums (MoE layers).
/// `bias`: the router's selection bias (MoE layers).
pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)>, pub rnorm: Option<Buf>, pub bias: Option<Buf> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

pub(super) struct NemoDev {
    pub n: usize,
    pub xs: Buf,
    pub cur: Buf,
    /// Block input of the FFN (floats 0..n) and router input (n..2n), read back together.
    pub fin: Buf,
    pub upd: Buf,
    /// Hidden row of a dense FFN on the device (`ffn_dense`).
    pub hid: Buf,
    /// Routed sum and normalized latent of one decode token; shared expert down row stays separate.
    pub sums: Buf,
    pub latent: Buf,
    pub shared: Buf,
    /// Router logits (`0..n_expert`) and latent of the pre-mixer router input, read back together.
    pub moe_in: Buf,
    /// Up rows of the shared expert before the clamped squared ReLU.
    pub shup: Buf,
    /// Host-visible copy of the router logits and latent (`STRATA_NEMO_MARK_READ`): the card writes it, the host reads
    /// it after the submit mark without another queue wait.
    pub moe_hm: Option<(Buf, usize)>,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub ik: Buf,
    /// The indexer's queries [ih][id] and raw weights [ih] (`mix_attn_card`).
    pub iq: Buf,
    pub iw: Buf,
    pub att: Buf,
    pub logits: Buf,
    pub head_read: Buf,
    pub out_norm: Buf,
    pub layers: Vec<DevLayer>,
}

/// Dimensions the attention ops need.
#[derive(Clone, Copy)]
pub(super) struct AttnDims { pub nh: usize, pub hd: usize, pub id: usize, pub ih: usize, pub top: usize }

fn be(d: &Dev) -> &dyn crate::backend::Backend { &*d.parts[0].be }

pub(super) fn upload(d: &Dev, v: &[f32]) -> Option<Buf> {
    d.small_f32(v)
}

pub(super) fn zeros(d: &Dev, n: usize) -> Option<Buf> {
    if 4 * n > 1 << 20 { crate::deepseek::mat::dev::big_alloc(be(d), 4 * n).ok() } else { d.small_f32(&vec![0f32; n]) }
}

pub(super) fn hc_buf(d: &Dev, read: &[f32], write: &[f32], mix: &[f32]) -> Option<DevHc> {
    let all: Vec<f32> = read.iter().chain(write).chain(mix).copied().collect();
    upload(d, &all).map(DevHc)
}

impl DevHc {
    fn read(&self) -> u64 { self.0.addr() }
    fn write(&self) -> u64 { self.0.addr() + 12 }
    fn mix(&self) -> u64 { self.0.addr() + 24 }
}

/// Matrices of one op, all in VRAM on the first GPU.
fn resident(d: &Dev, ms: &[&Mat]) -> bool { ms.iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED)) }

impl NemoDev {
    fn a(b: &Buf) -> u64 { b.addr() }

    /// The embedding into all three streams.
    pub fn embed(&self, d: &Dev, emb: &[f32]) -> Option<()> {
        for s in 0..3 { be(d).put(emb, &self.xs, s * self.n).ok()?; }
        Some(())
    }

    /// The router input of layer `il` (the streams before its mixer) into `fin[n..]`.
    pub fn route_read(&self, d: &Dev, il: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read(Self::a(&self.xs), Self::a(w), Self::a(norm), Self::a(&self.fin) + 4 * self.n as u64, self.n, eps).ok()
    }

    /// The mixer's block input, then the mixer into `upd`, then the stream write.
    fn mixer_io(&self, d: &Dev, il: usize, eps: f32, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_read(Self::a(&self.xs), l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), self.n, eps).ok()?;
        run()?;
        be(d).nemo_write(Self::a(&self.xs), l.attn_hc.mix(), l.attn_hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// Recurrent layer `il`, queued.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, eps, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, h, dk, dv, r, eps, 1e-6, dmin))
    }

    /// Attention layer `il` at position `pos`, queued: q, k, v and the indexer key from the block input, the cache row, the
    /// attention over the `pos + 1` keys, the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn(&self, d: &Dev, il: usize, ms: [&Mat; 5], norm_eps: f32, dims: AttnDims, pos: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k] = ms;
        if !resident(d, &ms) || pos >= CTX { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, .. } = dims;
        self.mixer_io(d, il, eps, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            b.gemv(&ts[0], cur, Self::a(&self.q)).ok()?;
            b.gemv(&ts[1], cur, Self::a(&self.k)).ok()?;
            b.gemv(&ts[2], cur, Self::a(&self.v)).ok()?;
            b.gemv(&ts[3], cur, Self::a(&self.ik)).ok()?;
            b.nemo_kv(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos, hd, id, norm_eps).ok()?;
            b.nemo_attn(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&self.att), pos + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            b.gemv(&ts[4], Self::a(&self.att), Self::a(&self.upd)).ok()
        })?;
        drop(owned);
        Some(())
    }

    /// Attention layer `il` at position `pos` past the indexer's `top_k` keys, queued, over the caches the prompt path keeps on the card
    /// under `keys` (indexer keys, K/V; `Dev::idx_attn_card`): q, k, v, the indexer key, query and weights from the block
    /// input, the token's cache rows into the caches there, the indexer's scores over all `pos + 1` keys, the pick of
    /// the top `dims.top` and the attention over them, the output projection. `host`: the host's cache rows (K, V,
    /// indexer keys), read only for rows the card lacks. None when a matrix is not in VRAM or a kernel refuses before
    /// anything is queued.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn_card(&self, d: &mut Dev, il: usize, ms: [&Mat; 7], keys: (usize, usize), host: (&[f32], &[f32], &[f32]), norm_eps: f32, dims: AttnDims, pos: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k, idx_q, idx_w] = ms;
        if !resident(d, &ms) { return None; }
        let (l, kv) = (&self.layers[il], self.layers[il].kv.as_ref()?);
        let AttnDims { nh, hd, id, ih, top } = dims;
        let (cur, upd, n) = (Self::a(&self.cur), Self::a(&self.upd), self.n);
        {
            let p = &d.parts[0];
            let all = [*q, *k, *v, *idx_k, *idx_q, *idx_w];
            let (owned, ts) = d.tensors(p, &[&all[..]])?;
            let b = &*p.be;
            b.nemo_read(Self::a(&self.xs), l.attn_hc.read(), Self::a(&l.attn_norm), cur, n, eps).ok()?;
            for (t, out) in ts[..4].iter().zip([&self.q, &self.k, &self.v, &self.ik]) { b.gemv(t, cur, Self::a(out)).ok()?; }
            // The indexer query reads the layer-normed block input (in `upd` until the output lands there).
            b.vit_norm(cur, upd, Self::a(&kv.qw), Self::a(&kv.qb), 1, n, norm_eps).ok()?;
            b.gemv(&ts[4], upd, Self::a(&self.iq)).ok()?;
            b.gemv(&ts[5], cur, Self::a(&self.iw)).ok()?;
            drop(owned);
        }
        let src = KvSrc { k_at: Self::a(&self.k), v_at: Self::a(&self.v), ik_at: Self::a(&self.ik), iq_at: Self::a(&self.iq), w_at: Self::a(&self.iw),
            nw: Self::a(&kv.nw), nb: Self::a(&kv.nb), eps: norm_eps, wscale: 1.0 / ((id * ih) as f32).sqrt(), k: host.0, v: host.1, ik: host.2, host: None };
        d.idx_attn_card(keys.0, keys.1, pos, 1, &src, Self::a(&self.q), Self::a(&self.att), nh, hd, ih, id, top)?;
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*o][..]])?;
        p.be.gemv(&ts[0], Self::a(&self.att), upd).ok()?;
        drop(owned);
        p.be.nemo_write(Self::a(&self.xs), l.attn_hc.mix(), l.attn_hc.write(), upd, n).ok()
    }

    /// The FFN's block input and router input of layer `il`, read back in one trip.
    pub fn ffn_in(&self, d: &Dev, il: usize, eps: f32) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let n = self.n;
        let mut v = be(d).get::<f32>(&self.fin, 0, if f.route.is_some() { 2 * n } else { n }).ok()?;
        let routed = f.route.is_some().then(|| v.split_off(n));
        Some((v, routed))
    }

    /// The FFN's block input of layer `il` into `fin[..n]`, queued (the router input is in `fin[n..]` from `route_read`).
    /// Returns the device addresses of the block input and the router input.
    pub fn ffn_read(&self, d: &Dev, il: usize, eps: f32) -> Option<(u64, u64)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
        Some((Self::a(&self.fin), Self::a(&self.fin) + 4 * self.n as u64))
    }

    /// Dense FFN of layer `il` wholly on the device, queued: the block input, up, the clamped squared ReLU, down, the
    /// stream write. None (nothing queued) unless both matrices are in VRAM on the first GPU.
    pub fn ffn_dense(&self, d: &Dev, il: usize, up: &Mat, down: &Mat, eps: f32) -> Option<()> {
        if !resident(d, &[up, down]) || 4 * up.rows > self.hid.len() { return None; }
        let f = self.layers[il].ffn.as_ref()?;
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*up, *down][..]])?;
        let b = &*p.be;
        b.nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
        b.gemv(&ts[0], Self::a(&self.fin), Self::a(&self.hid)).ok()?;
        b.relu_sqr(Self::a(&self.hid), up.rows, super::RELU_CLAMP).ok()?;
        b.gemv(&ts[1], Self::a(&self.hid), Self::a(&self.upd)).ok()?;
        b.nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()?;
        drop(owned);
        Some(())
    }

    /// Router logits and latent of the layer's pre-mixer router input (in `fin[n..]`), queued, read back in one trip.
    /// None unless both matrices are in VRAM on the first GPU and the buffers hold them.
    pub fn moe_route_lat(&self, d: &Dev, gate: &Mat, lat: &Mat) -> Option<(Vec<f32>, Vec<f32>)> {
        let p = &d.parts[0];
        if !resident(d, &[gate, lat]) { return None; }
        let (ng, nl) = (gate.rows, lat.rows);
        if self.moe_in.len() < 4 * (ng + nl) { return None; }
        let (owned, ts) = d.tensors(p, &[&[*gate, *lat][..]])?;
        let (xr, y) = (Self::a(&self.fin) + 4 * self.n as u64, Self::a(&self.moe_in));
        p.be.gemv(&ts[0], xr, y).ok()?;
        p.be.gemv(&ts[1], xr, y + 4 * ng as u64).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let v = p.be.get::<f32>(&self.moe_in, 0, ng + nl).ok()?;
        drop(owned);
        let latent = v[ng..].to_vec();
        Some((v[..ng].to_vec(), latent))
    }

    /// The device address of the latent `moe_route_lat` wrote.
    pub fn moe_lat_at(&self, gate_rows: usize) -> u64 { Self::a(&self.moe_in) + 4 * gate_rows as u64 }

    /// `moe_route_lat` without a queue wait: the gemvs write `moe_in`, a device-to-device copy puts it into the
    /// host-visible memory, and `kick_signal` returns the mark to wait for; the caller queues the mixer and kicks it
    /// before `moe_route_lat_take`, so the card runs the mixer while the host waits for the mark.
    pub fn moe_route_lat_mark(&self, d: &Dev, gate: &Mat, lat: &Mat) -> Option<crate::backend::HostSignal> {
        let p = &d.parts[0];
        if !resident(d, &[gate, lat]) { return None; }
        let (ng, nl) = (gate.rows, lat.rows);
        let (hm, _) = self.moe_hm.as_ref()?;
        if self.moe_in.len() < 4 * (ng + nl) || hm.len() < 4 * (ng + nl) { return None; }
        let (owned, ts) = d.tensors(p, &[&[*gate, *lat][..]])?;
        let (xr, y) = (Self::a(&self.fin) + 4 * self.n as u64, Self::a(&self.moe_in));
        p.be.gemv(&ts[0], xr, y).ok()?;
        p.be.gemv(&ts[1], xr, y + 4 * ng as u64).ok()?;
        p.be.dtod(&self.moe_in, 0, hm, 0, 4 * (ng + nl)).ok()?;
        let m = be(d).kick_signal().ok()??;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        drop(owned);
        Some(m)
    }

    /// Wait for `moe_route_lat_mark`'s mark and read the logits and latent out of the host-visible copy.
    pub fn moe_route_lat_take(&self, d: &Dev, gate_rows: usize, lat_rows: usize, m: crate::backend::HostSignal) -> Option<(Vec<f32>, Vec<f32>)> {
        be(d).signal_waiter()?(m).ok()?;
        let (_, ptr) = self.moe_hm.as_ref()?;
        // SAFETY: the mark is up (the copy is done and made visible to host reads by `kick_signal`), and `moe_hm` is
        // owned by this model for its lifetime.
        let v = unsafe { std::slice::from_raw_parts(*ptr as *const f32, gate_rows + lat_rows) }.to_vec();
        let latent = v[gate_rows..].to_vec();
        Some((v[..gate_rows].to_vec(), latent))
    }

    /// Submit the ops queued so far without waiting (`Backend::kick`).
    pub fn kick(&self, d: &Dev) -> Option<()> { be(d).kick().ok() }

    /// The shared expert's down row from the post-mixer block input at its device address `xc`, queued: `up_sh`, the
    /// clamped squared ReLU, `down_sh` into `shared`. None unless both matrices are in VRAM on the first GPU.
    pub fn moe_shared(&self, d: &Dev, up_sh: &Mat, down_sh: &Mat, xc: u64, lim: f32) -> Option<()> {
        let p = &d.parts[0];
        if !resident(d, &[up_sh, down_sh]) || down_sh.cols != up_sh.rows { return None; }
        let (nu, nd) = (up_sh.rows, down_sh.rows);
        if self.shup.len() < 4 * nu || self.shared.len() < 4 * nd { return None; }
        let (owned, ts) = d.tensors(p, &[&[*up_sh, *down_sh][..]])?;
        p.be.gemv(&ts[0], xc, Self::a(&self.shup)).ok()?;
        p.be.relu_sqr(Self::a(&self.shup), nu, lim).ok()?;
        p.be.gemv(&ts[1], Self::a(&self.shup), Self::a(&self.shared)).ok()?;
        drop(owned);
        Some(())
    }

    /// Zero the routed sum row (a token whose routed experts all run on the CPU).
    pub fn moe_sums_zero(&self, d: &Dev) -> Option<()> { be(d).memset(&self.sums).ok() }

    /// `ffn_moe_tail` when the shared expert's down row is already on the card in `shared` (`moe_shared`).
    pub fn ffn_moe_tail_card(&self, d: &Dev, il: usize, lat_up: &Mat, cpu: &[f32], eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        let p = &d.parts[0];
        if !resident(d, &[lat_up]) || cpu.len() != lat_up.cols || self.sums.len() < 4 * cpu.len() || self.shared.len() < 4 * self.n { return None; }
        let (owned, ts) = d.tensors(p, &[&[*lat_up][..]])?;
        let b = &*p.be;
        b.put(cpu, &self.latent, 0).ok()?;
        b.add(Self::a(&self.sums), Self::a(&self.latent), cpu.len()).ok()?;
        b.rms_norm(Self::a(&self.sums), cpu.len(), Self::a(f.rnorm.as_ref()?), Self::a(&self.latent), cpu.len(), cpu.len(), 1, eps).ok()?;
        b.gemv(&ts[0], Self::a(&self.latent), Self::a(&self.upd)).ok()?;
        b.add(Self::a(&self.upd), Self::a(&self.shared), self.n).ok()?;
        b.nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()?;
        drop(owned);
        Some(())
    }

    /// `ffn_moe_tail_card` when the routed sum in `sums` already holds the CPU experts' rows (`nemo_moe_combine`):
    /// normalize it, project up, add the shared expert's row and write the streams.
    pub fn ffn_moe_tail_card_pre(&self, d: &Dev, il: usize, lat_up: &Mat, eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        let p = &d.parts[0];
        let nl = lat_up.cols;
        if !resident(d, &[lat_up]) || self.sums.len() < 4 * nl || self.shared.len() < 4 * self.n { return None; }
        let (owned, ts) = d.tensors(p, &[&[*lat_up][..]])?;
        let b = &*p.be;
        b.rms_norm(Self::a(&self.sums), nl, Self::a(f.rnorm.as_ref()?), Self::a(&self.latent), nl, nl, 1, eps).ok()?;
        b.gemv(&ts[0], Self::a(&self.latent), Self::a(&self.upd)).ok()?;
        b.add(Self::a(&self.upd), Self::a(&self.shared), self.n).ok()?;
        b.nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()?;
        drop(owned);
        Some(())
    }

    /// Whether layer `il` has its FFN buffers on the device (a norm and, on MoE layers, the routed norm).
    pub fn has_ffn(&self, il: usize) -> bool { self.layers.get(il).and_then(|l| l.ffn.as_ref()).is_some_and(|f| f.rnorm.is_some()) }

    /// Add the CPU experts to the routed sum left by the GPU experts, normalize, project and write the streams.
    /// `sums` already contains the weighted GPU rows; only the CPU contribution and shared row cross to the card.
    pub fn ffn_moe_tail(&self, d: &Dev, il: usize, lat_up: &Mat, cpu: &[f32], shared: &[f32], eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        let p = &d.parts[0];
        if !resident(d, &[lat_up]) || cpu.len() != lat_up.cols || shared.len() != self.n || self.sums.len() < 4 * cpu.len() { return None; }
        let (owned, ts) = d.tensors(p, &[&[*lat_up][..]])?;
        let b = &*p.be;
        b.put(cpu, &self.latent, 0).ok()?;
        b.add(Self::a(&self.sums), Self::a(&self.latent), cpu.len()).ok()?;
        b.rms_norm(Self::a(&self.sums), cpu.len(), Self::a(f.rnorm.as_ref()?), Self::a(&self.latent), cpu.len(), cpu.len(), 1, eps).ok()?;
        b.gemv(&ts[0], Self::a(&self.latent), Self::a(&self.upd)).ok()?;
        b.put(shared, &self.shared, 0).ok()?;
        b.add(Self::a(&self.upd), Self::a(&self.shared), self.n).ok()?;
        b.nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()?;
        drop(owned);
        Some(())
    }

    /// The FFN's output of layer `il` goes up and into the streams (queued).
    pub fn ffn_out(&self, d: &Dev, il: usize, upd: &[f32]) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).put(upd, &self.upd, 0).ok()?;
        be(d).nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// The three streams (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The hidden rows (the streams weighted by `head_read` and `out_norm`-normed) of the chunk's `nt` tokens, from
    /// the streams on the card (`MTP`).
    pub fn chunk_hidden(&self, d: &Dev, c: &ChunkDev, nt: usize, eps: f32) -> Option<Vec<Vec<f32>>> {
        be(d).nemo_read_rows(c.xs.addr(), Self::a(&self.head_read), Self::a(&self.out_norm), c.cur.addr(), self.n, eps, nt).ok()?;
        let v = be(d).get::<f32>(&c.cur, 0, self.n * nt).ok()?;
        Some(v.chunks_exact(self.n).map(|r| r.to_vec()).collect())
    }

    /// The head: the streams weighted and normed, then the output projection; the logits come back.
    pub fn head(&self, d: &Dev, out_w: &Mat, eps: f32) -> Option<Vec<f32>> { self.head_at(d, out_w, Self::a(&self.xs), eps) }

    /// The head on the streams of one token at device address `xs`.
    pub fn head_at(&self, d: &Dev, out_w: &Mat, xs: u64, eps: f32) -> Option<Vec<f32>> {
        if !resident(d, &[out_w]) { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        p.be.nemo_read(xs, Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps).ok()?;
        p.be.gemv(&ts[0], Self::a(&self.cur), Self::a(&self.logits)).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = p.be.get::<f32>(&self.logits, 0, out_w.rows).ok()?;
        drop(owned);
        Some(y)
    }

    /// Rows `0..rows` of layer `il`'s caches: K, V, indexer keys.
    pub fn kv_down(&self, d: &Dev, il: usize, rows: usize, dims: AttnDims) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let kv = self.layers[il].kv.as_ref()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let b = be(d);
        Some((b.get(&kv.kc, 0, rows * dims.hd).ok()?, b.get(&kv.vc, 0, rows * dims.hd).ok()?, b.get(&kv.ic, 0, rows * dims.id).ok()?))
    }

    /// Replace layer `il`'s caches with the host's rows.
    pub fn kv_up(&self, d: &Dev, il: usize, k: &[f32], v: &[f32], idx: &[f32]) -> Option<()> {
        let kv = self.layers[il].kv.as_ref()?;
        let b = be(d);
        if !k.is_empty() { b.put(k, &kv.kc, 0).ok()?; b.put(v, &kv.vc, 0).ok()?; b.put(idx, &kv.ic, 0).ok()?; }
        Some(())
    }
}

/// The rows of a prompt chunk on the card (`forward_chunk_dev`), for up to `cap` tokens: the streams [token][3][n], the
/// block input `cur`, the router input `routed`, the block output `upd` and the shared expert's rows `shared`
/// ([token][n] each); the router logits [token][ne]; the latent `lat` and the routed sums `sums` ([token][nl]);
/// the attention's rows `att` (q, k, v, indexer key, query and weights, then its output), a view of the recurrent
/// layers' scratch (`Dev::prepare_nemo_chunk`).
/// `ids`: the router's choice, `k` expert ids then `k` weights a token (`cap * k` words each); `host`: the same in
/// host-mapped memory (buffer, pointer), where the host reads the choice without waiting for later work. None where
/// the backend has no such memory.
pub(super) struct ChunkDev { pub cap: usize, pub xs: Buf, pub cur: Buf, pub routed: Buf, pub upd: Buf, pub shared: Buf, pub logits: Buf, pub lat: Buf, pub sums: Buf, pub att: Buf,
                             pub ids: Buf, pub host: Option<(Buf, usize)> }

impl ChunkDev {
    /// The VRAM `new` takes for `cap` tokens.
    pub fn bytes(n: usize, ne: usize, nl: usize, k: usize, cap: usize) -> usize { 4 * cap * (7 * n + ne + 2 * nl + 2 * k) }

    #[allow(clippy::too_many_arguments)]
    pub fn new(d: &Dev, n: usize, ne: usize, nl: usize, k: usize, cap: usize, att: Buf) -> Option<Self> {
        let host = be(d).alloc_host_mapped(8 * k * cap).ok().flatten().map(|(b, p)| (b, p as usize));
        Some(ChunkDev { cap, xs: zeros(d, 3 * n * cap)?, cur: zeros(d, n * cap)?, routed: zeros(d, n * cap)?, upd: zeros(d, n * cap)?,
                        shared: zeros(d, n * cap)?, logits: zeros(d, ne * cap)?, lat: zeros(d, nl * cap)?, sums: zeros(d, nl * cap)?,
                        att, ids: zeros(d, 2 * k * cap)?, host })
    }

    /// The streams of token `t`.
    pub fn row(&self, n: usize, t: usize) -> u64 { self.xs.addr() + 4 * (3 * n * t) as u64 }

    /// `nt` rows of `buf` as host rows of `n`.
    pub fn down(d: &Dev, buf: &Buf, n: usize, nt: usize) -> Option<Vec<Vec<f32>>> {
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let v = be(d).get::<f32>(buf, 0, n * nt).ok()?;
        Some(v.chunks_exact(n).map(|c| c.to_vec()).collect())
    }

    /// Host rows into `buf`.
    pub fn up(d: &Dev, buf: &Buf, rows: &[Vec<f32>]) -> Option<()> {
        let flat: Vec<f32> = rows.concat();
        be(d).put(&flat, buf, 0).ok()
    }
}

impl NemoDev {
    /// The mixer's block input of layer `il` for the chunk's `nt` tokens into `c.cur`.
    pub fn chunk_mixer_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_read_rows(c.xs.addr(), l.attn_hc.read(), Self::a(&l.attn_norm), c.cur.addr(), self.n, eps, nt).ok()
    }

    /// The router input of layer `il` (the streams before its mixer) into `c.routed`; nothing on a layer without experts.
    pub fn chunk_route_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read_rows(c.xs.addr(), Self::a(w), Self::a(norm), c.routed.addr(), self.n, eps, nt).ok()
    }

    /// The mixer's output `c.upd` into the streams.
    pub fn chunk_mixer_out(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_write_rows(c.xs.addr(), l.attn_hc.mix(), l.attn_hc.write(), c.upd.addr(), self.n, nt).ok()
    }

    /// The FFN's block input of layer `il` into `c.cur`.
    pub fn chunk_ffn_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read_rows(c.xs.addr(), f.hc.read(), Self::a(&f.norm), c.cur.addr(), self.n, eps, nt).ok()
    }

    /// The FFN's output `c.upd` into the streams.
    pub fn chunk_ffn_out(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_write_rows(c.xs.addr(), f.hc.mix(), f.hc.write(), c.upd.addr(), self.n, nt).ok()
    }
}
