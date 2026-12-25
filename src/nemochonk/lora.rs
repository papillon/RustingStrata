//! LoRA adapters beside NemoChonk's matrices on the card (`--lora`): y = W x + m B (A x) at every product, the weights as they
//! are. The factors hang on the matrix in VRAM (`Dev::set_adapter`), so the prompt chunks, the short pieces, the decode
//! tokens and the MTP window add the same step. After Basalt's adapters (MIT): several on one matrix become one of their summed
//! rank, and what cannot be applied is an error, never left out.
use crate::gguf::Gguf;
use crate::model::load_lora;
use anyhow::{Result, bail, ensure};
use std::collections::BTreeMap;
use std::sync::Mutex;

static FILES: Mutex<Vec<(String, f32)>> = Mutex::new(vec![]);
/// The adapters of the next model that loads: files in GGUF (docs/LORA.md) and their strengths. None: the model as it is.
pub fn set_loras(files: Vec<(String, f32)>) { *FILES.lock().unwrap() = files; }

/// The factors of one matrix over all adapters: A [rank][cols], and B [rows][rank] with the strengths folded in.
struct Factors { a: Vec<f32>, b: Vec<f32>, rank: usize }

/// The adapters behind each other: the ranks add up, and with them the changes.
fn join(rows: usize, parts: &[(&crate::model::LoraEntry, f32)]) -> Factors {
    let rank = parts.iter().map(|p| p.0.rank).sum();
    let mut f = Factors { a: Vec::new(), b: vec![0.0; rows * rank], rank };
    let mut at = 0;
    for &(e, m) in parts {
        f.a.extend_from_slice(&e.a[0]);
        for (d, s) in f.b.chunks_exact_mut(rank).zip(e.b[0].chunks_exact(e.rank)) {
            for (d, s) in d[at..at + e.rank].iter_mut().zip(s) { *d = m * s; }
        }
        at += e.rank;
    }
    f
}

fn some(names: &[&String]) -> String {
    let more = names.len().saturating_sub(4);
    names.iter().take(4).map(|s| s.as_str()).collect::<Vec<_>>().join(", ") + &if more > 0 { format!(" and {more} more") } else { String::new() }
}

/// Put the adapters of `set_loras` on the matrices of `g`, which are on the card by now; without any, take off what an earlier
/// model of the same file had.
pub(super) fn attach(g: &Gguf) -> Result<()> {
    use crate::deepseek::mat::dev;
    let files = FILES.lock().unwrap().clone();
    if files.is_empty() {
        if let Some(d) = dev::opened() {
            let mut d = d.lock().unwrap();
            for t in g.tensors.values() { d.set_adapter(g.bytes(t), None, None)?; }
        }
        return Ok(());
    }
    let on = |k: &str| std::env::var_os(k).is_some();
    let vulkan = dev::get().is_some_and(|d| d.lock().unwrap().info().0 == "vulkan");
    ensure!(vulkan && super::forward::fast() && on("STRATA_NEMO_DEVROUTE") && g.moe.arena,
        "--lora with NemoChonk runs only on Vulkan in fast mode so far: start with STRATA_NEMO_FAST=1 STRATA_NEMO_DEVROUTE=1 and --gpu --backend vulkan --arena");
    let loras = files.iter().map(|(p, s)| load_lora(p, *s)).collect::<Result<Vec<_>>>()?;
    let mut want: BTreeMap<&String, Vec<(&crate::model::LoraEntry, f32)>> = BTreeMap::new();
    for ((path, _), l) in files.iter().zip(&loras) {
        ensure!(!l.entries.is_empty(), "lora: {path} holds no NAME.lora_a and NAME.lora_b");
        if let Some(n) = Gguf::open(std::path::Path::new(path))?.tensors.keys().find(|n| !n.ends_with(".lora_a") && !n.ends_with(".lora_b")) {
            bail!("lora: {path} changes the model by more than A and B: {n}");
        }
        for (name, e) in &l.entries {
            ensure!(e.a[0].iter().chain(&e.b[0]).all(|v| v.is_finite()), "lora: {path}: {name} holds values that are not finite");
            want.entry(name).or_default().push((e, if l.alpha > 0.0 { l.scale * l.alpha / e.rank as f32 } else { l.scale }));
        }
    }
    let experts: Vec<_> = want.keys().copied().filter(|n| n.contains("_exps")).collect();
    if !experts.is_empty() { bail!("lora: NemoChonk takes no adapter on the routed experts so far: {}", some(&experts)); }
    let mut d = dev::get().unwrap().lock().unwrap();
    let unknown: Vec<_> = want.keys().copied().filter(|n| !g.tensors.get(*n).is_some_and(|t| d.has_matrix(g.bytes(t)))).collect();
    if !unknown.is_empty() { bail!("lora: no matrix of this model on the card for {}", some(&unknown)); }
    for (name, t) in &g.tensors { if !want.contains_key(name) { d.set_adapter(g.bytes(t), None, None)?; } }
    let (mut bytes, mut ranks) = (0, (usize::MAX, 0));
    // Matrices of one layer often share A (a projection trained as one and cut up): one copy, computed once a step.
    let mut shared: Vec<(Vec<f32>, crate::backend::GpuTensor)> = vec![];
    let mut layer = "";
    for (name, parts) in &want {
        let t = &g.tensors[*name];
        let (cols, rows) = (t.dims[0] as usize, t.dims[1..].iter().product::<u64>() as usize);
        for (e, _) in parts {
            ensure!((e.out_dim, e.in_dim, e.n_expert) == (rows, cols, 1), "lora: {name} is {rows} x {cols}, the adapter's {} x {}", e.out_dim, e.in_dim);
        }
        let of = name.split('.').nth(1).unwrap_or("");
        if of != layer { shared.clear(); layer = of; }
        let f = join(rows, parts);
        let same = shared.iter().find(|s| s.0 == f.a).map(|s| s.1.clone());
        let own = same.is_none();
        let a = d.set_adapter(g.bytes(t), Some((&f.a, &f.b, f.rank)), same).map_err(|e| anyhow::anyhow!("lora: {name}: {e:#}"))?;
        bytes += 4 * f.rank.next_multiple_of(crate::backend::Adapter::RANK_PAD) * (rows + if own { cols } else { 0 });
        ranks = (ranks.0.min(f.rank), ranks.1.max(f.rank));
        if let (true, Some(a)) = (own, a) { shared.push((f.a, a)); }
    }
    for ((path, scale), l) in files.iter().zip(&loras) {
        crate::say!("lora: {path} at strength {scale}: {} of {} matrices applied, none left out", l.entries.len(), l.entries.len());
    }
    crate::say!("lora: {} matrices of the model changed, rank {} to {}, {} MB of VRAM", want.len(), ranks.0, ranks.1, bytes >> 20);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LoraEntry;

    /// Two adapters joined give the sum of their changes.
    #[test]
    fn joined_adapters_add_up() {
        let e = |rank: usize, s: f32| LoraEntry { rank, in_dim: 3, out_dim: 2, n_expert: 1,
            a: vec![(0..rank * 3).map(|i| s + i as f32).collect()], b: vec![(0..2 * rank).map(|i| s - i as f32).collect()] };
        let (x, y) = (e(1, 0.5), e(2, -1.0));
        let delta = |a: &[f32], b: &[f32], rank: usize, m: f32| -> Vec<f32> {
            (0..6).map(|i| m * (0..rank).map(|k| b[i / 3 * rank + k] * a[k * 3 + i % 3]).sum::<f32>()).collect()
        };
        let f = join(2, &[(&x, 2.0), (&y, 0.25)]);
        let want: Vec<f32> = delta(&x.a[0], &x.b[0], 1, 2.0).iter().zip(delta(&y.a[0], &y.b[0], 2, 0.25)).map(|(p, q)| p + q).collect();
        assert_eq!((f.rank, delta(&f.a, &f.b, 3, 1.0)), (3, want));
    }
}
