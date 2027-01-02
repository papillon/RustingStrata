//! Optional end-to-end CUDA probe. Teacher force a prompt suffix through the
//! packed decode path, including two rolling boundaries and a second request.
use super::*;

#[test]
#[ignore = "requires STRATA_MODEL, STRATA_TEST_CODEC, STRATA_TEST_TEXT and STRATA_NO_GRAPH=1"]
fn packed_prompt_suffix() -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::var("STRATA_MODEL")?);
    let codec = rusting_strata::gpu_model::qwen4_codec::Codec::load(Path::new(&std::env::var(
        "STRATA_TEST_CODEC",
    )?))?;
    let cli = Cli::try_parse_from([
        "rs",
        "serve",
        "--gpu",
        "--backend",
        "cuda",
        "--kv",
        "q8",
        "--ctx",
        "4608",
        "--fixed-experts",
        "--chunk",
        "2048",
    ])?;
    let Some(Cmd::Serve { mut engine, .. }) = cli.cmd else {
        unreachable!()
    };
    engine.mtp = Some(0);
    let g = engine.open_model(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let ids = tok.encode(&std::fs::read_to_string(std::env::var(
        "STRATA_TEST_TEXT",
    )?)?)?;
    let m = engine.load_inference_model(&g, None)?;
    let Runner::Gpu(mut gpu) = engine.runner(&m, &path)? else {
        anyhow::bail!("CUDA required")
    };
    const N: usize = 4096;
    const STEPS: usize = 128;
    anyhow::ensure!(ids.len() > N + STEPS, "test needs more than 4224 tokens");
    let mut baseline = None;
    for start in [N, N / 2] {
        gpu.reset()?;
        let now = Instant::now();
        gpu.prefill(&ids[..start])?;
        let predictions = gpu.with_codec(&codec, |step, bytes| {
            let mut top = Vec::new();
            for (i, &id) in ids.iter().enumerate().take(N + STEPS).skip(start) {
                if i == N {
                    eprintln!(
                        "prefix={start} initial_cache_bytes={bytes} prompt_seconds={:.3}",
                        now.elapsed().as_secs_f64()
                    );
                }
                let logits = step(id)?;
                anyhow::ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite step {i}");
                if i >= N {
                    top.push(
                        logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0 as u32,
                    );
                }
            }
            Ok(top)
        })?;
        let hits = predictions
            .iter()
            .zip(&ids[N + 1..])
            .filter(|(a, b)| a == b)
            .count();
        eprintln!("prefix={start} hits={hits}/{STEPS}");
        if let Some(ref other) = baseline {
            let matches = predictions
                .iter()
                .zip(other)
                .filter(|(a, b)| a == b)
                .count();
            eprintln!("agreement={matches}/{STEPS}");
        }
        baseline = Some(predictions);
    }
    Ok(())
}
