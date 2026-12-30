//! `mantle probe --score kl`: score each candidate quantisation by the whole
//! model's KL divergence from the unquantised model, with only that tensor (or
//! group) quantised.
//!
//! The default `--score output` measures the error in a tensor's own output on
//! inputs from the unquantised layers before it. That misses what happens
//! downstream: on Qwen3-0.6B a knapsack over it cut the summed local error by
//! 93% against uniform k4 and made KL six times worse, and `lm_head`, 35th by
//! local error, was the most damaging tensor measured. This mode measures the
//! end-to-end effect instead, one forward pass per candidate, the way
//! `compare` scores a container.
//!
//! The model is read once. Each candidate is quantised in memory, built into
//! the same weight variant a container load would produce
//! ([`weight_from_mat`] with `compare`'s load options), swapped in, and scored
//! with `compare`'s own scorer on a runner rebuilt over the changed weights,
//! because the forward sizes its scratch from them. Then it is swapped back.
//! The untouched model is scored once more after the last candidate and must
//! give exactly zero KL, which shows every swap was undone.
//!
//! Each tensor is scored on its own, so interactions between quantised tensors
//! are invisible: summing the KLs, as `allocate` does, is an approximation to
//! check with `compare`. Separately stored experts of one layer and role are
//! one group unless `--per-expert` is given: an expert sees only the tokens
//! routed to it, so its own KL is mostly noise, and a forward per expert would
//! run thousands of passes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantle_engine::loader::weight_from_mat;
use mantle_engine::model::Mat;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::{StackedMat, Weight};
use mcf::{ContainerSet, SectionType, TensorIndex};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::compare::{
    PositionLogProbs, load_options, load_runner_with_paths, score_candidate_windows,
    score_reference_windows,
};
use crate::corpus::CorpusPreset;
use crate::importance::{Calibration, ImportanceTensor, normalised};
use crate::probe::{ProbeArgs, load_probe_windows, quantizable_targets};
use crate::quantize::{
    QuantMethod, TensorInfo, quantize_stacked_tensor, quantize_tensor, read_tensor_f32,
};
use mantle_tokenizer::from_mcf::TokenizerPaths;

type Error = Box<dyn std::error::Error + Send + Sync>;

/// Runs the KL-scored probe and writes its table to `out`.
pub(crate) fn run(
    model_path: &Path,
    text_files: &[PathBuf],
    corpus: Option<CorpusPreset>,
    methods: &[QuantMethod],
    args: &ProbeArgs,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    run_inner(model_path, text_files, corpus, methods, args, out)
        .map_err(|err| -> Box<dyn std::error::Error> { err })
}

fn run_inner(
    model_path: &Path,
    text_files: &[PathBuf],
    corpus: Option<CorpusPreset>,
    methods: &[QuantMethod],
    args: &ProbeArgs,
    out: &Path,
) -> Result<(), Error> {
    if let Some(method) = methods.iter().find(|m| m.keep || m.family == 'u') {
        return Err(format!(
            "probe: --score kl cannot score {}: it needs a dtype the loader builds in memory",
            method.name
        )
        .into());
    }
    #[cfg(not(feature = "cuda"))]
    if args.backend == "cuda" {
        return Err("probe: --backend cuda requires a CUDA build (just build-cuda)".into());
    }

    let importance: Option<HashMap<String, ImportanceTensor>> = match args.importance.as_deref() {
        Some(path) => Some(crate::importance::read(path)?),
        None => None,
    };
    let calibration: Option<Calibration> = match args.calibration.as_deref() {
        Some(path) => Some(Calibration::open(path, args.damp, args.act_order)?),
        None => None,
    };

    let paths = TokenizerPaths {
        tokenizer_json: args.tokenizer_json.clone(),
        tokenizer_config: args.tokenizer_config.clone(),
        tiktoken_model: args.tiktoken_model.clone(),
        tekken_json: args.tekken_json.clone(),
    };
    let (runner, tokenizer) =
        load_runner_with_paths(model_path, args.tokens + 1, &paths).map_err(to_send)?;
    let set = ContainerSet::open(model_path)?;
    let file = set.primary();
    let windows = load_probe_windows(file, &tokenizer, &paths, text_files, corpus, args.tokens)
        .map_err(|err| -> Error { err.to_string().into() })?;
    let total_positions: usize = windows.iter().map(|w| w.len().saturating_sub(1)).sum();
    let index_bytes = file
        .read_metadata_section(SectionType::TENSOR_INDEX)?
        .ok_or("probe: missing tensor index section")?;
    let index = TensorIndex::parse(&index_bytes)?;
    let data_sections = mcf::validate_split_tensor_store(&set, &index)?;
    let roles = crate::quantize::ContainerRoles::from_file(file);
    let targets = quantizable_targets(&index, args.tensors.as_deref(), &roles).map_err(to_send)?;

    // Only weights the forward reads can be swapped; the rest are listed.
    if args.per_expert && targets.iter().any(|(_, info)| info.shape.len() == 3) {
        return Err(
            "probe: --per-expert cannot split rank-3 stacked expert tensors; each stacked tensor is one layer tensor"
                .into(),
        );
    }
    let mut instance = runner.into_instance();
    let mut reachable: HashSet<String> = instance
        .weight_slots()
        .iter()
        .map(|slot| slot.weight.name().to_string())
        .collect();
    for (name, _) in &targets {
        if !reachable.contains(name) && !instance.stacked_slots_named(name).is_empty() {
            reachable.insert(name.clone());
        }
    }
    let mut runner = Runner::load(instance)?;
    let mut groups: BTreeMap<String, Vec<(String, TensorInfo)>> = BTreeMap::new();
    let mut unreachable: Vec<String> = Vec::new();
    for (name, info) in targets {
        if reachable.contains(&name) {
            groups
                .entry(group_key(&name, args.per_expert))
                .or_default()
                .push((name, info));
        } else {
            unreachable.push(name);
        }
    }
    if groups.is_empty() {
        return Err("probe: none of the tensors is a weight the forward reads".into());
    }

    let (try_cuda, allow_fallback) = crate::probe::resolve_backend(&args.backend)?;
    let has_rank3 = groups.values().any(|members| {
        members
            .first()
            .is_some_and(|(_, info)| info.shape.len() == 3)
    });
    if has_rank3 && try_cuda && !allow_fallback {
        return Err(
            "probe: --score kl --backend cuda does not support rank-3 stacked expert tensors"
                .into(),
        );
    }
    let try_cuda = try_cuda && !has_rank3;
    let _ = (try_cuda, allow_fallback);

    #[cfg(feature = "cuda")]
    let (cuda_ctx, reference) = if try_cuda {
        let attempt = (|| -> Result<_, Box<dyn std::error::Error + Send + Sync>> {
            let cuda = mantle_cuda::Cuda::new().map_err(|e| format!("probe: cuda init: {e}"))?;
            let mapped = ContainerSet::map(model_path)?;
            let label = model_path.display().to_string();
            let dev_opts = mantle_cuda::DeviceOptions {
                max_context: args.tokens + 1,
                kv_type: mantle_cuda::DeviceKvType::F16,
                moe_placement: Some(mantle_cuda::MoePlacement::Auto),
                ..mantle_cuda::DeviceOptions::default()
            };
            let mut device =
                mantle_cuda::DeviceModel::load_from_set(cuda, &mapped, &label, &dev_opts)
                    .map_err(|e| format!("probe: cuda reference load: {e}"))?;
            let reference = score_reference_windows(&mut device, &windows)?;
            Ok(((mapped, label, dev_opts), reference))
        })();
        match attempt {
            Ok((ctx, reference)) => (Some(ctx), reference),
            Err(err) if allow_fallback => {
                eprintln!("probe: CUDA unavailable ({err}); falling back to CPU");
                (None, score_reference_windows(&mut runner, &windows)?)
            }
            Err(err) => return Err(err),
        }
    } else {
        (None, score_reference_windows(&mut runner, &windows)?)
    };
    #[cfg(not(feature = "cuda"))]
    let reference = score_reference_windows(&mut runner, &windows)?;

    let total = groups.len() * methods.len();
    let started = Instant::now();
    let mut done = 0usize;
    let mut rows: Vec<Value> = Vec::with_capacity(groups.len());
    for (key, members) in &groups {
        let rank3 = members
            .first()
            .is_some_and(|(_, info)| info.shape.len() == 3);
        let group_methods: Vec<&QuantMethod> = methods
            .iter()
            .filter(|method| !rank3 || method.keep || mcf::is_stacked_quant_dtype(method.dtype))
            .collect();
        if group_methods.is_empty() {
            return Err(format!("probe: {key}: rank-3 stacked expert requires nq*/tq*/tc*").into());
        }
        let sources: Vec<Vec<f32>> = members
            .par_iter()
            .map(|(name, info)| {
                let shard = set.shard(info.shard_index)?;
                let data_section = data_sections
                    .get(info.shard_index as usize)
                    .and_then(|s| s.as_ref())
                    .ok_or(crate::quantize::QuantizeError::Mcf(mcf::McfError::Corrupt(
                        "missing tensor data section",
                    )))?;
                read_tensor_f32(shard, info, name, data_section)
            })
            .collect::<Result<_, _>>()?;
        let mut candidates = serde_json::Map::new();
        for method in group_methods {
            let calibration = calibration
                .as_ref()
                .filter(|_| matches!(method.family, 'n' | 't' | 'c'));
            let payloads: Vec<Vec<u8>> =
                crate::importance::map_by_source(members, calibration, |i, name, info| {
                    encode_candidate(
                        name,
                        info,
                        &sources[i],
                        method,
                        calibration,
                        importance.as_ref(),
                    )
                })
                .into_iter()
                .collect::<Result<_, _>>()?;
            let bytes: u64 = payloads.iter().map(|p| p.len() as u64).sum();

            #[cfg(feature = "cuda")]
            let stats = if let Some((mapped, label, dev_opts)) = &cuda_ctx {
                let load_opts = mantle_engine::loader::LoadOptions {
                    build_quant_cache: false,
                    cache_q8: false,
                    cache_type: mantle_engine::kv::KvDtype::F16,
                    ..mantle_engine::loader::LoadOptions::default()
                };
                let mut dev_instance = mantle_engine::loader::load_model_from_set(
                    mapped,
                    label,
                    dev_opts.max_context,
                    &load_opts,
                )?;
                for ((name, info), payload) in members.iter().zip(payloads) {
                    let slots = dev_instance.weight_slots_named(name);
                    let copies = std::iter::repeat_n(payload, slots.len());
                    for (slot, payload) in slots.into_iter().zip(copies) {
                        let mat = Mat::from_owned_raw(
                            info.shape[0],
                            info.shape[1],
                            method.dtype,
                            payload,
                        )?;
                        let weight = weight_from_mat(name, mat, false, &load_opts)?;
                        *slot.weight = weight;
                    }
                }
                let cuda =
                    mantle_cuda::Cuda::new().map_err(|e| format!("probe: cuda init: {e}"))?;
                let mut device =
                    mantle_cuda::DeviceModel::from_instance(cuda, dev_instance, dev_opts)
                        .map_err(|e| format!("probe: cuda candidate load: {e}"))?;
                score_candidate_windows(&mut device, &windows, &reference)?.0
            } else {
                let (mut swapped, displaced) = swap_in(runner, members, payloads, method)?;
                let scored = score_candidate_windows(&mut swapped, &windows, &reference);
                runner = restore(swapped, members, displaced)?;
                scored?.0
            };
            #[cfg(not(feature = "cuda"))]
            let stats = {
                let (mut swapped, displaced) = swap_in(runner, members, payloads, method)?;
                let scored = score_candidate_windows(&mut swapped, &windows, &reference);
                runner = restore(swapped, members, displaced)?;
                scored?.0
            };

            done += 1;
            let per = started.elapsed().as_secs_f64() / done as f64;
            eprintln!(
                "probe: [{done}/{total}] {key} {}: kl {:.6} top1 {:.4} ({:.0} s left)",
                method.name,
                stats.mean_kl,
                stats.top1_agree,
                per * (total - done) as f64
            );
            candidates.insert(
                method.name.clone(),
                json!({"bytes": bytes, "kl": stats.mean_kl, "top1": stats.top1_agree}),
            );
        }
        let (first, info) = &members[0];
        let mut row = serde_json::Map::new();
        row.insert("name".into(), json!(key));
        if members.len() > 1 || key != first {
            let names: Vec<&str> = members.iter().map(|(name, _)| name.as_str()).collect();
            row.insert("members".into(), json!(names));
        }
        if info.shape.len() == 3 {
            row.insert("shape".into(), json!(info.shape));
            row.insert("rows".into(), json!(info.shape[0] * info.shape[1]));
            row.insert("cols".into(), json!(info.shape[2]));
        } else {
            row.insert("rows".into(), json!(info.shape[0]));
            row.insert("cols".into(), json!(info.shape[1]));
        }
        row.insert("candidates".into(), Value::Object(candidates));
        rows.push(Value::Object(row));
    }

    // Zero here means every swap was undone and the forward is deterministic,
    // which the per-candidate scores depend on.
    #[cfg(feature = "cuda")]
    let baseline = if let Some((mapped, label, dev_opts)) = &cuda_ctx {
        let cuda = mantle_cuda::Cuda::new().map_err(|e| format!("probe: cuda init: {e}"))?;
        let mut device = mantle_cuda::DeviceModel::load_from_set(cuda, mapped, label, dev_opts)
            .map_err(|e| format!("probe: cuda baseline load: {e}"))?;
        score_candidate_windows(&mut device, &windows, &reference)?
            .0
            .mean_kl
    } else {
        untouched_kl(&mut runner, &windows, &reference)?
    };
    #[cfg(not(feature = "cuda"))]
    let baseline = untouched_kl(&mut runner, &windows, &reference)?;
    if baseline != 0.0 {
        return Err(format!(
            "probe: the untouched model scored KL {baseline} after the candidates; a swap was not undone or the forward is not deterministic"
        )
        .into());
    }

    let method_names: Vec<&str> = methods.iter().map(|m| m.name.as_str()).collect();
    let table = json!({
        "model": model_path.display().to_string(),
        "tokens": total_positions,
        "methods": method_names,
        "score": "kl",
        "metric": "kl is the mean per-position KL(unquantised || candidate) with only this row's tensors quantised; top1 is argmax agreement",
        "tensors": rows,
        "unreachable": unreachable,
    });
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out, serde_json::to_string_pretty(&table)? + "\n")?;
    eprintln!(
        "probe: {} groups x {} methods over {} positions in {:.0} s, {} tensors not reachable",
        groups.len(),
        methods.len(),
        total_positions,
        started.elapsed().as_secs_f64(),
        unreachable.len()
    );
    println!("{}", out.display());
    Ok(())
}

pub(crate) fn encode_candidate(
    name: &str,
    info: &TensorInfo,
    source: &[f32],
    method: &QuantMethod,
    calibration: Option<&Calibration>,
    importance: Option<&HashMap<String, ImportanceTensor>>,
) -> Result<Vec<u8>, Error> {
    let imp = importance.and_then(|map| map.get(name));
    if info.shape.len() == 3 {
        let [experts, rows, cols] = info.shape.as_slice() else {
            return Err(format!("{name}: expected a 3-D stacked weight").into());
        };
        let (payload, _, _) = quantize_stacked_tensor(
            name,
            source,
            *experts,
            *rows,
            *cols,
            method,
            None,
            None,
            imp,
            calibration,
        )?;
        return Ok(payload);
    }
    let &[rows, cols] = info.shape.as_slice() else {
        return Err(format!("{name}: expected a 2-D weight matrix").into());
    };
    let factor = match calibration {
        Some(cal) if matches!(method.family, 'n' | 't') => cal.factor_slice(name, 0, cols)?,
        Some(cal) if method.family == 'c' => cal.factor_fwht64_slice(name, 0, cols)?,
        _ => None,
    };
    let supplied = match imp {
        Some(tensor) if tensor.slices == 1 => tensor.slice(0),
        Some(tensor) => {
            return Err(format!(
                "{name}: importance has {} slices, the tensor is 2-D",
                tensor.slices
            )
            .into());
        }
        None => None,
    };
    let derived = match (supplied, &factor) {
        (None, Some(factor)) => normalised(factor.diag()),
        _ => None,
    };
    let (payload, _, _) = quantize_tensor(
        name,
        source,
        rows,
        cols,
        method,
        None,
        None,
        supplied.or(derived.as_deref()),
        factor.as_deref(),
    )?;
    Ok(payload)
}

/// The group a tensor is scored in: itself, or with `--per-expert` unset, all
/// `experts.<n>.` tensors of one layer and role as `experts.*.`.
fn group_key(name: &str, per_expert: bool) -> String {
    const MARK: &str = ".experts.";
    if !per_expert && let Some(at) = name.find(MARK) {
        let rest = &name[at + MARK.len()..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && rest[digits..].starts_with('.') {
            return format!("{}{MARK}*{}", &name[..at], &rest[digits..]);
        }
    }
    name.to_string()
}

/// Displaced weights for one member, either rank-2 weights or rank-3
/// stacked mats.
pub(crate) enum DisplacedSlots {
    Weights(Vec<Weight>),
    Stacked(Vec<StackedMat>),
}

/// Builds each payload into the weight a container load would produce, swaps
/// it into every slot with that name (a tied head shares the embedding's, a
/// rank-3 stack swaps its StackedMat), and loads a runner over the result, so
/// scratch sized from the weights is rebuilt as a load builds it. Returns the
/// displaced weights per member.
pub(crate) fn swap_in(
    runner: Runner,
    members: &[(String, TensorInfo)],
    payloads: Vec<Vec<u8>>,
    method: &QuantMethod,
) -> Result<(Runner, Vec<DisplacedSlots>), Error> {
    let opts = load_options();
    let mut instance = runner.into_instance();
    let mut displaced = Vec::with_capacity(members.len());
    for ((name, info), payload) in members.iter().zip(payloads) {
        let slots = instance.weight_slots_named(name);
        if !slots.is_empty() {
            if info.shape.len() != 2 {
                return Err(format!("probe: {name} is rank-3 but resolved to 2-D slots").into());
            }
            let mut old = Vec::with_capacity(slots.len());
            // repeat_n moves the original into the final (usually only) slot.
            let copies = std::iter::repeat_n(payload, slots.len());
            for (slot, payload) in slots.into_iter().zip(copies) {
                let mat = Mat::from_owned_raw(info.shape[0], info.shape[1], method.dtype, payload)?;
                let weight = weight_from_mat(name, mat, slot.allow_repack, &opts)?;
                old.push(std::mem::replace(slot.weight, weight));
            }
            displaced.push(DisplacedSlots::Weights(old));
            continue;
        }
        if info.shape.len() != 3 {
            return Err(format!("probe: {name} is not a weight the forward reads").into());
        }
        let stacked_slots = instance.stacked_slots_named(name);
        if stacked_slots.is_empty() {
            return Err(format!("probe: {name} is not a weight the forward reads").into());
        }
        let mut old = Vec::with_capacity(stacked_slots.len());
        let copies = std::iter::repeat_n(payload, stacked_slots.len());
        for (slot, payload) in stacked_slots.into_iter().zip(copies) {
            let rows = slot
                .experts
                .checked_mul(slot.rows_per_expert)
                .ok_or_else(|| format!("probe: {name}: stacked row count overflow"))?;
            let mat = Mat::from_owned_raw(rows, slot.cols, method.dtype, payload)?;
            old.push(std::mem::replace(slot.weight, StackedMat::Quant(mat)));
        }
        displaced.push(DisplacedSlots::Stacked(old));
    }
    Ok((Runner::load(instance)?, displaced))
}

/// Puts the displaced weights back and loads a runner over the original model.
pub(crate) fn restore(
    runner: Runner,
    members: &[(String, TensorInfo)],
    displaced: Vec<DisplacedSlots>,
) -> Result<Runner, Error> {
    let mut instance = runner.into_instance();
    for ((name, _), old) in members.iter().zip(displaced) {
        match old {
            DisplacedSlots::Weights(old) => {
                let slots = instance.weight_slots_named(name);
                if slots.len() != old.len() {
                    return Err(format!("probe: {name} changed slots while it was swapped").into());
                }
                for (slot, weight) in slots.into_iter().zip(old) {
                    *slot.weight = weight;
                }
            }
            DisplacedSlots::Stacked(old) => {
                let slots = instance.stacked_slots_named(name);
                if slots.len() != old.len() {
                    return Err(format!("probe: {name} changed slots while it was swapped").into());
                }
                for (slot, mat) in slots.into_iter().zip(old) {
                    *slot.weight = mat;
                }
            }
        }
    }
    Ok(Runner::load(instance)?)
}

fn untouched_kl(
    runner: &mut Runner,
    windows: &[Vec<i32>],
    reference: &[PositionLogProbs],
) -> Result<f64, Error> {
    Ok(score_candidate_windows(runner, windows, reference)?
        .0
        .mean_kl)
}

fn to_send(err: Box<dyn std::error::Error>) -> Error {
    err.to_string().into()
}

#[cfg(test)]
mod tests {
    use super::group_key;

    #[test]
    fn experts_of_one_layer_and_role_share_a_group() {
        let a = "model.layers.3.feed_forward.experts.0.w1.weight";
        let b = "model.layers.3.feed_forward.experts.17.w1.weight";
        let want = "model.layers.3.feed_forward.experts.*.w1.weight";
        assert_eq!(
            (group_key(a, false), group_key(b, false)),
            (want.into(), want.into())
        );
        assert_ne!(
            group_key("model.layers.3.feed_forward.experts.0.w2.weight", false),
            want,
            "roles stay apart"
        );
        assert_ne!(
            group_key("model.layers.4.feed_forward.experts.0.w1.weight", false),
            want,
            "layers stay apart"
        );
    }

    #[test]
    fn other_tensors_and_per_expert_keep_their_names() {
        for name in [
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.feed_forward.experts.w1.weight",
            "model.layers.3.feed_forward.experts.x1.w1.weight",
            "lm_head.weight",
        ] {
            assert_eq!(group_key(name, false), name);
        }
        let expert = "model.layers.3.feed_forward.experts.0.w1.weight";
        assert_eq!(group_key(expert, true), expert);
    }
}
