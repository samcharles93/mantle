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

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;

use mantle_engine::loader::weight_from_mat;
use mantle_engine::model::Mat;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::Weight;
use mcf::{File, SectionType, TensorIndex};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::compare::{
    PositionLogProbs, load_options, load_runner, score_candidate, score_reference,
};
use crate::probe::{ProbeArgs, quantizable_targets};
use crate::quantize::{QuantMethod, TensorInfo, quantize_tensor, read_tensor_f32};
use crate::text::encode;

type Error = Box<dyn std::error::Error + Send + Sync>;

/// Runs the KL-scored probe and writes its table to `out`.
pub(crate) fn run(
    model_path: &Path,
    text_file: &Path,
    methods: &[QuantMethod],
    args: &ProbeArgs,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    run_inner(model_path, text_file, methods, args, out)
        .map_err(|err| -> Box<dyn std::error::Error> { err })
}

fn run_inner(
    model_path: &Path,
    text_file: &Path,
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

    let (runner, tokenizer) = load_runner(model_path, args.tokens + 1).map_err(to_send)?;
    let text = std::fs::read_to_string(text_file)?;
    let tokens = encode(&tokenizer, &text)?;
    if tokens.len() < 2 {
        return Err("probe: the text file has fewer than two tokens".into());
    }
    let window = &tokens[..tokens.len().min(args.tokens + 1)];

    let file = File::open(model_path)?;
    let index_section = file
        .section(SectionType::TENSOR_INDEX)
        .ok_or("probe: missing tensor index section")?;
    let index_bytes = file.read_section(index_section)?;
    let index = TensorIndex::parse(&index_bytes)?;
    let data_section = mcf::validate_tensor_store(&file, &index)?;
    let targets = quantizable_targets(&index, args.tensors.as_deref()).map_err(to_send)?;

    // Only weights the forward reads can be swapped; the rest are listed.
    let mut instance = runner.into_instance();
    let reachable: HashSet<String> = instance
        .weight_slots()
        .iter()
        .map(|slot| slot.weight.name().to_string())
        .collect();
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

    let reference = score_reference(&mut runner, window)?;

    let total = groups.len() * methods.len();
    let started = Instant::now();
    let mut done = 0usize;
    let mut rows: Vec<Value> = Vec::with_capacity(groups.len());
    for (key, members) in &groups {
        let sources: Vec<Vec<f32>> = members
            .par_iter()
            .map(|(name, info)| read_tensor_f32(&file, &index, info, name, &data_section))
            .collect::<Result<_, _>>()?;
        let mut candidates = serde_json::Map::new();
        for method in methods {
            let payloads: Vec<Vec<u8>> = members
                .par_iter()
                .zip(sources.par_iter())
                .map(|((name, info), source)| {
                    let mut work = source.clone();
                    quantize_tensor(
                        name,
                        &mut work,
                        info.shape[0],
                        info.shape[1],
                        method,
                        None,
                        None,
                        None,
                        // KL scoring captures no activations, so the
                        // activation-aware encoders run unweighted here.
                        None,
                        None,
                    )
                    .map(|(payload, _, _)| payload)
                })
                .collect::<Result<_, _>>()?;
            let bytes: u64 = payloads.iter().map(|p| p.len() as u64).sum();

            let (mut swapped, displaced) = swap_in(runner, members, payloads, method)?;
            let scored = score_candidate(&mut swapped, window, &reference);
            runner = restore(swapped, members, displaced)?;
            let (stats, _) = scored?;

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
        row.insert("rows".into(), json!(info.shape[0]));
        row.insert("cols".into(), json!(info.shape[1]));
        row.insert("candidates".into(), Value::Object(candidates));
        rows.push(Value::Object(row));
    }

    // Zero here means every swap was undone and the forward is deterministic,
    // which the per-candidate scores depend on.
    let baseline = untouched_kl(&mut runner, window, &reference)?;
    if baseline != 0.0 {
        return Err(format!(
            "probe: the untouched model scored KL {baseline} after the candidates; a swap was not undone or the forward is not deterministic"
        )
        .into());
    }

    let method_names: Vec<&str> = methods.iter().map(|m| m.name.as_str()).collect();
    let table = json!({
        "model": model_path.display().to_string(),
        "tokens": window.len() - 1,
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
        window.len() - 1,
        started.elapsed().as_secs_f64(),
        unreachable.len()
    );
    println!("{}", out.display());
    Ok(())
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

/// Builds each payload into the weight a container load would produce, swaps
/// it into every slot with that name (a tied head shares the embedding's), and
/// loads a runner over the result, so scratch sized from the weights is
/// rebuilt as a load builds it. Returns the displaced weights per member.
fn swap_in(
    runner: Runner,
    members: &[(String, TensorInfo)],
    payloads: Vec<Vec<u8>>,
    method: &QuantMethod,
) -> Result<(Runner, Vec<Vec<Weight>>), Error> {
    let opts = load_options();
    let mut instance = runner.into_instance();
    let mut displaced = Vec::with_capacity(members.len());
    for ((name, info), payload) in members.iter().zip(payloads) {
        let slots = instance.weight_slots_named(name);
        if slots.is_empty() {
            return Err(format!("probe: {name} is not a weight the forward reads").into());
        }
        let mut old = Vec::with_capacity(slots.len());
        for slot in slots {
            let mat =
                Mat::from_owned_raw(info.shape[0], info.shape[1], method.dtype, payload.clone())?;
            let weight = weight_from_mat(name, mat, slot.allow_repack, &opts)?;
            old.push(std::mem::replace(slot.weight, weight));
        }
        displaced.push(old);
    }
    Ok((Runner::load(instance)?, displaced))
}

/// Puts the displaced weights back and loads a runner over the original model.
fn restore(
    runner: Runner,
    members: &[(String, TensorInfo)],
    displaced: Vec<Vec<Weight>>,
) -> Result<Runner, Error> {
    let mut instance = runner.into_instance();
    for ((name, _), old) in members.iter().zip(displaced) {
        let slots = instance.weight_slots_named(name);
        if slots.len() != old.len() {
            return Err(format!("probe: {name} changed slots while it was swapped").into());
        }
        for (slot, weight) in slots.into_iter().zip(old) {
            *slot.weight = weight;
        }
    }
    Ok(Runner::load(instance)?)
}

fn untouched_kl(
    runner: &mut Runner,
    window: &[i32],
    reference: &[PositionLogProbs],
) -> Result<f64, Error> {
    Ok(score_candidate(runner, window, reference)?.0.mean_kl)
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
