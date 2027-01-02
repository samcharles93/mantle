//! `mantle allocate`: choose a quantisation method per tensor from a probe
//! table.
//!
//! Picks one method per tensor so the total size fits a byte budget with the
//! least summed error. This is a multiple-choice knapsack, solved by dynamic
//! programming over a scaled budget. The output is the assignment JSON that
//! `mantle quantize --assignments` reads.
//!
//! By default (`--metric auto`), `kl` is used when the table was probed with
//! `--score kl`, otherwise `rel_mse` when present, and `abs_mse` otherwise.
//! `--keep`, `--floor`, and `--pin` constrain individual tensors or wildcard
//! groups. A row that names `members` scores a group of tensors together, so
//! they get one method and each member is written out by name.
//!
//! Summing per-tensor cost is an approximation; check the result with
//! `mantle compare`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::quantize::parse_quant_method;
use clap::Args;
use mantle_engine::{RoleAction, TensorClassification, TensorRole};
use mcf::{ContainerSet, SectionType, TensorIndex, expected_tensor_size, is_stacked_quant_dtype};

/// Arguments for `mantle allocate`.
#[derive(Args, Debug)]
pub struct AllocateArgs {
    /// Cost table from `mantle probe`
    #[arg(index = 1, value_name = "PROBE")]
    pub probe_pos: Option<PathBuf>,

    /// Output file
    #[arg(index = 2, value_name = "OUT")]
    pub out_pos: Option<PathBuf>,

    /// Cost table from `mantle probe`
    #[arg(long = "probe", value_name = "PATH")]
    pub probe: Option<PathBuf>,

    /// Output assignments JSON path
    #[arg(long = "out", value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Size budget (e.g. 2.5GiB, 800MiB, or raw bytes)
    #[arg(
        long = "budget",
        value_name = "SIZE",
        conflicts_with = "budget_bytes",
        help_heading = "Allocation"
    )]
    pub budget: Option<String>,

    /// Size budget in raw bytes (deprecated alias for `--budget`)
    #[arg(
        long = "budget-bytes",
        value_name = "BYTES",
        conflicts_with = "budget",
        help_heading = "Allocation"
    )]
    pub budget_bytes: Option<u64>,

    /// Model container whose full tensor list is allocated
    ///
    /// Defaults to the probe table's model path when it exists on disk.
    #[arg(
        short = 'm',
        long = "model",
        value_name = "PATH",
        help_heading = "Allocation"
    )]
    pub model: Option<PathBuf>,

    /// Fallback method for tensors absent from the probe table
    #[arg(
        long = "default",
        value_name = "METHOD",
        default_value = "q8",
        help_heading = "Allocation"
    )]
    pub default: String,

    /// Disable built-in role-based keep and floor rules
    ///
    /// Also disables the q8 embedding floor for tensors absent from the probe
    /// table.
    #[arg(long = "no-arch-defaults", help_heading = "Allocation")]
    pub no_arch_defaults: bool,

    /// Leave tensors with this architecture role unchanged
    ///
    /// Roles: diffusion-control, router, control-gate, vision-tower,
    /// audio-tower, prediction-head, embedding, per-layer-input, core-matrix,
    /// routed-expert or non-matrix. Repeatable.
    #[arg(long = "keep-role", value_name = "ROLE", help_heading = "Allocation")]
    pub keep_role: Vec<String>,

    /// Force tensors with this architecture role to a method (ROLE=METHOD)
    ///
    /// Accepts the same role names as --keep-role. Repeatable.
    #[arg(
        long = "pin-role",
        value_name = "ROLE=METHOD",
        help_heading = "Allocation"
    )]
    pub pin_role: Vec<String>,

    /// Restrict candidates to these comma-separated methods
    #[arg(long = "allow", value_name = "LIST", help_heading = "Allocation")]
    pub allow: Option<String>,

    /// Candidate cost metric (`auto` prefers `kl`, then `rel_mse`, then `abs_mse`)
    #[arg(
        long = "metric",
        default_value = "auto",
        value_parser = ["auto", "kl", "rel_mse", "abs_mse"],
        help_heading = "Allocation"
    )]
    pub metric: String,

    /// Keep tensors matching `*`-wildcard unquantised (`keep`)
    #[arg(long = "keep", value_name = "PATTERN", help_heading = "Allocation")]
    pub keep: Vec<String>,

    /// Require at least METHOD's byte size for matching tensors
    #[arg(
        long = "floor",
        value_name = "PATTERN=METHOD",
        help_heading = "Allocation"
    )]
    pub floor: Vec<String>,

    /// Force matching tensors to METHOD
    #[arg(
        long = "pin",
        value_name = "PATTERN=METHOD",
        help_heading = "Allocation"
    )]
    pub pin: Vec<String>,

    /// Unquantised reference .mcf model for Stage-2 joint-KL swaps
    #[arg(
        long = "refine-model",
        value_name = "PATH",
        help_heading = "Stage-2 Refinement"
    )]
    pub refine_model: Option<PathBuf>,

    /// Evaluation text file(s) for Stage-2 refinement (repeatable or comma-separated)
    #[arg(
        long = "refine-text",
        value_name = "PATH",
        value_delimiter = ',',
        help_heading = "Stage-2 Refinement"
    )]
    pub refine_text: Vec<PathBuf>,

    /// Tokens scored during Stage-2 refinement
    #[arg(
        long = "refine-tokens",
        value_name = "N",
        default_value_t = 64,
        help_heading = "Stage-2 Refinement"
    )]
    pub refine_tokens: usize,

    /// Maximum accepted upgrade/downgrade swap rounds
    #[arg(
        long = "refine-steps",
        value_name = "N",
        default_value_t = 16,
        help_heading = "Stage-2 Refinement"
    )]
    pub refine_steps: usize,

    /// Backend for Stage-2 joint-KL refinement (auto uses CUDA when built with CUDA)
    #[arg(
        long = "refine-backend",
        value_name = "MODE",
        default_value = "auto",
        value_parser = ["auto", "cpu", "cuda"],
        help_heading = "Stage-2 Refinement"
    )]
    pub refine_backend: String,

    /// Importance file for Stage-2 candidate encoding
    #[arg(long, value_name = "PATH", help_heading = "Stage-2 Refinement")]
    pub importance: Option<PathBuf>,

    /// GPTQ calibration file for Stage-2 candidate encoding
    #[arg(long, value_name = "PATH", help_heading = "Stage-2 Refinement")]
    pub calibration: Option<PathBuf>,

    /// GPTQ damping factor (with `--calibration`)
    #[arg(long, value_name = "VAL", default_value_t = mcf::DEFAULT_DAMP, help_heading = "Stage-2 Refinement")]
    pub damp: f64,

    /// Code highest-energy columns first (with `--calibration`)
    #[arg(long = "act-order", help_heading = "Stage-2 Refinement")]
    pub act_order: bool,
}

/// Upper bound on dynamic-programming cells for the budget axis.
const MAX_BUDGET_UNITS: u64 = 250_000;

struct Entry {
    name: String,
    /// The tensors this row assigns: its own name, or the group's members.
    members: Vec<String>,
    /// `(method, bytes, cost)` per candidate, cheapest first.
    options: Vec<(String, u64, f64)>,
}

// One backtracking row. Each cell holds a candidate or an all-ones hole;
// rounding to 1, 2, 4 or 8 bits keeps a cell inside one byte.
struct ChoiceRow {
    data: Vec<u8>,
    bits: usize,
    mask: u8,
}

impl ChoiceRow {
    fn new(cells: usize, options: usize) -> Self {
        debug_assert!((1..=u8::MAX as usize).contains(&options));
        let bits = (options.ilog2() as usize + 1).next_power_of_two();
        Self {
            data: vec![u8::MAX; (cells * bits).div_ceil(8)],
            bits,
            mask: u8::MAX >> (8 - bits),
        }
    }

    fn set(&mut self, cell: usize, option: u8) {
        let bit = cell * self.bits;
        let byte = &mut self.data[bit / 8];
        let shift = bit % 8;
        *byte = (*byte & !(self.mask << shift)) | (option << shift);
    }

    fn get(&self, cell: usize) -> Option<u8> {
        let bit = cell * self.bits;
        let option = (self.data[bit / 8] >> (bit % 8)) & self.mask;
        (option != self.mask).then_some(option)
    }
}

struct PatternRule {
    pattern: String,
    method: String,
}

fn canonical_method_name(raw: &str) -> String {
    parse_quant_method(raw)
        .map(|method| method.name)
        .unwrap_or_else(|_| raw.to_string())
}

fn parse_pattern_rule(flag: &str, raw: &str) -> Result<PatternRule, String> {
    let Some((pattern, method)) = raw.rsplit_once('=') else {
        return Err(format!(
            "allocate: {flag} {raw:?} must have the form PATTERN=METHOD"
        ));
    };
    let pattern = pattern.trim();
    let method = method.trim();
    if pattern.is_empty() || method.is_empty() {
        return Err(format!(
            "allocate: {flag} {raw:?} must have non-empty PATTERN and METHOD"
        ));
    }
    Ok(PatternRule {
        pattern: pattern.to_string(),
        method: canonical_method_name(method),
    })
}

pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut match_ti = 0usize;
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star = Some(pi);
            pi += 1;
            match_ti = ti;
        } else if let Some(star_pi) = star {
            pi = star_pi + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn matches_entry(pattern: &str, name: &str, members: &[String]) -> bool {
    glob_match(pattern, name) || members.iter().any(|member| glob_match(pattern, member))
}

fn resolve_cost_key(
    metric: &str,
    table: &serde_json::Value,
    tensors: &[serde_json::Value],
) -> String {
    if metric != "auto" {
        return metric.to_string();
    }
    if table.get("score").and_then(serde_json::Value::as_str) == Some("kl") {
        return "kl".to_string();
    }
    let has_rel_mse = tensors
        .iter()
        .filter_map(|tensor| {
            tensor
                .get("candidates")
                .and_then(serde_json::Value::as_object)
        })
        .flat_map(|candidates| candidates.values())
        .any(|data| data.get("rel_mse").is_some());
    if has_rel_mse {
        "rel_mse".to_string()
    } else {
        "abs_mse".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn select_pinned(
    pin_rules: &[PatternRule],
    keep: &[String],
    pin_role_rules: &[(TensorRole, String)],
    keep_roles: &[TensorRole],
    classification: &TensorClassification,
    no_arch_defaults: bool,
    name: &str,
    members: &[String],
) -> Result<Option<String>, String> {
    let mut pinned: Option<String> = None;
    for rule in pin_rules {
        if matches_entry(&rule.pattern, name, members) {
            if let Some(prev) = &pinned
                && prev != &rule.method
            {
                return Err(format!(
                    "allocate: {name} matches conflicting --pin rules ({prev} vs {})",
                    rule.method
                ));
            }
            pinned = Some(rule.method.clone());
        }
    }
    for (role, method) in pin_role_rules {
        if *role == classification.role {
            if let Some(prev) = &pinned
                && prev != method
            {
                return Err(format!(
                    "allocate: {name} matches conflicting --pin/--pin-role rules ({prev} vs {method})"
                ));
            }
            pinned = Some(method.clone());
        }
    }
    if pinned.is_none()
        && (keep
            .iter()
            .any(|pattern| matches_entry(pattern, name, members))
            || keep_roles.contains(&classification.role))
    {
        pinned = Some("keep".to_string());
    }
    if classification.default_action == RoleAction::MandatoryKeep
        && classification.role != TensorRole::NonMatrix
    {
        pinned = Some("keep".to_string());
    }
    if pinned.is_none()
        && !no_arch_defaults
        && classification.default_action == RoleAction::DefaultKeep
    {
        pinned = Some("keep".to_string());
    }
    Ok(pinned)
}

fn probe_pattern_matches(tensors: &[serde_json::Value], pattern: &str) -> bool {
    tensors.iter().any(|tensor| {
        let Some(name) = tensor.get("name").and_then(serde_json::Value::as_str) else {
            return false;
        };
        let members: Vec<String> = match tensor.get("members").and_then(serde_json::Value::as_array)
        {
            Some(list) => list
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_string)
                .collect(),
            None => vec![name.to_string()],
        };
        matches_entry(pattern, name, &members)
    })
}

fn shape_u64(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|&dim| dim as u64).collect()
}

pub fn run(mut args: AllocateArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut free = crate::Positionals::new(
        "allocate",
        [args.probe_pos.take(), args.out_pos.take()]
            .into_iter()
            .flatten(),
    );
    let probe = free.require(args.probe.take(), "PROBE", "--probe")?;
    let out = free.require(args.out.take(), "OUT", "--out")?;
    free.finish()?;
    let budget_bytes = match (args.budget.as_deref(), args.budget_bytes) {
        (Some(raw), None) => {
            crate::parse_byte_size(raw).map_err(|err| format!("allocate: --budget: {err}"))?
        }
        (None, Some(bytes)) => bytes,
        (None, None) => {
            return Err("allocate: missing --budget (or --budget-bytes)".into());
        }
        (Some(_), Some(_)) => {
            return Err("allocate: --budget and --budget-bytes are mutually exclusive".into());
        }
    };
    if budget_bytes == 0 {
        return Err("allocate: --budget must be greater than zero".into());
    }

    let floor_rules: Vec<PatternRule> = args
        .floor
        .iter()
        .map(|raw| parse_pattern_rule("--floor", raw))
        .collect::<Result<_, _>>()?;
    let pin_rules: Vec<PatternRule> = args
        .pin
        .iter()
        .map(|raw| parse_pattern_rule("--pin", raw))
        .collect::<Result<_, _>>()?;
    let keep_roles: Vec<TensorRole> = args
        .keep_role
        .iter()
        .map(|raw| {
            mantle_engine::parse_role(raw).map_err(|err| format!("allocate: --keep-role: {err}"))
        })
        .collect::<Result<_, _>>()?;
    let pin_role_rules: Vec<(TensorRole, String)> = args
        .pin_role
        .iter()
        .map(|raw| {
            let rule = parse_pattern_rule("--pin-role", raw)?;
            let role = mantle_engine::parse_role(&rule.pattern)
                .map_err(|err| format!("allocate: --pin-role: {err}"))?;
            Ok((role, rule.method))
        })
        .collect::<Result<_, String>>()?;

    let text = std::fs::read_to_string(&probe)?;
    let table: serde_json::Value = serde_json::from_str(&text)?;
    let tensors = table
        .get("tensors")
        .and_then(serde_json::Value::as_array)
        .ok_or("allocate: the probe table has no \"tensors\" array")?;

    let cost_key = resolve_cost_key(&args.metric, &table, tensors);

    let allowed: Option<Vec<String>> = args.allow.as_ref().map(|raw| {
        raw.split(',')
            .map(str::trim)
            .filter(|method| !method.is_empty())
            .map(canonical_method_name)
            .collect()
    });

    // Open the container when one is available (explicit --model or the probe
    // table's model path on disk), returning every tensor it declares.
    let model_path: Option<PathBuf> = match args.model.as_ref() {
        Some(path) => Some(path.clone()),
        None => table
            .get("model")
            .and_then(serde_json::Value::as_str)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_file()),
    };
    let mut container_tensors: BTreeMap<String, crate::quantize::TensorInfo> = BTreeMap::new();
    let mut cfg_opt: Option<mantle_engine::HFConfig> = None;
    let mut spec_opt: Option<mantle_engine::ArchSpec> = None;
    if let Some(path) = &model_path {
        let set = ContainerSet::open(path)
            .map_err(|err| format!("allocate: --model {}: {err}", path.display()))?;
        let file = set.primary();
        let index_bytes = file
            .read_metadata_section(SectionType::TENSOR_INDEX)?
            .ok_or_else(|| format!("allocate: {}: missing tensor index section", path.display()))?;
        let index = TensorIndex::parse(&index_bytes)?;
        mcf::validate_split_tensor_store(&set, &index)?;
        for (name, position) in crate::quantize::sorted_tensors(&index)? {
            let info = crate::quantize::tensor_info_at(&index, position)?;
            container_tensors.insert(name.to_owned(), info);
        }
        if let Some(bytes) = file.read_metadata_section(SectionType::HF_CONFIG_JSON)?
            && let Ok(mut cfg) = mantle_engine::load_hf_config_bytes(&bytes)
            && let Ok(spec) = mantle_engine::detect_arch(&mut cfg)
        {
            cfg_opt = Some(cfg);
            spec_opt = Some(spec);
        }
    }
    let have_container = model_path.is_some();
    let cfg = cfg_opt.as_ref();
    let spec = spec_opt.as_ref();

    let mut entries: Vec<Entry> = Vec::with_capacity(tensors.len());
    let mut kept_members: Vec<String> = Vec::new();
    let mut kept_rows = 0usize;
    let mut covered: HashSet<String> = HashSet::new();

    for tensor in tensors {
        let name = tensor
            .get("name")
            .and_then(serde_json::Value::as_str)
            .ok_or("allocate: a tensor has no name")?
            .to_string();
        let candidates = tensor
            .get("candidates")
            .and_then(serde_json::Value::as_object)
            .ok_or("allocate: a tensor has no candidates")?;
        let members = match tensor.get("members").and_then(serde_json::Value::as_array) {
            Some(list) => list
                .iter()
                .map(|member| {
                    member
                        .as_str()
                        .map(str::to_string)
                        .ok_or_else(|| format!("allocate: {name}: a member is not a name"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![name.clone()],
        };
        covered.extend(members.iter().cloned());
        if container_tensors.contains_key(&name) {
            covered.insert(name.clone());
        }
        let shape_for_class: Vec<usize> = if let Some(info) = members
            .iter()
            .find_map(|member| container_tensors.get(member))
        {
            info.shape.clone()
        } else if let Some(shape) = tensor.get("shape").and_then(serde_json::Value::as_array) {
            shape
                .iter()
                .filter_map(|d| d.as_u64().map(|d| d as usize))
                .collect()
        } else {
            let rows = tensor
                .get("rows")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1) as usize;
            let cols = tensor
                .get("cols")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1) as usize;
            vec![rows, cols]
        };
        let first_name = members.first().map(String::as_str).unwrap_or(&name);
        let classification =
            mantle_engine::classify_tensor_role_shape(cfg, spec, first_name, &shape_for_class);
        if classification.role == TensorRole::NonMatrix {
            continue;
        }
        let shape_rank3 = shape_for_class.len() == 3;
        let compatible = |method: &str| -> bool {
            if !shape_rank3 {
                return true;
            }
            if method == "keep" {
                return true;
            }
            parse_quant_method(method).is_ok_and(|m| m.keep || is_stacked_quant_dtype(m.dtype))
        };

        let pinned_method = select_pinned(
            &pin_rules,
            &args.keep,
            &pin_role_rules,
            &keep_roles,
            &classification,
            args.no_arch_defaults,
            &name,
            &members,
        )?;

        if let Some(pin) = &pinned_method {
            if pin != "keep" && !compatible(pin) {
                return Err(format!(
                    "allocate: {name}: method {pin} cannot quantize a rank-3 stacked tensor (use nq4-*, tq-*, tc*-*, or keep)"
                )
                .into());
            }
            if pin == "keep" && !candidates.contains_key("keep") {
                kept_rows += 1;
                kept_members.extend(members);
                continue;
            }
            let data = candidates.get(pin).ok_or_else(|| {
                format!("allocate: {name}: --pin method {pin} is not in candidates")
            })?;
            let bytes = data
                .get("bytes")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("allocate: {name}: {pin} has no bytes"))?;
            let cost = data
                .get(&cost_key)
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| format!("allocate: {name}: {pin} has no {cost_key}"))?;
            entries.push(Entry {
                name,
                members,
                options: vec![(pin.clone(), bytes, cost)],
            });
            continue;
        }

        let mut floor_bytes: Option<u64> = None;
        let mut user_floor_matched = false;
        for rule in &floor_rules {
            if matches_entry(&rule.pattern, &name, &members) {
                user_floor_matched = true;
                let data = candidates.get(&rule.method).ok_or_else(|| {
                    format!(
                        "allocate: {name}: --floor method {} is not in candidates",
                        rule.method
                    )
                })?;
                let bytes = data
                    .get("bytes")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| format!("allocate: {name}: {} has no bytes", rule.method))?;
                floor_bytes = Some(floor_bytes.map_or(bytes, |prev| prev.max(bytes)));
            }
        }
        if !user_floor_matched
            && !args.no_arch_defaults
            && let RoleAction::DefaultFloor(method) = classification.default_action
            && let Some(data) = candidates.get(method)
            && let Some(bytes) = data.get("bytes").and_then(serde_json::Value::as_u64)
        {
            floor_bytes = Some(floor_bytes.map_or(bytes, |prev| prev.max(bytes)));
        }

        let constrained = floor_bytes.is_some() || allowed.is_some();

        let mut options: Vec<(String, u64, f64)> = Vec::with_capacity(candidates.len());
        for (method, data) in candidates {
            if !compatible(method) {
                continue;
            }
            if let Some(allowed) = &allowed
                && !allowed.iter().any(|want| want == method)
            {
                continue;
            }
            let bytes = data
                .get("bytes")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("allocate: {name}: {method} has no bytes"))?;
            if let Some(min_bytes) = floor_bytes
                && bytes < min_bytes
            {
                continue;
            }
            let cost = data
                .get(&cost_key)
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| format!("allocate: {name}: {method} has no {cost_key}"))?;
            options.push((method.clone(), bytes, cost));
        }
        if options.is_empty() {
            if shape_rank3 {
                return Err(format!(
                    "allocate: {name}: rank-3 stacked expert requires nq*/tq*/tc* candidates or keep"
                )
                .into());
            }
            return Err(format!("allocate: {name} has no eligible candidates").into());
        }
        if !shape_rank3 && !constrained && options.len() < 2 {
            return Err(format!(
                "allocate: {name} has {} candidate(s); a choice needs two",
                options.len()
            )
            .into());
        }
        if options.len() > u8::MAX as usize {
            return Err(format!(
                "allocate: {name} has {} candidates (max {})",
                options.len(),
                u8::MAX
            )
            .into());
        }
        options.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        prune_dominated(&mut options);
        entries.push(Entry {
            name,
            members,
            options,
        });
    }

    // Every remaining quantizable container tensor absent from the probe table
    // is assigned explicitly rather than dropped.
    if have_container {
        for (name, info) in &container_tensors {
            if covered.contains(name) {
                continue;
            }
            if !crate::quantize::is_quantizable_dtype(info.dtype) {
                continue;
            }
            let classification =
                mantle_engine::classify_tensor_role_shape(cfg, spec, name, &info.shape);
            if classification.role == TensorRole::NonMatrix {
                continue;
            }
            let members = vec![name.clone()];
            let pinned = select_pinned(
                &pin_rules,
                &args.keep,
                &pin_role_rules,
                &keep_roles,
                &classification,
                args.no_arch_defaults,
                name,
                &members,
            )?;
            let method_name = if let Some(pin) = pinned {
                pin
            } else if !args.no_arch_defaults {
                match classification.default_action {
                    RoleAction::DefaultFloor(method) => method.to_string(),
                    _ => args.default.clone(),
                }
            } else {
                args.default.clone()
            };
            if method_name == "keep" {
                kept_rows += 1;
                kept_members.push(name.clone());
                continue;
            }
            let method = parse_quant_method(&method_name)
                .map_err(|err| format!("allocate: {name}: {err}"))?;
            if method.keep {
                kept_rows += 1;
                kept_members.push(name.clone());
                continue;
            }
            if info.shape.len() == 3 && !is_stacked_quant_dtype(method.dtype) {
                return Err(format!(
                    "allocate: method {} cannot quantize rank-3 stacked tensor {name}; pass --default nq4-32 or --keep for unprobed stacked expert {name}",
                    method.name
                )
                .into());
            }
            let bytes = expected_tensor_size(&shape_u64(&info.shape), method.dtype)
                .map_err(|err| format!("allocate: {name}: {err}"))?;
            entries.push(Entry {
                name: name.clone(),
                members,
                options: vec![(method.name.clone(), bytes, 0.0)],
            });
        }
    }

    if entries.is_empty() && kept_members.is_empty() {
        return Err("allocate: the cost table is empty".into());
    }

    let (total, summed_error, dp_cells, mut assigned, chosen, method_bytes) = if entries.is_empty()
    {
        (
            0u64,
            0.0f64,
            0usize,
            Vec::new(),
            Vec::new(),
            Default::default(),
        )
    } else {
        let floor: u64 = entries.iter().map(|entry| entry.options[0].1).sum();
        if floor > budget_bytes {
            return Err(format!(
                "allocate: the cheapest assignment needs {floor} bytes, budget is {budget_bytes}"
            )
            .into());
        }

        let unit = budget_bytes.div_ceil(MAX_BUDGET_UNITS).max(1);
        let units = (budget_bytes / unit) as usize;

        let mut dp = vec![f64::INFINITY; units + 1];
        dp[0] = 0.0;
        let mut choice = Vec::with_capacity(entries.len());
        let mut next = vec![f64::INFINITY; units + 1];
        for entry in &entries {
            let mut row = ChoiceRow::new(units + 1, entry.options.len());
            next.fill(f64::INFINITY);
            for (option_index, (_, bytes, entry_cost)) in entry.options.iter().enumerate() {
                let cost = (bytes / unit) as usize;
                if cost > units {
                    continue;
                }
                for j in cost..=units {
                    let previous = dp[j - cost];
                    if !previous.is_finite() {
                        continue;
                    }
                    let candidate = previous + entry_cost;
                    if candidate < next[j] {
                        next[j] = candidate;
                        row.set(j, option_index as u8);
                    }
                }
            }
            choice.push(row);
            std::mem::swap(&mut dp, &mut next);
        }

        let (best, _) = dp
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_finite())
            .min_by(|(ja, va), (jb, vb)| va.total_cmp(vb).then_with(|| ja.cmp(jb)))
            .ok_or("allocate: no feasible assignment fits the budget")?;

        let mut picks: Vec<u8> = vec![0; entries.len()];
        let mut j = best;
        for i in (0..entries.len()).rev() {
            let option_index = choice[i]
                .get(j)
                .ok_or("allocate: the dynamic program left a hole")?;
            picks[i] = option_index;
            let bytes = entries[i].options[option_index as usize].1;
            let cost = (bytes / unit) as usize;
            if cost > j {
                return Err("allocate: backtracking overran the budget".into());
            }
            j -= cost;
        }
        drop((choice, dp, next));

        let mut total: u64 = entries
            .iter()
            .zip(&picks)
            .map(|(entry, &pick)| entry.options[pick as usize].1)
            .sum();
        while total > budget_bytes {
            let mut best_downgrade: Option<(usize, f64)> = None;
            for (i, entry) in entries.iter().enumerate() {
                let pick = picks[i] as usize;
                if pick == 0 {
                    continue;
                }
                let (_, here, here_error) = &entry.options[pick];
                let (_, below, below_error) = &entry.options[pick - 1];
                let saved = here.saturating_sub(*below);
                if saved == 0 {
                    continue;
                }
                let penalty = (below_error - here_error).max(0.0) / saved as f64;
                if best_downgrade.is_none_or(|(_, best)| penalty < best) {
                    best_downgrade = Some((i, penalty));
                }
            }
            let Some((i, _)) = best_downgrade else {
                return Err("allocate: the budget cannot be met with these methods".into());
            };
            let before = entries[i].options[picks[i] as usize].1;
            picks[i] -= 1;
            let after = entries[i].options[picks[i] as usize].1;
            total -= before.saturating_sub(after);
        }

        if let Some(refine_model) = args.refine_model.as_deref() {
            if args.refine_text.is_empty() {
                return Err("allocate: --refine-model requires at least one --refine-text".into());
            }
            total = refine_joint_kl(
                refine_model,
                &args,
                &entries,
                &mut picks,
                total,
                budget_bytes,
            )?;
        }

        let mut chosen: Vec<(String, String, u64, f64)> = Vec::with_capacity(entries.len());
        for (entry, &pick) in entries.iter().zip(&picks) {
            let (method, bytes, cost) = &entry.options[pick as usize];
            chosen.push((entry.name.clone(), method.clone(), *bytes, *cost));
        }
        let assigned: Vec<(String, String)> = entries
            .iter()
            .zip(&chosen)
            .flat_map(|(entry, (_, method, _, _))| {
                entry
                    .members
                    .iter()
                    .map(move |member| (member.clone(), method.clone()))
            })
            .collect();
        let summed_error: f64 = chosen.iter().map(|(_, _, _, error)| error).sum();
        let method_bytes: std::collections::BTreeMap<String, u64> =
            chosen
                .iter()
                .fold(Default::default(), |mut acc, (_, method, bytes, _)| {
                    *acc.entry(method.clone()).or_default() += bytes;
                    acc
                });
        (
            total,
            summed_error,
            (units + 1) * entries.len(),
            assigned,
            chosen,
            method_bytes,
        )
    };

    for member in &kept_members {
        assigned.push((member.clone(), "keep".to_string()));
    }

    // Report unmatched user patterns and, when no container was read, emit
    // unmatched --keep / --pin rules into the assignment so they are not
    // silently lost.
    let mut unmatched_keeps: Vec<String> = Vec::new();
    for pattern in &args.keep {
        let matched = if have_container {
            container_tensors
                .keys()
                .any(|name| glob_match(pattern, name))
        } else {
            probe_pattern_matches(tensors, pattern)
        };
        if !matched {
            eprintln!("allocate: warning: --keep {pattern:?} matched no tensors");
            unmatched_keeps.push(pattern.clone());
        }
    }
    let mut unmatched_pins: Vec<PatternRule> = Vec::new();
    for rule in &pin_rules {
        let matched = if have_container {
            container_tensors
                .keys()
                .any(|name| glob_match(&rule.pattern, name))
        } else {
            probe_pattern_matches(tensors, &rule.pattern)
        };
        if !matched {
            eprintln!(
                "allocate: warning: --pin {:?} matched no tensors",
                format!("{}={}", rule.pattern, rule.method)
            );
            unmatched_pins.push(PatternRule {
                pattern: rule.pattern.clone(),
                method: rule.method.clone(),
            });
        }
    }
    for rule in &floor_rules {
        let matched = if have_container {
            container_tensors
                .keys()
                .any(|name| glob_match(&rule.pattern, name))
        } else {
            probe_pattern_matches(tensors, &rule.pattern)
        };
        if !matched {
            eprintln!(
                "allocate: warning: --floor {:?} matched no tensors",
                format!("{}={}", rule.pattern, rule.method)
            );
        }
    }
    if !have_container {
        let mut seen_assigned: HashSet<String> =
            assigned.iter().map(|(name, _)| name.clone()).collect();
        for pattern in unmatched_keeps {
            if seen_assigned.insert(pattern.clone()) {
                assigned.push((pattern, "keep".to_string()));
            }
        }
        for rule in unmatched_pins {
            if seen_assigned.insert(rule.pattern.clone()) {
                assigned.push((rule.pattern, rule.method));
            }
        }
    }

    let breakdown = if have_container {
        let probe_names: HashSet<String> = tensors
            .iter()
            .flat_map(|tensor| {
                let name = tensor
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();
                match tensor.get("members").and_then(serde_json::Value::as_array) {
                    Some(list) => list
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::to_string)
                        .collect::<Vec<_>>(),
                    None => vec![name],
                }
            })
            .collect();
        let mut probed_bytes = 0u64;
        let mut unprobed_quantized_bytes = 0u64;
        let mut quantized_names: HashSet<String> = HashSet::new();
        for (name, method_name) in &assigned {
            let Some(info) = container_tensors.get(name) else {
                continue;
            };
            if let Ok(method) = parse_quant_method(method_name)
                && !method.keep
            {
                let bytes = expected_tensor_size(&shape_u64(&info.shape), method.dtype)
                    .unwrap_or(info.data_size);
                quantized_names.insert(name.clone());
                if probe_names.contains(name) {
                    probed_bytes = probed_bytes.saturating_add(bytes);
                } else {
                    unprobed_quantized_bytes = unprobed_quantized_bytes.saturating_add(bytes);
                }
            }
        }
        let kept_bytes: u64 = container_tensors
            .iter()
            .filter(|(name, _)| !quantized_names.contains(*name))
            .map(|(_, info)| info.data_size)
            .sum();
        let estimated_container_bytes = probed_bytes
            .saturating_add(unprobed_quantized_bytes)
            .saturating_add(kept_bytes);
        Some((
            probed_bytes,
            unprobed_quantized_bytes,
            kept_bytes,
            estimated_container_bytes,
        ))
    } else {
        None
    };

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        &out,
        assignment_json(
            &args,
            budget_bytes,
            &assigned,
            total,
            &cost_key,
            summed_error,
            breakdown,
        ),
    )?;

    eprintln!(
        "allocate: {} rows ({} tensors), {total} bytes of {budget_bytes}, summed {cost_key} {summed_error:.4e}, {dp_cells} DP cells",
        chosen.len(),
        assigned.len(),
    );
    if kept_rows > 0 {
        eprintln!(
            "allocate: kept {kept_rows} unbudgeted row(s) ({} tensor(s)) via --keep/--pin/arch defaults",
            kept_members.len()
        );
    }
    for (method, bytes) in &method_bytes {
        eprintln!("allocate: {method:10} {bytes:>12} bytes");
    }
    println!("{}", out.display());
    Ok(())
}

fn assignment_json(
    args: &AllocateArgs,
    budget_bytes: u64,
    assigned: &[(String, String)],
    total: u64,
    cost_key: &str,
    summed_error: f64,
    breakdown: Option<(u64, u64, u64, u64)>,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"default\": \"{}\",\n",
        json_escape(&args.default)
    ));
    out.push_str(&format!("  \"budget_bytes\": {total},\n"));
    let extra = match breakdown {
        Some((probed, unprobed, kept, estimated)) => format!(
            ", \"probed_bytes\": {probed}, \"unprobed_quantized_bytes\": {unprobed}, \"kept_bytes\": {kept}, \"estimated_container_bytes\": {estimated}"
        ),
        None => String::new(),
    };
    out.push_str(&format!(
        "  \"allocate\": {{\"target_bytes\": {budget_bytes}, \"summed_{cost_key}\": {:.9e}{extra}}},\n",
        summed_error
    ));
    out.push_str("  \"tensors\": {\n");
    for (index, (name, method)) in assigned.iter().enumerate() {
        out.push_str(&format!(
            "    \"{}\": \"{}\"{}",
            json_escape(name),
            json_escape(method),
            if index + 1 == assigned.len() {
                "\n"
            } else {
                ",\n"
            }
        ));
    }
    out.push_str("  }\n}\n");
    out
}

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

/// Drops any option that costs at least as many bytes AND at least as much
/// error as an earlier (smaller) option. Expects `options` sorted by
/// `(bytes asc, cost asc)`.
fn prune_dominated(options: &mut Vec<(String, u64, f64)>) {
    let mut best_cost = f64::INFINITY;
    options.retain(|(_, _, cost)| {
        if *cost < best_cost {
            best_cost = *cost;
            true
        } else {
            false
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SwapMove {
    Upgrade(usize),
    Pair { up: usize, down: usize },
}

/// Generates budget-preserving candidate moves from `picks`, ranked by
/// Stage-1 proxy cost reduction (highest first).
fn propose_refinement_moves(
    entries: &[Entry],
    picks: &[u8],
    total: u64,
    budget_bytes: u64,
    limit: usize,
) -> Vec<(SwapMove, u64, f64)> {
    let mut moves: Vec<(SwapMove, u64, f64)> = Vec::new();
    let slack = budget_bytes.saturating_sub(total);

    let mut upgradable: Vec<(usize, u64, f64)> = Vec::new();
    let mut downgradable: Vec<(usize, u64, f64)> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let p = picks[i] as usize;
        let (_, cur_b, cur_c) = entry.options[p];
        if p + 1 < entry.options.len() {
            let (_, hi_b, hi_c) = entry.options[p + 1];
            let add = hi_b.saturating_sub(cur_b);
            let gain = (cur_c - hi_c).max(0.0);
            if add <= slack {
                moves.push((SwapMove::Upgrade(i), total + add, gain));
            }
            upgradable.push((i, add, gain));
        }
        if p > 0 {
            let (_, lo_b, lo_c) = entry.options[p - 1];
            let saved = cur_b.saturating_sub(lo_b);
            let loss = (lo_c - cur_c).max(0.0);
            downgradable.push((i, saved, loss));
        }
    }

    // Sort upgradables by highest gain per byte, downgradables by lowest loss per byte.
    upgradable.sort_by(|a, b| {
        let sa = a.2 / a.1.max(1) as f64;
        let sb = b.2 / b.1.max(1) as f64;
        sb.total_cmp(&sa)
    });
    downgradable.sort_by(|a, b| {
        let sa = a.2 / a.1.max(1) as f64;
        let sb = b.2 / b.1.max(1) as f64;
        sa.total_cmp(&sb)
    });

    for &(u, add, gain) in upgradable.iter().take(16) {
        for &(d, saved, loss) in downgradable.iter().take(16) {
            if u == d {
                continue;
            }
            let new_total = total.saturating_sub(saved).saturating_add(add);
            if new_total <= budget_bytes {
                moves.push((SwapMove::Pair { up: u, down: d }, new_total, gain - loss));
            }
        }
    }
    moves.sort_by(|a, b| b.2.total_cmp(&a.2));
    moves.truncate(limit);
    moves
}

#[allow(clippy::too_many_arguments)]
fn refine_joint_kl(
    model_path: &Path,
    args: &AllocateArgs,
    entries: &[Entry],
    picks: &mut [u8],
    mut total: u64,
    budget_bytes: u64,
) -> Result<u64, Box<dyn std::error::Error>> {
    #[cfg(not(feature = "cuda"))]
    if args.refine_backend == "cuda" {
        return Err("allocate: --refine-backend cuda requires a CUDA build".into());
    }

    let importance: Option<HashMap<String, crate::importance::ImportanceTensor>> =
        match args.importance.as_deref() {
            Some(path) => Some(
                crate::importance::read(path).map_err(|e| -> Box<dyn std::error::Error> { e })?,
            ),
            None => None,
        };
    let calibration = match args.calibration.as_deref() {
        Some(path) => Some(
            crate::importance::Calibration::open(path, args.damp, args.act_order)
                .map_err(|e| -> Box<dyn std::error::Error> { e })?,
        ),
        None => None,
    };

    let (runner, tokenizer) = crate::compare::load_runner(model_path, args.refine_tokens + 1)?;
    let windows =
        crate::probe::load_token_windows(&args.refine_text, &tokenizer, args.refine_tokens)
            .map_err(|e| -> Box<dyn std::error::Error> { e })?;

    let set = ContainerSet::open(model_path)?;
    let file = set.primary();
    let index_bytes = file
        .read_metadata_section(SectionType::TENSOR_INDEX)?
        .ok_or("allocate: missing tensor index section")?;
    let index = TensorIndex::parse(&index_bytes)?;
    let data_sections = mcf::validate_split_tensor_store(&set, &index)?;

    let mut tensor_infos: HashMap<String, crate::quantize::TensorInfo> = HashMap::new();
    for entry in entries {
        for name in &entry.members {
            if !tensor_infos.contains_key(name) {
                let info = crate::quantize::tensor_info(&index, name)?;
                tensor_infos.insert(name.clone(), info);
            }
        }
    }

    type MemberInfos = Vec<(String, crate::quantize::TensorInfo)>;
    type EncodedEntry = (crate::quantize::QuantMethod, MemberInfos, Vec<Vec<u8>>);
    type UndoEntry = (MemberInfos, Vec<crate::probe_kl::DisplacedSlots>);

    type PayloadCache = HashMap<(String, String), Vec<u8>>;
    let mut payload_cache = PayloadCache::new();
    let get_payloads = |entry: &Entry,
                        method_name: &str,
                        mut cache: Option<&mut PayloadCache>|
     -> Result<EncodedEntry, Box<dyn std::error::Error>> {
        let method = crate::quantize::parse_quant_method(method_name)?;
        if method.keep {
            return Ok((method, Vec::new(), Vec::new()));
        }
        let members: Vec<(String, crate::quantize::TensorInfo)> = entry
            .members
            .iter()
            .map(|n| (n.clone(), tensor_infos[n].clone()))
            .collect();
        // Expand only one cache miss at a time, even for a large expert group.
        // The encoder itself parallelises over the matrix.
        let mut payloads = Vec::with_capacity(members.len());
        for (name, info) in &members {
            let key = (name.clone(), method.name.clone());
            if let Some(hit) = cache.as_ref().and_then(|cache| cache.get(&key)) {
                payloads.push(hit.clone());
                continue;
            }
            let shard = set.shard(info.shard_index)?;
            let data_section = data_sections
                .get(info.shard_index as usize)
                .and_then(|s| s.as_ref())
                .ok_or("allocate: missing tensor data section")?;
            let source = crate::quantize::read_tensor_f32(shard, info, name, data_section)?;
            let payload = crate::probe_kl::encode_candidate(
                name,
                info,
                &source,
                &method,
                calibration.as_ref(),
                importance.as_ref(),
            )
            .map_err(|e| -> Box<dyn std::error::Error> { e })?;
            drop(source);
            if let Some(cache) = &mut cache {
                cache.insert(key, payload.clone());
            }
            payloads.push(payload);
        }
        Ok((method, members, payloads))
    };

    let (try_cuda, allow_fallback) = match args.refine_backend.as_str() {
        "cpu" => (false, false),
        "cuda" => (cfg!(feature = "cuda"), false),
        "auto" => (cfg!(feature = "cuda"), true),
        other => return Err(format!("allocate: unsupported --refine-backend {other:?}").into()),
    };
    let _ = allow_fallback;
    // Some probe rows (or unprobed fixed container entries) are not bound by
    // the text forward the Stage-2 runner builds; leave those untouched.
    let mut cur_runner = runner;
    let mut reachable_entry = vec![false; entries.len()];
    {
        let mut instance = cur_runner.into_instance();
        let weight_names: HashSet<String> = instance
            .weight_slots()
            .iter()
            .map(|slot| slot.weight.name().to_string())
            .collect();
        for (index, entry) in entries.iter().enumerate() {
            for member in &entry.members {
                if weight_names.contains(member) || !instance.stacked_slots_named(member).is_empty()
                {
                    reachable_entry[index] = true;
                    break;
                }
            }
        }
        cur_runner = mantle_engine::runner::Runner::load(instance)?;
    }

    #[cfg(feature = "cuda")]
    let (cuda_mapped, reference) = if try_cuda {
        let attempt = (|| -> Result<_, Box<dyn std::error::Error>> {
            let cuda = mantle_cuda::Cuda::new()?;
            let mapped = ContainerSet::map(model_path)?;
            let label = model_path.display().to_string();
            let dev_opts = mantle_cuda::DeviceOptions {
                max_context: args.refine_tokens + 1,
                kv_type: mantle_cuda::DeviceKvType::F16,
                moe_placement: Some(mantle_cuda::MoePlacement::Auto),
                ..mantle_cuda::DeviceOptions::default()
            };
            let mut device =
                mantle_cuda::DeviceModel::load_from_set(cuda, &mapped, &label, &dev_opts)
                    .map_err(|e| format!("allocate: cuda reference load: {e}"))?;
            let reference = crate::compare::score_reference_windows(&mut device, &windows)?;
            Ok(((mapped, label, dev_opts), reference))
        })();
        match attempt {
            Ok((ctx, reference)) => (Some(ctx), reference),
            Err(err) if allow_fallback => {
                eprintln!("allocate: CUDA unavailable ({err}); falling back to CPU refinement");
                (
                    None,
                    crate::compare::score_reference_windows(&mut cur_runner, &windows)?,
                )
            }
            Err(err) => return Err(err),
        }
    } else {
        (
            None,
            crate::compare::score_reference_windows(&mut cur_runner, &windows)?,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let reference = crate::compare::score_reference_windows(&mut cur_runner, &windows)?;

    #[cfg(feature = "cuda")]
    let cuda_backend = cuda_mapped.is_some();
    #[cfg(not(feature = "cuda"))]
    let cuda_backend = {
        let _ = try_cuda;
        false
    };

    if cuda_backend {
        for (index, (entry, &pick)) in entries.iter().zip(picks.iter()).enumerate() {
            if !reachable_entry[index] {
                continue;
            }
            let method_name = &entry.options[pick as usize].0;
            let (_, _, _) = get_payloads(entry, method_name, Some(&mut payload_cache))?;
        }
    } else {
        for (index, (entry, &pick)) in entries.iter().zip(picks.iter()).enumerate() {
            if !reachable_entry[index] {
                continue;
            }
            let method_name = &entry.options[pick as usize].0;
            let (method, members, payloads) = get_payloads(entry, method_name, None)?;
            if !method.keep {
                let (next_runner, _) =
                    crate::probe_kl::swap_in(cur_runner, &members, payloads, &method)
                        .map_err(|e| -> Box<dyn std::error::Error> { e })?;
                cur_runner = next_runner;
            }
        }
    }

    let score_current = |r: &mut mantle_engine::runner::Runner,
                         picks_now: &[u8],
                         cache: &PayloadCache|
     -> Result<f64, Box<dyn std::error::Error>> {
        #[cfg(feature = "cuda")]
        if let Some((mapped, label, dev_opts)) = &cuda_mapped {
            let load_opts = mantle_engine::loader::LoadOptions {
                build_quant_cache: false,
                cache_q8: false,
                cache_type: mantle_engine::kv::KvDtype::F16,
                ..mantle_engine::loader::LoadOptions::default()
            };
            let mut dev_inst = mantle_engine::loader::load_model_from_set(
                mapped,
                label,
                dev_opts.max_context,
                &load_opts,
            )?;
            for (index, (entry, &pick)) in entries.iter().zip(picks_now.iter()).enumerate() {
                if !reachable_entry[index] {
                    continue;
                }
                let method = crate::quantize::parse_quant_method(&entry.options[pick as usize].0)?;
                if method.keep {
                    continue;
                }
                for name in &entry.members {
                    let info = &tensor_infos[name];
                    let payload = &cache[&(name.clone(), method.name.clone())];
                    let slots = dev_inst.weight_slots_named(name);
                    if !slots.is_empty() {
                        for slot in slots {
                            let mat = mantle_engine::model::Mat::from_owned_raw(
                                info.shape[0],
                                info.shape[1],
                                method.dtype,
                                payload.clone(),
                            )?;
                            *slot.weight = mantle_engine::loader::weight_from_mat(
                                name,
                                mat,
                                slot.allow_repack,
                                &load_opts,
                            )?;
                        }
                    } else if info.shape.len() == 3 {
                        for slot in dev_inst.stacked_slots_named(name) {
                            let rows = slot
                                .experts
                                .checked_mul(slot.rows_per_expert)
                                .ok_or("allocate: stacked row count overflow")?;
                            let mat = mantle_engine::model::Mat::from_owned_raw(
                                rows,
                                slot.cols,
                                method.dtype,
                                payload.clone(),
                            )?;
                            *slot.weight = mantle_engine::runtime::StackedMat::Quant(mat);
                        }
                    }
                }
            }
            let cuda = mantle_cuda::Cuda::new()?;
            let mut device = mantle_cuda::DeviceModel::from_instance(cuda, dev_inst, dev_opts)?;
            return Ok(
                crate::compare::score_candidate_windows(&mut device, &windows, &reference)?
                    .0
                    .mean_kl,
            );
        }
        let _ = (picks_now, cache);
        Ok(
            crate::compare::score_candidate_windows(r, &windows, &reference)?
                .0
                .mean_kl,
        )
    };
    let mut current_kl = score_current(&mut cur_runner, picks, &payload_cache)?;
    let initial_kl = current_kl;
    let mut accepted = 0usize;

    for step in 0..args.refine_steps {
        let candidates = propose_refinement_moves(entries, picks, total, budget_bytes, 8);
        let mut improved = false;
        for (mv, new_total, _) in candidates {
            let mut edits: Vec<(usize, u8)> = Vec::new();
            match mv {
                SwapMove::Upgrade(u) => edits.push((u, picks[u] + 1)),
                SwapMove::Pair { up, down } => {
                    edits.push((up, picks[up] + 1));
                    edits.push((down, picks[down] - 1));
                }
            }
            if edits.iter().any(|&(idx, _)| !reachable_entry[idx]) {
                continue;
            }
            let mut undo: Vec<UndoEntry> = Vec::new();
            let mut skipped_keep = false;
            for &(idx, new_pick) in &edits {
                let mname = &entries[idx].options[new_pick as usize].0;
                let (method, members, payloads) =
                    get_payloads(&entries[idx], mname, Some(&mut payload_cache))?;
                if method.keep {
                    skipped_keep = true;
                    break;
                }
                if !cuda_backend {
                    let (next_r, displaced) =
                        crate::probe_kl::swap_in(cur_runner, &members, payloads, &method)
                            .map_err(|e| -> Box<dyn std::error::Error> { e })?;
                    cur_runner = next_r;
                    undo.push((members, displaced));
                }
            }
            if skipped_keep {
                if !cuda_backend {
                    for (members, displaced) in undo.into_iter().rev() {
                        cur_runner = crate::probe_kl::restore(cur_runner, &members, displaced)
                            .map_err(|e| -> Box<dyn std::error::Error> { e })?;
                    }
                }
                continue;
            }
            let mut trial_picks = picks.to_vec();
            for &(idx, new_pick) in &edits {
                trial_picks[idx] = new_pick;
            }
            let kl = score_current(&mut cur_runner, &trial_picks, &payload_cache)?;
            if kl + 1e-6 < current_kl {
                for (idx, new_pick) in edits {
                    picks[idx] = new_pick;
                }
                total = new_total;
                current_kl = kl;
                accepted += 1;
                improved = true;
                eprintln!(
                    "allocate: refine step {} accepted {:?}: joint KL {:.6} -> {:.6}, bytes={total}",
                    step + 1,
                    mv,
                    initial_kl,
                    current_kl
                );
                break;
            }
            if !cuda_backend {
                for (members, displaced) in undo.into_iter().rev() {
                    cur_runner = crate::probe_kl::restore(cur_runner, &members, displaced)
                        .map_err(|e| -> Box<dyn std::error::Error> { e })?;
                }
            }
        }
        if !improved {
            break;
        }
    }
    eprintln!(
        "allocate: Stage-2 refinement finished ({accepted} swap(s)): joint KL {initial_kl:.6} -> {current_kl:.6}"
    );
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_choices_preserve_neighbours_holes_and_replacements() {
        for options in [1usize, 2, 3, 4, 15, 16, 255] {
            let mut row = ChoiceRow::new(19, options);
            for i in 0..19 {
                row.set(i, (options - 1) as u8);
                if i < 18 {
                    assert_eq!(row.get(i + 1), None);
                }
            }
            for i in (0..19).step_by(2) {
                row.set(i, 0);
            }
            for i in 0usize..19 {
                let want = if i.is_multiple_of(2) {
                    0
                } else {
                    (options - 1) as u8
                };
                assert_eq!(row.get(i), Some(want));
            }
        }
    }

    #[test]
    fn prune_dominated_keeps_strict_pareto_frontier() {
        let mut opts: Vec<(String, u64, f64)> = vec![
            ("tq-64".to_string(), 100, 0.50),
            ("k2".to_string(), 120, 0.60), // dominated by tq-64 (bigger & worse)
            ("tc2-64".to_string(), 120, 0.20), // keeps
            ("k3".to_string(), 150, 0.25), // dominated by tc2-64
            ("tc3-64".to_string(), 160, 0.08), // keeps
            ("k4".to_string(), 200, 0.08), // dominated (same cost, more bytes)
            ("q8".to_string(), 320, 0.01), // keeps
        ];
        opts.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)));
        prune_dominated(&mut opts);
        let names: Vec<&str> = opts.iter().map(|o| o.0.as_str()).collect();
        assert_eq!(names, vec!["tq-64", "tc2-64", "tc3-64", "q8"]);
    }

    #[test]
    fn propose_refinement_moves_respects_budget_and_ranks_by_gain() {
        let entries = vec![
            Entry {
                name: "a".into(),
                members: vec!["a".into()],
                options: vec![
                    ("tc2-64".into(), 100, 0.40),
                    ("tc3-64".into(), 150, 0.05), // big gain (+50B -> -0.35 KL)
                ],
            },
            Entry {
                name: "b".into(),
                members: vec!["b".into()],
                options: vec![
                    ("tc2-64".into(), 100, 0.12),
                    ("tc3-64".into(), 150, 0.10), // tiny loss if downgraded (-50B -> +0.02 KL)
                ],
            },
        ];
        let picks = [0u8, 1u8];
        let moves = propose_refinement_moves(&entries, &picks, 250, 250, 4);
        assert_eq!(moves.len(), 1);
        assert_eq!(moves[0].0, SwapMove::Pair { up: 0, down: 1 });
        assert_eq!(moves[0].1, 250);
        assert!((moves[0].2 - 0.33).abs() < 1e-9);
    }

    #[test]
    fn pattern_rule_canonicalises_nq4_alias() {
        let rule = parse_pattern_rule("--pin", "*down_proj*=nq4").expect("rule");
        assert_eq!(rule.pattern, "*down_proj*");
        assert_eq!(rule.method, "nq4-64");
    }
}
