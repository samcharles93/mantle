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

use std::path::PathBuf;

use clap::Args;

/// Arguments for `mantle allocate`.
#[derive(Args, Debug)]
pub struct AllocateArgs {
    /// Cost table from `mantle probe`
    #[arg(index = 1, value_name = "PROBE")]
    pub probe_pos: Option<PathBuf>,

    /// Cost table from `mantle probe`
    #[arg(long = "probe")]
    pub probe: Option<PathBuf>,

    /// Size budget in bytes
    #[arg(long = "budget-bytes")]
    pub budget_bytes: u64,

    /// Method for tensors that are not in the table
    #[arg(long = "default", default_value = "q8")]
    pub default: String,

    /// Only use these methods (comma separated)
    #[arg(long = "allow")]
    pub allow: Option<String>,

    /// Candidate cost metric (`auto` selects `kl` if probed with `--score kl`,
    /// else `rel_mse` if present, else `abs_mse`)
    #[arg(
        long = "metric",
        default_value = "auto",
        value_parser = ["auto", "kl", "rel_mse", "abs_mse"]
    )]
    pub metric: String,

    /// Keep tensors matching this `*`-wildcard pattern unquantised (`keep`)
    #[arg(long = "keep", value_name = "PATTERN")]
    pub keep: Vec<String>,

    /// Require at least METHOD's byte size for tensors matching PATTERN
    #[arg(long = "floor", value_name = "PATTERN=METHOD")]
    pub floor: Vec<String>,

    /// Force tensors matching PATTERN to METHOD
    #[arg(long = "pin", value_name = "PATTERN=METHOD")]
    pub pin: Vec<String>,

    /// Output file
    #[arg(index = 2, value_name = "OUT")]
    pub out_pos: Option<PathBuf>,

    /// Output file
    #[arg(long = "out")]
    pub out: Option<PathBuf>,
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

struct PatternRule {
    pattern: String,
    method: String,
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
        method: method.to_string(),
    })
}

fn glob_match(pattern: &str, text: &str) -> bool {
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
    if args.budget_bytes == 0 {
        return Err("allocate: --budget-bytes must be greater than zero".into());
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

    let text = std::fs::read_to_string(&probe)?;
    let table: serde_json::Value = serde_json::from_str(&text)?;
    let tensors = table
        .get("tensors")
        .and_then(serde_json::Value::as_array)
        .ok_or("allocate: the probe table has no \"tensors\" array")?;

    let cost_key = resolve_cost_key(&args.metric, &table, tensors);

    let allowed: Option<Vec<String>> = args.allow.as_ref().map(|raw| {
        raw.split(',')
            .map(|method| method.trim().to_string())
            .filter(|method| !method.is_empty())
            .collect()
    });

    let mut entries: Vec<Entry> = Vec::with_capacity(tensors.len());
    let mut kept_members: Vec<String> = Vec::new();
    let mut kept_rows = 0usize;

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

        let mut pinned_method: Option<String> = None;
        for rule in &pin_rules {
            if matches_entry(&rule.pattern, &name, &members) {
                if let Some(prev) = &pinned_method
                    && prev != &rule.method
                {
                    return Err(format!(
                        "allocate: {name} matches conflicting --pin rules ({prev} vs {})",
                        rule.method
                    )
                    .into());
                }
                pinned_method = Some(rule.method.clone());
            }
        }
        if pinned_method.is_none()
            && args
                .keep
                .iter()
                .any(|pattern| matches_entry(pattern, &name, &members))
        {
            pinned_method = Some("keep".to_string());
        }

        let mut floor_bytes: Option<u64> = None;
        for rule in &floor_rules {
            if matches_entry(&rule.pattern, &name, &members) {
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

        let constrained = pinned_method.is_some() || floor_bytes.is_some() || allowed.is_some();

        if let Some(pin) = &pinned_method {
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

        let mut options: Vec<(String, u64, f64)> = Vec::with_capacity(candidates.len());
        for (method, data) in candidates {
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
            return Err(format!("allocate: {name} has no eligible candidates").into());
        }
        if !constrained && options.len() < 2 {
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
        // Cheapest first, so the DP's unit costs are monotone in method order.
        options.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        entries.push(Entry {
            name,
            members,
            options,
        });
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
        // Any solution must give every tensor its cheapest option.
        let floor: u64 = entries.iter().map(|entry| entry.options[0].1).sum();
        if floor > args.budget_bytes {
            return Err(format!(
                "allocate: the cheapest assignment needs {floor} bytes, budget is {}",
                args.budget_bytes
            )
            .into());
        }

        // Scale the budget so the DP stays small. Rounded costs can round the
        // solution over the real budget, which the repair pass below fixes.
        let unit = args.budget_bytes.div_ceil(MAX_BUDGET_UNITS).max(1);
        let units = (args.budget_bytes / unit) as usize;

        // dp[j] = the smallest summed error reachable using exactly j units.
        let mut dp = vec![f64::INFINITY; units + 1];
        dp[0] = 0.0;
        // choice[i][j] = the option index picked for tensor i at budget j.
        let mut choice = vec![vec![u8::MAX; units + 1]; entries.len()];
        let mut next = vec![f64::INFINITY; units + 1];
        for (i, entry) in entries.iter().enumerate() {
            next.fill(f64::INFINITY);
            for (option_index, (_, bytes, entry_cost)) in entry.options.iter().enumerate() {
                // Round down so the cheapest assignment always fits; the repair
                // pass enforces the real budget.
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
                        choice[i][j] = option_index as u8;
                    }
                }
            }
            std::mem::swap(&mut dp, &mut next);
        }

        // Pick the reachable budget with the smallest error (tie-break smaller budget).
        let (best, _) = dp
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_finite())
            .min_by(|(ja, va), (jb, vb)| va.total_cmp(vb).then_with(|| ja.cmp(jb)))
            .ok_or("allocate: no feasible assignment fits the budget")?;

        let mut picks: Vec<u8> = vec![0; entries.len()];
        let mut j = best;
        for i in (0..entries.len()).rev() {
            let option_index = choice[i][j];
            if option_index == u8::MAX {
                return Err("allocate: the dynamic program left a hole".into());
            }
            picks[i] = option_index;
            let bytes = entries[i].options[option_index as usize].1;
            let cost = (bytes / unit) as usize;
            if cost > j {
                return Err("allocate: backtracking overran the budget".into());
            }
            j -= cost;
        }

        // Exact repair: scaled costs can exceed the real budget, so downgrade the
        // tensor with the smallest error penalty per byte saved until it fits.
        let mut total: u64 = entries
            .iter()
            .zip(&picks)
            .map(|(entry, &pick)| entry.options[pick as usize].1)
            .sum();
        while total > args.budget_bytes {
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

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        &out,
        assignment_json(&args, &assigned, total, &cost_key, summed_error),
    )?;

    eprintln!(
        "allocate: {} rows ({} tensors), {total} bytes of {}, summed {cost_key} {summed_error:.4e}, {dp_cells} DP cells",
        chosen.len(),
        assigned.len(),
        args.budget_bytes,
    );
    if kept_rows > 0 {
        eprintln!(
            "allocate: kept {kept_rows} unbudgeted row(s) ({} tensor(s)) via --keep/--pin",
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
    assigned: &[(String, String)],
    total: u64,
    cost_key: &str,
    summed_error: f64,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"default\": \"{}\",\n",
        json_escape(&args.default)
    ));
    out.push_str(&format!("  \"budget_bytes\": {total},\n"));
    out.push_str(&format!(
        "  \"allocate\": {{\"target_bytes\": {}, \"summed_{cost_key}\": {:.9e}}},\n",
        args.budget_bytes, summed_error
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
