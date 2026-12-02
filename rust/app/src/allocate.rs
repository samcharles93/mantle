//! `mantle allocate`: turn a probe table into a per-tensor method assignment.
//!
//! Given the cost table from [`crate::probe`], choose one candidate method per
//! tensor so that the total payload fits a byte budget while the summed
//! layer-output error is as small as possible. That is a multiple-choice
//! knapsack, solved exactly by dynamic programming over a scaled budget, and it
//! writes the same assignment JSON `mantle quantize --assignments` already
//! reads.
//!
//! Why this shape: the released GSQ-RCO builds spend bits very unevenly across
//! tensors (QUANT-PLAN.md section 3b measures loop layers at 6.42 bpw against
//! 5.42 for the rest at the 3.50 bpw build), so a uniform method leaves quality
//! on the table. Scoring each tensor with the error it injects into its own
//! output and then solving the knapsack recovers most of that structure without
//! a gradient search.
//!
//! The objective is additive per tensor, which is the same first-order
//! assumption the reference pipeline's per-tensor candidate database makes. It
//! ranks and allocates; `mantle compare` is the acceptance gate.

use std::path::PathBuf;

use clap::Args;

/// Arguments for `mantle allocate`.
#[derive(Args, Debug)]
pub struct AllocateArgs {
    /// Cost table from `mantle probe`
    #[arg(index = 1, value_name = "PROBE")]
    pub probe_pos: Option<PathBuf>,

    /// Cost table from `mantle probe` (same argument as the positional)
    #[arg(long = "probe")]
    pub probe: Option<PathBuf>,

    /// Payload budget in bytes for the tensors in the table
    #[arg(long = "budget-bytes")]
    pub budget_bytes: u64,

    /// Method for tensors the table does not cover
    #[arg(long = "default", default_value = "q8")]
    pub default: String,

    /// Restrict the choice set to these methods (comma separated). A floor, not
    /// a filter: every tensor must still have at least one candidate.
    #[arg(long = "allow")]
    pub allow: Option<String>,

    /// Write the assignment JSON here
    #[arg(index = 2, value_name = "OUT")]
    pub out_pos: Option<PathBuf>,

    /// Write the assignment JSON here (same argument as the positional)
    #[arg(long = "out")]
    pub out: Option<PathBuf>,
}

/// Upper bound on dynamic-programming cells for the budget axis.
const MAX_BUDGET_UNITS: u64 = 250_000;

struct Entry {
    name: String,
    /// `(method, bytes, abs_mse)` per candidate, cheapest first.
    options: Vec<(String, u64, f64)>,
}

pub fn run(mut args: AllocateArgs) -> Result<(), Box<dyn std::error::Error>> {
    let probe = crate::either(
        "allocate",
        args.probe_pos.take(),
        args.probe.take(),
        "probe",
    )?
    .ok_or("allocate: missing the probe table (positionally, or with --probe)")?;
    let out = crate::either("allocate", args.out_pos.take(), args.out.take(), "out")?
        .ok_or("allocate: missing the output path (positionally, or with --out)")?;
    if args.budget_bytes == 0 {
        return Err("allocate: --budget-bytes must be greater than zero".into());
    }
    let text = std::fs::read_to_string(&probe)?;
    let table: serde_json::Value = serde_json::from_str(&text)?;
    let tensors = table
        .get("tensors")
        .and_then(serde_json::Value::as_array)
        .ok_or("allocate: the probe table has no \"tensors\" array")?;

    let allowed: Option<Vec<String>> = args.allow.as_ref().map(|raw| {
        raw.split(',')
            .map(|method| method.trim().to_string())
            .filter(|method| !method.is_empty())
            .collect()
    });

    let mut entries: Vec<Entry> = Vec::with_capacity(tensors.len());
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
            let abs_mse = data
                .get("abs_mse")
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| format!("allocate: {name}: {method} has no abs_mse"))?;
            options.push((method.clone(), bytes, abs_mse));
        }
        if options.len() < 2 {
            return Err(format!(
                "allocate: {name} has {} candidate(s); a choice needs two",
                options.len()
            )
            .into());
        }
        // Cheapest first, so the DP's unit costs are monotone in method order.
        options.sort_by_key(|(_, bytes, _)| *bytes);
        entries.push(Entry { name, options });
    }
    if entries.is_empty() {
        return Err("allocate: the cost table is empty".into());
    }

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
    let units = args.budget_bytes / unit;
    let units = units as usize;

    // dp[j] = the smallest summed error reachable using exactly j units.
    let mut dp = vec![f64::INFINITY; units + 1];
    dp[0] = 0.0;
    // choice[i][j] = the option index picked for tensor i at budget j.
    let mut choice = vec![vec![u8::MAX; units + 1]; entries.len()];
    let mut next = vec![f64::INFINITY; units + 1];
    for (i, entry) in entries.iter().enumerate() {
        next.fill(f64::INFINITY);
        for (option_index, (_, bytes, abs_mse)) in entry.options.iter().enumerate() {
            // Floor, not ceil: an understated cost keeps the cheapest
            // assignment representable, and the exact repair pass below is what
            // enforces the real budget.
            let cost = (bytes / unit) as usize;
            if cost > units {
                continue;
            }
            for j in cost..=units {
                let previous = dp[j - cost];
                if !previous.is_finite() {
                    continue;
                }
                let candidate = previous + abs_mse;
                if candidate < next[j] {
                    next[j] = candidate;
                    choice[i][j] = option_index as u8;
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }

    // The best cell at or below the budget: `dp` grows monotonically in error as
    // the budget grows, so the largest feasible index is the answer.
    let best = dp
        .iter()
        .rposition(|value| value.is_finite())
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
        let (method, bytes, abs_mse) = &entry.options[pick as usize];
        chosen.push((entry.name.clone(), method.clone(), *bytes, *abs_mse));
    }
    let summed_error: f64 = chosen.iter().map(|(_, _, _, error)| error).sum();
    let method_bytes: std::collections::BTreeMap<&str, u64> =
        chosen
            .iter()
            .fold(Default::default(), |mut acc, (_, method, bytes, _)| {
                *acc.entry(method.as_str()).or_default() += bytes;
                acc
            });

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out, assignment_json(&args, &chosen, total, summed_error))?;

    eprintln!(
        "allocate: {} tensors, {total} bytes of {}, summed abs_mse {summed_error:.4e}, {} DP cells",
        chosen.len(),
        args.budget_bytes,
        (units + 1) * entries.len()
    );
    for (method, bytes) in &method_bytes {
        eprintln!("allocate: {method:10} {bytes:>12} bytes");
    }
    println!("{}", out.display());
    Ok(())
}

fn assignment_json(
    args: &AllocateArgs,
    chosen: &[(String, String, u64, f64)],
    total: u64,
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
        "  \"allocate\": {{\"target_bytes\": {}, \"summed_abs_mse\": {:.9e}}},\n",
        args.budget_bytes, summed_error
    ));
    out.push_str("  \"tensors\": {\n");
    for (index, (name, method, _, _)) in chosen.iter().enumerate() {
        out.push_str(&format!(
            "    \"{}\": \"{}\"{}",
            json_escape(name),
            json_escape(method),
            if index + 1 == chosen.len() {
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
