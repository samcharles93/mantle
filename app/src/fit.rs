//! Choosing a run's context length from the memory it has.
//!
//! With no `-c`, a run asks for the model's maximum context and gets the
//! largest that fits: CUDA fits the KV cache into free device memory at load,
//! and the CPU fits it into the host memory left after the weights. `-c 0`
//! asks for the model maximum as it is and `-c N` for exactly `N`.

use mantle_engine::runner::Runner;
use mantle_engine::runtime::{Instance, largest_context_within};

/// The smallest context fitting settles for: the fixed default it replaced.
///
/// Below it a CUDA load refuses, so `--backend auto` runs on the CPU with a
/// longer context instead of on the GPU with a short one.
pub(crate) const MIN_FITTED_CONTEXT: usize = 4096;

/// Host memory a fitted CPU context leaves for the rest of the machine.
const HOST_RESERVE: u64 = 1 << 30;

/// The context the model picker checks fit at: the one asked for, or with
/// none, the least fitting would accept.
pub(crate) fn picker_context(requested: Option<usize>) -> usize {
    requested.unwrap_or(MIN_FITTED_CONTEXT)
}

/// KV bytes the host can give a model whose file is `model_bytes`: memory
/// available now, less the weights (mapped from the file, so they take page
/// cache as they are read) and [`HOST_RESERVE`].
pub(crate) fn host_kv_budget(available: u64, model_bytes: u64) -> usize {
    let budget = available
        .saturating_sub(model_bytes)
        .saturating_sub(HOST_RESERVE);
    usize::try_from(budget).unwrap_or(usize::MAX)
}

/// The context to lower `max` to so its KV cache fits `budget`, or `None` to
/// keep `max`. With no room at all it keeps [`MIN_FITTED_CONTEXT`] rather than
/// refuse: the CPU has nothing to fall back to, and the caches only grow as a
/// conversation does.
fn fitted(max: usize, budget: usize, bytes: impl Fn(usize) -> Option<usize>) -> Option<usize> {
    let context = largest_context_within(max, budget, bytes).unwrap_or(MIN_FITTED_CONTEXT.min(max));
    (context < max).then_some(context)
}

/// Lowers a CPU runner's context to fit `budget`. Returns the context it
/// replaced, when it lowered it.
pub(crate) fn fit_runner(runner: &mut Runner, budget: usize) -> Option<usize> {
    let max = runner.instance().max_context;
    let context = fitted(max, budget, |context| runner.kv_cache_bytes(context))?;
    runner.limit_context(context);
    Some(max)
}

/// Lowers an instance's context to fit `budget`, before a driver is built on
/// it. Returns the context it replaced, when it lowered it.
pub(crate) fn fit_instance(instance: &mut Instance, budget: usize) -> Option<usize> {
    let max = instance.max_context;
    let context = fitted(max, budget, |context| instance.kv_cache_bytes(context))?;
    instance.max_context = context;
    Some(max)
}

/// The notice for a context that fitting lowered from `requested` to `context`.
pub(crate) fn lowered_notice(context: usize, requested: usize) -> String {
    format!(
        "context: {}/{}",
        crate::human::count(context),
        crate::human::count(requested)
    )
}

/// The notice for `-c N` past the model's own limit, or `None` when the
/// request was met.
pub(crate) fn clamped_notice(requested: Option<usize>, context: usize) -> Option<String> {
    let requested = requested.filter(|&n| n > context)?;
    Some(format!(
        "context {} is past this model's limit; using {}",
        crate::human::count(requested),
        crate::human::count(context)
    ))
}

/// A CPU run's placement, for `--show-plan`.
pub(crate) fn cpu_plan(
    model_bytes: u64,
    kv_bytes: usize,
    context: usize,
    available: Option<u64>,
    specache: Option<crate::SpecacheCliOpts>,
) -> String {
    let available = available.map_or_else(|| "unknown".to_string(), crate::human::bytes);
    let specache = specache.map_or_else(String::new, |sc| format!(" · {}", sc.banner_label()));
    format!(
        "plan: cpu · weights {} mapped from the file · KV cache up to {} for {} tokens, \
         allocated as used{specache} · host {available} available",
        crate::human::bytes(model_bytes),
        crate::human::bytes(kv_bytes as u64),
        crate::human::count(context),
    )
}

/// Compact one-line residency summary for the interactive chat startup banner.
#[cfg(feature = "metal")]
pub(crate) fn metal_banner_residency(report: &mantle_metal::MetalResidencyReport) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let used = report
        .weights_bytes
        .saturating_add(report.kv_bytes)
        .saturating_add(report.scratch_bytes);
    format!(
        "all gpu ({}) · unified {} · {} free",
        report.device_name,
        bytes(used),
        bytes(report.free_memory_bytes),
    )
}

/// A Metal run's placement, for `--show-plan`.
#[cfg(feature = "metal")]
pub(crate) fn metal_plan(report: &mantle_metal::MetalResidencyReport) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let fitted = report
        .requested_context
        .map_or_else(String::new, |requested| {
            format!(", fitted from {}", crate::human::count(requested))
        });
    format!(
        "plan: {} (metal) · weights {} · KV {} ({}, {}{fitted}) · scratch {} · free {}",
        report.device_name,
        bytes(report.weights_bytes),
        bytes(report.kv_bytes),
        report.kv_type,
        crate::human::count(report.context),
        bytes(report.scratch_bytes),
        bytes(report.free_memory_bytes),
    )
}

/// Compact one-line residency summary for the interactive chat startup banner.
#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_banner_residency(report: &mantle_vulkan::VulkanResidencyReport) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let used = report
        .weights_bytes
        .saturating_add(report.kv_bytes)
        .saturating_add(report.scratch_bytes);
    format!(
        "all gpu ({}) · vram {} · {} free",
        report.device_name,
        bytes(used),
        bytes(report.free_vram_bytes),
    )
}

/// A Vulkan run's placement, for `--show-plan`.
#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_plan(report: &mantle_vulkan::VulkanResidencyReport) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let fitted = report
        .requested_context
        .map_or_else(String::new, |requested| {
            format!(", fitted from {}", crate::human::count(requested))
        });
    format!(
        "plan: {} (vulkan) · weights {} · KV {} ({}, {}{fitted}) · scratch {} · free {}",
        report.device_name,
        bytes(report.weights_bytes),
        bytes(report.kv_bytes),
        report.kv_type,
        crate::human::count(report.context),
        bytes(report.scratch_bytes),
        bytes(report.free_vram_bytes),
    )
}

/// Compact one-line residency summary for the interactive chat startup banner.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_banner_residency(
    report: &mantle_cuda::ResidencyReport,
    sidecar_bytes: usize,
) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let used_vram = report
        .weight_bytes
        .saturating_add(report.kv_bytes)
        .saturating_add(sidecar_bytes);
    let placement = if report.device_expert_layers + report.host_expert_layers > 0 {
        if report.host_expert_layers == 0 {
            format!("moe {} gpu", report.device_expert_layers)
        } else {
            let mut host_notes = Vec::new();
            if report.host_expert_pool_layers > 0 {
                host_notes.push(format!("{} pooled", report.host_expert_pool_layers));
            }
            if report.pinned_host_expert_layers > 0 {
                host_notes.push(format!("{} pinned", bytes(report.pinned_host_expert_bytes)));
            } else if report.host_weight_bytes > 0 {
                host_notes.push(format!("{} ram", bytes(report.host_weight_bytes)));
            }
            if host_notes.is_empty() {
                format!(
                    "moe {} gpu / {} cpu",
                    report.device_expert_layers, report.host_expert_layers
                )
            } else {
                format!(
                    "moe {} gpu / {} cpu ({})",
                    report.device_expert_layers,
                    report.host_expert_layers,
                    host_notes.join(", ")
                )
            }
        }
    } else if report.host_dense_ffn_layers > 0 {
        format!(
            "dense {} gpu / {} cpu ({} ram)",
            report.device_dense_ffn_layers,
            report.host_dense_ffn_layers,
            bytes(report.host_weight_bytes)
        )
    } else {
        "all gpu".to_string()
    };
    let draft = if sidecar_bytes > 0 {
        format!(" (+{} draft)", bytes(sidecar_bytes))
    } else {
        String::new()
    };
    format!(
        "{placement} · vram {}{draft} · {} free",
        bytes(used_vram),
        bytes(report.free_after),
    )
}

/// A CUDA run's placement, for `--show-plan`.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_plan(
    report: &mantle_cuda::ResidencyReport,
    specache: Option<crate::SpecacheCliOpts>,
) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let fitted = report
        .requested_context
        .map_or_else(String::new, |requested| {
            format!(", fitted from {}", crate::human::count(requested))
        });
    let total_moe = report.device_expert_layers + report.host_expert_layers;
    let total_dense = report.device_dense_ffn_layers + report.host_dense_ffn_layers;
    let device_moe = if report.device_expert_layers > 0 {
        format!(
            ", {}/{total_moe} MoE on device",
            report.device_expert_layers
        )
    } else if report.host_dense_ffn_layers > 0 && report.device_dense_ffn_layers > 0 {
        format!(
            ", {}/{total_dense} FFN on device",
            report.device_dense_ffn_layers
        )
    } else {
        String::new()
    };
    let host = if report.host_weight_bytes > 0
        || report.host_expert_layers > 0
        || report.host_dense_ffn_layers > 0
    {
        if total_moe > 0 {
            format!(
                " · host experts {} ({}/{total_moe} MoE)",
                bytes(report.host_weight_bytes),
                report.host_expert_layers,
            )
        } else if report.host_dense_ffn_layers > 0 {
            format!(
                " · host FFN {} ({}/{total_dense} layers)",
                bytes(report.host_weight_bytes),
                report.host_dense_ffn_layers,
            )
        } else {
            format!(
                " · experts {} in host memory",
                bytes(report.host_weight_bytes)
            )
        }
    } else {
        String::new()
    };
    let specache_part = if specache.is_some()
        || report.specache_proxy_bytes > 0
        || report.specache_exact_cache_bytes > 0
        || report.specache_host_kv_bytes > 0
    {
        let label = specache.map_or_else(|| "specache".to_string(), |sc| sc.banner_label());
        format!(
            " · {label} (proxy {}, exact cache {}, host KV up to {})",
            bytes(report.specache_proxy_bytes),
            bytes(report.specache_exact_cache_bytes),
            bytes(report.specache_host_kv_bytes),
        )
    } else {
        String::new()
    };
    let vision_part = match report.vision_on_device {
        Some(true) => " · vision gpu",
        Some(false) => " · vision host",
        None => "",
    };
    let planned = report.weight_bytes + report.scratch_bytes;
    let drift = if report.actual_resident_bytes.abs_diff(planned) > (16 << 20) {
        format!(
            " · uploaded {} for {} planned",
            bytes(report.actual_resident_bytes),
            bytes(planned)
        )
    } else {
        String::new()
    };
    format!(
        "plan: cuda · weights {} ({} tensors{device_moe}){host}{vision_part} · KV cache {} for {} tokens{fitted}{specache_part} · \
         scratch {}{drift} · device {} free of {}",
        bytes(report.weight_bytes),
        report.weight_tensors,
        bytes(report.kv_bytes),
        crate::human::count(report.context),
        bytes(report.scratch_bytes),
        bytes(report.free_before),
        bytes(report.total_vram),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 100 bytes per position up to a 1000-position maximum.
    fn linear(context: usize) -> Option<usize> {
        context.checked_mul(100)
    }

    #[test]
    fn host_budget_leaves_the_weights_and_the_reserve() {
        let gib = 1u64 << 30;
        assert_eq!(host_kv_budget(10 * gib, 4 * gib), (5 * gib) as usize);
        assert_eq!(host_kv_budget(4 * gib, 4 * gib), 0, "never negative");
    }

    #[test]
    fn fitting_lowers_only_when_the_maximum_does_not_fit() {
        assert_eq!(fitted(1000, 100_000, linear), None, "the maximum fits");
        assert_eq!(fitted(1000, 50_050, linear), Some(500));
        // No room at all keeps the floor, or the maximum when that is lower.
        assert_eq!(fitted(100_000, 0, linear), Some(MIN_FITTED_CONTEXT));
        assert_eq!(fitted(1000, 0, linear), None);
    }

    #[test]
    fn the_picker_checks_the_request_or_the_floor() {
        assert_eq!(picker_context(None), MIN_FITTED_CONTEXT);
        assert_eq!(picker_context(Some(0)), 0);
        assert_eq!(picker_context(Some(512)), 512);
    }

    #[test]
    fn notices_name_both_contexts() {
        assert_eq!(lowered_notice(23_552, 40_960), "context: 23.6k/41.0k");
        assert_eq!(
            clamped_notice(Some(200_000), 131_072).as_deref(),
            Some("context 200.0k is past this model's limit; using 131.1k")
        );
        assert_eq!(clamped_notice(Some(4096), 4096), None);
        assert_eq!(
            clamped_notice(Some(0), 131_072),
            None,
            "0 asks for the maximum"
        );
        assert_eq!(clamped_notice(None, 131_072), None);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_plan_names_the_measured_upload_only_when_it_drifts() {
        let mib = 1usize << 20;
        let mut report = mantle_cuda::ResidencyReport {
            weight_tensors: 10,
            weight_bytes: 1000 * mib,
            context: 4096,
            requested_context: None,
            kv_bytes: 100 * mib,
            scratch_bytes: 24 * mib,
            host_weight_bytes: 0,
            device_expert_layers: 0,
            host_expert_layers: 0,
            host_expert_pool_layers: 0,
            host_expert_pool_max_cap: 0,
            pinned_host_expert_layers: 0,
            pinned_host_expert_bytes: 0,
            device_dense_ffn_layers: 0,
            host_dense_ffn_layers: 0,
            total_needed: 1124 * mib,
            actual_resident_bytes: 1030 * mib,
            free_before: 3000 * mib,
            free_after: 1800 * mib,
            total_vram: 4096 * mib,
            specache_proxy_bytes: 0,
            specache_exact_cache_bytes: 0,
            specache_host_kv_bytes: 0,
            vision_on_device: None,
        };
        assert!(!cuda_plan(&report, None).contains("uploaded"));
        report.actual_resident_bytes = 1124 * mib;
        let plan = cuda_plan(&report, None);
        assert!(plan.contains("uploaded 1.1GiB for 1GiB planned"), "{plan}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_plan_reports_moe_device_and_host_split() {
        let mib = 1usize << 20;
        let gib = 1usize << 30;
        let base = mantle_cuda::ResidencyReport {
            weight_tensors: 120,
            weight_bytes: 4 * gib,
            context: 4096,
            requested_context: None,
            kv_bytes: 256 * mib,
            scratch_bytes: 128 * mib,
            host_weight_bytes: 0,
            device_expert_layers: 0,
            host_expert_layers: 0,
            host_expert_pool_layers: 0,
            host_expert_pool_max_cap: 0,
            pinned_host_expert_layers: 0,
            pinned_host_expert_bytes: 0,
            device_dense_ffn_layers: 0,
            host_dense_ffn_layers: 0,
            total_needed: 4 * gib + 384 * mib,
            actual_resident_bytes: 4 * gib + 128 * mib,
            free_before: 10 * gib,
            free_after: 5 * gib,
            total_vram: 12 * gib,
            specache_proxy_bytes: 0,
            specache_exact_cache_bytes: 0,
            specache_host_kv_bytes: 0,
            vision_on_device: None,
        };

        let all_device = mantle_cuda::ResidencyReport {
            device_expert_layers: 27,
            host_expert_layers: 0,
            ..base
        };
        let plan = cuda_plan(&all_device, None);
        assert!(plan.contains("120 tensors, 27/27 MoE on device"), "{plan}");
        assert!(!plan.contains("host experts"), "{plan}");

        let split = mantle_cuda::ResidencyReport {
            device_expert_layers: 16,
            host_expert_layers: 8,
            host_weight_bytes: 4915 * mib,
            ..base
        };
        let plan = cuda_plan(&split, None);
        assert!(plan.contains("120 tensors, 16/24 MoE on device"), "{plan}");
        assert!(plan.contains("· host experts 4.8GiB (8/24 MoE)"), "{plan}");

        let all_host = mantle_cuda::ResidencyReport {
            device_expert_layers: 0,
            host_expert_layers: 24,
            host_weight_bytes: 19 * gib,
            ..base
        };
        let plan = cuda_plan(&all_host, None);
        assert!(!plan.contains("MoE on device"), "{plan}");
        assert!(plan.contains("· host experts 19GiB (24/24 MoE)"), "{plan}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_plan_reports_specache_tiers_when_active() {
        let mib = 1usize << 20;
        let gib = 1usize << 30;
        let base = mantle_cuda::ResidencyReport {
            weight_tensors: 196,
            weight_bytes: 1200 * mib,
            context: 40_960,
            requested_context: None,
            kv_bytes: 512 * mib,
            scratch_bytes: 48 * mib,
            host_weight_bytes: 0,
            device_expert_layers: 0,
            host_expert_layers: 0,
            host_expert_pool_layers: 0,
            host_expert_pool_max_cap: 0,
            pinned_host_expert_layers: 0,
            pinned_host_expert_bytes: 0,
            device_dense_ffn_layers: 0,
            host_dense_ffn_layers: 0,
            total_needed: 1760 * mib,
            actual_resident_bytes: 1248 * mib,
            free_before: 3500 * mib,
            free_after: 1740 * mib,
            total_vram: 4 * gib,
            specache_proxy_bytes: 0,
            specache_exact_cache_bytes: 0,
            specache_host_kv_bytes: 0,
            vision_on_device: None,
        };
        assert!(!cuda_plan(&base, None).contains("specache"));

        let active = mantle_cuda::ResidencyReport {
            specache_proxy_bytes: 420 * mib,
            specache_exact_cache_bytes: 64 * mib,
            specache_host_kv_bytes: 4480 * mib,
            ..base
        };
        let opts = crate::SpecacheCliOpts {
            top_k: 128,
            hot_cache_slots: 1024,
            bits: 2,
        };
        let plan = cuda_plan(&active, Some(opts));
        assert!(
            plan.contains(
                "· specache 2b K=128 (proxy 420MiB, exact cache 64MiB, host KV up to 4.38GiB)"
            ),
            "{plan}"
        );
    }

    #[test]
    fn cpu_plan_mentions_specache_only_when_active() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        let plain = cpu_plan(1200 * mib, (256 * mib) as usize, 4096, Some(16 * gib), None);
        assert!(!plain.contains("specache"), "{plain}");

        let opts = crate::SpecacheCliOpts {
            top_k: 128,
            hot_cache_slots: 1024,
            bits: 2,
        };
        let with_sc = cpu_plan(
            1200 * mib,
            (256 * mib) as usize,
            4096,
            Some(16 * gib),
            Some(opts),
        );
        assert!(with_sc.contains("· specache 2b K=128 ·"), "{with_sc}");
    }
}
