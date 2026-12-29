//! Which MoE layers, routers and shared experts fit in VRAM, ranked by visits per byte.

use super::*;

pub(super) fn supports_device_shared_ffn(moe: &MoELayer, hidden: usize) -> bool {
    let Some(shared) = &moe.shared else {
        return false;
    };
    let width = shared.intermediate;
    if !matches!(moe.activation, MoEActivation::Silu)
        || width == 0
        || check_weight_shape(&shared.up, hidden, width, "shared.up").is_err()
        || check_weight_shape(&shared.gate, hidden, width, "shared.gate").is_err()
        || check_weight_shape(&shared.down, width, hidden, "shared.down").is_err()
        || require_device_weight(&shared.up, "shared.up").is_err()
        || require_device_weight(&shared.gate, "shared.gate").is_err()
        || require_device_weight(&shared.down, "shared.down").is_err()
    {
        return false;
    }
    if let Some(gate) = &shared.output_gate
        && (check_weight_shape(gate, hidden, 1, "shared.output_gate").is_err()
            || require_device_embedding(gate).is_err())
    {
        return false;
    }
    true
}

pub(super) fn supports_table_device_moe(moe: &MoELayer, hidden: usize) -> bool {
    let experts = moe.experts.len();
    if hidden == 0
        || experts == 0
        || moe.top_k == 0
        || moe.top_k > MAX_ROUTED_TOP_K
        || moe.top_k > experts
        || moe.router.rows() != experts
        || moe.router.cols() != hidden
        || require_device_embedding(&moe.router).is_err()
        || (!moe.expert_bias.is_empty() && moe.expert_bias.len() != experts)
    {
        return false;
    }
    if moe.shared.is_some() && !supports_device_shared_ffn(moe, hidden) {
        return false;
    }
    match &moe.experts {
        MoEExperts::Separate(list) => {
            let width = list[0].up.rows();
            if width == 0 {
                return false;
            }
            list.iter().all(|expert| {
                expert.up.rows() == width
                    && expert.up.cols() == hidden
                    && expert.gate.rows() == width
                    && expert.gate.cols() == hidden
                    && expert.down.rows() == hidden
                    && expert.down.cols() == width
                    && [&expert.gate, &expert.up, &expert.down]
                        .into_iter()
                        .all(|w| raw_table_mat(w).is_ok_and(|mat| table_mat_regions(mat).is_ok()))
            })
        }
        MoEExperts::Stacked(stacked) => {
            stacked.intermediate > 0
                && matches!(
                    (&stacked.gate_up, &stacked.down),
                    (StackedMat::Quant(gu), StackedMat::Quant(dn))
                        if gu.rows == stacked.experts * 2 * stacked.intermediate
                            && gu.cols == hidden
                            && dn.rows == stacked.experts * hidden
                            && dn.cols == stacked.intermediate
                            && table_mat_regions(gu).is_ok()
                            && table_mat_regions(dn).is_ok()
                )
        }
    }
}

pub(super) fn supports_device_moe(moe: &MoELayer, hidden: usize) -> bool {
    looped::supports_native_device_moe(moe, hidden) || supports_table_device_moe(moe, hidden)
}

pub(super) fn planned_table_moe_aux_bytes(
    moe: &MoELayer,
    hidden: usize,
) -> Result<(usize, usize), DeviceError> {
    let experts = moe.experts.len();
    let router_bytes = router_planned_bytes(moe, experts, hidden);
    let bias_bytes = if moe.expert_bias.is_empty() {
        0
    } else {
        moe.expert_bias.len() * 4
    };
    let (intermediate, exp_bytes, exp_tensors) = match &moe.experts {
        MoEExperts::Separate(list) => {
            let gates: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.gate))
                .collect::<Result<_, _>>()?;
            let ups: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.up))
                .collect::<Result<_, _>>()?;
            let downs: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.down))
                .collect::<Result<_, _>>()?;
            let (gb, gt) = TableExpertMatrix::planned_separate_bytes(&gates)?;
            let (ub, ut) = TableExpertMatrix::planned_separate_bytes(&ups)?;
            let (db, dt) = TableExpertMatrix::planned_separate_bytes(&downs)?;
            (ups[0].rows, gb + ub + db, gt + ut + dt)
        }
        MoEExperts::Stacked(stacked) => {
            let (StackedMat::Quant(gu), StackedMat::Quant(dn)) = (&stacked.gate_up, &stacked.down)
            else {
                return Err(unsupported(
                    "on-device table MoE requires stacked quant experts",
                ));
            };
            let (gb, gt) = TableExpertMatrix::planned_stacked_bytes(
                gu,
                stacked.experts,
                2 * stacked.intermediate,
            )?;
            let (db, dt) = TableExpertMatrix::planned_stacked_bytes(dn, stacked.experts, hidden)?;
            (stacked.intermediate, gb + db, gt + dt)
        }
    };
    let (shared_bytes, shared_tensors) = moe
        .shared
        .as_ref()
        .map_or((0, 0), |s| DeviceSharedFfn::planned_aux_bytes(s, hidden));
    let scratch_bytes = TableRoutedScratch::planned_bytes(experts, moe.top_k, intermediate, hidden);
    let tensors = 1 + usize::from(!moe.expert_bias.is_empty()) + exp_tensors + shared_tensors;
    Ok((
        router_bytes + bias_bytes + exp_bytes + shared_bytes + scratch_bytes,
        tensors,
    ))
}

pub(super) fn planned_device_moe_aux_bytes(
    moe: &MoELayer,
    hidden: usize,
) -> Result<(usize, usize), DeviceError> {
    if looped::supports_native_device_moe(moe, hidden) {
        looped::planned_native_moe_bytes(moe, hidden)
    } else {
        planned_table_moe_aux_bytes(moe, hidden)
    }
}

pub(super) fn granule_round(bytes: usize) -> usize {
    if bytes >= ALLOC_GRANULE {
        bytes.div_ceil(ALLOC_GRANULE).saturating_mul(ALLOC_GRANULE)
    } else {
        bytes
    }
}

pub(super) fn planned_shared_ffn_footprint(
    shared: &MoEShared,
    hidden: usize,
) -> Result<usize, DeviceError> {
    let mut seen = WeightSeen::new();
    let mut total = 0usize;
    for w in [&shared.up, &shared.gate, &shared.down] {
        account_weight(w, &mut seen, &mut total)?;
    }
    let footprint = weight_seen_footprint(&seen, total);
    Ok(footprint.saturating_add(DeviceSharedFfn::planned_aux_bytes(shared, hidden).0))
}

pub(super) fn planned_host_shared_footprint(
    shared: &MoEShared,
    hidden: usize,
) -> Result<usize, DeviceError> {
    Ok(planned_shared_ffn_footprint(shared, hidden)?.saturating_add(hidden.saturating_mul(4)))
}

pub(super) fn planned_device_moe_footprint(
    moe: &MoELayer,
    hidden: usize,
) -> Result<usize, DeviceError> {
    let mut footprint = granule_round(router_planned_bytes(moe, moe.experts.len(), hidden));
    if !moe.expert_bias.is_empty() {
        footprint = footprint.saturating_add(moe.expert_bias.len() * 4);
    }
    if looped::supports_native_device_moe(moe, hidden) {
        let MoEExperts::Stacked(stacked) = &moe.experts else {
            return Err(unsupported("expected stacked native experts"));
        };
        let (StackedMat::Native(gu), StackedMat::Native(dn)) = (&stacked.gate_up, &stacked.down)
        else {
            return Err(unsupported("expected native NVFP4/MXFP8 experts"));
        };
        footprint = footprint
            .saturating_add(granule_round(gu.layout.codes_len as usize))
            .saturating_add(granule_round(gu.layout.scales_len as usize))
            .saturating_add(granule_round(dn.layout.codes_len as usize))
            .saturating_add(granule_round(dn.layout.scales_len as usize))
            .saturating_add(
                (stacked.experts + moe.top_k * 2 + 3 * stacked.intermediate + hidden) * 4,
            );
        if let Some(shared) = &moe.shared {
            footprint = footprint.saturating_add(planned_shared_ffn_footprint(shared, hidden)?);
        }
        return Ok(footprint);
    }
    let intermediate = match &moe.experts {
        MoEExperts::Separate(list) => {
            let gates: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.gate))
                .collect::<Result<_, _>>()?;
            let ups: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.up))
                .collect::<Result<_, _>>()?;
            let downs: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.down))
                .collect::<Result<_, _>>()?;
            for group in [&gates, &ups, &downs] {
                let mut total_q = 0usize;
                let mut total_s = 0usize;
                for mat in group {
                    let reg = table_mat_regions(mat)?;
                    total_q = total_q.saturating_add(reg.data.len() + 63);
                    total_s = total_s.saturating_add(reg.scales.len());
                }
                footprint = footprint
                    .saturating_add(granule_round(total_q))
                    .saturating_add(granule_round(total_s))
                    .saturating_add(group.len() * 32);
            }
            ups[0].rows
        }
        MoEExperts::Stacked(stacked) => {
            let (StackedMat::Quant(gu), StackedMat::Quant(dn)) = (&stacked.gate_up, &stacked.down)
            else {
                return Err(unsupported("expected stacked quant experts"));
            };
            for mat in [gu, dn] {
                let reg = table_mat_regions(mat)?;
                footprint = footprint
                    .saturating_add(granule_round(reg.data.len()))
                    .saturating_add(granule_round(reg.scales.len()))
                    .saturating_add(stacked.experts * 32);
            }
            stacked.intermediate
        }
    };
    footprint = footprint.saturating_add(TableRoutedScratch::planned_bytes(
        moe.experts.len(),
        moe.top_k,
        intermediate,
        hidden,
    ));
    if let Some(shared) = &moe.shared {
        footprint = footprint.saturating_add(planned_shared_ffn_footprint(shared, hidden)?);
    }
    Ok(footprint)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_kv_reserve(
    instance: &Instance,
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<usize, DeviceError> {
    if custom_budget {
        if has_fit_context {
            Ok(
                planned_kv_bytes_with(instance, kv_type, floor_context, loop_passes, specache)?
                    .saturating_add(FIT_HEADROOM),
            )
        } else {
            planned_kv_bytes_with(instance, kv_type, requested, loop_passes, specache)
        }
    } else if has_fit_context {
        let reserve_context = requested
            .min(AUTO_MOE_FIT_CONTEXT_RESERVE)
            .max(floor_context);
        Ok(
            planned_kv_footprint_with(instance, kv_type, reserve_context, loop_passes, specache)?
                .saturating_add(FIT_HEADROOM)
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD),
        )
    } else {
        Ok(
            planned_kv_footprint_with(instance, kv_type, requested, loop_passes, specache)?
                .saturating_add(64 << 20)
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD),
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn host_placement_running_base(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<usize, DeviceError> {
    let base_matrices = if custom_budget {
        planned_weight_bytes_with(instance, false, moe_on_device, shared_on_device)?
    } else {
        planned_weight_footprint_with(instance, false, moe_on_device, shared_on_device)?
    };
    let (base_aux, _) = planned_aux_bytes_with(
        instance,
        moe_on_device,
        shared_on_device,
        router_on_device,
        &[],
        loop_passes,
    )?;
    let kv_reserve = moe_kv_reserve(
        instance,
        kv_type,
        loop_passes,
        specache,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    Ok(base_matrices
        .saturating_add(base_aux)
        .saturating_add(scratch_bytes)
        .saturating_add(kv_reserve))
}

/// Decides which host-routed MoE layers keep their router resident on the
/// device so routing executes on the GPU stream and sends only the `top_k`
/// indices and weights down with the hidden state.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_host_router_placement(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let mut router_on_device = vec![false; n];
    let hidden = instance.config.embedding_length;
    let has_candidate = instance.layers.iter().enumerate().any(|(index, layer)| {
        !moe_on_device[index]
            && layer
                .moe
                .as_ref()
                .is_some_and(|moe| supports_device_host_router(moe, hidden))
    });
    if !has_candidate {
        return Ok(router_on_device);
    }
    let mut running = host_placement_running_base(
        instance,
        moe_on_device,
        shared_on_device,
        &router_on_device,
        kv_type,
        loop_passes,
        specache,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    for (index, layer) in instance.layers.iter().enumerate() {
        if moe_on_device[index] {
            continue;
        }
        if let Some(moe) = &layer.moe
            && supports_device_host_router(moe, hidden)
        {
            let footprint = DeviceHostRouter::planned_footprint(moe, hidden);
            if running.saturating_add(footprint) <= budget {
                router_on_device[index] = true;
                running = running.saturating_add(footprint);
            }
        }
    }
    Ok(router_on_device)
}

/// Decides which host-routed MoE layers keep their always-on shared expert
/// resident on the device so it can overlap with CPU routed experts without
/// exceeding the VRAM budget.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_host_shared_placement(
    instance: &Instance,
    moe_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let no_routers = vec![false; instance.layers.len()];
    plan_host_shared_placement_with_routers(
        instance,
        moe_on_device,
        &no_routers,
        kv_type,
        loop_passes,
        None,
        budget,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_host_shared_placement_with_routers(
    instance: &Instance,
    moe_on_device: &[bool],
    router_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let mut shared_on_device = vec![false; n];
    let hidden = instance.config.embedding_length;
    let has_candidate = instance.layers.iter().enumerate().any(|(index, layer)| {
        !moe_on_device[index]
            && layer
                .moe
                .as_ref()
                .is_some_and(|moe| supports_device_shared_ffn(moe, hidden))
    });
    if !has_candidate {
        return Ok(shared_on_device);
    }
    let mut running = host_placement_running_base(
        instance,
        moe_on_device,
        &shared_on_device,
        router_on_device,
        kv_type,
        loop_passes,
        specache,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    for (index, layer) in instance.layers.iter().enumerate() {
        if moe_on_device[index] {
            continue;
        }
        if let Some(moe) = &layer.moe
            && supports_device_shared_ffn(moe, hidden)
            && let Some(shared) = &moe.shared
        {
            let footprint = planned_host_shared_footprint(shared, hidden)?;
            if running.saturating_add(footprint) <= budget {
                shared_on_device[index] = true;
                running = running.saturating_add(footprint);
            }
        }
    }
    Ok(shared_on_device)
}

/// Minimum free VRAM kept beyond the plan (on top of `AUTO_MOE_DRIVER_OVERHEAD`
/// and granule-rounded resident footprints) so batched prefill scratch still
/// allocates even after every eligible host MoE layer gets a minimal streaming
/// pool (`cap = 2` for double-buffered async H2D).
const EXPERT_POOL_MIN_HEADROOM: usize = 64 << 20;

/// Free VRAM target preserved beyond the plan (on top of
/// `AUTO_MOE_DRIVER_OVERHEAD` and granule-rounded resident footprints) before
/// growing host expert pools above the minimal streaming capacity into larger
/// decode hot-expert caches, so multi-hundred-token prefill chunks fit without
/// splitting and re-streaming.
const EXPERT_POOL_HEADROOM: usize = 224 << 20;
/// Larger free-VRAM reserve on >= 8 GiB GPUs so multi-thousand-token prefill
/// allocates large `Batch` chunks (2-4 passes instead of 16-18 passes of
/// PCIe expert streaming) while giving up only a few pool slots per layer.
const EXPERT_POOL_LARGE_VRAM_THRESHOLD: usize = 8 << 30;
const EXPERT_POOL_LARGE_HEADROOM: usize = 768 << 20;
/// Below 6 GiB of VRAM, wide-expert MoE layers (`>= 64` experts) stay at their
/// Tier-1 streaming pool (`cap = 2`) rather than spending hundreds of MiB on
/// low-coverage Tier-2 cache growth that steals KV context and prefill batch
/// capacity.
const EXPERT_POOL_SMALL_VRAM_THRESHOLD: usize = 6 << 30;
const EXPERT_POOL_WIDE_EXPERT_THRESHOLD: usize = 64;

pub(super) fn host_pool_headroom_for_budget(budget: usize) -> usize {
    if budget >= EXPERT_POOL_LARGE_VRAM_THRESHOLD {
        EXPERT_POOL_LARGE_HEADROOM
    } else {
        EXPERT_POOL_HEADROOM
    }
}

/// Planned device bytes of a host-routed layer's expert pool at `cap`
/// experts, including the host-routed output buffer it needs to add a CPU
/// partial result onto a GPU one.
fn host_expert_pool_cost(
    moe: &MoELayer,
    hidden: usize,
    shared_on_device: bool,
    cap: usize,
) -> Result<usize, DeviceError> {
    if cap == 0 {
        return Ok(0);
    }
    let (pool, _) = planned_host_pool_bytes(moe, hidden, shared_on_device, cap)?;
    Ok(pool + if shared_on_device { 0 } else { hidden * 4 })
}

/// Allocator-granule-rounded device VRAM footprint of a host-routed layer's
/// expert pool at `cap` experts, matching how `cudaMalloc` rounds each
/// allocation >= [`ALLOC_GRANULE`].
pub(super) fn host_expert_pool_footprint(
    moe: &MoELayer,
    hidden: usize,
    shared_on_device: bool,
    cap: usize,
) -> Result<usize, DeviceError> {
    if cap == 0 {
        return Ok(0);
    }
    let (table, experts, width) = match &moe.experts {
        MoEExperts::Stacked(stacked) => {
            let (StackedMat::Quant(gate_up), StackedMat::Quant(down)) =
                (&stacked.gate_up, &stacked.down)
            else {
                return host_expert_pool_cost(moe, hidden, shared_on_device, cap);
            };
            let bufs = crate::moe::TableExpertPool::planned_buffer_sizes(
                gate_up,
                down,
                stacked.experts,
                stacked.intermediate,
                hidden,
                cap,
            )?;
            let table: usize = bufs.into_iter().map(granule_round).sum();
            (table, stacked.experts, stacked.intermediate)
        }
        MoEExperts::Separate(list) => {
            let gates: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.gate))
                .collect::<Result<_, _>>()?;
            let ups: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.up))
                .collect::<Result<_, _>>()?;
            let downs: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.down))
                .collect::<Result<_, _>>()?;
            let intermediate = ups[0].rows;
            let bufs = crate::moe::TableExpertPool::planned_separate_buffer_sizes(
                &gates,
                &ups,
                &downs,
                intermediate,
                hidden,
                cap,
            )?;
            let table: usize = bufs.into_iter().map(granule_round).sum();
            (table, list.len(), intermediate)
        }
    };
    let router = granule_round(router_planned_bytes(moe, experts, hidden));
    let bias = if moe.expert_bias.is_empty() {
        0
    } else {
        moe.expert_bias.len() * 4
    };
    let scratch = TableRoutedScratch::planned_bytes(experts, moe.top_k, width, hidden);
    let routed_out = if shared_on_device { 0 } else { hidden * 4 };
    Ok(table
        .saturating_add(router)
        .saturating_add(bias)
        .saturating_add(scratch)
        .saturating_add(routed_out))
}

/// Running VRAM footprint of the base model, KV reserve, and already-placed
/// on-device MoE layers, shared experts, and routers. Matches the granule-rounded
/// accounting used by [`plan_all_moe_residency`] when planning against real
/// device VRAM (`!custom_budget`), and exact planned bytes under an explicit
/// `custom_budget`.
#[allow(clippy::too_many_arguments)]
fn host_pool_running_base(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<usize, DeviceError> {
    if custom_budget {
        return host_placement_running_base(
            instance,
            moe_on_device,
            shared_on_device,
            router_on_device,
            kv_type,
            loop_passes,
            specache,
            scratch_bytes,
            has_fit_context,
            custom_budget,
            floor_context,
            requested,
        );
    }
    let n = instance.layers.len();
    let all_host = vec![false; n];
    let hidden = instance.config.embedding_length;
    let base_matrices = planned_weight_footprint_with(instance, false, &all_host, &all_host)?;
    let (base_aux, _) = planned_aux_bytes(instance, &all_host, &all_host, loop_passes)?;
    let kv_reserve = moe_kv_reserve(
        instance,
        kv_type,
        loop_passes,
        specache,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    let mut running = base_matrices
        .saturating_add(base_aux)
        .saturating_add(scratch_bytes)
        .saturating_add(kv_reserve);
    for (index, layer) in instance.layers.iter().enumerate() {
        let Some(moe) = &layer.moe else {
            continue;
        };
        if moe_on_device[index] {
            running = running.saturating_add(planned_device_moe_footprint(moe, hidden)?);
        } else {
            if router_on_device[index] {
                running = running.saturating_add(DeviceHostRouter::planned_footprint(moe, hidden));
            }
            if shared_on_device[index]
                && let Some(shared) = &moe.shared
            {
                running = running.saturating_add(planned_host_shared_footprint(shared, hidden)?);
            }
        }
    }
    Ok(running)
}

/// Gives the leftover VRAM budget to the host-routed layers that can stream
/// experts through a device pool, sizing in two tiers:
/// 1. First give each eligible layer a minimal streaming pool (`cap = 2` for
///    double-buffered async H2D, falling back to `1`) above
///    [`EXPERT_POOL_MIN_HEADROOM`] so prefill avoids CPU fallback.
/// 2. Then grow pools in even steps (keeping double-buffered halves aligned and
///    avoiding odd-granule waste) only from VRAM above [`EXPERT_POOL_HEADROOM`],
///    so multi-hundred-token prefill scratch still allocates cleanly.
///
/// Layers that receive a pool drop their planned device host router, which the
/// pool's own router replaces.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_host_expert_pools(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &mut [bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<usize>, DeviceError> {
    plan_host_expert_pools_with_reserve(
        instance,
        moe_on_device,
        shared_on_device,
        router_on_device,
        kv_type,
        loop_passes,
        specache,
        budget,
        scratch_bytes,
        0,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_host_expert_pools_with_reserve(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &mut [bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    budget: usize,
    scratch_bytes: usize,
    screen_plan_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<usize>, DeviceError> {
    struct PoolCandidate {
        index: usize,
        experts: usize,
        shared: bool,
        saved_router: usize,
        cap: usize,
    }
    let n = instance.layers.len();
    let mut pools = vec![0usize; n];
    let hidden = instance.config.embedding_length;
    let mut plans: Vec<PoolCandidate> = Vec::new();
    for (index, layer) in instance.layers.iter().enumerate() {
        if moe_on_device[index] {
            continue;
        }
        let Some(moe) = &layer.moe else { continue };
        if !supports_expert_pool(moe, hidden, shared_on_device[index]) {
            continue;
        }
        let experts = moe.experts.len();
        if experts < 2 {
            continue;
        }
        let shared = shared_on_device[index];
        let (one, _) = planned_host_pool_bytes(moe, hidden, shared, 1)?;
        let (two, _) = planned_host_pool_bytes(moe, hidden, shared, 2)?;
        if two.saturating_sub(one) == 0 {
            continue;
        }
        let saved_router = if router_on_device[index] {
            if custom_budget {
                DeviceHostRouter::planned_aux_bytes(moe, hidden).0
            } else {
                DeviceHostRouter::planned_footprint(moe, hidden)
            }
        } else {
            0
        };
        plans.push(PoolCandidate {
            index,
            experts,
            shared,
            saved_router,
            cap: 0,
        });
    }
    if plans.is_empty() {
        return Ok(pools);
    }
    let running = host_pool_running_base(
        instance,
        moe_on_device,
        shared_on_device,
        router_on_device,
        kv_type,
        loop_passes,
        specache,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    // `moe_kv_reserve` already carries `FIT_HEADROOM` (256 MiB) when
    // `has_fit_context` is set, and `64 MiB` otherwise (for `!custom_budget`).
    // Subtract only the remaining delta to reach our target free-VRAM floor.
    let kv_built_in_headroom = if custom_budget {
        0
    } else if has_fit_context {
        FIT_HEADROOM
    } else {
        64 << 20
    };
    let running = running.saturating_add(screen_plan_bytes);
    let min_extra = if custom_budget {
        64 << 20
    } else {
        EXPERT_POOL_MIN_HEADROOM.saturating_sub(kv_built_in_headroom)
    };
    let pool_headroom = if budget >= EXPERT_POOL_LARGE_VRAM_THRESHOLD {
        EXPERT_POOL_LARGE_HEADROOM
    } else {
        EXPERT_POOL_HEADROOM
    };
    let growth_extra = if custom_budget {
        64 << 20
    } else {
        pool_headroom.saturating_sub(kv_built_in_headroom)
    };
    let usable_min = budget.saturating_sub(running).saturating_sub(min_extra) as i128;
    if usable_min <= 0 {
        return Ok(pools);
    }
    let usable_growth = budget.saturating_sub(running).saturating_sub(growth_extra) as i128;

    let cost_at = |p: &PoolCandidate, cap: usize| -> Result<i128, DeviceError> {
        if cap == 0 {
            return Ok(0);
        }
        let moe = instance.layers[p.index]
            .moe
            .as_ref()
            .expect("pool candidate moe");
        let bytes = if custom_budget {
            host_expert_pool_cost(moe, hidden, p.shared, cap)?
        } else {
            host_expert_pool_footprint(moe, hidden, p.shared, cap)?
        };
        Ok(bytes as i128 - p.saved_router as i128)
    };

    // Tier 1: give every layer a minimal streaming pool (cap = 2 for double-
    // buffered async H2D, falling back to 1 when tight) within `usable_min`.
    let mut total: i128 = 0;
    for target in [1usize, 2usize] {
        for p in plans.iter_mut() {
            if p.cap >= target || target > p.experts {
                continue;
            }
            let before = cost_at(p, p.cap)?;
            let after = cost_at(p, target)?;
            let increase = after - before;
            if total + increase <= usable_min {
                p.cap = target;
                total += increase;
            }
        }
    }

    // Tier 2: grow pools in even steps from VRAM beyond `EXPERT_POOL_HEADROOM`.
    // On sub-6 GiB GPUs with wide-expert MoE layers (>= 64 experts), growing
    // past `cap = 2` still leaves < 6.5% decode coverage while stealing
    // hundreds of MiB from KV context and prefill batch chunks.
    let cap_wide_pools_on_small_vram = !custom_budget && budget < EXPERT_POOL_SMALL_VRAM_THRESHOLD;
    if usable_growth > total {
        loop {
            let mut grew = false;
            for p in plans.iter_mut() {
                if p.cap >= p.experts {
                    continue;
                }
                if cap_wide_pools_on_small_vram
                    && p.cap >= 2
                    && p.experts >= EXPERT_POOL_WIDE_EXPERT_THRESHOLD
                {
                    continue;
                }
                let next_cap = if p.cap + 2 <= p.experts {
                    // Keep `cap` even while below `experts` so double-buffering
                    // splits slots evenly without odd-granule padding.
                    if p.cap.is_multiple_of(2) {
                        p.cap + 2
                    } else {
                        p.cap + 1
                    }
                } else {
                    p.experts
                };
                let before = cost_at(p, p.cap)?;
                let after = cost_at(p, next_cap)?;
                let increase = after - before;
                if total + increase <= usable_growth {
                    p.cap = next_cap;
                    total += increase;
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
    }

    for p in &plans {
        if p.cap > 0 {
            pools[p.index] = p.cap;
            router_on_device[p.index] = false;
        }
    }
    Ok(pools)
}

/// `(moe_on_device, shared_on_device, router_on_device, pool_experts)`, one
/// entry per layer.
pub(super) type LayerResidency = (Vec<bool>, Vec<bool>, Vec<bool>, Vec<usize>);

/// Plans `(moe_on_device, shared_on_device, router_on_device)` across all
/// layers in descending heat-density order (always-on routers first, always-on
/// shared experts second, full routed expert slabs third).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_all_moe_residency(
    instance: &Instance,
    placement: MoePlacement,
    kv_type: DeviceKvType,
    loop_passes: usize,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<LayerResidency, DeviceError> {
    plan_all_moe_residency_with(
        instance,
        placement,
        kv_type,
        loop_passes,
        None,
        budget,
        scratch_bytes,
        0,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_all_moe_residency_with(
    instance: &Instance,
    placement: MoePlacement,
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    budget: usize,
    scratch_bytes: usize,
    screen_plan_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<LayerResidency, DeviceError> {
    let n = instance.layers.len();
    match placement {
        MoePlacement::DeviceOnly => {
            let moe_on_device = instance.layers.iter().map(|l| l.moe.is_some()).collect();
            Ok((moe_on_device, vec![false; n], vec![false; n], vec![0; n]))
        }
        MoePlacement::HostOnly => {
            let moe_on_device = vec![false; n];
            let no_shared = vec![false; n];
            let router_on_device = plan_host_router_placement(
                instance,
                &moe_on_device,
                &no_shared,
                kv_type,
                loop_passes,
                specache,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let shared_on_device = plan_host_shared_placement_with_routers(
                instance,
                &moe_on_device,
                &router_on_device,
                kv_type,
                loop_passes,
                specache,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            Ok((
                moe_on_device,
                shared_on_device,
                router_on_device,
                vec![0; n],
            ))
        }
        MoePlacement::Auto => {
            let mut moe_on_device = vec![false; n];
            let no_shared = vec![false; n];
            let no_routers = vec![false; n];
            let mut shared_on_device = plan_host_shared_placement_with_routers(
                instance,
                &moe_on_device,
                &no_routers,
                kv_type,
                loop_passes,
                specache,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;

            let hidden = instance.config.embedding_length;
            let is_looped = looped::is_block_residual_model(instance);
            let base_matrices = if custom_budget {
                planned_weight_bytes_with(instance, false, &moe_on_device, &no_shared)?
            } else {
                planned_weight_footprint_with(instance, false, &moe_on_device, &no_shared)?
            };
            let (base_aux, _) =
                planned_aux_bytes(instance, &moe_on_device, &no_shared, loop_passes)?;
            let kv_reserve = moe_kv_reserve(
                instance,
                kv_type,
                loop_passes,
                specache,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let mut running = base_matrices
                .saturating_add(base_aux)
                .saturating_add(scratch_bytes)
                .saturating_add(kv_reserve);
            for (index, layer) in instance.layers.iter().enumerate() {
                let Some(moe) = &layer.moe else {
                    continue;
                };
                if shared_on_device[index]
                    && let Some(shared) = &moe.shared
                {
                    running =
                        running.saturating_add(planned_host_shared_footprint(shared, hidden)?);
                }
            }

            let mut candidates: Vec<(usize, usize, usize)> = Vec::new();
            for (index, layer) in instance.layers.iter().enumerate() {
                let Some(moe) = &layer.moe else {
                    continue;
                };
                if !supports_device_moe(moe, hidden) {
                    continue;
                }
                let visits = if is_looped && loop_passes > 1 {
                    looped::layer_visit_count(instance, index, loop_passes)
                } else {
                    1
                };
                let footprint = planned_device_moe_footprint(moe, hidden)?;
                candidates.push((index, visits, footprint));
            }
            candidates.sort_by(|&(a_idx, a_visits, a_fp), &(b_idx, b_visits, b_fp)| {
                (a_visits as u128 * b_fp as u128)
                    .cmp(&(b_visits as u128 * a_fp as u128))
                    .reverse()
                    .then_with(|| a_idx.cmp(&b_idx))
            });
            // Check whether every MoE layer fits on device without host offload.
            let mut all_moe_running = running;
            let mut all_moe_supported = true;
            for (index, layer) in instance.layers.iter().enumerate() {
                let Some(moe) = &layer.moe else {
                    continue;
                };
                if !supports_device_moe(moe, hidden) {
                    all_moe_supported = false;
                    break;
                }
                let mut reserved = 0usize;
                if shared_on_device[index]
                    && let Some(shared) = &moe.shared
                {
                    reserved =
                        reserved.saturating_add(planned_host_shared_footprint(shared, hidden)?);
                }
                let full_fp = planned_device_moe_footprint(moe, hidden)?;
                all_moe_running = all_moe_running
                    .saturating_sub(reserved)
                    .saturating_add(full_fp);
            }
            let all_moe_fit = all_moe_supported && all_moe_running <= budget;

            // When partial offload is unavoidable, protect both the 2-bit LM
            // head screen (saves ~2 ms/tok on every decode step) and minimal
            // cap=2 streaming expert pools (avoids CPU prefill fallback across
            // all host-offloaded layers) before spending VRAM on extra full
            // MoE layers.
            let kv_built_in_headroom = if custom_budget {
                0
            } else if has_fit_context {
                FIT_HEADROOM
            } else {
                64 << 20
            };
            // `moe_kv_reserve` already carries `AUTO_MOE_DRIVER_OVERHEAD + 64 MiB`
            // (208 MiB) or `AUTO_MOE_DRIVER_OVERHEAD + FIT_HEADROOM` (400 MiB),
            // which already covers `LM_HEAD_SCREEN_HEADROOM` (128 MiB) after
            // driver context overhead; reserving only `screen_plan_bytes` avoids
            // double-counting headroom and knocking an eligible full MoE layer
            // off the device.
            let min_pool_extra = if custom_budget {
                64 << 20
            } else {
                EXPERT_POOL_MIN_HEADROOM.saturating_sub(kv_built_in_headroom)
            };
            let reserve_screen = !all_moe_fit
                && screen_plan_bytes > 0
                && running.saturating_add(screen_plan_bytes) <= budget;
            let effective_screen = if reserve_screen { screen_plan_bytes } else { 0 };

            let mut tier1_pool_net = vec![0usize; n];
            let mut tier1_remaining = 0usize;
            if !all_moe_fit {
                for (index, layer) in instance.layers.iter().enumerate() {
                    let Some(moe) = &layer.moe else { continue };
                    if moe.experts.len() < 2
                        || !supports_expert_pool(moe, hidden, shared_on_device[index])
                    {
                        continue;
                    }
                    let shared = shared_on_device[index];
                    let pool_bytes = if custom_budget {
                        host_expert_pool_cost(moe, hidden, shared, 2)?
                    } else {
                        host_expert_pool_footprint(moe, hidden, shared, 2)?
                    };
                    tier1_pool_net[index] = pool_bytes;
                    tier1_remaining = tier1_remaining.saturating_add(pool_bytes);
                }
            }
            let reserve_tier1 = !all_moe_fit
                && tier1_remaining > 0
                && running
                    .saturating_add(effective_screen)
                    .saturating_add(tier1_remaining)
                    .saturating_add(min_pool_extra)
                    <= budget;

            // For non-looped sparse MoE models under partial offload, pinning
            // whole layers spends VRAM on cold experts while starving the
            // remaining layers at tiny Tier-1 pools. When every MoE layer is a
            // poolable sparse layer (>= `SPREAD_POOL_MIN_EXPERTS`) and fewer
            // than `SPREAD_POOL_FULL_NUM / SPREAD_POOL_FULL_DEN` of all MoE
            // layers fit whole, skip full-layer pinning so
            // `plan_host_expert_pools_with_reserve` spreads expert VRAM evenly
            // across every layer's hot-expert cache. Above that share, whole
            // layers win: each one drops a host round trip per token and joins
            // the multi-layer decode graphs. Qwen4 nq4-32 on a 12 GiB card fits
            // 20 of 40 layers whole and decodes at 36.7 tok/s pinned against
            // 27.8 tok/s spread.
            const SPREAD_POOL_MIN_EXPERTS: usize = 32;
            const SPREAD_POOL_FULL_NUM: usize = 1;
            const SPREAD_POOL_FULL_DEN: usize = 4;
            let total_moe_layers = instance.layers.iter().filter(|l| l.moe.is_some()).count();
            let all_sparse_poolable = !all_moe_fit
                && !is_looped
                && total_moe_layers > 0
                && candidates.len() == total_moe_layers
                && instance.layers.iter().enumerate().all(|(idx, layer)| {
                    layer.moe.as_ref().is_none_or(|moe| {
                        moe.experts.len() >= SPREAD_POOL_MIN_EXPERTS
                            && supports_expert_pool(moe, hidden, shared_on_device[idx])
                    })
                });
            let mut fit_full_count = 0usize;
            if all_sparse_poolable {
                let mut sim_running = running;
                let mut sim_tier1 = tier1_remaining;
                for &(index, _, full_fp) in &candidates {
                    let moe = instance.layers[index].moe.as_ref().expect("candidate moe");
                    let mut reserved = 0usize;
                    if shared_on_device[index]
                        && let Some(shared) = &moe.shared
                    {
                        reserved =
                            reserved.saturating_add(planned_host_shared_footprint(shared, hidden)?);
                    }
                    let upgraded = sim_running.saturating_sub(reserved).saturating_add(full_fp);
                    let remaining_tier1 = if reserve_tier1 {
                        sim_tier1.saturating_sub(tier1_pool_net[index])
                    } else {
                        0
                    };
                    let headroom_need = if reserve_tier1 { min_pool_extra } else { 0 };
                    let needed = upgraded
                        .saturating_add(effective_screen)
                        .saturating_add(remaining_tier1)
                        .saturating_add(headroom_need);
                    if needed <= budget {
                        sim_running = upgraded;
                        sim_tier1 = remaining_tier1;
                        fit_full_count += 1;
                    }
                }
            }
            let spread_pools_across_all = all_sparse_poolable
                && fit_full_count * SPREAD_POOL_FULL_DEN < total_moe_layers * SPREAD_POOL_FULL_NUM;

            if !spread_pools_across_all {
                for (index, _, full_fp) in candidates {
                    let moe = instance.layers[index].moe.as_ref().expect("candidate moe");
                    let mut reserved = 0usize;
                    if shared_on_device[index]
                        && let Some(shared) = &moe.shared
                    {
                        reserved =
                            reserved.saturating_add(planned_host_shared_footprint(shared, hidden)?);
                    }
                    let upgraded = running.saturating_sub(reserved).saturating_add(full_fp);
                    let remaining_tier1 = if reserve_tier1 {
                        tier1_remaining.saturating_sub(tier1_pool_net[index])
                    } else {
                        0
                    };
                    let headroom_need = if reserve_tier1 { min_pool_extra } else { 0 };
                    let needed = upgraded
                        .saturating_add(effective_screen)
                        .saturating_add(remaining_tier1)
                        .saturating_add(headroom_need);
                    if needed <= budget {
                        moe_on_device[index] = true;
                        shared_on_device[index] = false;
                        running = upgraded;
                        if reserve_tier1 {
                            tier1_remaining = remaining_tier1;
                        }
                    }
                }
            }
            // Place device-resident routers on remaining host-offloaded layers
            // after full MoE layers so routers never displace a whole layer.
            let mut router_on_device = plan_host_router_placement(
                instance,
                &moe_on_device,
                &shared_on_device,
                kv_type,
                loop_passes,
                specache,
                budget.saturating_sub(effective_screen),
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let pools = plan_host_expert_pools_with_reserve(
                instance,
                &moe_on_device,
                &shared_on_device,
                &mut router_on_device,
                kv_type,
                loop_passes,
                specache,
                budget,
                scratch_bytes,
                effective_screen,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            Ok((moe_on_device, shared_on_device, router_on_device, pools))
        }
    }
}

/// Decides which dense (non-MoE) layers keep their FFN projections on the
/// device and which fall back to host memory when the full model does not fit
/// in `budget`.
///
/// Leaves every dense FFN on the device whenever the full model fits. When it
/// does not, keeps attention, KV cache, norms, PLE and output head on the
/// device and greedily places as many dense FFNs (layer 0 upward) as fit
/// alongside a working KV reserve.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_dense_ffn_residency(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    aux_bytes: usize,
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
    budget: usize,
    scratch_bytes: usize,
    screen_plan_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let all_device = vec![true; n];
    let is_latent_loop = latent_loop::is_latent_loop_model(instance);
    if mistral5::is_mistral5_model(instance) {
        return Ok(all_device);
    }
    let has_dense = if is_latent_loop {
        instance.layers.iter().any(|l| l.attn_type == "mlp")
    } else {
        instance.layers.iter().any(|l| l.moe.is_none())
    };
    if !has_dense {
        return Ok(all_device);
    }

    let floor_kv = planned_kv_bytes_with(instance, kv_type, floor_context, loop_passes, specache)?;
    let full_matrices = if custom_budget {
        planned_weight_bytes_inner(
            instance,
            false,
            false,
            false,
            moe_on_device,
            shared_on_device,
            Some(&all_device),
        )?
    } else {
        planned_weight_footprint_inner(
            instance,
            false,
            false,
            false,
            moe_on_device,
            shared_on_device,
            Some(&all_device),
        )?
    };
    let full_fixed = full_matrices
        .saturating_add(aux_bytes)
        .saturating_add(scratch_bytes);
    let driver_overhead = if custom_budget {
        0
    } else {
        AUTO_MOE_DRIVER_OVERHEAD
    };
    let full_kv_need = if has_fit_context {
        planned_kv_footprint_with(instance, kv_type, floor_context, loop_passes, specache)?
            .saturating_add(FIT_HEADROOM)
            .saturating_add(driver_overhead)
    } else {
        floor_kv
    };
    // Keep every dense FFN on the device when the full model fits.
    if full_fixed.saturating_add(full_kv_need) <= budget {
        return Ok(all_device);
    }

    let none_device = vec![false; n];
    let base_matrices = if custom_budget {
        planned_weight_bytes_inner(
            instance,
            false,
            false,
            false,
            moe_on_device,
            shared_on_device,
            Some(&none_device),
        )?
    } else {
        planned_weight_footprint_inner(
            instance,
            false,
            false,
            false,
            moe_on_device,
            shared_on_device,
            Some(&none_device),
        )?
    };
    let base_fixed = base_matrices
        .saturating_add(aux_bytes)
        .saturating_add(scratch_bytes);
    let floor_reserve = if has_fit_context {
        planned_kv_footprint_with(instance, kv_type, floor_context, loop_passes, specache)?
            .saturating_add(FIT_HEADROOM)
            .saturating_add(driver_overhead)
    } else {
        floor_kv.saturating_add(driver_overhead)
    };
    // Even offloading every dense FFN does not fit in `budget`: return
    // `all_device` so the loader's standard `InsufficientVram` error reports
    // the model's full weight requirement.
    if base_fixed.saturating_add(floor_reserve) > budget {
        return Ok(all_device);
    }

    // Reserve a usable KV cache (up to 4k tokens when context fitting is on)
    // before filling remaining VRAM with dense FFNs.
    let kv_reserve = if has_fit_context {
        let target_ctx = requested.min(4096).max(floor_context);
        let target_reserve =
            planned_kv_footprint_with(instance, kv_type, target_ctx, loop_passes, specache)?
                .saturating_add(FIT_HEADROOM)
                .saturating_add(driver_overhead);
        if base_fixed.saturating_add(target_reserve) <= budget {
            target_reserve
        } else {
            floor_reserve
        }
    } else {
        floor_reserve
    };

    let screen_extra = if screen_plan_bytes > 0 && !custom_budget && !has_fit_context {
        load::LM_HEAD_SCREEN_HEADROOM
    } else {
        0
    };
    let screen_reserve = if screen_plan_bytes > 0
        && base_fixed
            .saturating_add(kv_reserve)
            .saturating_add(screen_plan_bytes)
            .saturating_add(screen_extra)
            <= budget
    {
        screen_plan_bytes.saturating_add(screen_extra)
    } else {
        0
    };
    let total_reserve = kv_reserve.saturating_add(screen_reserve);

    let mut dense_on_device = none_device;
    let mut running = base_fixed;
    if is_latent_loop {
        for index in latent_loop::order_latent_loop_mlp_candidates(instance, loop_passes) {
            let (exact, footprint) =
                latent_loop::latent_loop_mlp_weight_bytes_and_footprint(&instance.layers[index])?;
            let ffn_bytes = if custom_budget { exact } else { footprint };
            if running
                .saturating_add(ffn_bytes)
                .saturating_add(total_reserve)
                <= budget
            {
                dense_on_device[index] = true;
                running = running.saturating_add(ffn_bytes);
            }
        }
        return Ok(dense_on_device);
    }
    for (index, layer) in instance.layers.iter().enumerate() {
        if layer.moe.is_some() {
            continue;
        }
        let (up, gate, down) = dense_ffn_weights(layer, index)?;
        let mut seen = WeightSeen::new();
        let mut ffn_bytes = 0usize;
        account_weight(up, &mut seen, &mut ffn_bytes)?;
        account_weight(gate, &mut seen, &mut ffn_bytes)?;
        account_weight(down, &mut seen, &mut ffn_bytes)?;
        let ffn_cost = if custom_budget {
            ffn_bytes
        } else {
            weight_seen_footprint(&seen, ffn_bytes)
        };
        if running
            .saturating_add(ffn_cost)
            .saturating_add(total_reserve)
            <= budget
        {
            dense_on_device[index] = true;
            running = running.saturating_add(ffn_cost);
        }
    }
    Ok(dense_on_device)
}
