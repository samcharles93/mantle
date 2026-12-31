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
    looped::supports_native_device_moe(moe, hidden)
        || supports_table_device_moe(moe, hidden)
        || routed::supports_resident_separate_moe(moe, hidden)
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
    } else if supports_table_device_moe(moe, hidden) {
        planned_table_moe_aux_bytes(moe, hidden)
    } else {
        routed::planned_resident_separate_moe_bytes(moe, hidden)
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
    if !looped::supports_native_device_moe(moe, hidden) && !supports_table_device_moe(moe, hidden) {
        return routed::planned_resident_separate_moe_footprint(moe, hidden);
    }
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

/// Total VRAM budget for the single shared `2 × 32 MiB` ping-pong prefill
/// staging arena owned by `TableRoutedBatchScratch`. Any host-routed MoE layer
/// with a `DeviceHostRouter` streams through this arena during prefill without
/// holding a dedicated `cap = 2` weight pool.
pub(super) const PREFILL_ARENA_TOTAL_BYTES: usize = 64 << 20;

/// Minimum free VRAM kept beyond the plan (on top of `AUTO_MOE_DRIVER_OVERHEAD`,
/// granule-rounded resident footprints, and [`PREFILL_ARENA_TOTAL_BYTES`]) so
/// batched prefill scratch still allocates cleanly under partial host offload.
const EXPERT_POOL_MIN_HEADROOM: usize = 64 << 20;

/// Free VRAM target preserved beyond the plan (on top of
/// `AUTO_MOE_DRIVER_OVERHEAD` and granule-rounded resident footprints) before
/// allocating decode hot-expert caches, so multi-hundred-token prefill chunks
/// fit alongside the shared prefill arena without splitting and re-streaming.
const EXPERT_POOL_HEADROOM: usize = 224 << 20;
/// Larger free-VRAM reserve on >= 8 GiB GPUs so multi-thousand-token prefill
/// allocates large `Batch` chunks (2-4 passes instead of 16-18 passes of
/// PCIe expert streaming) while giving up only a few pool slots per layer.
const EXPERT_POOL_LARGE_VRAM_THRESHOLD: usize = 8 << 30;
const EXPERT_POOL_LARGE_HEADROOM: usize = 768 << 20;
/// Below 6 GiB of VRAM, wide-expert MoE layers (`>= 64` experts) skip decode
/// hot-expert caches and rely on `DeviceHostRouter` plus the shared prefill
/// arena rather than spending hundreds of MiB on low-coverage pools that steal
/// KV context and prefill batch capacity.
const EXPERT_POOL_SMALL_VRAM_THRESHOLD: usize = 6 << 30;
const EXPERT_POOL_WIDE_EXPERT_THRESHOLD: usize = 64;

/// Minimum decode hot-expert pool capacity worth allocating for a host-routed
/// layer (`>= 6.25%` coverage, rounded up to an even slot count). Prefill
/// streams through the shared prefill arena, so pools below this floor waste
/// VRAM on low-hit-rate decode caches.
pub(super) fn min_decode_pool_cap(experts: usize) -> usize {
    if experts < 2 {
        return 0;
    }
    let min_cap = experts.div_ceil(16).max(2);
    let even_cap = min_cap + (min_cap & 1);
    even_cap.min(experts)
}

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

/// Allocates leftover VRAM above [`host_pool_headroom_for_budget`] to
/// host-routed layers as decode hot-expert caches:
/// 1. Admit each eligible layer directly at [`min_decode_pool_cap`] (`>= 6.25%`
///    coverage) so wide-expert layers never waste VRAM on tiny `cap = 2` pools
///    now that prefill streams through the shared prefill arena.
/// 2. Grow admitted pools round-robin in `+2` steps up to `experts`.
///
/// Layers that receive a pool drop their standalone `DeviceHostRouter` (the
/// pool's own router replaces it). Layers left at `cap = 0` keep their
/// `DeviceHostRouter` so prefill still streams through the shared arena.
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
    let pool_headroom = host_pool_headroom_for_budget(budget);
    let growth_extra = if custom_budget {
        PREFILL_ARENA_TOTAL_BYTES
    } else {
        pool_headroom.saturating_sub(kv_built_in_headroom)
    };
    let usable_growth = budget.saturating_sub(running).saturating_sub(growth_extra) as i128;
    if usable_growth <= 0 {
        return Ok(pools);
    }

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

    // On sub-6 GiB GPUs, wide-expert MoE layers (>= 64 experts) skip decode
    // caches so they do not steal KV context and prefill batch capacity; they
    // keep `DeviceHostRouter` and stream through the shared prefill arena.
    let skip_wide_pools_on_small_vram = !custom_budget && budget < EXPERT_POOL_SMALL_VRAM_THRESHOLD;

    // Pass 1: jump each eligible layer directly from `0` to
    // `min_decode_pool_cap(experts)` (>= 6.25% decode coverage). Layers that
    // cannot afford that floor stay at `cap = 0` (`DeviceHostRouter` only).
    let mut total: i128 = 0;
    for p in plans.iter_mut() {
        if skip_wide_pools_on_small_vram && p.experts >= EXPERT_POOL_WIDE_EXPERT_THRESHOLD {
            continue;
        }
        let min_cap = min_decode_pool_cap(p.experts);
        if min_cap == 0 {
            continue;
        }
        let increase = cost_at(p, min_cap)?;
        if total + increase <= usable_growth {
            p.cap = min_cap;
            total += increase;
        }
    }

    // Pass 2: grow already-admitted pools round-robin in `+2` steps up to
    // `experts`, keeping capacities even while below `experts` so
    // double-buffering splits slots evenly without odd-granule padding.
    loop {
        let mut grew = false;
        for p in plans.iter_mut() {
            if p.cap == 0 || p.cap >= p.experts {
                continue;
            }
            let next_cap = if p.cap + 2 <= p.experts {
                p.cap + 2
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
    if mistral5::is_mistral5_model(instance) {
        return mistral5::plan_mistral5_moe_residency(
            instance,
            placement,
            kv_type,
            budget,
            scratch_bytes,
            has_fit_context,
            custom_budget,
            floor_context,
            requested,
        );
    }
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

            // When partial offload is unavoidable, protect the 2-bit LM head
            // screen (saves ~2 ms/tok on every decode step), per-layer device
            // host routers, and one shared ping-pong prefill staging arena
            // before spending VRAM on extra full MoE layers.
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
            let reserve_screen = !all_moe_fit
                && screen_plan_bytes > 0
                && running.saturating_add(screen_plan_bytes) <= budget;
            let effective_screen = if reserve_screen { screen_plan_bytes } else { 0 };

            let mut router_reserve_net = vec![0usize; n];
            let mut router_reserve_remaining = 0usize;
            let mut max_arena_bank = 0usize;
            if !all_moe_fit {
                let max_bank = PREFILL_ARENA_TOTAL_BYTES / 2;
                for (index, layer) in instance.layers.iter().enumerate() {
                    let Some(moe) = &layer.moe else { continue };
                    let experts = moe.experts.len();
                    if experts < 2 || !supports_expert_pool(moe, hidden, shared_on_device[index]) {
                        continue;
                    }
                    let router_bytes = DeviceHostRouter::planned_footprint(moe, hidden);
                    router_reserve_net[index] = router_bytes;
                    router_reserve_remaining =
                        router_reserve_remaining.saturating_add(router_bytes);

                    let shared = shared_on_device[index];
                    let (one, _) = planned_host_pool_bytes(moe, hidden, shared, 1)?;
                    let (two, _) = planned_host_pool_bytes(moe, hidden, shared, 2)?;
                    let max_expert_bytes = two.saturating_sub(one);
                    let bank_bytes = experts
                        .div_ceil(2)
                        .saturating_mul(max_expert_bytes)
                        .saturating_add(6 * 64)
                        .div_ceil(64)
                        .saturating_mul(64)
                        .min(max_bank);
                    max_arena_bank = max_arena_bank.max(bank_bytes);
                }
            }
            let arena_reserve_bytes = max_arena_bank
                .saturating_mul(2)
                .min(PREFILL_ARENA_TOTAL_BYTES);
            let min_arena_extra = if custom_budget {
                PREFILL_ARENA_TOTAL_BYTES
            } else {
                arena_reserve_bytes
                    .saturating_add(EXPERT_POOL_MIN_HEADROOM)
                    .saturating_sub(kv_built_in_headroom)
            };
            let reserve_host_stream = !all_moe_fit
                && router_reserve_remaining > 0
                && running
                    .saturating_add(effective_screen)
                    .saturating_add(router_reserve_remaining)
                    .saturating_add(min_arena_extra)
                    <= budget;

            // For non-looped sparse MoE models under partial offload, pinning
            // whole layers spends VRAM on cold experts while starving the
            // remaining layers of decode hot-expert cache capacity. When every
            // MoE layer is a poolable sparse layer (>= `SPREAD_POOL_MIN_EXPERTS`)
            // and fewer than `SPREAD_POOL_FULL_NUM / SPREAD_POOL_FULL_DEN` of
            // all MoE layers fit whole, skip full-layer pinning so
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
                let mut sim_routers = router_reserve_remaining;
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
                    let remaining_routers = if reserve_host_stream {
                        sim_routers.saturating_sub(router_reserve_net[index])
                    } else {
                        0
                    };
                    let arena_headroom = if reserve_host_stream && remaining_routers > 0 {
                        min_arena_extra
                    } else {
                        0
                    };
                    let needed = upgraded
                        .saturating_add(effective_screen)
                        .saturating_add(remaining_routers)
                        .saturating_add(arena_headroom);
                    if needed <= budget {
                        sim_running = upgraded;
                        sim_routers = remaining_routers;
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
                    let remaining_routers = if reserve_host_stream {
                        router_reserve_remaining.saturating_sub(router_reserve_net[index])
                    } else {
                        0
                    };
                    let arena_headroom = if reserve_host_stream && remaining_routers > 0 {
                        min_arena_extra
                    } else {
                        0
                    };
                    let needed = upgraded
                        .saturating_add(effective_screen)
                        .saturating_add(remaining_routers)
                        .saturating_add(arena_headroom);
                    if needed <= budget {
                        moe_on_device[index] = true;
                        shared_on_device[index] = false;
                        running = upgraded;
                        if reserve_host_stream {
                            router_reserve_remaining = remaining_routers;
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
    _screen_plan_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let all_device = vec![true; n];
    let is_latent_loop = latent_loop::is_latent_loop_model(instance);
    let is_mistral5 = mistral5::is_mistral5_model(instance);
    let has_dense = if is_mistral5 {
        instance.layers.iter().any(|l| {
            l.mistral5.as_deref().is_some_and(|m5| {
                matches!(m5.ffn, mantle_engine::runtime::Mistral5Ffn::Dense { .. })
            })
        })
    } else if is_latent_loop {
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

    // Dense FFN residency takes precedence over `lm_head_screen`: spilling a
    // dense FFN layer to host memory costs far more per token than running the
    // unscreened output head. `build_lm_head_screen_if_fits` still builds the
    // screen opportunistically from any VRAM remaining after layer and KV
    // allocation.
    let mut dense_on_device = none_device;
    let mut running = base_fixed;
    if is_latent_loop {
        for index in latent_loop::order_latent_loop_mlp_candidates(instance, loop_passes) {
            let (exact, footprint) =
                latent_loop::latent_loop_mlp_weight_bytes_and_footprint(&instance.layers[index])?;
            let ffn_bytes = if custom_budget { exact } else { footprint };
            if running.saturating_add(ffn_bytes).saturating_add(kv_reserve) <= budget {
                dense_on_device[index] = true;
                running = running.saturating_add(ffn_bytes);
            }
        }
    } else if is_mistral5 {
        for (index, layer) in instance.layers.iter().enumerate() {
            if !layer.mistral5.as_deref().is_some_and(|m5| {
                matches!(m5.ffn, mantle_engine::runtime::Mistral5Ffn::Dense { .. })
            }) {
                continue;
            }
            let (exact, footprint) =
                mistral5::mistral5_dense_ffn_weight_bytes_and_footprint(layer, index)?;
            let ffn_cost = if custom_budget { exact } else { footprint };
            if running.saturating_add(ffn_cost).saturating_add(kv_reserve) <= budget {
                dense_on_device[index] = true;
                running = running.saturating_add(ffn_cost);
            }
        }
    } else {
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
            if running.saturating_add(ffn_cost).saturating_add(kv_reserve) <= budget {
                dense_on_device[index] = true;
                running = running.saturating_add(ffn_cost);
            }
        }
    }
    Ok(dense_on_device)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn dense_ffn_residency_prioritises_ffn_layers_over_lm_head_screen() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/muse_glimmer/tiny.mcf");
        let mut instance =
            loader::load_model(&path, 64, &LoadOptions::default()).expect("load tiny glimmer");
        instance.max_context = 64;
        let n = instance.layers.len();
        assert!(n >= 4, "expected at least 4 dense layers, got {n}");
        let no_moe = vec![false; n];
        let all_dense = vec![true; n];
        let none_dense = vec![false; n];
        let dims = dims_of(&instance).expect("dims");
        let scratch = scratch_bytes(&dims).expect("scratch");
        let (aux_bytes, _) = planned_aux_bytes(&instance, &no_moe, &no_moe, 1).expect("aux");

        let mut ffn_exact = Vec::with_capacity(n);
        let mut ffn_fp = Vec::with_capacity(n);
        for (index, layer) in instance.layers.iter().enumerate() {
            let (up, gate, down) = dense_ffn_weights(layer, index).expect("dense ffn");
            let mut seen = WeightSeen::new();
            let mut bytes = 0usize;
            account_weight(up, &mut seen, &mut bytes).expect("up");
            account_weight(gate, &mut seen, &mut bytes).expect("gate");
            account_weight(down, &mut seen, &mut bytes).expect("down");
            ffn_exact.push(bytes);
            ffn_fp.push(weight_seen_footprint(&seen, bytes));
        }

        let keep = n - 1;
        let mut expected = vec![false; n];
        expected[..keep].fill(true);

        // Explicit budget fitting `base_fixed + kv_reserve + keep` dense FFNs
        // with no extra room for `screen_plan_bytes` on top.
        let base_exact = planned_weight_bytes_inner(
            &instance,
            false,
            false,
            false,
            &no_moe,
            &no_moe,
            Some(&none_dense),
        )
        .expect("base exact");
        let full_exact = planned_weight_bytes_inner(
            &instance,
            false,
            false,
            false,
            &no_moe,
            &no_moe,
            Some(&all_dense),
        )
        .expect("full exact");
        let kv_exact =
            planned_kv_bytes_with(&instance, DeviceKvType::F16, 64, 1, None).expect("kv exact");
        let keep_ffn_exact: usize = ffn_exact[..keep].iter().sum();
        let budget_exact = base_exact + aux_bytes + scratch + kv_exact + keep_ffn_exact;
        assert!(
            full_exact + aux_bytes + scratch + kv_exact > budget_exact,
            "exact budget must force partial dense FFN offload"
        );
        let screen_exact = ffn_exact[0] + ffn_exact[1];
        let placed_exact = plan_dense_ffn_residency(
            &instance,
            &no_moe,
            &no_moe,
            aux_bytes,
            DeviceKvType::F16,
            1,
            None,
            budget_exact,
            scratch,
            screen_exact,
            false,
            true,
            64,
            64,
        )
        .expect("plan dense ffn residency (custom budget)");
        assert_eq!(
            placed_exact, expected,
            "custom budget must not spill dense FFN layers to reserve lm_head_screen"
        );

        // Auto-VRAM + fit-context mode with the same tight headroom.
        let base_fp = planned_weight_footprint_inner(
            &instance,
            false,
            false,
            false,
            &no_moe,
            &no_moe,
            Some(&none_dense),
        )
        .expect("base fp");
        let full_fp = planned_weight_footprint_inner(
            &instance,
            false,
            false,
            false,
            &no_moe,
            &no_moe,
            Some(&all_dense),
        )
        .expect("full fp");
        let kv_fp =
            planned_kv_footprint_with(&instance, DeviceKvType::F16, 64, 1, None).expect("kv fp");
        let reserve_fp = kv_fp + FIT_HEADROOM + AUTO_MOE_DRIVER_OVERHEAD;
        let keep_ffn_fp: usize = ffn_fp[..keep].iter().sum();
        let budget_fp = base_fp + aux_bytes + scratch + reserve_fp + keep_ffn_fp;
        assert!(
            full_fp + aux_bytes + scratch + reserve_fp > budget_fp,
            "auto budget must force partial dense FFN offload"
        );
        let screen_fp = ffn_fp[0] + ffn_fp[1];
        let placed_fp = plan_dense_ffn_residency(
            &instance,
            &no_moe,
            &no_moe,
            aux_bytes,
            DeviceKvType::F16,
            1,
            None,
            budget_fp,
            scratch,
            screen_fp,
            true,
            false,
            64,
            64,
        )
        .expect("plan dense ffn residency (auto fit-context)");
        assert_eq!(
            placed_fp, expected,
            "auto fit-context mode must not spill dense FFN layers to reserve lm_head_screen"
        );
    }
}
