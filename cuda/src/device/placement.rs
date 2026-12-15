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
    looped::supports_native_device_moe(moe) || supports_table_device_moe(moe, hidden)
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
    if looped::supports_native_device_moe(moe) {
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
    let mut seen = HashMap::new();
    let mut footprint = 0usize;
    for w in [&shared.up, &shared.gate, &shared.down] {
        let mut w_bytes = 0usize;
        account_weight(w, &mut seen, &mut w_bytes)?;
        footprint = footprint.saturating_add(granule_round(w_bytes));
    }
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
    if looped::supports_native_device_moe(moe) {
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
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<usize, DeviceError> {
    if custom_budget {
        if has_fit_context {
            Ok(
                planned_kv_bytes(instance, kv_type, floor_context, loop_passes)?
                    .saturating_add(FIT_HEADROOM),
            )
        } else {
            planned_kv_bytes(instance, kv_type, requested, loop_passes)
        }
    } else if has_fit_context {
        let reserve_context = requested
            .min(AUTO_MOE_FIT_CONTEXT_RESERVE)
            .max(floor_context);
        Ok(
            planned_kv_footprint(instance, kv_type, reserve_context, loop_passes)?
                .saturating_add(FIT_HEADROOM)
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD),
        )
    } else {
        Ok(
            planned_kv_footprint(instance, kv_type, requested, loop_passes)?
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
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<usize, DeviceError> {
    let base_matrices =
        planned_weight_bytes_with(instance, false, moe_on_device, shared_on_device)?;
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
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let mut router_on_device = vec![false; n];
    if looped::is_block_residual_model(instance) {
        return Ok(router_on_device);
    }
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
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let mut shared_on_device = vec![false; n];
    // Looped block-residual layers dispatch host-routed FFNs without a cuBLAS
    // handle, so keep any shared expert on the host for looped models.
    if looped::is_block_residual_model(instance) {
        return Ok(shared_on_device);
    }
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

/// Device VRAM kept free beyond the plan so batched prefill scratch and the
/// driver's own allocations still fit after expert pools take the leftover.
const EXPERT_POOL_HEADROOM: usize = 64 << 20;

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

/// Gives the leftover VRAM budget to the host-routed layers that can stream
/// experts through a device pool, as many experts per layer as fit. Layers
/// that receive a pool drop their planned device host router, which the pool's
/// own router replaces.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_host_expert_pools(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &mut [bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<usize>, DeviceError> {
    struct PoolCandidate {
        index: usize,
        experts: usize,
        expert_bytes: usize,
        fixed: usize,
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
        let expert_bytes = two.saturating_sub(one);
        if expert_bytes == 0 {
            continue;
        }
        let fixed = host_expert_pool_cost(moe, hidden, shared, 1)?.saturating_sub(expert_bytes);
        let saved_router = if router_on_device[index] {
            DeviceHostRouter::planned_aux_bytes(moe, hidden).0
        } else {
            0
        };
        plans.push(PoolCandidate {
            index,
            experts,
            expert_bytes,
            fixed,
            saved_router,
            cap: 0,
        });
    }
    if plans.is_empty() {
        return Ok(pools);
    }
    let running = host_placement_running_base(
        instance,
        moe_on_device,
        shared_on_device,
        router_on_device,
        kv_type,
        loop_passes,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    let usable = budget
        .saturating_sub(running)
        .saturating_sub(EXPERT_POOL_HEADROOM) as i128;
    if usable <= 0 {
        return Ok(pools);
    }
    let delta = |p: &PoolCandidate| -> i128 {
        if p.cap == 0 {
            0
        } else {
            (p.fixed + p.cap * p.expert_bytes) as i128 - p.saved_router as i128
        }
    };
    let share = usable / plans.len() as i128;
    let mut total: i128 = 0;
    for p in plans.iter_mut() {
        let allow = share + p.saved_router as i128;
        if allow > p.fixed as i128 {
            let cap = ((allow - p.fixed as i128) / p.expert_bytes as i128) as usize;
            p.cap = cap.min(p.experts);
        }
        total += delta(p);
    }
    while total > usable {
        let Some(p) = plans.iter_mut().filter(|p| p.cap > 0).max_by_key(|p| p.cap) else {
            break;
        };
        p.cap -= 1;
        total = plans.iter().map(delta).sum();
    }
    loop {
        let mut grew = false;
        for p in plans.iter_mut() {
            if p.cap >= p.experts {
                continue;
            }
            let before = delta(p);
            p.cap += 1;
            let increase = delta(p) - before;
            if total + increase > usable {
                p.cap -= 1;
                continue;
            }
            total += increase;
            grew = true;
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
            let mut router_on_device = plan_host_router_placement(
                instance,
                &moe_on_device,
                &no_shared,
                kv_type,
                loop_passes,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let mut shared_on_device = plan_host_shared_placement_with_routers(
                instance,
                &moe_on_device,
                &router_on_device,
                kv_type,
                loop_passes,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;

            let hidden = instance.config.embedding_length;
            let is_looped = looped::is_block_residual_model(instance);
            let base_matrices =
                planned_weight_bytes_with(instance, false, &moe_on_device, &no_shared)?;
            let (base_aux, _) =
                planned_aux_bytes(instance, &moe_on_device, &no_shared, loop_passes)?;
            let kv_reserve = moe_kv_reserve(
                instance,
                kv_type,
                loop_passes,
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
                if router_on_device[index] {
                    running =
                        running.saturating_add(DeviceHostRouter::planned_footprint(moe, hidden));
                }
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
            for (index, _, full_fp) in candidates {
                let moe = instance.layers[index].moe.as_ref().expect("candidate moe");
                let mut reserved = 0usize;
                if router_on_device[index] {
                    reserved =
                        reserved.saturating_add(DeviceHostRouter::planned_footprint(moe, hidden));
                }
                if shared_on_device[index]
                    && let Some(shared) = &moe.shared
                {
                    reserved =
                        reserved.saturating_add(planned_host_shared_footprint(shared, hidden)?);
                }
                let upgraded = running.saturating_sub(reserved).saturating_add(full_fp);
                if upgraded <= budget {
                    moe_on_device[index] = true;
                    router_on_device[index] = false;
                    shared_on_device[index] = false;
                    running = upgraded;
                }
            }
            let pools = plan_host_expert_pools(
                instance,
                &moe_on_device,
                &shared_on_device,
                &mut router_on_device,
                kv_type,
                loop_passes,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            Ok((moe_on_device, shared_on_device, router_on_device, pools))
        }
    }
}
