//! Building a `DeviceModel` from a loaded instance: residency planning and layer upload.

use super::*;

/// Returns whether every attention layer (and any `nextn_mtp` layer) has
/// 32-aligned `head_dim` and `kv_stride` required by CUDA Q8 KV kernels.
#[allow(dead_code)]
pub(super) fn supports_q8_kv_geometry(instance: &Instance) -> bool {
    let layers_ok = instance.layers.iter().enumerate().all(|(index, layer)| {
        let Some((head_dim, _)) = attention_shape(layer) else {
            return true;
        };
        let kv_heads = layer_kv_heads(instance, index);
        let Some(kv_stride) = kv_heads.checked_mul(head_dim) else {
            return false;
        };
        head_dim.is_multiple_of(32) && kv_stride.is_multiple_of(32)
    });
    let nextn_ok = instance.nextn_mtp.as_deref().is_none_or(|nextn| {
        let layer = &nextn.layer;
        let Some((head_dim, kv_heads)) = attention_shape(layer) else {
            return true;
        };
        let Some(kv_stride) = kv_heads.checked_mul(head_dim) else {
            return false;
        };
        head_dim.is_multiple_of(32) && kv_stride.is_multiple_of(32)
    });
    layers_ok && nextn_ok
}

fn device_load_options(options: &DeviceOptions) -> Result<LoadOptions, DeviceError> {
    if options.max_context == 0 {
        return Err(unsupported("max_context must be greater than zero"));
    }
    Ok(LoadOptions {
        // Device weights upload straight from the container mapping: neither
        // the CPU int8 quant cache nor the CPU 4-bit repack is read here.
        build_quant_cache: false,
        cache_q8: false,
        cache_type: match options.kv_type {
            DeviceKvType::F16 => KvDtype::F16,
            DeviceKvType::Q8 => KvDtype::Q8,
            DeviceKvType::Fp4 => KvDtype::Q8,
        },
        disable_swa: options.disable_swa,
        load_mtp: options.mtp,
    })
}

impl DeviceModel {
    /// Load `path` (single-file or split container), plan residency, upload
    /// every weight once and allocate the KV cache and scratch buffers.
    pub fn load(
        cuda: Cuda,
        path: impl AsRef<Path>,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        let path = path.as_ref();
        let set = mcf::ContainerSet::map(path).map_err(LoadError::from)?;
        Self::load_from_set(cuda, &set, &path.display().to_string(), options)
    }

    /// Load from an already-mapped single-file or split [`mcf::ContainerSet`].
    pub fn load_from_set(
        cuda: Cuda,
        set: &mcf::ContainerSet,
        label: &str,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        let load_options = device_load_options(options)?;
        let instance = loader::load_model_from_set(set, label, options.max_context, &load_options)?;
        Self::from_instance(cuda, instance, options)
    }

    /// Load from an already-mapped [`mcf::File`] without reopening the path.
    pub fn load_from_file(
        cuda: Cuda,
        file: &mcf::File,
        label: &str,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        let load_options = device_load_options(options)?;
        let instance =
            loader::load_model_from_file(file, label, options.max_context, &load_options)?;
        Self::from_instance(cuda, instance, options)
    }

    pub fn from_instance(
        cuda: Cuda,
        mut instance: Instance,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        if options.max_context == 0 {
            return Err(unsupported("max_context must be greater than zero"));
        }
        let cuda = if options.profile {
            cuda.with_profiler()?
        } else {
            cuda
        };
        let graphs_enabled =
            graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref());
        let head_screen_enabled =
            graphs_env_enabled(std::env::var("MANTLE_CUDA_HEAD_SCREEN").ok().as_deref());
        let cold_experts_gpu = options.cold_experts_gpu.unwrap_or_else(|| {
            std::env::var("MANTLE_COLD_EXPERTS").ok().is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "gpu" | "1" | "true")
            })
        });
        let profiling_active = options.profile || mantle_engine::profile::enabled();
        let graph_replay_requested = options.graph_replay && graphs_enabled;
        if let Some(handle) = cuda.profile_handle() {
            handle.set_graph_replay_suppressed(graph_replay_requested && profiling_active);
        }
        let placement = options.effective_moe_placement();
        let requested_loops = match (options.loop_passes, options.loop_passes_optional) {
            (Some(requested), true) => instance.config.resolve_optional_loop_passes(requested),
            (other, _) => other,
        };
        let loop_passes = looped::resolve_loop_passes(&instance, requested_loops)?;
        let specache_opts = options.specache.as_ref();
        validate_supported_with(
            &instance,
            options.kv_type,
            placement,
            loop_passes,
            specache_opts,
        )?;
        let is_looped = looped::is_block_residual_model(&instance);
        let is_latent_loop = latent_loop::is_latent_loop_model(&instance);
        let is_mistral5 = mistral5::is_mistral5_model(&instance);

        // MTP is strictly opt-in via `options.mtp`; never infer it from container contents.
        if !options.mtp {
            instance.tap_drafter = None;
            instance.nextn_mtp = None;
        }
        let (mtp_draft_tokens, nextn_draft_tokens) = if options.mtp {
            match (
                instance.tap_drafter.as_deref(),
                instance.nextn_mtp.as_deref(),
            ) {
                (Some(mtp_weights), _) => {
                    if !is_looped {
                        return Err(unsupported("this MTP head requires a looped decoder"));
                    }
                    mtp::validate_mtp_weights(mtp_weights)?;
                    let layers_n = instance.layers.len();
                    let loop_layers = instance
                        .config
                        .loop_layer_end
                        .min(layers_n)
                        .saturating_sub(instance.config.loop_layer_start.min(layers_n));
                    let total_visits = layers_n + loop_layers * loop_passes.saturating_sub(1);
                    if let Some(&bad) = mtp_weights
                        .config
                        .target_layer_ids
                        .iter()
                        .find(|&&id| id > total_visits)
                    {
                        return Err(unsupported(format!(
                            "inkling mtp: target_layer_id {bad} exceeds executed visits {total_visits} for passes={loop_passes}"
                        )));
                    }
                    let draft_tokens = mantle_engine::tap_drafter::resolve_mtp_draft_tokens(
                        mtp_weights.config.block_size,
                        options.mtp_steps,
                    )
                    .map_err(unsupported)?;
                    (Some(draft_tokens), None)
                }
                (None, Some(nextn_weights)) => {
                    nextn_mtp::validate_nextn_mtp_weights(&instance, nextn_weights)?;
                    let draft_tokens =
                        mantle_engine::nextn_mtp::resolve_nextn_mtp_draft_tokens(options.mtp_steps)
                            .map_err(unsupported)?;
                    (None, Some(draft_tokens))
                }
                (None, None) => return Err(unsupported("this model has no MTP head")),
            }
        } else {
            (None, None)
        };
        let extra_ring = instance
            .tap_drafter
            .as_deref()
            .map_or(0, |m| m.config.block_size);

        let (free_before, total_vram) = cuda.mem_info()?;
        let blas = Blas::new(&cuda)?;
        let (free_after_blas, _) = cuda.mem_info()?;
        let blas_bytes = free_before.saturating_sub(free_after_blas);
        let sidecar_reserve = options.sidecar_vram_reserve;
        let budget = options
            .vram_budget
            .unwrap_or(free_after_blas)
            .saturating_sub(sidecar_reserve);
        let reported_budget = options
            .vram_budget
            .unwrap_or(free_before)
            .saturating_sub(sidecar_reserve);
        let resolved_specache = resolve_auto_qsa_specache(
            &instance,
            options,
            placement,
            loop_passes,
            is_looped,
            is_latent_loop,
            budget,
        )?;
        let specache_opts = resolved_specache.as_ref();
        let requested = instance.max_context;
        let requested_kv = planned_kv_bytes_with(
            &instance,
            options.kv_type,
            requested,
            loop_passes,
            specache_opts,
        )?;
        let requested_footprint = planned_kv_footprint_with(
            &instance,
            options.kv_type,
            requested,
            loop_passes,
            specache_opts,
        )?;
        let floor_context = options.fit_context.map_or(requested, |f| f.min(requested));
        let floor_kv = planned_kv_bytes_with(
            &instance,
            options.kv_type,
            floor_context,
            loop_passes,
            specache_opts,
        )?;
        let floor_kv_footprint = planned_kv_footprint_with(
            &instance,
            options.kv_type,
            floor_context,
            loop_passes,
            specache_opts,
        )?;
        // Scratch does not depend on the context, so only the KV cache moves
        // when the context is fitted.
        let mtp_verify_scratch = match instance.tap_drafter.as_deref() {
            Some(mtp_w) => {
                let vcfg = looped::LoopedVerifyConfig {
                    tap_visit_ids: &mtp_w.config.target_layer_ids,
                    tap_cap: mtp::MTP_TAP_CAP,
                    max_verify_batch: mtp_w.config.block_size,
                };
                looped::planned_looped_verify_scratch_bytes(&instance, loop_passes, vcfg)
                    + mtp::planned_mtp_scratch_bytes(&mtp_w.config)
            }
            None => 0,
        } + match instance.nextn_mtp.as_deref() {
            Some(nextn_w) => nextn_mtp::planned_nextn_scratch_bytes(
                instance.config.embedding_length,
                nextn_w.head_mixer.streams,
            ),
            None => 0,
        };
        let dims_pre = dims_of(&instance)?;
        let output_vocab_len_pre = if instance.config.unpadded_vocab_size > 0
            && instance.config.unpadded_vocab_size <= dims_pre.vocab
        {
            instance.config.unpadded_vocab_size
        } else {
            dims_pre.vocab
        };
        let screen_plan_bytes_pre = if head_screen_enabled {
            planned_lm_head_screen_bytes_for_weight(
                &instance.output,
                output_vocab_len_pre,
                options.int8_decode,
                instance.config.lm_head_multiplier,
            )?
        } else {
            0
        };
        let scratch_bytes = scratch_bytes(&dims_pre)?
            .checked_add(if is_looped {
                looped::LoopedScratch::planned_bytes(&instance)
            } else if is_latent_loop {
                latent_loop::LatentLoopDeviceScratch::planned_bytes(&instance)
            } else if is_mistral5 {
                mistral5::Mistral5DeviceScratch::planned_bytes(&instance)
            } else {
                0
            })
            .and_then(|v| v.checked_add(mtp_verify_scratch))
            .ok_or_else(|| shape("residency", "scratch size overflows usize"))?;
        let (moe_on_device, shared_on_device, router_on_device, pool_experts) =
            plan_all_moe_residency_with(
                &instance,
                placement,
                options.kv_type,
                loop_passes,
                specache_opts,
                budget,
                scratch_bytes,
                screen_plan_bytes_pre,
                options.fit_context.is_some(),
                options.vram_budget.is_some(),
                floor_context,
                requested,
            )?;
        let (mut aux_bytes, mut aux_tensors) = planned_aux_bytes_with(
            &instance,
            &moe_on_device,
            &shared_on_device,
            &router_on_device,
            &pool_experts,
            loop_passes,
        )?;
        let dense_ffn_on_device = plan_dense_ffn_residency(
            &instance,
            &moe_on_device,
            &shared_on_device,
            aux_bytes,
            options.kv_type,
            loop_passes,
            specache_opts,
            budget,
            scratch_bytes,
            screen_plan_bytes_pre,
            options.fit_context.is_some(),
            options.vram_budget.is_some(),
            floor_context,
            requested,
        )?;
        let (planned_matrices, planned_matrices_footprint) =
            planned_weight_bytes_and_footprint_with_audio(
                &instance,
                false,
                false,
                false,
                false,
                &moe_on_device,
                &shared_on_device,
                Some(&dense_ffn_on_device),
            )?;
        let mut planned_weights = planned_matrices
            .checked_add(aux_bytes)
            .ok_or_else(|| shape("residency", "resident size overflows usize"))?;
        let mut fixed = planned_weights
            .checked_add(scratch_bytes)
            .ok_or_else(|| shape("residency", "allocation size overflows usize"))?;
        let all_trunk_moe_on_device = instance
            .layers
            .iter()
            .enumerate()
            .all(|(i, l)| l.moe.is_none() || moe_on_device[i]);
        let nextn_reserve = if options.vram_budget.is_some() {
            floor_kv
        } else {
            requested_footprint.saturating_add(AUTO_MOE_DRIVER_OVERHEAD)
        };
        let free_for_nextn = budget.saturating_sub(fixed.saturating_add(nextn_reserve));
        let nextn_screen_reserve = if screen_plan_bytes_pre > 0 {
            screen_plan_bytes_pre.saturating_add(LM_HEAD_SCREEN_HEADROOM)
        } else {
            0
        };
        let nextn_moe = nextn_mtp::nextn_mtp_plan_moe(
            &instance,
            all_trunk_moe_on_device,
            free_for_nextn,
            nextn_screen_reserve,
        )?;
        if nextn_moe.on_device || nextn_moe.pool_cap.is_some() {
            let (upgraded_aux, upgraded_tensors) = planned_aux_bytes_full(
                &instance,
                &moe_on_device,
                &shared_on_device,
                &router_on_device,
                &pool_experts,
                loop_passes,
                nextn_moe,
            )?;
            aux_bytes = upgraded_aux;
            aux_tensors = upgraded_tensors;
            planned_weights = planned_matrices
                .checked_add(aux_bytes)
                .ok_or_else(|| shape("residency", "resident size overflows usize"))?;
            fixed = planned_weights
                .checked_add(scratch_bytes)
                .ok_or_else(|| shape("residency", "allocation size overflows usize"))?;
        }
        let refuse = |free: usize, weights: usize, kv_override: Option<usize>| {
            let (ctx, kv, headroom) = if options.fit_context.is_some() {
                (floor_context, kv_override.unwrap_or(floor_kv), FIT_HEADROOM)
            } else {
                (requested, kv_override.unwrap_or(requested_kv), 0)
            };
            DeviceError::InsufficientVram {
                needed: weights
                    .saturating_add(kv)
                    .saturating_add(scratch_bytes)
                    .saturating_add(headroom),
                free,
                weights,
                kv,
                scratch: scratch_bytes,
                context: ctx,
            }
        };
        // The plan only refuses early and cheaply, before anything is
        // uploaded: the smallest context the caller accepts must fit alongside
        // the fitting headroom when context fitting is enabled.
        let floor_min_need = if options.fit_context.is_some() {
            floor_kv.saturating_add(FIT_HEADROOM)
        } else {
            floor_kv
        };
        // An explicit budget caps exact bytes, so a footprint-only gate there
        // would reject a run the upload can still satisfy.
        let footprint_refused = if options.vram_budget.is_none() {
            let fixed_fp = planned_matrices_footprint
                .saturating_add(aux_bytes)
                .saturating_add(scratch_bytes);
            let floor_min_fp = if options.fit_context.is_some() {
                floor_kv_footprint.saturating_add(FIT_HEADROOM)
            } else {
                floor_kv_footprint
            };
            fixed_fp.saturating_add(floor_min_fp) > budget
        } else {
            false
        };
        if fixed.saturating_add(floor_min_need) > budget || footprint_refused {
            let early_weights = if footprint_refused {
                planned_matrices_footprint
                    .saturating_add(aux_bytes)
                    .saturating_add(blas_bytes)
            } else {
                planned_weights.saturating_add(if options.vram_budget.is_some() {
                    0
                } else {
                    blas_bytes
                })
            };
            return Err(refuse(reported_budget, early_weights, None));
        }
        let mut dims = dims_of(&instance)?;

        // Mandatory weights and context-independent state go up first so that
        // optional large tables (untied token embeddings, vision tower, MTP
        // Markov table) and the KV cache are sized from the VRAM really left.
        // Pre-reserve 64 MiB slabs for mid-sized weight buffers so they share
        // allocations instead of wasting 2 MiB `cudaMalloc` granules each.
        let slab_sizes = planned_weight_slab_sizes(
            &instance,
            &moe_on_device,
            &shared_on_device,
            Some(&dense_ffn_on_device),
        )?;
        cuda.begin_weight_slab_for(&slab_sizes)?;
        let mut cache: WeightCache = HashMap::new();
        let mut v_ones_cache: HashMap<usize, Rc<DeviceBuffer>> = HashMap::new();
        let output = upload_weight(&cuda, &instance.output, &mut cache)?;
        let mrope_axis_map = match &instance.mrope {
            Some(spec) if !spec.axis_map.is_empty() => {
                let buf = cuda.alloc_i32(spec.axis_map.len())?;
                let vals: Vec<i32> = spec.axis_map.iter().map(|&a| i32::from(a)).collect();
                buf.upload_i32(&cuda, &vals)?;
                Some(buf)
            }
            _ => None,
        };
        let head_input = match &instance.head_input {
            HeadInput::Norm(norm) => DeviceHeadInput::Norm(upload_values(&cuda, norm)?),
            HeadInput::Streams(mixer) => {
                DeviceHeadInput::Streams(Box::new(upload_mixer(&cuda, mixer, &mut cache)?))
            }
        };
        let embedding_norm = if !is_looped && !is_latent_loop && !is_mistral5 {
            match &instance.embedding_norm {
                Some(norm) => Some(upload_values(&cuda, norm)?),
                None => None,
            }
        } else {
            None
        };

        let per_layer = match &instance.per_layer_inputs {
            Some(pl) => Some(DevicePerLayerInputs {
                embeddings: pl.embeddings.clone(),
                projection: upload_weight(&cuda, &pl.projection, &mut cache)?,
                projection_norm: upload_values(&cuda, &pl.projection_norm)?,
                hidden_size: pl.hidden_size,
                layer_count: pl.layer_count,
                embedding_scale: pl.embedding_scale,
                projection_scale: pl.projection_scale,
                input_scale: pl.input_scale,
            }),
            None => None,
        };

        let mut layers = Vec::with_capacity(if is_latent_loop || is_mistral5 {
            0
        } else {
            instance.layers.len()
        });
        if !is_latent_loop && !is_mistral5 {
            for (index, layer) in instance.layers.iter().enumerate() {
                layers.push(upload_layer(
                    &cuda,
                    &instance,
                    index,
                    layer,
                    moe_on_device[index],
                    router_on_device[index],
                    shared_on_device[index],
                    pool_experts[index],
                    dense_ffn_on_device[index],
                    &mut cache,
                    &mut v_ones_cache,
                )?);
            }
        }

        let mut scratch = Scratch::new(&cuda, &dims)?;
        scratch.cold_stage.enabled = cold_experts_gpu;
        let step_meta = cuda.alloc_i32(3)?;
        let verify_cfg = instance
            .tap_drafter
            .as_deref()
            .map(|mtp_w| looped::LoopedVerifyConfig {
                tap_visit_ids: &mtp_w.config.target_layer_ids,
                tap_cap: mtp::MTP_TAP_CAP,
                max_verify_batch: mtp_w.config.block_size,
            });
        let looped_static = if is_looped {
            Some(looped::DeviceLooped::build_static(
                &cuda,
                &instance,
                loop_passes,
                verify_cfg,
            )?)
        } else {
            None
        };
        let latent_loop_static = if is_latent_loop {
            Some(latent_loop::LatentLoopStatic::build(
                &cuda,
                &instance,
                loop_passes,
                &dense_ffn_on_device,
                &mut cache,
            )?)
        } else {
            None
        };
        let mistral5_static = if is_mistral5 {
            Some(mistral5::Mistral5Static::build(
                &cuda,
                &instance,
                &moe_on_device,
                &shared_on_device,
                &dense_ffn_on_device,
                &mut cache,
            )?)
        } else {
            None
        };
        let nextn_static = match (instance.nextn_mtp.as_deref(), nextn_draft_tokens) {
            (Some(nextn_w), Some(draft_tokens)) => Some(nextn_mtp::NextnMtpStatic::build(
                &cuda,
                &instance,
                nextn_w,
                draft_tokens,
                nextn_moe,
                &mut cache,
                &mut v_ones_cache,
            )?),
            _ => None,
        };
        cuda.end_weight_slab();

        // Decide optional device placements (untied token embeddings, MTP
        // Markov table, vision tower) against both the plan and live post-core
        // free VRAM so they never starve the working KV cache.
        let has_host_stream_layers = pool_experts
            .iter()
            .zip(&router_on_device)
            .any(|(&c, &r)| c > 0 || r);
        let pool_prefill_reserve = if has_host_stream_layers && options.vram_budget.is_none() {
            placement::host_pool_headroom_for_budget(budget)
        } else {
            0
        };
        let optional_kv_context = if options.vram_budget.is_none() && options.fit_context.is_some()
        {
            requested
                .min(AUTO_MOE_FIT_CONTEXT_RESERVE)
                .max(floor_context)
        } else {
            floor_context
        };
        let optional_kv_footprint = planned_kv_footprint_with(
            &instance,
            options.kv_type,
            optional_kv_context,
            loop_passes,
            specache_opts,
        )?;
        let embed_plan_reserve = if options.vram_budget.is_some() {
            if options.fit_context.is_some() {
                floor_kv.saturating_add(FIT_HEADROOM)
            } else {
                floor_kv
            }
        } else if options.fit_context.is_some() {
            optional_kv_footprint
                .saturating_add(FIT_HEADROOM.max(pool_prefill_reserve))
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD)
        } else {
            optional_kv_footprint
                .saturating_add(pool_prefill_reserve)
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD)
        };
        let embed_live_reserve = if options.fit_context.is_some() {
            optional_kv_footprint
                .saturating_add(FIT_HEADROOM.max(pool_prefill_reserve))
                .saturating_add(32 << 20)
                .saturating_add(sidecar_reserve)
        } else {
            optional_kv_footprint
                .saturating_add(pool_prefill_reserve)
                .saturating_add(32 << 20)
                .saturating_add(sidecar_reserve)
        };
        let vision_screen_reserve = if options.vram_budget.is_none() {
            screen_plan_bytes_pre.saturating_add(if options.fit_context.is_none() {
                LM_HEAD_SCREEN_HEADROOM
            } else {
                0
            })
        } else {
            0
        };

        let mut matrices_exact = planned_matrices;
        let mut matrices_fp = planned_matrices_footprint;
        let base_non_matrix = aux_bytes.saturating_add(scratch_bytes);

        let (embed_extra_exact, embed_extra_fp) = if embedding_gatherable(&instance.embeddings) {
            let (exact, fp) = planned_weight_bytes_and_footprint_with_audio(
                &instance,
                true,
                false,
                false,
                false,
                &moe_on_device,
                &shared_on_device,
                Some(&dense_ffn_on_device),
            )?;
            (
                exact.saturating_sub(matrices_exact),
                fp.saturating_sub(matrices_fp),
            )
        } else {
            (usize::MAX, usize::MAX)
        };
        let device_embedding = if embed_extra_exact == 0 {
            true
        } else if embed_extra_exact == usize::MAX {
            false
        } else {
            let plan_fits = if options.vram_budget.is_some() {
                fixed
                    .saturating_add(embed_extra_exact)
                    .saturating_add(embed_plan_reserve)
                    <= budget
            } else {
                matrices_fp
                    .saturating_add(base_non_matrix)
                    .saturating_add(embed_extra_fp)
                    .saturating_add(embed_plan_reserve)
                    <= budget
            };
            if plan_fits && options.vram_budget.is_none() {
                let (free_opt, _) = cuda.mem_info()?;
                embed_extra_fp.saturating_add(embed_live_reserve) <= free_opt
            } else {
                plan_fits
            }
        };
        let resident_embedding = if device_embedding {
            if embed_extra_exact > 0 {
                matrices_exact = matrices_exact.saturating_add(embed_extra_exact);
                matrices_fp = matrices_fp.saturating_add(embed_extra_fp);
                planned_weights = planned_weights.saturating_add(embed_extra_exact);
                fixed = fixed.saturating_add(embed_extra_exact);
            }
            Some(upload_weight(&cuda, &instance.embeddings, &mut cache)?)
        } else {
            None
        };

        let (markov_extra_exact, markov_extra_fp) = match instance.tap_drafter.as_deref() {
            Some(mtp_w) if embedding_gatherable(&mtp_w.markov.markov_w1) => {
                let (exact, fp) = planned_weight_bytes_and_footprint_with_audio(
                    &instance,
                    device_embedding,
                    true,
                    false,
                    false,
                    &moe_on_device,
                    &shared_on_device,
                    Some(&dense_ffn_on_device),
                )?;
                (
                    exact.saturating_sub(matrices_exact),
                    fp.saturating_sub(matrices_fp),
                )
            }
            _ => (usize::MAX, usize::MAX),
        };
        let device_markov_w1 = if markov_extra_exact == 0 {
            true
        } else if markov_extra_exact == usize::MAX {
            false
        } else {
            let plan_fits = if options.vram_budget.is_some() {
                fixed
                    .saturating_add(markov_extra_exact)
                    .saturating_add(embed_plan_reserve)
                    <= budget
            } else {
                matrices_fp
                    .saturating_add(base_non_matrix)
                    .saturating_add(markov_extra_fp)
                    .saturating_add(embed_plan_reserve)
                    <= budget
            };
            if plan_fits && options.vram_budget.is_none() {
                let (free_opt, _) = cuda.mem_info()?;
                markov_extra_fp.saturating_add(embed_live_reserve) <= free_opt
            } else {
                plan_fits
            }
        };
        let mtp_static = match (instance.tap_drafter.as_deref(), mtp_draft_tokens) {
            (Some(mtp_w), Some(draft_tokens)) => {
                if device_markov_w1 && markov_extra_exact > 0 {
                    matrices_exact = matrices_exact.saturating_add(markov_extra_exact);
                    matrices_fp = matrices_fp.saturating_add(markov_extra_fp);
                    planned_weights = planned_weights.saturating_add(markov_extra_exact);
                    fixed = fixed.saturating_add(markov_extra_exact);
                }
                Some(mtp::MtpStatic::build(
                    &cuda,
                    mtp_w,
                    draft_tokens,
                    device_markov_w1,
                    &mut cache,
                )?)
            }
            _ => None,
        };

        let all_dense_ffn_on_device = dense_ffn_on_device.iter().all(|&on| on);
        // `audio::account` already adds both the tower's matrices and its aux
        // vector bytes to `exact`/`fp`, while `planned_aux_bytes_full` excludes
        // audio (just like vision).
        let (audio_extra_exact, audio_extra_fp) = match &instance.audio {
            Some(_) if all_dense_ffn_on_device => {
                let (exact, fp) = planned_weight_bytes_and_footprint_with_audio(
                    &instance,
                    device_embedding,
                    device_markov_w1,
                    false,
                    true,
                    &moe_on_device,
                    &shared_on_device,
                    Some(&dense_ffn_on_device),
                )?;
                (
                    exact.saturating_sub(matrices_exact),
                    fp.saturating_sub(matrices_fp),
                )
            }
            _ => (usize::MAX, usize::MAX),
        };
        let device_audio = if audio_extra_exact == usize::MAX {
            false
        } else {
            let plan_fits = if options.vram_budget.is_some() {
                fixed
                    .saturating_add(audio_extra_exact)
                    .saturating_add(embed_plan_reserve)
                    .saturating_add(vision_screen_reserve)
                    <= budget
            } else {
                matrices_fp
                    .saturating_add(base_non_matrix)
                    .saturating_add(audio_extra_fp)
                    .saturating_add(embed_plan_reserve)
                    .saturating_add(vision_screen_reserve)
                    <= budget
            };
            if plan_fits && options.vram_budget.is_none() {
                let (free_opt, _) = cuda.mem_info()?;
                audio_extra_fp
                    .saturating_add(embed_live_reserve)
                    .saturating_add(vision_screen_reserve)
                    <= free_opt
            } else {
                plan_fits
            }
        };
        let audio = if device_audio {
            matrices_exact = matrices_exact.saturating_add(audio_extra_exact);
            matrices_fp = matrices_fp.saturating_add(audio_extra_fp);
            planned_weights = planned_weights.saturating_add(audio_extra_exact);
            fixed = fixed.saturating_add(audio_extra_exact);
            instance
                .audio
                .as_ref()
                .map(|tower| audio::DeviceAudio::upload(&cuda, tower, &mut cache).map(Box::new))
                .transpose()?
        } else {
            instance
                .audio
                .take()
                .map(|tower| Box::new(audio::DeviceAudio::host(tower)))
        };

        let (vision_extra_exact, vision_extra_fp) = match &instance.vision {
            Some(tower) if validate_vision(tower).is_ok() => {
                let (exact, fp) = planned_weight_bytes_and_footprint_with_audio(
                    &instance,
                    device_embedding,
                    device_markov_w1,
                    true,
                    device_audio,
                    &moe_on_device,
                    &shared_on_device,
                    Some(&dense_ffn_on_device),
                )?;
                (
                    exact.saturating_sub(matrices_exact),
                    fp.saturating_sub(matrices_fp),
                )
            }
            _ => (usize::MAX, usize::MAX),
        };
        let device_vision = if vision_extra_exact == usize::MAX {
            false
        } else {
            let plan_fits = if options.vram_budget.is_some() {
                fixed
                    .saturating_add(vision_extra_exact)
                    .saturating_add(embed_plan_reserve)
                    .saturating_add(vision_screen_reserve)
                    <= budget
            } else {
                matrices_fp
                    .saturating_add(base_non_matrix)
                    .saturating_add(vision_extra_fp)
                    .saturating_add(embed_plan_reserve)
                    .saturating_add(vision_screen_reserve)
                    <= budget
            };
            if plan_fits && options.vram_budget.is_none() {
                let (free_opt, _) = cuda.mem_info()?;
                vision_extra_fp
                    .saturating_add(embed_live_reserve)
                    .saturating_add(vision_screen_reserve)
                    <= free_opt
            } else {
                plan_fits
            }
        };
        let vision = if device_vision {
            planned_weights = planned_weights.saturating_add(vision_extra_exact);
            fixed = fixed.saturating_add(vision_extra_exact);
            instance
                .vision
                .as_ref()
                .map(|tower| {
                    vision::DeviceVisionTower::upload(&cuda, tower, &mut cache)
                        .map(|t| vision::DeviceVision::Gpu(Box::new(t)))
                })
                .transpose()?
        } else {
            instance
                .vision
                .take()
                .map(|tower| vision::DeviceVision::Host(Box::new(tower)))
        };

        let actual_aux_bytes = actual_aux_bytes(
            &head_input,
            per_layer.as_ref(),
            mrope_axis_map.as_ref(),
            embedding_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
                + looped_static
                    .as_ref()
                    .map_or(0, looped::LoopedStatic::aux_byte_len)
                + latent_loop_static
                    .as_ref()
                    .map_or(0, latent_loop::LatentLoopStatic::aux_byte_len)
                + mistral5_static
                    .as_ref()
                    .map_or(0, mistral5::Mistral5Static::aux_byte_len)
                + mtp_static.as_ref().map_or(0, mtp::MtpStatic::aux_byte_len)
                + nextn_static
                    .as_ref()
                    .map_or(0, nextn_mtp::NextnMtpStatic::aux_byte_len),
            &layers,
            &v_ones_cache,
        );
        debug_assert_eq!(aux_bytes, actual_aux_bytes);
        let weight_tensors = cache.len()
            + aux_tensors
            + audio.as_ref().map_or(0, |a| a.aux_count())
            + vision.as_ref().map_or(0, vision::DeviceVision::aux_count);
        let weight_bytes = cache
            .values()
            .map(|buffers| {
                buffers.primary.byte_len()
                    + buffers.scales.as_ref().map_or(0, |b| b.byte_len())
                    + buffers.sub_scales.as_ref().map_or(0, |b| b.byte_len())
            })
            .sum::<usize>()
            + actual_aux_bytes
            + audio.as_ref().map_or(0, |a| a.aux_bytes())
            + vision.as_ref().map_or(0, vision::DeviceVision::aux_bytes);
        let actual_scratch_bytes = scratch.byte_len()
            + step_meta.byte_len()
            + looped_static
                .as_ref()
                .map_or(0, looped::LoopedStatic::scratch_byte_len)
            + latent_loop_static
                .as_ref()
                .map_or(0, latent_loop::LatentLoopStatic::scratch_byte_len)
            + mistral5_static
                .as_ref()
                .map_or(0, mistral5::Mistral5Static::scratch_byte_len)
            + mtp_static
                .as_ref()
                .map_or(0, mtp::MtpStatic::scratch_byte_len)
            + nextn_static
                .as_ref()
                .map_or(0, nextn_mtp::NextnMtpStatic::scratch_byte_len);
        debug_assert_eq!(scratch_bytes, actual_scratch_bytes);

        // The measured difference carries what the plan cannot see: the
        // cuBLAS handle and allocator granularity.
        let (free_now, _) = cuda.mem_info()?;
        let actual_resident_bytes = free_before.saturating_sub(free_now);
        let free_now_eff = free_now.saturating_sub(sidecar_reserve);
        // The budget caps the plan. The device is held to what it reports now.
        let planned_room = budget.saturating_sub(fixed);
        let planned_cost = |context: usize| {
            planned_kv_bytes_with(
                &instance,
                options.kv_type,
                context,
                loop_passes,
                specache_opts,
            )
            .ok()
        };
        let measured_cost = |context: usize| {
            planned_kv_footprint_with(
                &instance,
                options.kv_type,
                context,
                loop_passes,
                specache_opts,
            )
            .ok()
        };
        let mut requested_context = None;
        let output_vocab_len = if instance.config.unpadded_vocab_size > 0
            && instance.config.unpadded_vocab_size <= dims.vocab
        {
            instance.config.unpadded_vocab_size
        } else {
            dims.vocab
        };
        let screen_plan_bytes = if head_screen_enabled {
            planned_lm_head_screen_bytes(
                &output,
                output_vocab_len,
                options.int8_decode,
                instance.config.lm_head_multiplier,
            )
        } else {
            0
        };
        let context = if let Some(floor) = options.fit_context {
            // An explicit `vram_budget` gives all KV room to the fitted context
            // first; `build_lm_head_screen_if_fits` still builds the screen
            // whenever spare budget remains after KV allocation.
            let screen_reserve = if options.vram_budget.is_none() && screen_plan_bytes > 0 {
                let min_screen_ctx = floor.max(4096).min(requested);
                let by_budget = largest_context_within(
                    requested,
                    planned_room
                        .saturating_sub(FIT_HEADROOM)
                        .saturating_sub(screen_plan_bytes),
                    planned_cost,
                );
                let by_device = largest_context_within(
                    requested,
                    free_now_eff
                        .saturating_sub(FIT_HEADROOM)
                        .saturating_sub(screen_plan_bytes),
                    measured_cost,
                );
                let fits = by_budget
                    .zip(by_device)
                    .map(|(budgeted, measured)| budgeted.min(measured))
                    .is_some_and(|ctx| ctx >= min_screen_ctx);
                if fits { screen_plan_bytes } else { 0 }
            } else {
                0
            };
            // The budget caps the plan; the device is held to the allocator's
            // footprint of what it reports free now.
            let by_budget = largest_context_within(
                requested,
                planned_room
                    .saturating_sub(FIT_HEADROOM)
                    .saturating_sub(screen_reserve),
                planned_cost,
            );
            let by_device = largest_context_within(
                requested,
                free_now_eff
                    .saturating_sub(FIT_HEADROOM)
                    .saturating_sub(screen_reserve),
                measured_cost,
            );
            let fitted = by_budget
                .zip(by_device)
                .map(|(budgeted, measured)| budgeted.min(measured))
                .filter(|&context| context >= floor.min(requested));
            let Some(context) = fitted else {
                let reported_free =
                    reported_budget.min(actual_resident_bytes.saturating_add(free_now_eff));
                let reported_weights =
                    planned_weights.max(actual_resident_bytes.saturating_sub(scratch_bytes));
                let floor_kv_reported = if floor_kv.saturating_add(FIT_HEADROOM) > planned_room
                    || floor_kv.saturating_add(FIT_HEADROOM) > free_now_eff
                {
                    floor_kv
                } else {
                    floor_kv_footprint
                };
                return Err(refuse(
                    reported_free,
                    reported_weights,
                    Some(floor_kv_reported),
                ));
            };
            if context < requested {
                requested_context = Some(requested);
            }
            context
        } else {
            if requested_kv > planned_room || requested_footprint > free_now_eff {
                let reported_free =
                    reported_budget.min(actual_resident_bytes.saturating_add(free_now_eff));
                let reported_weights =
                    planned_weights.max(actual_resident_bytes.saturating_sub(scratch_bytes));
                let kv_reported = if requested_kv > planned_room || requested_kv > free_now_eff {
                    requested_kv
                } else {
                    requested_footprint
                };
                return Err(refuse(reported_free, reported_weights, Some(kv_reported)));
            }
            requested
        };
        instance.max_context = context;
        dims.max_context = context;
        let kv_bytes = planned_kv_bytes_with(
            &instance,
            options.kv_type,
            context,
            loop_passes,
            specache_opts,
        )?;
        let total_needed = fixed
            .checked_add(kv_bytes)
            .ok_or_else(|| shape("residency", "allocation size overflows usize"))?;

        let mut specache_layer_id = 0usize;
        let (kv, looped_state, latent_loop_state, mistral5_state) =
            match (looped_static, latent_loop_static, mistral5_static) {
                (Some(state), _, _) => {
                    let state =
                        state.with_kv(&cuda, &instance, context, options.kv_type, extra_ring)?;
                    (
                        (0..instance.layers.len()).map(|_| None).collect(),
                        Some(Box::new(state)),
                        None,
                        None,
                    )
                }
                (_, Some(state), _) => {
                    let state = state.with_kv(&cuda, context, options.kv_type)?;
                    (Vec::new(), None, Some(Box::new(state)), None)
                }
                (_, _, Some(state)) => {
                    let state = state.with_kv(&cuda, context, options.kv_type)?;
                    (Vec::new(), None, None, Some(Box::new(state)))
                }
                (None, None, None) => {
                    let mut kv = Vec::with_capacity(instance.layers.len());
                    for (index, layer) in instance.layers.iter().enumerate() {
                        if let Some(sc_opts) = specache_opts
                            && layer_uses_specache(layer, specache_opts)
                        {
                            let qsa_sel = layer
                                .qsa_indexer
                                .as_ref()
                                .map(|qsa| qsa_max_selected(qsa.budget, qsa.compress_ratio));
                            let sc = SpecacheLayer::new(
                                &cuda,
                                options.kv_type,
                                layer.head_kv,
                                layer.head_dim,
                                context,
                                sc_opts,
                                qsa_sel,
                                specache_layer_id,
                                index,
                            )?;
                            let (qsa_tail, qsa_blocks) =
                                allocate_qsa_buffers(&cuda, layer, context)?;
                            specache_layer_id += 1;
                            kv.push(Some(DeviceKv {
                                storage: DeviceKvStorage::Specache(Box::new(sc)),
                                kv_stride: layer.kv_stride(),
                                cache_len: context,
                                ring: false,
                                qsa_tail,
                                qsa_blocks,
                            }));
                        } else {
                            kv.push(allocate_kv(
                                &cuda,
                                layer,
                                context,
                                options.kv_type,
                                false,
                                0,
                            )?);
                        }
                    }
                    (kv, None, None, None)
                }
            };
        let specache_shared = if let Some(sc_opts) = specache_opts
            && specache_layer_id > 0
        {
            let sc_dims = SpecacheModelDims::from_instance(&instance, specache_opts)
                .with_consumers(&instance, specache_opts);
            Some(Box::new(SpecacheShared::new(
                &cuda,
                &sc_dims,
                options.kv_type,
                context,
                sc_opts,
            )?))
        } else {
            None
        };
        let mtp_state = match mtp_static {
            Some(state) => Some(Box::new(state.with_kv(
                &cuda,
                context,
                graph_replay_requested && !profiling_active,
            )?)),
            None => None,
        };
        let nextn_state = match (nextn_static, instance.nextn_mtp.as_deref()) {
            (Some(state), Some(nextn_w)) => Some(Box::new(state.with_kv(
                &cuda,
                &nextn_w.layer,
                context,
                options.kv_type,
            )?)),
            _ => None,
        };
        let actual_kv_bytes: usize = match (&looped_state, &latent_loop_state, &mistral5_state) {
            (Some(state), _, _) => state.kv_byte_len(),
            (_, Some(state), _) => state.kv_byte_len(),
            (_, _, Some(state)) => state.kv_byte_len(),
            (None, None, None) => kv.iter().flatten().map(DeviceKv::byte_len).sum(),
        } + specache_shared
            .as_deref()
            .map_or(0, SpecacheShared::byte_len)
            + mtp_state
                .as_deref()
                .map_or(0, mtp::DeviceTapDrafter::kv_byte_len)
            + nextn_state
                .as_deref()
                .map_or(0, nextn_mtp::DeviceNextnMtp::kv_byte_len);
        debug_assert_eq!(kv_bytes, actual_kv_bytes);
        debug_assert_eq!(total_needed, weight_bytes + kv_bytes + scratch_bytes);
        let mut specache_proxy_bytes = 0usize;
        let mut specache_exact_cache_bytes = 0usize;
        let mut specache_host_kv_bytes = 0usize;
        if specache_opts.is_some() {
            for cache in kv.iter().flatten() {
                if let DeviceKvStorage::Specache(sc) = &cache.storage {
                    specache_proxy_bytes += sc.proxy_vram_bytes();
                    specache_exact_cache_bytes += sc.exact_cache_vram_bytes();
                    specache_host_kv_bytes += sc.max_host_kv_bytes();
                }
            }
        }
        let (free_before_engram, _) = cuda.mem_info()?;
        attach_engram_vram_caches(
            &cuda,
            &mut layers,
            free_before_engram.saturating_sub(sidecar_reserve),
        );
        let config = &instance.config;
        let lm_head_screen = if screen_plan_bytes > 0 {
            build_lm_head_screen_if_fits(
                &cuda,
                &output,
                output_vocab_len,
                options.int8_decode,
                config.lm_head_multiplier,
                options.vram_budget.map(|b| {
                    b.saturating_sub(sidecar_reserve)
                        .saturating_sub(total_needed)
                }),
                sidecar_reserve,
            )?
        } else {
            None
        };
        let (free_after, _) = cuda.mem_info()?;
        let embedding = instance.embeddings.clone();
        let host_ple_row = per_layer
            .as_ref()
            .map_or_else(Vec::new, |pl| vec![0.0; pl.total_size()]);
        let mut device_expert_layers = 0usize;
        let mut host_expert_layers = 0usize;
        let mut host_expert_pool_layers = 0usize;
        let mut host_expert_pool_max_cap = 0usize;
        let mut pinned_host_expert_layers = 0usize;
        let mut pinned_host_expert_bytes = 0usize;
        let mut device_dense_ffn_layers = 0usize;
        let mut host_dense_ffn_layers = 0usize;
        let mut host_weight_bytes = 0usize;
        if let Some(ll) = latent_loop_state.as_deref() {
            let (dev, host, bytes) = ll.mlp_residency_stats();
            device_dense_ffn_layers = dev;
            host_dense_ffn_layers = host;
            host_weight_bytes = bytes;
        } else if let Some(m5) = mistral5_state.as_deref() {
            let (dev_dense, host_dense, dev_moe, host_moe, host_bytes) = m5.ffn_residency_stats();
            device_dense_ffn_layers = dev_dense;
            host_dense_ffn_layers = host_dense;
            device_expert_layers = dev_moe;
            host_expert_layers = host_moe;
            host_weight_bytes = host_bytes;
        } else {
            for (index, layer) in instance.layers.iter().enumerate() {
                if layer.moe.is_some() {
                    match &layers[index].ffn {
                        DeviceFfn::DeviceRouted(_) => device_expert_layers += 1,
                        DeviceFfn::HostRouted(host) => {
                            host_expert_layers += 1;
                            host_weight_bytes += host.block.weight_bytes();
                            let pinned = host.pinned_byte_len();
                            if pinned > 0 {
                                pinned_host_expert_layers += 1;
                                pinned_host_expert_bytes += pinned;
                            }
                            if let Some(pool) = host.pool.as_ref() {
                                host_expert_pool_layers += 1;
                                host_expert_pool_max_cap =
                                    host_expert_pool_max_cap.max(pool.table.cap());
                            }
                        }
                        DeviceFfn::Dense(_) | DeviceFfn::HostDense(_) => {}
                    }
                } else {
                    match &layers[index].ffn {
                        DeviceFfn::Dense(_) => device_dense_ffn_layers += 1,
                        DeviceFfn::HostDense(host) => {
                            host_dense_ffn_layers += 1;
                            host_weight_bytes += host.weight_bytes();
                        }
                        DeviceFfn::DeviceRouted(_) | DeviceFfn::HostRouted(_) => {}
                    }
                }
            }
        }
        let vision_on_device = vision.as_ref().map(vision::DeviceVision::is_gpu);
        Ok(Self {
            // A profile run replays no graphs: a captured FFN is one launch, so
            // its inner phases would be invisible in the table.
            graphs: GraphCache::new(graph_replay_requested && !profiling_active),
            blas,
            cuda,
            audio,
            vision,
            mrope_axis_map,
            layers,
            kv,
            specache: specache_shared,
            specache_enabled: specache_opts.is_some(),
            scratch,
            batch_decode: None,
            verify_block: None,
            verify_device_state: None,
            hybrid_rollback: None,
            verify_rollback_policy: options.draft_verify_rollback,
            last_verify_rollback_mode: VerifyRollbackMode::None,
            ring_saved: Vec::new(),
            step_meta,
            embedding,
            resident_embedding,
            embedding_norm,
            per_layer,
            looped: looped_state,
            latent_loop: latent_loop_state,
            mistral5: mistral5_state,
            mtp: mtp_state,
            nextn_mtp: nextn_state,
            sidecar: None,
            sidecar_capture: None,
            sidecar_draft_tokens: None,
            last_sidecar_drafted: None,
            preserve_sidecar_verify: false,
            last_sidecar_commit: None,
            output,
            lm_head_screen,
            head_input,
            host_token_row: vec![0.0; dims.hidden],
            host_ple_row,
            unpadded_vocab_size: config.unpadded_vocab_size,
            dims,
            rms_epsilon: instance.rms_epsilon,
            post_norm_eps: if config.post_norm_eps > 0.0 {
                config.post_norm_eps as f32
            } else {
                instance.rms_epsilon
            },
            embedding_multiplier: config.embedding_multiplier,
            mu_p_scale: instance.mu_p_scale,
            residual_scale: if config.residual_scale == 0.0 {
                1.0
            } else {
                config.residual_scale
            },
            lm_head_multiplier: config.lm_head_multiplier,
            final_logit_softcap: config.final_logit_softcap,
            attn_logit_softcap: config.attn_logit_softcap,
            mamba_cfg: MambaRuntimeConfig::from_config(config),
            int8_decode: options.int8_decode,
            kv_type: options.kv_type,
            pos: 0,
            rope_delta: 0,
            multimodal_prefill_end: 0,
            checkpoints: Vec::new(),
            prefill_stats: PrefillStats::default(),
            untiled_prefill_attention: false,
            mma_terms: options.mma_terms,
            prefill_batch_rows_cap: 0,
            inject_batch_alloc_failure: false,
            arch: config.arch.clone(),
            reset_error: None,
            residency: ResidencyReport {
                weight_tensors,
                weight_bytes,
                context: dims.max_context,
                requested_context,
                kv_bytes,
                scratch_bytes,
                host_weight_bytes,
                device_expert_layers,
                host_expert_layers,
                host_expert_pool_layers,
                host_expert_pool_max_cap,
                pinned_host_expert_layers,
                pinned_host_expert_bytes,
                device_dense_ffn_layers,
                host_dense_ffn_layers,
                total_needed,
                actual_resident_bytes,
                free_before,
                free_after,
                total_vram,
                specache_proxy_bytes,
                specache_exact_cache_bytes,
                specache_host_kv_bytes,
                vision_on_device,
            },
        })
    }
}

/// Minimum vocabulary size for building an automatic 2-bit LM head screen.
const MIN_SCREEN_VOCAB: usize = 4096;

/// Extra free-VRAM cushion kept beyond `PREFILL_WORKSPACE_HEADROOM` when
/// deciding whether a 2-bit LM head proxy fits beside the KV cache.
pub(super) const LM_HEAD_SCREEN_HEADROOM: usize = PREFILL_WORKSPACE_HEADROOM + (64 << 20);

fn lm_head_screen_supported_layout(layout: ResidentLayout) -> bool {
    matches!(
        layout,
        ResidentLayout::CachedInt8 { .. }
            | ResidentLayout::RawK4 { .. }
            | ResidentLayout::RawK6 { .. }
            | ResidentLayout::RawTable {
                format: TableFormat::Nq4 { .. },
                ..
            }
            | ResidentLayout::RawAq4 { .. }
            | ResidentLayout::DenseBf16
    )
}

fn lm_head_screen_plan_bytes_inner(
    layout: ResidentLayout,
    resident_bytes: usize,
    output_rows: usize,
    output_cols: usize,
    output_vocab_len: usize,
    mode: Int8Decode,
    lm_head_multiplier: f32,
) -> usize {
    let rows = output_vocab_len.min(output_rows);
    let cols = output_cols;
    let scale = branch_scale(lm_head_multiplier);
    if rows < MIN_SCREEN_VOCAB
        || !lm_head_screen_supported_cols(cols)
        || !scale.is_finite()
        || scale <= 0.0
    {
        return 0;
    }
    if mode != Int8Decode::Fast && !matches!(layout, ResidentLayout::DenseBf16) {
        return 0;
    }
    if !lm_head_screen_supported_layout(layout) {
        return 0;
    }
    let weight_bytes = lm_head_screen_weight_bytes(rows, cols);
    if weight_bytes * 4 >= resident_bytes * 3 {
        return 0;
    }
    lm_head_screen_total_bytes(rows, cols)
}

fn planned_lm_head_screen_bytes_for_weight(
    weight: &Weight,
    output_vocab_len: usize,
    mode: Int8Decode,
    lm_head_multiplier: f32,
) -> Result<usize, DeviceError> {
    let (layout, resident_bytes) = match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => match mat.dtype {
            ModelDType::BF16 => (
                ResidentLayout::DenseBf16,
                mat.rows.saturating_mul(mat.stride).saturating_mul(2),
            ),
            ModelDType::F32 => (
                ResidentLayout::DenseF32,
                mat.rows.saturating_mul(mat.stride).saturating_mul(4),
            ),
            _ => return Ok(0),
        },
        Weight::Quant { cache, .. } => (
            ResidentLayout::CachedInt8 {
                blocks_per_row: cache.blocks_per_row,
            },
            cache
                .q
                .len()
                .saturating_add(cache.scales.len().saturating_mul(4)),
        ),
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
            raw_quant_residency(weight, mat)?
        }
    };
    Ok(lm_head_screen_plan_bytes_inner(
        layout,
        resident_bytes,
        weight.rows(),
        weight.cols(),
        output_vocab_len,
        mode,
        lm_head_multiplier,
    ))
}

/// Returns the VRAM bytes needed for an automatic 2-bit LM head screen, or `0`
/// when the output head is ineligible by size, layout, or savings ratio.
fn planned_lm_head_screen_bytes(
    output: &Resident,
    output_vocab_len: usize,
    mode: Int8Decode,
    lm_head_multiplier: f32,
) -> usize {
    lm_head_screen_plan_bytes_inner(
        output.layout,
        output.resident_bytes(),
        output.rows,
        output.cols,
        output_vocab_len,
        mode,
        lm_head_multiplier,
    )
}

fn build_lm_head_screen_if_fits(
    cuda: &Cuda,
    output: &Resident,
    output_vocab_len: usize,
    mode: Int8Decode,
    lm_head_multiplier: f32,
    budget_remaining: Option<usize>,
    sidecar_reserve: usize,
) -> Result<Option<LmHeadScreen>, DeviceError> {
    let total_bytes =
        planned_lm_head_screen_bytes(output, output_vocab_len, mode, lm_head_multiplier);
    if total_bytes == 0 {
        return Ok(None);
    }
    let rows = output_vocab_len.min(output.rows);
    let cols = output.cols;
    if let Some(remaining) = budget_remaining
        && total_bytes > remaining
    {
        return Ok(None);
    }
    let (free_vram, _) = cuda.mem_info()?;
    if free_vram
        < total_bytes
            .saturating_add(LM_HEAD_SCREEN_HEADROOM)
            .saturating_add(sidecar_reserve)
    {
        return Ok(None);
    }
    let screen = match output.layout {
        ResidentLayout::CachedInt8 { blocks_per_row } => {
            let (q, scales, _) = output
                .cached_int8()
                .ok_or_else(|| shape(&output.name, "missing cached int8 scales"))?;
            LmHeadScreen::pack_q8(cuda, q, scales, rows, blocks_per_row, cols)?
        }
        ResidentLayout::RawK4 { blocks_per_row } => {
            let (q, super_scales, sub_scales, _) = output
                .raw_k4()
                .ok_or_else(|| shape(&output.name, "missing raw k4 scales"))?;
            LmHeadScreen::pack_k4(
                cuda,
                q,
                super_scales,
                sub_scales,
                rows,
                blocks_per_row,
                cols,
            )?
        }
        ResidentLayout::RawK6 { blocks_per_row } => {
            let (q, super_scales, sub_scales, _) = output
                .raw_k6()
                .ok_or_else(|| shape(&output.name, "missing raw k6 scales"))?;
            LmHeadScreen::pack_k6(
                cuda,
                q,
                super_scales,
                sub_scales,
                rows,
                blocks_per_row,
                cols,
            )?
        }
        ResidentLayout::RawTable {
            blocks_per_row,
            format: TableFormat::Nq4 { group },
        } => {
            let (q, scales, _, _) = output
                .raw_table()
                .ok_or_else(|| shape(&output.name, "missing raw table scales"))?;
            let groups_per_row = cols.div_ceil(group);
            LmHeadScreen::pack_nq4(
                cuda,
                q,
                scales,
                rows,
                blocks_per_row,
                groups_per_row,
                group,
                cols,
            )?
        }
        ResidentLayout::RawAq4 {
            blocks_per_row,
            group,
            form,
        } => {
            let (codes, scales, bias, _, _, _) = output
                .raw_aq4()
                .ok_or_else(|| shape(&output.name, "missing raw aq4 scales/bias"))?;
            let groups_per_row = cols.div_ceil(group);
            LmHeadScreen::pack_aq4(
                cuda,
                codes,
                scales,
                bias,
                rows,
                blocks_per_row,
                groups_per_row,
                group,
                form,
                cols,
            )?
        }
        ResidentLayout::DenseBf16 => {
            LmHeadScreen::pack_bf16(cuda, &output.buffers.primary, rows, output.stride, cols)?
        }
        _ => return Ok(None),
    };
    Ok(Some(screen))
}

pub(super) fn upload_conv_kernel(
    cuda: &Cuda,
    kernel: &ConvKernel,
) -> Result<DeviceBuffer, DeviceError> {
    let want = kernel
        .rows
        .checked_mul(kernel.cols)
        .ok_or_else(|| shape(&kernel.name, "conv kernel size overflows usize"))?;
    if kernel.data.len() != want {
        return Err(shape(
            &kernel.name,
            format!("conv kernel has {} values, want {want}", kernel.data.len()),
        ));
    }
    Ok(cuda.alloc_from(&kernel.data)?)
}

fn allocate_qsa_buffers(
    cuda: &Cuda,
    layer: &Layer,
    cache_len: usize,
) -> Result<(Option<DeviceBuffer>, Option<DeviceBuffer>), DeviceError> {
    match &layer.qsa_indexer {
        Some(qsa) => Ok((
            Some(cuda.alloc_f32(qsa.compress_ratio * qsa.head_dim)?),
            Some(cuda.alloc_f32((cache_len / qsa.compress_ratio).max(1) * qsa.head_dim)?),
        )),
        None => Ok((None, None)),
    }
}

pub(super) fn allocate_kv(
    cuda: &Cuda,
    layer: &Layer,
    max_context: usize,
    kv_type: DeviceKvType,
    is_block: bool,
    extra_ring: usize,
) -> Result<Option<DeviceKv>, DeviceError> {
    let stride = layer.kv_stride();
    // A sharing consumer reads its source's cache and allocates nothing.
    if stride == 0 || layer.is_recurrent || layer.shared_kv_source.is_some() {
        return Ok(None);
    }
    let cache_len = layer_kv_cache_len(layer, max_context, is_block, extra_ring);
    let storage = allocate_kv_storage(cuda, kv_type, cache_len, stride)?;
    let (qsa_tail, qsa_blocks) = allocate_qsa_buffers(cuda, layer, cache_len)?;
    Ok(Some(DeviceKv {
        storage,
        kv_stride: stride,
        cache_len,
        // The loader shortens a sliding-window layer's cache to its window, so
        // a cache shorter than the run's context limit is a ring by
        // construction. A full-context cache never wraps.
        ring: cache_len < max_context,
        qsa_tail,
        qsa_blocks,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn upload_layer(
    cuda: &Cuda,
    instance: &Instance,
    index: usize,
    layer: &Layer,
    moe_on_device: bool,
    router_on_device: bool,
    shared_on_device: bool,
    pool_experts: usize,
    dense_ffn_on_device: bool,
    cache: &mut WeightCache,
    v_ones_cache: &mut HashMap<usize, Rc<DeviceBuffer>>,
) -> Result<DeviceLayer, DeviceError> {
    let kv_source = kv_owner(instance, index);
    let owns_kv = kv_source == index;
    let kv_heads = layer_kv_heads(instance, index);
    let layer_heads = layer_head_count(instance, layer);
    let (inv_freq, rope_scale) = layer.rope(instance);
    upload_layer_inner(
        cuda,
        index,
        layer,
        instance.config.embedding_length,
        owns_kv,
        kv_source,
        kv_heads,
        layer_heads,
        inv_freq,
        rope_scale,
        instance.rope_local_only,
        moe_on_device,
        router_on_device,
        shared_on_device,
        pool_experts,
        dense_ffn_on_device,
        cache,
        v_ones_cache,
    )
}

/// Minimum VRAM saved by exact QSA host-tiered KV before auto-enabling it
/// under partial MoE offload, keeping short contexts and tiny test models on
/// dense VRAM KV.
const AUTO_QSA_SPECACHE_MIN_SAVINGS: usize = 128 << 20;

/// Auto-enables exact (zero-proxy) QSA SpeCache when a partially offloaded MoE
/// model requests a long context whose dense KV cache would eat significantly
/// into GPU MoE expert pools.
///
/// On QSA layers every attention step already selects a bounded block window,
/// so SpeCache stores full history in paged host RAM and keeps only the active
/// QSA window in VRAM with zero quality approximation.
pub(super) fn resolve_auto_qsa_specache(
    instance: &Instance,
    options: &DeviceOptions,
    placement: MoePlacement,
    loop_passes: usize,
    is_looped: bool,
    is_latent_loop: bool,
    budget: usize,
) -> Result<Option<DeviceSpecacheOptions>, DeviceError> {
    let auto_enabled =
        graphs_env_enabled(std::env::var("MANTLE_AUTO_QSA_SPECACHE").ok().as_deref());
    resolve_auto_qsa_specache_with(
        instance,
        options,
        placement,
        loop_passes,
        is_looped,
        is_latent_loop,
        budget,
        auto_enabled,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_auto_qsa_specache_with(
    instance: &Instance,
    options: &DeviceOptions,
    placement: MoePlacement,
    loop_passes: usize,
    is_looped: bool,
    is_latent_loop: bool,
    budget: usize,
    auto_enabled: bool,
) -> Result<Option<DeviceSpecacheOptions>, DeviceError> {
    if options.specache.is_some() {
        return Ok(options.specache);
    }
    if !auto_enabled
        || options.kv_type == DeviceKvType::Fp4
        // Skip auto-QSA SpeCache for DSpine2 (which reads dense target KV
        // caches directly) and conservatively when a caller reserves sidecar
        // VRAM without identifying the sidecar architecture.
        || options.sidecar_arch == Some(SidecarArch::DSpine2)
        || (options.sidecar_arch.is_none() && options.sidecar_vram_reserve > 0)
        || is_looped
        || is_latent_loop
        || placement != MoePlacement::Auto
    {
        return Ok(None);
    }
    let has_moe = instance.layers.iter().any(|l| l.moe.is_some());
    if !has_moe {
        return Ok(None);
    }
    let mut full_kv_layers = 0usize;
    let mut max_qsa_sel = 0usize;
    for layer in &instance.layers {
        if layer.is_recurrent
            || layer.shared_kv_source.is_some()
            || layer.kv_stride() == 0
            || layer.attn_window > 0
        {
            continue;
        }
        full_kv_layers += 1;
        let Some(qsa) = &layer.qsa_indexer else {
            return Ok(None);
        };
        max_qsa_sel = max_qsa_sel.max(qsa_max_selected(qsa.budget, qsa.compress_ratio));
    }
    if full_kv_layers == 0 || instance.max_context <= max_qsa_sel.saturating_mul(2) {
        return Ok(None);
    }
    let mut candidate = DeviceSpecacheOptions::default();
    let dense_kv = planned_kv_footprint_with(
        instance,
        options.kv_type,
        instance.max_context,
        loop_passes,
        None,
    )?;
    let tiered_kv = planned_kv_footprint_with(
        instance,
        options.kv_type,
        instance.max_context,
        loop_passes,
        Some(&candidate),
    )?;
    if dense_kv.saturating_sub(tiered_kv) < AUTO_QSA_SPECACHE_MIN_SAVINGS {
        return Ok(None);
    }
    // Keep dense KV in VRAM when every MoE layer (including table-expert aux
    // buffers) already fits alongside it.
    let all_moe: Vec<bool> = instance.layers.iter().map(|l| l.moe.is_some()).collect();
    let no_shared = vec![false; instance.layers.len()];
    let full_weights = if options.vram_budget.is_some() {
        planned_weight_bytes_with(instance, false, &all_moe, &no_shared)?
    } else {
        planned_weight_footprint_with(instance, false, &all_moe, &no_shared)?
    };
    let (full_aux, _) = planned_aux_bytes(instance, &all_moe, &no_shared, loop_passes)?;
    let all_moe_fixed = full_weights.saturating_add(full_aux);
    if all_moe_fixed.saturating_add(dense_kv) <= budget {
        return Ok(None);
    }

    // Size the QSA hot cache so prompts up to the hot capacity run 100%
    // identity-mapped in VRAM without thrashing at `qsa_max_selected + 1`,
    // while preserving headroom for >=128k (or >=64k) context when all MoE
    // layers fit, and staying lean under partial offload.
    let overhead = FIT_HEADROOM
        .saturating_add(AUTO_MOE_DRIVER_OVERHEAD)
        .saturating_add(64 << 20);
    if all_moe_fixed.saturating_add(overhead) < budget {
        let kv_budget = budget.saturating_sub(all_moe_fixed.saturating_add(overhead));
        let targets = if options.fit_context.is_some() {
            [
                instance.max_context.min(131_072),
                instance.max_context.min(65_536),
            ]
        } else {
            [instance.max_context, instance.max_context]
        };
        'choose: for target_ctx in targets {
            for &slots in &[16_384usize, 12_288, 8_192, 4_096] {
                let mut probe = candidate;
                probe.hot_cache_slots = slots.max(max_qsa_sel).min(target_ctx);
                let kv_fp = planned_kv_footprint_with(
                    instance,
                    options.kv_type,
                    target_ctx,
                    loop_passes,
                    Some(&probe),
                )?;
                if kv_fp <= kv_budget {
                    candidate = probe;
                    break 'choose;
                }
            }
        }
    } else if budget >= (8 << 30) {
        // Under partial offload on >= 8 GiB cards, keep 2x the QSA window hot
        // (~+22 MiB on Qwen4) so decode doesn't thrash at `qsa_max_selected + 1`.
        candidate.hot_cache_slots = candidate
            .hot_cache_slots
            .max(max_qsa_sel.saturating_mul(2).min(4_096));
    }
    Ok(Some(candidate))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn upload_layer_inner(
    cuda: &Cuda,
    index: usize,
    layer: &Layer,
    hidden: usize,
    owns_kv: bool,
    kv_source: usize,
    kv_heads: usize,
    layer_heads: usize,
    inv_freq: &[f64],
    rope_scale: f32,
    rope_local_only: bool,
    moe_on_device: bool,
    router_on_device: bool,
    shared_on_device: bool,
    pool_experts: usize,
    dense_ffn_on_device: bool,
    cache: &mut WeightCache,
    v_ones_cache: &mut HashMap<usize, Rc<DeviceBuffer>>,
) -> Result<DeviceLayer, DeviceError> {
    let llama4_query_scale = layer.llama4_query_scale.map(|s| (s.beta, s.original_max));
    let ffn = match &layer.moe {
        Some(block) if !moe_on_device => DeviceFfn::HostRouted(Box::new(HostRoutedFfn::new(
            cuda,
            block.clone(),
            hidden,
            router_on_device,
            shared_on_device,
            pool_experts,
            cache,
        )?)),
        Some(block) => DeviceFfn::DeviceRouted(Box::new(DeviceRoutedFfn::from_moe(
            cuda, block, hidden, cache,
        )?)),
        None => {
            let (up, gate, down) = dense_ffn_weights(layer, index)?;
            if dense_ffn_on_device {
                DeviceFfn::Dense(Box::new(DenseFfn {
                    width: up.rows(),
                    up: upload_weight(cuda, up, cache)?,
                    gate: upload_weight(cuda, gate, cache)?,
                    down: upload_weight(cuda, down, cache)?,
                }))
            } else {
                DeviceFfn::HostDense(Box::new(HostDenseFfn::new(
                    cuda,
                    up.clone(),
                    gate.clone(),
                    down.clone(),
                    hidden,
                )?))
            }
        }
    };
    let block = looped::upload_block_layer(cuda, layer, cache)?;
    let ffn_activation = parse_ffn_activation(&layer.ffn_activation)?;
    let ple = match &layer.per_layer_input {
        Some(ple) => Some(DevicePleLayer {
            input_gate: upload_weight(cuda, &ple.input_gate, cache)?,
            projection: upload_weight(cuda, &ple.projection, cache)?,
            post_norm: upload_values(cuda, &ple.post_norm)?,
        }),
        None => None,
    };
    // Gemma 4 BF16 rounding: the block rounds activations to BF16 when
    // it has a per-layer input, an MoE block, or a non-unit layer scale.
    let round_bf16 = layer.round_activations_bf16
        || ple.is_some()
        || layer.parallel_moe.is_some()
        || layer.layer_scale != 1.0;
    let residual = match &layer.residual {
        Residual::Single {
            attn_norm,
            ffn_norm,
        } => DeviceResidual::Single {
            attn_norm: upload_values(cuda, attn_norm)?,
            ffn_norm: upload_values(cuda, ffn_norm)?,
        },
        Residual::Streams { attn, ffn } => DeviceResidual::Streams {
            attn: Box::new(upload_mixer(cuda, attn, cache)?),
            ffn: Box::new(upload_mixer(cuda, ffn, cache)?),
        },
    };
    let ngram_embed = match &layer.ngram_embed {
        Some(ngram) => {
            let streams = match &residual {
                DeviceResidual::Streams { attn, .. } => attn.streams,
                DeviceResidual::Single { .. } => {
                    return Err(unsupported("n-gram PLE block requires residual streams"));
                }
            };
            Some(Box::new(upload_ngram(cuda, ngram, streams, cache)?))
        }
        None => None,
    };
    let post_attn_norm = match &layer.post_attn_norm {
        Some(norm) => Some(upload_values(cuda, norm)?),
        None => None,
    };
    let post_ffn_norm = match &layer.post_ffn_norm {
        Some(norm) => Some(upload_values(cuda, norm)?),
        None => None,
    };

    if layer.is_recurrent {
        if let Some(conv) = &layer.short_conv {
            let exact = shortconv_is_exact(conv);
            return Ok(DeviceLayer {
                residual,
                post_attn_norm,
                post_ffn_norm,
                attention: None,
                short_conv: Some(DeviceShortConv {
                    kernel: upload_conv_kernel(cuda, &conv.kernel)?,
                    state: cuda.alloc_from(&conv.state)?,
                    in_proj: upload_weight(cuda, &conv.in_proj, cache)?,
                    out_proj: upload_weight(cuda, &conv.out_proj, cache)?,
                    embd: conv.kernel.rows,
                    klen: conv.kernel.cols,
                    exact,
                    rollback: None,
                }),
                delta_net: None,
                mamba: None,
                ngram_embed,
                ffn,
                ffn_activation,
                round_bf16,
                layer_scale: layer.layer_scale,
                ple,
                block: None,
            });
        }
        if let Some(ml) = &layer.mamba {
            return Ok(DeviceLayer {
                residual,
                post_attn_norm,
                post_ffn_norm,
                attention: None,
                short_conv: None,
                delta_net: None,
                mamba: Some(upload_mamba(cuda, ml, cache)?),
                ngram_embed,
                ffn,
                ffn_activation,
                round_bf16,
                layer_scale: layer.layer_scale,
                ple,
                block: None,
            });
        }
        let dn = layer.delta_net.as_ref().ok_or_else(|| {
            unsupported(format!("layer {index}: missing recurrent layer weights"))
        })?;
        let conv_state = if dn.conv_state.is_empty() {
            cuda.alloc_from(&[0.0])?
        } else {
            cuda.alloc_from(&dn.conv_state)?
        };
        return Ok(DeviceLayer {
            residual,
            post_attn_norm,
            post_ffn_norm,
            attention: None,
            short_conv: None,
            delta_net: Some(DeviceDeltaNet {
                qkv_proj: upload_weight(cuda, &dn.qkv_proj, cache)?,
                a_proj: upload_weight(cuda, &dn.a_proj, cache)?,
                b_proj: upload_weight(cuda, &dn.b_proj, cache)?,
                z_proj: upload_weight(cuda, &dn.z_proj, cache)?,
                out_proj: upload_weight(cuda, &dn.out_proj, cache)?,
                conv_kernel: upload_conv_kernel(cuda, &dn.conv)?,
                conv_state,
                norm: upload_values(cuda, &dn.norm)?,
                a_log: upload_values(cuda, &dn.a_log)?,
                dt_bias: upload_values(cuda, &dn.dt_bias)?,
                recurrent_state: cuda.alloc_from(&dn.recurrent_state)?,
                num_key_heads: dn.num_key_heads,
                num_value_heads: dn.num_value_heads,
                head_key_dim: dn.head_key_dim,
                head_value_dim: dn.head_value_dim,
                value_dim: dn.value_dim,
                conv_dim: 2 * dn.key_dim + dn.value_dim,
                conv_klen: dn.conv.cols,
                output_gate: dn.output_gate,
            }),
            mamba: None,
            ngram_embed,
            ffn,
            ffn_activation,
            round_bf16,
            layer_scale: layer.layer_scale,
            ple,
            block: None,
        });
    }

    let wq = layer
        .wq
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing q_proj")))?;
    let wo = layer
        .wo
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing o_proj")))?;
    // A sharing consumer reads the source's cache and never projects K or V,
    // so those weights stay on the host.
    let upload_kv = |weight: &Weight, cache: &mut WeightCache| -> Result<Resident, DeviceError> {
        upload_weight(cuda, weight, cache)
    };
    let wk = match &layer.wk {
        Some(weight) if owns_kv => Some(upload_kv(weight, cache)?),
        _ => None,
    };
    let wv = match &layer.wv {
        Some(weight) if owns_kv => Some(upload_kv(weight, cache)?),
        _ => None,
    };

    // The table stays `f64` on the device: RoPE multiplies the position by the
    // inverse frequency, and an `f32` table loses the angle's precision long
    // before the trig does.
    let rope = if inv_freq.is_empty() {
        // A 1-element placeholder keeps the buffer non-empty; `apply_rope`
        // stays false when the table is empty.
        Rc::new(cuda.alloc_from_f64(&[0.0])?)
    } else {
        Rc::new(cuda.alloc_from_f64(inv_freq)?)
    };
    let apply_rope = !layer.no_rope
        && !inv_freq.is_empty()
        && !(rope_local_only && layer.attn_type == "full_attention");
    // The reference's batched gate: `layer.NoRoPE`, or a RoPE-applying layer
    // whose table is empty or longer than half the head dimension.
    let host_applies_rope =
        !layer.no_rope && !(rope_local_only && layer.attn_type == "full_attention");
    let prefill_blocker =
        if host_applies_rope && (inv_freq.is_empty() || inv_freq.len() * 2 > layer.head_dim) {
            Some(format!(
                "layer {index}: RoPE table of {} entries does not fit head dimension {}",
                inv_freq.len(),
                layer.head_dim
            ))
        } else {
            None
        };
    let gate_per_head = !layer.fused_q_gate
        && layer.attn_gate.as_ref().is_some_and(|gate| {
            gate.rows() == layer_heads && layer_heads * layer.head_dim != gate.rows()
        });
    // The zero-tail V norm has no weight vector of its own, so the batched
    // weightless RMSNorm runs with an all-ones weight, shared per head
    // dimension.
    let v_ones = match layer.apply_v_norm {
        true => {
            let buffer = match v_ones_cache.entry(layer.head_dim) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.get().clone(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Rc::new(ones(cuda, layer.head_dim)?)).clone()
                }
            };
            Some(buffer)
        }
        false => None,
    };

    let mamba = match &layer.mamba {
        Some(ml) => Some(upload_mamba(cuda, ml, cache)?),
        None => None,
    };
    let key_scale = mamba.as_ref().map_or(1.0, |m| m.controls.key);

    Ok(DeviceLayer {
        residual,
        post_attn_norm,
        post_ffn_norm,
        attention: Some(DeviceAttention {
            wq: upload_weight(cuda, wq, cache)?,
            wk,
            wv,
            wo: upload_weight(cuda, wo, cache)?,
            gate: match &layer.attn_gate {
                Some(gate) => Some(upload_weight(cuda, gate, cache)?),
                None => None,
            },
            gate_per_head,
            fused_q_gate: layer.fused_q_gate,
            q_norm: match &layer.attn_q_norm {
                Some(norm) => Some(upload_values(cuda, norm)?),
                None => None,
            },
            k_norm: match &layer.attn_k_norm {
                Some(norm) => Some(upload_values(cuda, norm)?),
                None => None,
            },
            v_ones,
            q_bias: match &layer.wq_bias {
                Some(bias) => Some(upload_values(cuda, bias)?),
                None => None,
            },
            k_bias: match &layer.wk_bias {
                Some(bias) => Some(upload_values(cuda, bias)?),
                None => None,
            },
            v_bias: match &layer.wv_bias {
                Some(bias) => Some(upload_values(cuda, bias)?),
                None => None,
            },
            rope_inv_freq: rope,
            rope_half: inv_freq.len(),
            rope_scale,
            apply_rope,
            head_count: layer_heads,
            head_dim: layer.head_dim,
            q_dim: layer_heads * layer.head_dim,
            kv_heads,
            kv_stride: kv_heads * layer.head_dim,
            window: layer.attn_window,
            scale: if layer.attn_scale == 0.0 {
                (1.0 / (layer.head_dim as f64).sqrt()) as f32
            } else {
                layer.attn_scale
            },
            value_from_key: layer.value_from_key,
            kv_source,
            owns_kv,
            prefill_blocker,
            qsa_indexer: match &layer.qsa_indexer {
                Some(qsa) => Some(Box::new(DeviceQsaIndexer {
                    qk_proj: upload_weight(cuda, &qsa.qk_proj, cache)?,
                    q_norm: upload_values(cuda, &qsa.q_norm)?,
                    k_norm: upload_values(cuda, &qsa.k_norm)?,
                    heads: qsa.heads,
                    head_dim: qsa.head_dim,
                    budget: qsa.budget,
                    compress_ratio: qsa.compress_ratio,
                    apply_rope: !inv_freq.is_empty(),
                })),
                None => None,
            },
            llama4_query_scale,
            key_scale,
        }),
        short_conv: None,
        delta_net: None,
        mamba,
        ngram_embed,
        ffn,
        ffn_activation,
        round_bf16,
        layer_scale: layer.layer_scale,
        ple,
        block,
    })
}

fn upload_mamba(
    cuda: &Cuda,
    ml: &mantle_engine::runtime::MambaLayer,
    cache: &mut WeightCache,
) -> Result<DeviceMamba, DeviceError> {
    let conv_state = if ml.conv_state.is_empty() {
        cuda.alloc_from(&[0.0])?
    } else {
        cuda.alloc_from(&ml.conv_state)?
    };
    Ok(DeviceMamba {
        in_proj: upload_weight(cuda, &ml.in_proj, cache)?,
        out_proj: upload_weight(cuda, &ml.out_proj, cache)?,
        conv_kernel: upload_conv_kernel(cuda, &ml.conv)?,
        conv_bias: match &ml.conv_bias {
            Some(bias) => Some(upload_values(cuda, bias)?),
            None => None,
        },
        a_log: upload_values(cuda, &ml.a_log)?,
        d: upload_values(cuda, &ml.d)?,
        dt_bias: upload_values(cuda, &ml.dt_bias)?,
        norm: match &ml.norm {
            Some(norm) => Some(upload_values(cuda, norm)?),
            None => None,
        },
        conv_state,
        ssm_state: cuda.alloc_from(&ml.ssm_state)?,
        inner: ml.inner,
        head_count: ml.head_count,
        head_dim: ml.head_dim,
        d_state: ml.d_state,
        groups: ml.groups,
        group_size: ml.group_size,
        conv_channels: ml.conv_channels,
        conv_klen: ml.conv.cols,
        d_in_proj: ml.inner + ml.conv_channels + ml.head_count,
        controls: ml.controls,
    })
}

// ---------------------------------------------------------------------------
// Host-side helpers
// ---------------------------------------------------------------------------

/// Copies one dense embedding row into `out`, widening BF16 to f32.
pub(super) fn copy_dense_row(mat: &Mat, row: usize, out: &mut [f32]) -> Result<(), DeviceError> {
    if row >= mat.rows || out.len() < mat.cols {
        return Err(shape(
            "embedding",
            "row out of range or destination too short",
        ));
    }
    match mat.dtype {
        ModelDType::F32 => {
            let start = row
                .checked_mul(mat.stride)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| shape("embedding", "row offset overflows"))?;
            let need = mat
                .cols
                .checked_mul(4)
                .ok_or_else(|| shape("embedding", "row size overflows"))?;
            let bytes = mat
                .raw()
                .get(start..start + need)
                .ok_or_else(|| shape("embedding", "row is outside the payload"))?;
            for (slot, chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *slot = f32::from_le_bytes(*chunk);
            }
            Ok(())
        }
        ModelDType::BF16 => {
            let start = row
                .checked_mul(mat.stride)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| shape("embedding", "row offset overflows"))?;
            let need = mat
                .cols
                .checked_mul(2)
                .ok_or_else(|| shape("embedding", "row size overflows"))?;
            let bytes = mat
                .raw()
                .get(start..start + need)
                .ok_or_else(|| shape("embedding", "row is outside the payload"))?;
            for (slot, chunk) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*chunk) as u32;
                *slot = f32::from_bits(bits << 16);
            }
            Ok(())
        }
        other => Err(unsupported(format!(
            "embedding dtype {other} is not BF16 or F32"
        ))),
    }
}

/// A raw-view `QuantMat` for `dequantize_row` (no cache, no repack).
pub(super) fn quant_view(weight: &Weight) -> Result<QuantMat<'_>, DeviceError> {
    let mat = weight.mat();
    if !matches!(
        mat.dtype,
        ModelDType::Q4 | ModelDType::K4 | ModelDType::K6 | ModelDType::Q8
    ) && !mat.dtype.is_nq()
        && !mat.dtype.is_tq()
        && !mat.dtype.is_tc()
        && !mat.dtype.is_aq()
    {
        return Err(unsupported(format!(
            "{}: row dequant for dtype {} is outside the device subset",
            weight.name(),
            mat.dtype
        )));
    }
    Ok(QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: None,
        packed4x8: None,
    })
}

fn validate_dspine2_target_kv(
    specache_enabled: bool,
    kv_type: DeviceKvType,
) -> Result<(), DeviceError> {
    if specache_enabled {
        return Err(unsupported(
            "DSpine2 cannot attach when SpeCache is enabled on the target model; it reads dense F16 or Q8 target KV caches directly",
        ));
    }
    if !matches!(kv_type, DeviceKvType::F16 | DeviceKvType::Q8) {
        return Err(unsupported(format!(
            "DSpine2 requires an F16 or Q8 target KV cache; got {kv_type:?}"
        )));
    }
    Ok(())
}

impl DeviceModel {
    fn ensure_sidecar_attachable(&self) -> Result<(), DeviceError> {
        if self.sidecar.is_some() {
            return Err(unsupported("a sidecar draft model is already attached"));
        }
        if self.mtp.is_some() || self.nextn_mtp.is_some() {
            return Err(unsupported(
                "sidecar draft models cannot be attached alongside built-in MTP heads",
            ));
        }
        if self.pos != 0 {
            return Err(unsupported(
                "sidecar draft models must be attached at position 0",
            ));
        }
        Ok(())
    }

    fn install_sidecar(
        &mut self,
        drafter: Box<dyn sidecar::DeviceSidecarDrafter>,
    ) -> Result<(), DeviceError> {
        if self
            .looped
            .as_deref()
            .is_some_and(looped::DeviceLooped::has_adaptive)
        {
            return Err(unsupported(
                "sidecar draft models cannot be attached with adaptive looping",
            ));
        }
        let tap_spec = drafter.tap_spec().clone();
        let effective_target_layers = self
            .looped
            .as_deref()
            .map_or(self.layers.len(), |l| l.total_visits(self.layers.len()));
        let capture = SidecarCapture::new(
            &self.cuda,
            tap_spec,
            &self.layers,
            effective_target_layers,
            self.dims.hidden,
        )?;
        let block_size = drafter.block_size();
        if let Some(looped) = self.looped.as_deref_mut() {
            looped.prepare_verify(&self.cuda, &self.layers, block_size, self.dims.vocab)?;
        }
        self.sidecar = Some(drafter);
        self.sidecar_capture = Some(capture);
        if let Ok((free_after, _)) = self.cuda.mem_info() {
            self.residency.free_after = free_after;
        }
        Ok(())
    }

    /// Validate and attach a DFlash 2 or DSpine2 sidecar drafter to this loaded target model.
    pub fn attach_sidecar(
        &mut self,
        draft_path: &Path,
        target_hf_cfg: &HFConfig,
        placement: DraftCodebookPlacement,
    ) -> Result<SidecarArch, DeviceError> {
        self.ensure_sidecar_attachable()?;

        let draft_file = ModelFile::map(draft_path).map_err(LoadError::from)?;
        let hf_bytes = draft_file
            .section_bytes(mcf::SectionType::HF_CONFIG_JSON)
            .ok_or_else(|| {
                LoadError::Unsupported(format!(
                    "{}: missing HF_CONFIG_JSON section for sidecar draft model",
                    draft_path.display()
                ))
            })?;
        let sidecar_cfg = parse_sidecar_config(hf_bytes)
            .map_err(unsupported)?
            .ok_or_else(|| {
                unsupported(format!(
                    "{}: container is not a DFlash2 or DSpine2 sidecar draft model",
                    draft_path.display()
                ))
            })?;
        sidecar_cfg
            .validate_against_target(target_hf_cfg)
            .map_err(unsupported)?;

        let arch = sidecar_cfg.arch();
        let load_opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: match self.kv_type {
                DeviceKvType::F16 => KvDtype::F16,
                DeviceKvType::Q8 | DeviceKvType::Fp4 => KvDtype::Q8,
            },
            disable_swa: false,
            load_mtp: false,
        };
        let drafter: Box<dyn sidecar::DeviceSidecarDrafter> = match &sidecar_cfg {
            SidecarConfig::DFlash2(cfg) => {
                let weights =
                    mantle_engine::dflash2::load_dflash2_weights(&draft_file, cfg, &load_opts)?;
                let mut dev = dflash2::DeviceDFlash2::load(
                    &self.cuda,
                    &self.blas,
                    cfg,
                    &weights,
                    self.kv_type,
                    placement,
                )?;
                let auto_default =
                    dflash2::default_dflash2_adaptive(self.residency.host_expert_layers);
                let explicit = std::env::var("MANTLE_DFLASH2_ADAPTIVE")
                    .ok()
                    .and_then(|v| dflash2::parse_dflash2_adaptive_spec(&v));
                dev.configure_adaptive_draft(auto_default, explicit);
                Box::new(dev)
            }
            SidecarConfig::DSpine2(cfg) => {
                validate_dspine2_target_kv(self.specache_enabled, self.kv_type)?;
                let weights =
                    mantle_engine::dspine2::load_dspine2_weights(&draft_file, cfg, &load_opts)?;
                let dev = dspine2::DeviceDSpine2::load(&self.cuda, &self.blas, cfg, &weights)?;
                Box::new(dev)
            }
        };

        self.install_sidecar(drafter)?;
        Ok(arch)
    }

    /// Validate and attach a DSpark draft model to this loaded target model.
    pub fn attach_dspark(
        &mut self,
        draft_path: &Path,
        target_hf_cfg: &HFConfig,
    ) -> Result<(), DeviceError> {
        self.ensure_sidecar_attachable()?;
        if self.has_non_kv_state() {
            return Err(unsupported(
                "dspark: target model keeps state outside the KV cache; speculative rollback is unsupported",
            ));
        }

        let draft_file = ModelFile::map(draft_path).map_err(LoadError::from)?;
        let hf_bytes = draft_file
            .section_bytes(mcf::SectionType::HF_CONFIG_JSON)
            .ok_or_else(|| {
                LoadError::Unsupported(format!(
                    "{}: missing HF_CONFIG_JSON section for DSpark draft model",
                    draft_path.display()
                ))
            })?;
        let cfg = mantle_engine::dspark::parse_dspark_config(hf_bytes)
            .map_err(|err| unsupported(err.to_string()))?;
        let target_vocab = self.output_vocab_len();
        if self.embedding.rows() != target_vocab
            || self.embedding.cols() != self.dims.hidden
            || self.output.cols != self.dims.hidden
        {
            return Err(unsupported(format!(
                "dspark: target embedding/output shapes [{}, {}] / [{}, {}] do not match vocab {target_vocab} x {}",
                self.embedding.rows(),
                self.embedding.cols(),
                self.output.rows,
                self.output.cols,
                self.dims.hidden
            )));
        }
        mantle_engine::dspark::validate_dspark_target_hf_config(
            &cfg,
            target_hf_cfg,
            self.layers.len(),
            self.dims.hidden,
            target_vocab,
            self.rms_epsilon,
        )
        .map_err(|err| unsupported(err.to_string()))?;

        let load_opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: match self.kv_type {
                DeviceKvType::F16 => KvDtype::F16,
                DeviceKvType::Q8 | DeviceKvType::Fp4 => KvDtype::Q8,
            },
            disable_swa: false,
            load_mtp: false,
        };
        let weights = mantle_engine::dspark::load_dspark_weights(&draft_file, &cfg, &load_opts)
            .map_err(|err| unsupported(err.to_string()))?;
        let dev = dspark::DeviceDSpark::load(
            &self.cuda,
            &cfg,
            &weights,
            self.dims.max_context,
            self.kv_type,
            self.graphs.enabled,
        )?;
        self.install_sidecar(Box::new(dev))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn qsa_long_ctx_instance() -> Instance {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
        let opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: KvDtype::F16,
            ..LoadOptions::default()
        };
        let mut instance = loader::load_model(&path, 131_072, &opts).expect("load tiny inkling");
        instance.config.loop_layer_start = 0;
        instance.config.loop_layer_end = 0;
        instance.max_context = 131_072;
        let hidden = instance.config.embedding_length;
        for (idx, layer) in instance.layers.iter_mut().enumerate() {
            if let Some(moe) = &mut layer.moe
                && let mantle_engine::runtime::MoEExperts::Stacked(stacked) = &mut moe.experts
            {
                let experts = stacked.experts;
                let width = stacked.intermediate;
                let (gu_dt, gu_raw) = mcf::encode_nq_tensor(
                    &vec![0.1f32; experts * 2 * width * hidden],
                    experts * 2 * width,
                    hidden,
                    32,
                )
                .expect("encode gu");
                let (dn_dt, dn_raw) = mcf::encode_nq_tensor(
                    &vec![0.1f32; experts * hidden * width],
                    experts * hidden,
                    width,
                    32,
                )
                .expect("encode dn");
                stacked.gate_up = mantle_engine::runtime::StackedMat::Quant(
                    mantle_engine::model::Mat::from_owned_raw(
                        experts * 2 * width,
                        hidden,
                        gu_dt,
                        gu_raw,
                    )
                    .expect("gu"),
                );
                stacked.down = mantle_engine::runtime::StackedMat::Quant(
                    mantle_engine::model::Mat::from_owned_raw(
                        experts * hidden,
                        width,
                        dn_dt,
                        dn_raw,
                    )
                    .expect("dn"),
                );
            }
            layer.attn_window = 0;
            layer.is_recurrent = false;
            layer.shared_kv_source = None;
            layer.head_kv = 4;
            layer.head_dim = 128;
            let qk_mat = mantle_engine::model::Mat::from_owned(
                5 * 64,
                hidden,
                ModelDType::F32,
                vec![0u8; 5 * 64 * hidden * 4],
            )
            .expect("qk_proj mat");
            layer.qsa_indexer = Some(Box::new(mantle_engine::runtime::QsaIndexer {
                qk_proj: Weight::Dense {
                    name: format!("blk.{idx}.qsa.qk"),
                    mat: qk_mat,
                },
                q_norm: mantle_engine::runtime::LoadedVec {
                    name: format!("blk.{idx}.qsa.q_norm"),
                    dtype: mcf::DType::F32,
                    values: vec![1.0; 64],
                },
                k_norm: mantle_engine::runtime::LoadedVec {
                    name: format!("blk.{idx}.qsa.k_norm"),
                    dtype: mcf::DType::F32,
                    values: vec![1.0; 64],
                },
                heads: 4,
                head_dim: 64,
                compress_ratio: 16,
                budget: 2048,
                tail: Vec::new(),
                blocks: Vec::new(),
                selected: None,
                selection: Vec::new(),
            }));
        }
        instance
    }

    #[test]
    fn resolve_auto_qsa_specache_skips_when_sidecar_reserves_vram() {
        let instance = qsa_long_ctx_instance();
        let tight_budget = 64 << 20;
        let base_opts = DeviceOptions {
            max_context: 131_072,
            kv_type: DeviceKvType::Q8,
            moe_placement: Some(MoePlacement::Auto),
            ..DeviceOptions::default()
        };
        assert!(
            resolve_auto_qsa_specache_with(
                &instance,
                &base_opts,
                MoePlacement::Auto,
                1,
                false,
                false,
                tight_budget,
                true,
            )
            .expect("auto without sidecar")
            .is_some(),
            "auto-QSA SpeCache should engage when no sidecar reserve is set"
        );

        let dflash_opts = DeviceOptions {
            sidecar_vram_reserve: 256 << 20,
            sidecar_arch: Some(SidecarArch::DFlash2),
            ..base_opts
        };
        assert!(
            resolve_auto_qsa_specache_with(
                &instance,
                &dflash_opts,
                MoePlacement::Auto,
                1,
                false,
                false,
                tight_budget,
                true,
            )
            .expect("auto with dflash2")
            .is_some(),
            "auto-QSA SpeCache should stay enabled for DFlash2"
        );

        let dspine_opts = DeviceOptions {
            sidecar_vram_reserve: 256 << 20,
            sidecar_arch: Some(SidecarArch::DSpine2),
            ..base_opts
        };
        assert!(
            resolve_auto_qsa_specache_with(
                &instance,
                &dspine_opts,
                MoePlacement::Auto,
                1,
                false,
                false,
                tight_budget,
                true,
            )
            .expect("auto with dspine2")
            .is_none(),
            "auto-QSA SpeCache must be skipped for DSpine2"
        );

        let unknown_sidecar_opts = DeviceOptions {
            sidecar_vram_reserve: 256 << 20,
            sidecar_arch: None,
            ..base_opts
        };
        assert!(
            resolve_auto_qsa_specache_with(
                &instance,
                &unknown_sidecar_opts,
                MoePlacement::Auto,
                1,
                false,
                false,
                tight_budget,
                true,
            )
            .expect("auto with untyped sidecar reserve")
            .is_none(),
            "auto-QSA SpeCache must be skipped when sidecar_vram_reserve > 0 without sidecar_arch"
        );

        // Explicit SpeCache still passes through so attach_sidecar enforces
        // architecture-specific checks.
        let explicit = DeviceSpecacheOptions::default();
        let explicit_opts = DeviceOptions {
            specache: Some(explicit),
            sidecar_vram_reserve: 256 << 20,
            ..base_opts
        };
        assert_eq!(
            resolve_auto_qsa_specache_with(
                &instance,
                &explicit_opts,
                MoePlacement::Auto,
                1,
                false,
                false,
                tight_budget,
                true,
            )
            .expect("explicit specache"),
            Some(explicit)
        );
    }

    #[test]
    fn validate_dspine2_target_kv_rejects_specache_and_fp4() {
        assert!(validate_dspine2_target_kv(false, DeviceKvType::F16).is_ok());
        assert!(validate_dspine2_target_kv(false, DeviceKvType::Q8).is_ok());
        assert!(matches!(
            validate_dspine2_target_kv(true, DeviceKvType::F16),
            Err(DeviceError::Unsupported(_))
        ));
        assert!(matches!(
            validate_dspine2_target_kv(true, DeviceKvType::Q8),
            Err(DeviceError::Unsupported(_))
        ));
        assert!(matches!(
            validate_dspine2_target_kv(false, DeviceKvType::Fp4),
            Err(DeviceError::Unsupported(_))
        ));
    }
}
