//! The single-token decoder layer loop, its FFN paths and the matvec dispatch.

use super::*;
use crate::{repeat_streams, stream_write_back_rows};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_decoder_layers_inner(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    kv: &mut [Option<DeviceKv>],
    mut specache: Option<&mut SpecacheShared>,
    scratch: &mut Scratch,
    step_meta: &DeviceBuffer,
    per_layer: Option<&DevicePerLayerInputs>,
    output: &Resident,
    lm_head_screen: Option<(&LmHeadScreen, bool)>,
    head_input: &DeviceHeadInput,
    token: u32,
    pos: usize,
    rope_pos: usize,
    first: usize,
    dims: &Dims,
    rms_epsilon: f32,
    post_norm_eps: f32,
    residual_scale: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    mamba_cfg: MambaRuntimeConfig,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    mut graphs: Option<&mut GraphCache>,
    prepared_ngram: bool,
    mut taps: Option<&mut Vec<Vec<f32>>>,
    skip_head: bool,
    mut sidecar_capture: Option<&mut SidecarCapture>,
) -> Result<bool, DeviceError> {
    if let Some(sc) = specache.as_deref_mut() {
        flush_pending_d2h_all(kv, sc)?;
    }
    if let Some(head_mixer) = head_input.streams() {
        if let Some(capture) = sidecar_capture {
            return run_stream_decoder_layers_with_sidecar(
                cuda,
                blas,
                layers,
                kv,
                specache,
                scratch,
                head_mixer,
                output,
                lm_head_screen,
                token,
                pos,
                rope_pos,
                dims,
                rms_epsilon,
                lm_head_multiplier,
                final_logit_softcap,
                attn_logit_softcap,
                int8_decode,
                dev_meta,
                graphs,
                prepared_ngram,
                taps,
                skip_head,
                capture,
            );
        }
        return run_stream_decoder_layers_inner(
            cuda,
            blas,
            layers,
            kv,
            specache,
            scratch,
            step_meta,
            head_mixer,
            output,
            lm_head_screen,
            token,
            pos,
            rope_pos,
            dims.hidden,
            dims.vocab,
            rms_epsilon,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            int8_decode,
            dev_meta,
            graphs,
            prepared_ngram,
            taps,
            skip_head,
        );
    }
    let output_norm = head_input
        .norm()
        .ok_or_else(|| shape("output_norm", "missing output norm"))?;

    if let Some(taps) = taps.as_deref_mut() {
        let mut row = vec![0.0; dims.hidden];
        scratch.x.download(cuda, &mut row)?;
        taps.push(row);
    }

    let _token = PhaseScope::new(cuda, Phase::Token);
    let _decode = nvtx_range!("decode token");

    let use_segments = dev_meta.is_none()
        && taps.is_none()
        && sidecar_capture.is_none()
        && cuda.profile_handle().is_none()
        && !mantle_engine::profile::enabled()
        && graphs.as_deref().is_some_and(GraphCache::segment_enabled)
        && first < layers.len();

    // The norm that opens a layer is fused into the previous layer's
    // residual add when that layer is not a Gemma 4 block; `attn_norm_done`
    // carries that, and `ready` the width a norm already quantized.
    let mut attn_norm_done = false;
    let mut ready: Option<usize> = None;
    let mut pending_residual = false;

    scratch.host_dense_decode.begin_token(cuda, layers, first)?;
    let loop_res: Result<(), DeviceError> = (|| {
        if use_segments {
            upload_step_meta(cuda, step_meta, token, pos, rope_pos)?;
            let graphs_ref = graphs.as_deref_mut().expect("checked above");
            let mut idx = first;
            while idx < layers.len() {
                if layer_segment_graphable(&layers[idx], kv, pos) {
                    let mut end = idx + 1;
                    while end < layers.len() && layer_segment_graphable(&layers[end], kv, pos) {
                        end += 1;
                    }
                    let key = SegmentGraphKey {
                        start: idx,
                        end,
                        pre_ffn_only: false,
                        pending_wb_in: pending_residual,
                        mode: int8_decode,
                        chunk_counts: attention_chunk_counts(
                            &layers[idx..end],
                            pos,
                            cuda.sm_count(),
                        ),
                        qsa_cap_blocks: qsa_cap_blocks_for_layers(&layers[idx..end], kv, pos),
                    };
                    let (prev, rest) = layers.split_at_mut(idx);
                    let prev_post_ffn = if pending_residual {
                        prev.last().and_then(|l| l.post_ffn_norm.as_ref())
                    } else {
                        None
                    };
                    let seg_layers = &mut rest[..end - idx];
                    graphs_ref.run_segment(cuda, key, |cuda| {
                        run_single_layer_segment(
                            cuda,
                            blas,
                            seg_layers,
                            idx,
                            kv,
                            scratch,
                            pos,
                            rope_pos,
                            dims,
                            rms_epsilon,
                            post_norm_eps,
                            residual_scale,
                            attn_logit_softcap,
                            mamba_cfg,
                            int8_decode,
                            Some(step_meta),
                            pending_residual,
                            prev_post_ffn,
                        )
                    })?;
                    pending_residual = true;
                    idx = end;
                } else if layer_pre_ffn_graphable(&layers[idx], kv, pos) {
                    let key = SegmentGraphKey {
                        start: idx,
                        end: idx + 1,
                        pre_ffn_only: true,
                        pending_wb_in: pending_residual,
                        mode: int8_decode,
                        chunk_counts: attention_chunk_counts(
                            &layers[idx..idx + 1],
                            pos,
                            cuda.sm_count(),
                        ),
                        qsa_cap_blocks: qsa_cap_blocks_for_layers(&layers[idx..idx + 1], kv, pos),
                    };
                    let (prev, rest) = layers.split_at_mut(idx);
                    let prev_post_ffn = if pending_residual {
                        prev.last().and_then(|l| l.post_ffn_norm.as_ref())
                    } else {
                        None
                    };
                    let (layer, tail) = rest.split_first_mut().expect("idx < layers.len()");
                    let ffn_ready = ffn_quantised_width(layer, int8_decode);
                    graphs_ref.run_segment(cuda, key, |cuda| {
                        let _ = run_single_layer_pre_ffn(
                            cuda,
                            blas,
                            layer,
                            idx,
                            kv,
                            None,
                            scratch,
                            pos,
                            rope_pos,
                            dims,
                            rms_epsilon,
                            post_norm_eps,
                            residual_scale,
                            attn_logit_softcap,
                            mamba_cfg,
                            int8_decode,
                            Some(step_meta),
                            None,
                            pending_residual,
                            prev_post_ffn,
                            false,
                            None,
                            None,
                        )?;
                        Ok(())
                    })?;
                    run_single_layer_ffn(
                        cuda,
                        blas,
                        scratch,
                        layer,
                        tail,
                        idx,
                        dims,
                        int8_decode,
                        ffn_ready,
                        Some(graphs_ref),
                    )?;
                    pending_residual = true;
                    idx += 1;
                } else {
                    // Non-graphable layer (e.g. SpeCache, ring overflow, or Gemma 4 rounded FFN).
                    let (prev, rest) = layers.split_at_mut(idx);
                    let prev_post_ffn = if pending_residual {
                        prev.last().and_then(|l| l.post_ffn_norm.as_ref())
                    } else {
                        None
                    };
                    let (layer, tail) = rest.split_first_mut().expect("idx < layers.len()");
                    let ffn_ready = run_single_layer_pre_ffn(
                        cuda,
                        blas,
                        layer,
                        idx,
                        kv,
                        specache.as_deref_mut(),
                        scratch,
                        pos,
                        rope_pos,
                        dims,
                        rms_epsilon,
                        post_norm_eps,
                        residual_scale,
                        attn_logit_softcap,
                        mamba_cfg,
                        int8_decode,
                        None,
                        Some(graphs_ref),
                        pending_residual,
                        prev_post_ffn,
                        false,
                        None,
                        None,
                    )?;
                    if layer.round_bf16 {
                        run_rounded_ffn_block(
                            cuda,
                            blas,
                            scratch,
                            layer,
                            tail,
                            per_layer,
                            idx,
                            dims,
                            rms_epsilon,
                            post_norm_eps,
                            int8_decode,
                            ffn_ready,
                            Some(graphs_ref),
                        )?;
                        pending_residual = false;
                    } else {
                        run_single_layer_ffn(
                            cuda,
                            blas,
                            scratch,
                            layer,
                            tail,
                            idx,
                            dims,
                            int8_decode,
                            ffn_ready,
                            Some(graphs_ref),
                        )?;
                        pending_residual = true;
                    }
                    idx += 1;
                }
            }
        } else {
            for index in first..layers.len() {
                let (head, tail) = layers.split_at_mut(index + 1);
                let layer = &mut head[index];
                let next = tail.first();
                nvtx::set_layer(index);
                let _layer = nvtx_range!("L{index} layer [1 row]");
                let ffn_ready = run_single_layer_pre_ffn(
                    cuda,
                    blas,
                    layer,
                    index,
                    kv,
                    specache.as_deref_mut(),
                    scratch,
                    pos,
                    rope_pos,
                    dims,
                    rms_epsilon,
                    post_norm_eps,
                    residual_scale,
                    attn_logit_softcap,
                    mamba_cfg,
                    int8_decode,
                    dev_meta,
                    graphs.as_deref_mut(),
                    false,
                    None,
                    attn_norm_done,
                    ready.take(),
                    sidecar_capture.as_deref_mut(),
                )?;
                attn_norm_done = false;

                if layer.round_bf16 {
                    let _p = PhaseScope::new(cuda, Phase::Ffn);
                    let _n = nvtx_range!("L{index} ffn_block [1x{}]", dims.hidden);
                    run_rounded_ffn_block(
                        cuda,
                        blas,
                        scratch,
                        layer,
                        tail,
                        per_layer,
                        index,
                        dims,
                        rms_epsilon,
                        post_norm_eps,
                        int8_decode,
                        ffn_ready,
                        graphs.as_deref_mut(),
                    )?;
                    drop(_n);
                    drop(_p);
                } else {
                    run_single_layer_ffn(
                        cuda,
                        blas,
                        scratch,
                        layer,
                        tail,
                        index,
                        dims,
                        int8_decode,
                        ffn_ready,
                        graphs.as_deref_mut(),
                    )?;

                    // The FFN residual and the norm that follows it (the next
                    // layer's attention norm, or the output norm after the last
                    // layer) share a launch. A tap wants the residual stream
                    // between them, so a tapped run keeps them apart.
                    let _p = PhaseScope::new(cuda, Phase::PostFfnResidual);
                    let (norm_weight, norm_label) = match next {
                        Some(next) => (next.single_norms()?.0, "attn_norm"),
                        None => (output_norm, "output_norm"),
                    };
                    let needs_hidden_tap = sidecar_capture
                        .as_deref()
                        .is_some_and(|c| c.tap_spec.hidden_layers.contains(&index));
                    if taps.is_none() && !needs_hidden_tap && (next.is_some() || !skip_head) {
                        ready = match next {
                            Some(next) => attn_quantised_width(next, int8_decode),
                            None => lm_head_quantised_width_for_screen(
                                output,
                                int8_decode,
                                lm_head_screen,
                            ),
                        };
                        let _n = span!(
                            cuda,
                            Op::ResidualNorm,
                            cost::residual_norm(dims.hidden, layer.post_ffn_norm.is_some(), ready),
                            "L{index} ffn_residual_{norm_label} [1x{}]",
                            dims.hidden
                        );
                        ResidualRmsNorm {
                            x: &mut scratch.x,
                            branch: Some(&scratch.proj),
                            post_weight: layer.post_ffn_norm.as_ref(),
                            scale: residual_scale,
                            norm_weight,
                            out: &mut scratch.norm,
                            quant: ready.map(|cols| QuantTarget {
                                xq: &mut scratch.x_quant,
                                xs: &mut scratch.x_scale,
                                cols,
                            }),
                            eps: rms_epsilon,
                            n: dims.hidden,
                            round_x: false,
                            round_norm: false,
                        }
                        .run_with_post_eps(cuda, post_norm_eps)?;
                        attn_norm_done = true;
                    } else {
                        let _n = span!(
                            cuda,
                            Op::Residual,
                            cost::residual(dims.hidden, layer.post_ffn_norm.is_some()),
                            "L{index} ffn_residual [1x{}]",
                            dims.hidden
                        );
                        if let Some(post) = &layer.post_ffn_norm {
                            rmsnorm(cuda, &mut scratch.norm, &scratch.proj, post, post_norm_eps)?;
                            residual(cuda, &mut scratch.x, &mut scratch.norm, residual_scale)?;
                        } else {
                            residual(cuda, &mut scratch.x, &mut scratch.proj, residual_scale)?;
                        }
                    }
                    drop(_p);
                }

                if let Some(taps) = taps.as_deref_mut() {
                    let mut row = vec![0.0; dims.hidden];
                    scratch.x.download(cuda, &mut row)?;
                    taps.push(row);
                }
                if let Some(cap) = sidecar_capture.as_deref_mut()
                    && let Some(bufs) = cap.slot_buffers_mut(SidecarCaptureSlot::Decode)
                {
                    bufs.record_hidden(cuda, index, &scratch.x, 1, dims.hidden, dims.hidden)?;
                }
            }
        }
        Ok(())
    })();
    scratch.host_dense_decode.end_token();
    loop_res?;

    if skip_head {
        if pending_residual {
            if let Some(post) = layers.last().and_then(|l| l.post_ffn_norm.as_ref()) {
                rmsnorm(cuda, &mut scratch.norm, &scratch.proj, post, post_norm_eps)?;
                residual(cuda, &mut scratch.x, &mut scratch.norm, residual_scale)?;
            } else {
                residual(cuda, &mut scratch.x, &mut scratch.proj, residual_scale)?;
            }
        }
        return Ok(false);
    }

    // After a fused last layer the output norm is already in `norm`.
    let lm_ready = if attn_norm_done {
        ready.take()
    } else {
        let _p = PhaseScope::new(cuda, Phase::OutputNorm);
        let lm_ready = lm_head_quantised_width_for_screen(output, int8_decode, lm_head_screen);
        let tail_post_ffn = if pending_residual {
            layers.last().and_then(|l| l.post_ffn_norm.as_ref())
        } else {
            None
        };
        let _n = span!(
            cuda,
            Op::RmsNorm,
            if pending_residual {
                cost::residual_norm(dims.hidden, tail_post_ffn.is_some(), lm_ready)
            } else {
                cost::norm(dims.hidden, lm_ready)
            },
            "output_norm [1x{}]",
            dims.hidden
        );
        ResidualRmsNorm {
            x: &mut scratch.x,
            branch: pending_residual.then_some(&scratch.proj),
            post_weight: tail_post_ffn,
            scale: if pending_residual {
                residual_scale
            } else {
                1.0
            },
            norm_weight: output_norm,
            out: &mut scratch.norm,
            quant: lm_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            eps: rms_epsilon,
            n: dims.hidden,
            round_x: false,
            round_norm: false,
        }
        .run_with_post_eps(cuda, post_norm_eps)?;
        lm_ready
    };

    if let Some(cap) = sidecar_capture
        && let Some(bufs) = cap.slot_buffers_mut(SidecarCaptureSlot::Decode)
    {
        bufs.record_final_hidden(cuda, &scratch.norm, 1, dims.hidden)?;
    }

    run_lm_head(
        cuda,
        blas,
        int8_decode,
        output,
        lm_head_screen,
        scratch,
        lm_ready,
        lm_head_multiplier,
        final_logit_softcap,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_stream_decoder_layers_with_sidecar(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    kv: &mut [Option<DeviceKv>],
    mut specache: Option<&mut SpecacheShared>,
    scratch: &mut Scratch,
    head_mixer: &super::streams::DeviceStreamMixer,
    output: &Resident,
    lm_head_screen: Option<(&LmHeadScreen, bool)>,
    token: u32,
    pos: usize,
    rope_pos: usize,
    dims: &Dims,
    rms_epsilon: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    mut graphs: Option<&mut GraphCache>,
    prepared_ngram: bool,
    mut taps: Option<&mut Vec<Vec<f32>>>,
    skip_head: bool,
    sidecar_capture: &mut SidecarCapture,
) -> Result<bool, DeviceError> {
    if !prepared_ngram {
        super::streams::prepare_ngram_rows(cuda, layers, token)?;
    }
    let streams = head_mixer.streams;
    let hidden = dims.hidden;
    let stream_width = streams * hidden;
    {
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        repeat_streams(cuda, &mut ss.state, &scratch.x, hidden, streams)?;
        if let Some(taps) = taps.as_deref_mut() {
            let mut row = vec![0.0; stream_width];
            ss.state.download(cuda, &mut row)?;
            taps.push(row);
        }
    }

    let _token = PhaseScope::new(cuda, Phase::Token);
    let _decode = nvtx_range!("decode token");
    let mut pending_wb = false;

    for (index, layer) in layers.iter_mut().enumerate() {
        let _ = super::streams::run_stream_layer_pre_ffn(
            cuda,
            blas,
            layer,
            index,
            kv,
            specache.as_deref_mut(),
            scratch,
            pos,
            rope_pos,
            hidden,
            streams,
            rms_epsilon,
            attn_logit_softcap,
            int8_decode,
            dev_meta,
            graphs.as_deref_mut(),
            &mut pending_wb,
            false,
        )?;
        sidecar_capture.capture_aux_and_gdn(
            cuda,
            SidecarCaptureSlot::Decode,
            index,
            &scratch.norm,
            1,
            hidden,
        )?;
        if let Some(qsa) = layer
            .attention
            .as_ref()
            .and_then(|a| a.qsa_indexer.as_ref())
            && let Some(qs) = scratch.qsa.as_ref()
        {
            sidecar_capture.capture_decode_qsa(cuda, index, pos, qsa, qs)?;
        }

        let super::streams::DeviceResidual::Streams { ffn: ffn_mixer, .. } = &layer.residual else {
            return Err(shape("streams", format!("layer {index}: missing streams")));
        };
        let ffn_ready = {
            let _m = span!(
                cuda,
                Op::StreamMix,
                super::cost::stream_mix(ffn_mixer, hidden, true),
                "L{index} stream_mix_ffn"
            );
            let (ffn_quant_cols, ffn_out_rht64) = ffn_stream_quant_spec(layer, int8_decode);
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing stream scratch"))?;
            mix_read_maybe_wb(
                cuda,
                blas,
                ffn_mixer,
                ss,
                &mut scratch.norm,
                hidden,
                rms_epsilon,
                int8_decode,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                ffn_quant_cols,
                Some(&scratch.proj),
                ffn_out_rht64,
            )?
        };
        run_single_layer_ffn(
            cuda,
            blas,
            scratch,
            layer,
            &[],
            index,
            dims,
            int8_decode,
            ffn_ready,
            graphs.as_deref_mut(),
        )?;
        pending_wb = true;

        let needs_hidden_tap = sidecar_capture.tap_spec.hidden_layers.contains(&index);
        if taps.is_some() || needs_hidden_tap {
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing stream scratch"))?;
            stream_write_back_rows(
                cuda,
                &mut ss.state,
                &scratch.proj,
                &ss.inject,
                hidden,
                streams,
                1,
            )?;
            pending_wb = false;
            if let Some(taps) = taps.as_deref_mut() {
                let mut row = vec![0.0; stream_width];
                ss.state.download(cuda, &mut row)?;
                taps.push(row);
            }
            if needs_hidden_tap
                && let Some(bufs) = sidecar_capture.slot_buffers_mut(SidecarCaptureSlot::Decode)
            {
                bufs.record_hidden(cuda, index, &ss.state, 1, hidden, streams * hidden)?;
            }
        }
    }

    if skip_head {
        if pending_wb {
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing stream scratch"))?;
            stream_write_back_rows(
                cuda,
                &mut ss.state,
                &scratch.proj,
                &ss.inject,
                hidden,
                streams,
                1,
            )?;
        }
        return Ok(false);
    }

    let lm_ready = {
        let _m = span!(
            cuda,
            Op::StreamMix,
            super::cost::stream_mix(head_mixer, hidden, pending_wb),
            "head_stream_mix"
        );
        let ss = scratch
            .streams
            .as_mut()
            .ok_or_else(|| shape("streams", "missing stream scratch"))?;
        mix_read_maybe_wb(
            cuda,
            blas,
            head_mixer,
            ss,
            &mut scratch.norm,
            hidden,
            rms_epsilon,
            int8_decode,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            lm_head_quantised_width_for_screen(output, int8_decode, lm_head_screen),
            pending_wb.then_some(&scratch.proj),
            false,
        )?
    };
    if let Some(bufs) = sidecar_capture.slot_buffers_mut(SidecarCaptureSlot::Decode) {
        bufs.record_final_hidden(cuda, &scratch.norm, 1, hidden)?;
    }

    run_lm_head(
        cuda,
        blas,
        int8_decode,
        output,
        lm_head_screen,
        scratch,
        lm_ready,
        lm_head_multiplier,
        final_logit_softcap,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_layer_pre_ffn(
    cuda: &Cuda,
    blas: &Blas,
    layer: &mut DeviceLayer,
    index: usize,
    kv: &mut [Option<DeviceKv>],
    specache: Option<&mut SpecacheShared>,
    scratch: &mut Scratch,
    pos: usize,
    rope_pos: usize,
    dims: &Dims,
    rms_epsilon: f32,
    post_norm_eps: f32,
    residual_scale: f32,
    attn_logit_softcap: f32,
    mamba_cfg: MambaRuntimeConfig,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    graphs: Option<&mut GraphCache>,
    pending_residual: bool,
    prev_post_ffn: Option<&DeviceBuffer>,
    attn_norm_done: bool,
    mut ready: Option<usize>,
    mut sidecar_capture: Option<&mut SidecarCapture>,
) -> Result<Option<usize>, DeviceError> {
    let (attn_norm, _) = layer.single_norms()?;
    if !attn_norm_done {
        let _p = PhaseScope::new(cuda, Phase::AttnNorm);
        ready = attn_quantised_width(layer, int8_decode);
        let _n = span!(
            cuda,
            Op::RmsNorm,
            if pending_residual {
                cost::residual_norm(dims.hidden, prev_post_ffn.is_some(), ready)
            } else {
                cost::norm(dims.hidden, ready)
            },
            "L{index} attn_norm [1x{}]",
            dims.hidden
        );
        ResidualRmsNorm {
            x: &mut scratch.x,
            branch: pending_residual.then_some(&scratch.proj),
            post_weight: prev_post_ffn,
            scale: if pending_residual {
                residual_scale
            } else {
                1.0
            },
            norm_weight: attn_norm,
            out: &mut scratch.norm,
            quant: ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            eps: rms_epsilon,
            n: dims.hidden,
            round_x: false,
            round_norm: false,
        }
        .run_with_post_eps(cuda, post_norm_eps)?;
    }
    let mut attn_ready = ready.take();

    let _p = PhaseScope::new(cuda, Phase::Attention);
    let _n = nvtx_range!("L{index} attn_block [1x{}]", dims.hidden);
    let has_mamba = layer.mamba.is_some();
    let mamba_only = has_mamba && layer.attention.is_none();
    if let Some(m) = &mut layer.mamba {
        let _r = span!(
            cuda,
            Op::Recurrent,
            Cost::traffic(0),
            "L{index} mamba [1 row]"
        );
        let mamba_ready = if mamba_cfg.has_ssm_in_scale() {
            None
        } else {
            attn_ready
        };
        run_mamba(
            cuda,
            blas,
            scratch,
            m,
            mamba_cfg,
            rms_epsilon,
            int8_decode,
            mamba_ready,
        )?;
        // Mamba's out_proj overwrites scratch.x_quant / scratch.x_scale.
        attn_ready = None;
    }
    if mamba_cfg.has_attn_in_scale() && !mamba_only {
        scale_f32_in_place_n(
            cuda,
            &mut scratch.norm,
            mamba_cfg.attn_in_scale,
            dims.hidden,
        )?;
        attn_ready = None;
    }
    if let Some(cap) = sidecar_capture.as_deref_mut() {
        cap.capture_aux_and_gdn(
            cuda,
            SidecarCaptureSlot::Decode,
            index,
            &scratch.norm,
            1,
            dims.hidden,
        )?;
    }
    if mamba_only {
        let mamba_out = &scratch
            .mamba
            .as_ref()
            .ok_or_else(|| unsupported("missing Mamba scratch buffers"))?
            .out;
        super::looped::copy_d2d(cuda, &scratch.proj, 0, mamba_out, 0, dims.hidden)?;
    } else if let Some(conv) = &mut layer.short_conv {
        let _r = span!(
            cuda,
            Op::Recurrent,
            Cost::traffic(0),
            "L{index} shortconv [1 row]"
        );
        run_shortconv(cuda, blas, scratch, conv, int8_decode, attn_ready)?;
    } else if let Some(dn) = &mut layer.delta_net {
        let _r = span!(
            cuda,
            Op::Recurrent,
            Cost::traffic(0),
            "L{index} delta_net [1 row]"
        );
        run_delta_net_graphed(
            cuda,
            blas,
            scratch,
            dn,
            rms_epsilon,
            int8_decode,
            attn_ready,
            graphs,
        )?;
    } else {
        let attention = layer
            .attention
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {index}: no attention block")))?;
        let cache = kv[attention.kv_source]
            .as_mut()
            .ok_or_else(|| unsupported(format!("layer {index}: no KV cache")))?;
        run_attention(
            cuda,
            blas,
            scratch,
            attention,
            cache,
            specache,
            pos,
            rope_pos,
            dev_meta,
            rms_epsilon,
            attn_logit_softcap,
            attention.head_count,
            int8_decode,
            attn_ready,
        )?;
        if let Some(cap) = sidecar_capture
            && let Some(qsa) = attention.qsa_indexer.as_ref()
            && let Some(qs) = scratch.qsa.as_ref()
        {
            cap.capture_decode_qsa(cuda, index, pos, qsa, qs)?;
        }
    }
    if mamba_cfg.has_attn_out_scale() && !mamba_only {
        scale_f32_in_place_n(
            cuda,
            &mut scratch.proj,
            mamba_cfg.attn_out_scale,
            dims.hidden,
        )?;
    }
    if has_mamba && !mamba_only {
        let mamba_out = &scratch
            .mamba
            .as_ref()
            .ok_or_else(|| unsupported("missing Mamba scratch buffers"))?
            .out;
        add_vectors_n(cuda, &mut scratch.proj, mamba_out, dims.hidden)?;
    }
    drop(_n);
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::PostAttnResidual);
    let ffn_ready = ffn_quantised_width(layer, int8_decode);
    let _n = span!(
        cuda,
        Op::ResidualNorm,
        cost::residual_norm(dims.hidden, layer.post_attn_norm.is_some(), ffn_ready),
        "L{index} attn_residual_ffn_norm [1x{}]",
        dims.hidden
    );
    let (_, ffn_norm) = layer.single_norms()?;
    ResidualRmsNorm {
        x: &mut scratch.x,
        branch: Some(&scratch.proj),
        post_weight: layer.post_attn_norm.as_ref(),
        scale: residual_scale,
        norm_weight: ffn_norm,
        out: &mut scratch.norm,
        quant: ffn_ready.map(|cols| QuantTarget {
            xq: &mut scratch.x_quant,
            xs: &mut scratch.x_scale,
            cols,
        }),
        eps: rms_epsilon,
        n: dims.hidden,
        round_x: layer.round_bf16,
        round_norm: layer.round_bf16,
    }
    .run_with_post_eps(cuda, post_norm_eps)?;
    drop(_n);
    drop(_p);
    Ok(ffn_ready)
}

#[allow(clippy::too_many_arguments)]
fn run_host_dense_decode(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    layer: &DeviceLayer,
    host: &HostDenseFfn,
    index: usize,
    tail: &[DeviceLayer],
    hidden: usize,
    mode: Int8Decode,
) -> Result<(), DeviceError> {
    let _p = PhaseScope::new(cuda, Phase::Ffn);
    let _n = span!(
        cuda,
        Op::GateUp,
        Cost::traffic(0),
        "L{index} host_ffn [1x{hidden}]"
    );
    let mlp_gate_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_gate);
    let mlp_down_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_down);
    let Scratch {
        norm,
        proj,
        ffn_up,
        bf16_act,
        x_quant,
        x_scale,
        host_dense_decode,
        ..
    } = scratch;
    host_dense_decode.run_layer(
        cuda,
        blas,
        mode,
        host,
        index,
        tail,
        layer.ffn_activation,
        layer.round_bf16,
        mlp_gate_scale,
        mlp_down_scale,
        norm,
        proj,
        ffn_up,
        bf16_act,
        x_quant,
        x_scale,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_layer_ffn(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    layer: &mut DeviceLayer,
    tail: &[DeviceLayer],
    index: usize,
    dims: &Dims,
    int8_decode: Int8Decode,
    ffn_ready: Option<usize>,
    mut graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let _p = PhaseScope::new(cuda, Phase::Ffn);
    let _n = nvtx_range!("L{index} ffn_block [1x{}]", dims.hidden);
    if let DeviceFfn::HostDense(host) = &layer.ffn {
        return run_host_dense_decode(
            cuda,
            blas,
            scratch,
            layer,
            host,
            index,
            tail,
            dims.hidden,
            int8_decode,
        );
    }
    let mut ran_routed = false;
    match &mut layer.ffn {
        DeviceFfn::HostRouted(routed) => {
            let _r = span!(
                cuda,
                Op::RoutedFfn,
                Cost::traffic(0),
                "L{index} routed_ffn [1 row]"
            );
            let pre_quant = ffn_ready
                .filter(|&cols| cols == dims.hidden)
                .map(|_| (&scratch.x_quant, &scratch.x_scale));
            routed.run_with_shared_ready(
                cuda,
                blas,
                int8_decode,
                &scratch.norm,
                &mut scratch.proj,
                pre_quant,
                Some(&mut scratch.cold_stage),
            )?;
            ran_routed = true;
        }
        DeviceFfn::DeviceRouted(routed) => {
            let _r = span!(
                cuda,
                Op::RoutedFfn,
                Cost::traffic(0),
                "L{index} routed_ffn [1 row]"
            );
            let pre_quant_rht64 = ffn_ready == Some(encode_rht64_ready(dims.hidden));
            let pre_quant = (ffn_ready == Some(dims.hidden) || pre_quant_rht64)
                .then_some((&scratch.x_quant, &scratch.x_scale));
            routed.run_graphed_with_rht64(
                cuda,
                blas,
                int8_decode,
                index,
                &scratch.norm,
                &mut scratch.proj,
                pre_quant,
                pre_quant_rht64,
                graphs.as_deref_mut(),
            )?;
            ran_routed = true;
        }
        DeviceFfn::Dense(_) | DeviceFfn::HostDense(_) => {}
    }
    if !ran_routed {
        run_ffn(
            cuda,
            blas,
            scratch,
            layer,
            dims.hidden,
            int8_decode,
            ffn_ready,
            graphs,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_single_layer_segment(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    start_index: usize,
    kv: &mut [Option<DeviceKv>],
    scratch: &mut Scratch,
    pos: usize,
    rope_pos: usize,
    dims: &Dims,
    rms_epsilon: f32,
    post_norm_eps: f32,
    residual_scale: f32,
    attn_logit_softcap: f32,
    mamba_cfg: MambaRuntimeConfig,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    mut pending_residual: bool,
    initial_post_ffn: Option<&DeviceBuffer>,
) -> Result<(), DeviceError> {
    let mut attn_norm_done = false;
    let mut ready: Option<usize> = None;
    for offset in 0..layers.len() {
        let index = start_index + offset;
        let (head, tail) = layers.split_at_mut(offset + 1);
        let layer = &mut head[offset];
        let next = tail.first();
        let prev_post_ffn = if offset == 0 { initial_post_ffn } else { None };
        let ffn_ready = run_single_layer_pre_ffn(
            cuda,
            blas,
            layer,
            index,
            kv,
            None,
            scratch,
            pos,
            rope_pos,
            dims,
            rms_epsilon,
            post_norm_eps,
            residual_scale,
            attn_logit_softcap,
            mamba_cfg,
            int8_decode,
            dev_meta,
            None,
            pending_residual,
            prev_post_ffn,
            attn_norm_done,
            ready.take(),
            None,
        )?;
        pending_residual = false;
        attn_norm_done = false;

        run_single_layer_ffn(
            cuda,
            blas,
            scratch,
            layer,
            &[],
            index,
            dims,
            int8_decode,
            ffn_ready,
            None,
        )?;

        if let Some(next_layer) = next {
            ready = attn_quantised_width(next_layer, int8_decode);
            ResidualRmsNorm {
                x: &mut scratch.x,
                branch: Some(&scratch.proj),
                post_weight: layer.post_ffn_norm.as_ref(),
                scale: residual_scale,
                norm_weight: next_layer.single_norms()?.0,
                out: &mut scratch.norm,
                quant: ready.map(|cols| QuantTarget {
                    xq: &mut scratch.x_quant,
                    xs: &mut scratch.x_scale,
                    cols,
                }),
                eps: rms_epsilon,
                n: dims.hidden,
                round_x: false,
                round_norm: false,
            }
            .run_with_post_eps(cuda, post_norm_eps)?;
            attn_norm_done = true;
        }
    }
    Ok(())
}

/// Fills `row` with the embedding of `token`, widening BF16 and dequantizing
/// quantized tables.
pub(super) fn host_embedding_row(
    embedding: &Weight,
    token: u32,
    row: &mut Vec<f32>,
) -> Result<(), DeviceError> {
    let rows = embedding.rows();
    if token as usize >= rows {
        return Err(DeviceError::TokenOutOfRange { token, vocab: rows });
    }
    row.clear();
    row.resize(embedding.cols(), 0.0);
    match embedding {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
            copy_dense_row(mat, token as usize, row)
        }
        quantized => {
            let view = quant_view(quantized)?;
            dequantize_row(row, &view, token as usize)
                .map_err(|message| quant_error(quantized.name(), message))
        }
    }
}

/// `0` and `1` both mean "unscaled", as the engine's multipliers do.
pub(super) fn branch_scale(value: f32) -> f32 {
    if value == 0.0 { 1.0 } else { value }
}

pub(super) fn residual(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    branch: &mut DeviceBuffer,
    scale: f32,
) -> Result<(), DeviceError> {
    if scale != 1.0 {
        scale_f32_in_place(cuda, branch, scale)?;
    }
    add_vectors(cuda, x, branch)?;
    Ok(())
}

/// Converts the first `weight.cols` f32 activation elements into the shared
/// BF16 scratch the GEMM reads.
pub(super) fn convert_activation(
    cuda: &Cuda,
    bf16: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &Resident,
) -> Result<(), DeviceError> {
    if weight.cols > x.len() {
        return Err(shape(
            &weight.name,
            format!(
                "input has {} elements, weight has {} columns",
                x.len(),
                weight.cols
            ),
        ));
    }
    if weight.cols > bf16.len() {
        return Err(shape(
            &weight.name,
            format!(
                "activation scratch is {} elements, weight has {} columns",
                bf16.len(),
                weight.cols
            ),
        ));
    }
    convert_f32_to_bf16_n(cuda, bf16, x, weight.cols)?;
    Ok(())
}

/// `out = W * x` on whichever cached-int8 kernel the model selected.
///
/// [`Int8Decode::Fast`] quantizes `x` into the scratch block buffers first; a
/// matrix that is not a cached-int8 resident takes its usual path regardless,
/// so a k4/q4/bf16 model is unaffected by the option.
#[allow(clippy::too_many_arguments)]
pub(super) fn matvec_selected(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    weight: &Resident,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    matvec_selected_ready(
        cuda, blas, mode, weight, out, x, bf16, x_quant, x_scale, None,
    )
}

/// High-bit tag on `ready: Option<usize>` indicating that `(x_quant, x_scale)`
/// holds block-64 RHT-rotated int8 activations rather than plain spatial int8.
/// Plain consumers check `ready == Some(cols)` and never accept a tagged buffer.
const RHT64_READY_TAG: usize = 1usize << (usize::BITS - 1);

pub(super) fn encode_rht64_ready(cols: usize) -> usize {
    debug_assert_eq!(cols & RHT64_READY_TAG, 0);
    cols | RHT64_READY_TAG
}

fn is_rht64_ready(ready: Option<usize>, cols: usize, blocks_per_row: usize) -> bool {
    ready == Some(cols | RHT64_READY_TAG) && blocks_per_row == cols.div_ceil(32)
}

/// Width of an activation consumed by a block-64 RHT `RawTable` matvec
/// (`tc2`/`tc3`), or `None` for any non-RHT-64 weight or unaligned width.
pub(super) fn rht64_quantised_width(weight: &Resident) -> Option<usize> {
    let (_, _, bpr, format) = weight.raw_table()?;
    (format.wants_rht64() && weight.cols.is_multiple_of(64) && bpr == weight.cols.div_ceil(32))
        .then_some(weight.cols)
}

/// True when `weight` reads or overwrites plain (non-RHT-64) int8 activations
/// in `x_quant`/`x_scale` under `Int8Decode::Fast`.
fn uses_plain_x_quant(weight: &Resident) -> bool {
    weight.cached_int8().is_some()
        || weight.raw_k4().is_some()
        || weight.raw_k6().is_some()
        || weight.raw_aq4().is_some()
        || weight
            .raw_table()
            .is_some_and(|(_, _, _, format)| !format.wants_rht64())
}

/// Returns `Some(cols)` when every quantised weight in `weights` expects RHT-64
/// activations of width `cols` (and none reads or overwrites plain `x_quant`).
fn all_rht64_width<'a>(weights: impl IntoIterator<Item = &'a Resident>) -> Option<usize> {
    let mut cols: Option<usize> = None;
    for w in weights {
        if uses_plain_x_quant(w) {
            return None;
        }
        if let Some(w_cols) = rht64_quantised_width(w) {
            if let Some(prev) = cols {
                if prev != w_cols {
                    return None;
                }
            } else {
                cols = Some(w_cols);
            }
        }
    }
    cols
}

/// Width and RHT-64 flag a stream mixer should quantise for the attention or
/// recurrent block of `layer`. Returns `(Some(cols), true)` only when every
/// quantised consumer in the block wants RHT-64 (never on mixed-format layers).
pub(super) fn attn_stream_quant_spec(
    layer: &DeviceLayer,
    mode: Int8Decode,
) -> (Option<usize>, bool) {
    if mode != Int8Decode::Fast {
        return (None, false);
    }
    if let Some(cols) = attn_quantised_width(layer, mode) {
        return (Some(cols), false);
    }
    let rht_cols = if let Some(conv) = &layer.short_conv {
        rht64_quantised_width(&conv.in_proj)
    } else if let Some(dn) = &layer.delta_net {
        all_rht64_width([&dn.qkv_proj, &dn.z_proj, &dn.a_proj, &dn.b_proj])
    } else if let Some(m) = &layer.mamba {
        rht64_quantised_width(&m.in_proj)
    } else if let Some(attn) = &layer.attention {
        all_rht64_width(
            [
                Some(&attn.wq),
                attn.gate.as_ref(),
                attn.wk.as_ref(),
                attn.wv.as_ref(),
            ]
            .into_iter()
            .flatten(),
        )
    } else {
        None
    };
    (rht_cols, rht_cols.is_some())
}

/// Width and RHT-64 flag a stream mixer should quantise for the FFN of `layer`.
/// Enables RHT-64 fusion for dense RHT-64 FFNs and on-device RHT-64 table MoE
/// blocks (when no plain spatial `shared` expert already claims `ffn_quantised_width`).
pub(super) fn ffn_stream_quant_spec(
    layer: &DeviceLayer,
    mode: Int8Decode,
) -> (Option<usize>, bool) {
    if mode != Int8Decode::Fast {
        return (None, false);
    }
    if let Some(cols) = ffn_quantised_width(layer, mode) {
        return (Some(cols), false);
    }
    let rht_cols = match &layer.ffn {
        DeviceFfn::Dense(dense) => all_rht64_width([&dense.up, &dense.gate]),
        DeviceFfn::DeviceRouted(routed) => match routed.as_ref() {
            DeviceRoutedFfn::Table(table)
                if table.experts.gate_up_wants_rht64()
                    && table.experts.hidden().is_multiple_of(64) =>
            {
                Some(table.experts.hidden())
            }
            _ => None,
        },
        DeviceFfn::HostRouted(_) | DeviceFfn::HostDense(_) => None,
    };
    (rht_cols, rht_cols.is_some())
}

/// Width of the activation a quantised decode matvec on `weight` quantizes, or
/// `None` when the matvec reads f32 activations or its blocks do not tile the
/// row as a norm kernel would write them.
pub(super) fn quantised_width(weight: &Resident) -> Option<usize> {
    let bpr = weight
        .cached_int8()
        .map(|(_, _, bpr)| bpr)
        .or_else(|| weight.raw_k4().map(|(_, _, _, bpr)| bpr))
        .or_else(|| weight.raw_k6().map(|(_, _, _, bpr)| bpr))
        .or_else(|| weight.raw_aq4().map(|(_, _, _, bpr, _, _)| bpr))
        .or_else(|| {
            weight
                .raw_table()
                .filter(|(_, _, _, format)| !format.wants_rht64())
                .map(|(_, _, bpr, _)| bpr)
        })?;
    (bpr == weight.cols.div_ceil(32)).then_some(weight.cols)
}

fn shared_ffn_quantised_width(shared: &DeviceSharedFfn) -> Option<usize> {
    let w = quantised_width(&shared.up)?;
    let up_rht = shared
        .up
        .raw_table()
        .is_some_and(|(_, _, _, f)| f.wants_rht64());
    let gate_rht = shared
        .gate
        .raw_table()
        .is_some_and(|(_, _, _, f)| f.wants_rht64());
    (!up_rht && !gate_rht && quantised_width(&shared.gate) == Some(w)).then_some(w)
}

/// Width a norm should quantize for the attention block of `layer`, when the
/// block's first matvec reads quantized activations. The DeltaNet block
/// quantizes inside its own helper.
/// Width a norm should quantize for the attention or recurrent block of `layer`.
pub(super) fn attn_quantised_width(layer: &DeviceLayer, mode: Int8Decode) -> Option<usize> {
    if mode != Int8Decode::Fast {
        return None;
    }
    if let Some(conv) = &layer.short_conv {
        return quantised_width(&conv.in_proj);
    }
    if let Some(dn) = &layer.delta_net {
        return quantised_width(&dn.qkv_proj);
    }
    if let Some(m) = &layer.mamba {
        return quantised_width(&m.in_proj);
    }
    quantised_width(&layer.attention.as_ref()?.wq)
}

/// Width a norm should quantize for the FFN of `layer`. Native NVFP4/MXFP8
/// routed FFNs read `f32`; dense and table-quantized (`nq4`/`tq`) routed FFNs
/// read `int8` blocks.
pub(super) fn ffn_quantised_width(layer: &DeviceLayer, mode: Int8Decode) -> Option<usize> {
    if mode != Int8Decode::Fast {
        return None;
    }
    match &layer.ffn {
        DeviceFfn::Dense(dense) => quantised_width(&dense.up),
        DeviceFfn::DeviceRouted(routed) => match routed.as_ref() {
            DeviceRoutedFfn::Table(table) => {
                if !table.experts.gate_up_wants_rht64() {
                    Some(table.experts.hidden())
                } else {
                    table.shared.as_ref().and_then(shared_ffn_quantised_width)
                }
            }
            DeviceRoutedFfn::Native(_) => None,
            DeviceRoutedFfn::ResidentSeparate(sep) => sep
                .experts
                .first()
                .and_then(|e| quantised_width(&e.up))
                .or_else(|| sep.shared.as_ref().and_then(shared_ffn_quantised_width)),
        },
        DeviceFfn::HostRouted(host) => {
            let shared_wants = host
                .gpu_shared
                .as_ref()
                .and_then(shared_ffn_quantised_width);
            let pool_wants = host.pool.as_ref().and_then(|pool| {
                (!pool.table.layout().gate_up_wants_rht64()).then_some(host.hidden)
            });
            shared_wants.or(pool_wants)
        }
        DeviceFfn::HostDense(_) => None,
    }
}

/// Width the output norm should quantize for the vocabulary projection.
pub(super) fn lm_head_quantised_width(output: &Resident, mode: Int8Decode) -> Option<usize> {
    (mode == Int8Decode::Fast)
        .then(|| quantised_width(output))
        .flatten()
}

/// Width the output norm should quantize when an optional 2-bit LM head screen
/// may handle the vocabulary projection. Screening always consumes int8
/// activation blocks (even for a dense BF16 head).
pub(super) fn lm_head_quantised_width_for_screen(
    output: &Resident,
    mode: Int8Decode,
    screen: Option<(&LmHeadScreen, bool)>,
) -> Option<usize> {
    if screen.is_some() {
        return Some(output.cols);
    }
    lm_head_quantised_width(output, mode)
}

/// Runs the final vocabulary projection or, when `screen` is active with a
/// positive logit scale, the two-stage 2-bit screener (into `scratch.argmax_idx`
/// when `emit_topk == false`, or into `screen`'s internal top-k buffer when
/// `emit_topk == true`). Returns `true` when the screener handled the head.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_lm_head(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    output: &Resident,
    screen: Option<(&LmHeadScreen, bool)>,
    scratch: &mut Scratch,
    lm_ready: Option<usize>,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
) -> Result<bool, DeviceError> {
    let scale = branch_scale(lm_head_multiplier);
    if let Some((screen, emit_topk)) = screen
        && scale > 0.0
    {
        let _p = PhaseScope::new(cuda, Phase::LmHead);
        let _n = span!(
            cuda,
            Op::LmHead,
            cost::lm_head_screen(screen),
            "lm_head_screen [1x{}->{}]",
            output.cols,
            screen.rows()
        );
        quantise_x(
            cuda,
            lm_ready,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            &scratch.norm,
            output.cols,
            output.cols / 32,
        )?;
        let out_id = (!emit_topk).then_some(&mut scratch.argmax_idx);
        match output.layout {
            ResidentLayout::CachedInt8 { blocks_per_row } => {
                let (q, scales, _) = output
                    .cached_int8()
                    .ok_or_else(|| shape(&output.name, "missing cached int8 scales"))?;
                screen.screen_q8(
                    cuda,
                    q,
                    scales,
                    blocks_per_row,
                    &scratch.x_quant,
                    &scratch.x_scale,
                    scale,
                    final_logit_softcap,
                    out_id,
                )?;
            }
            ResidentLayout::RawK4 { blocks_per_row } => {
                let (q, super_scales, sub_scales, _) = output
                    .raw_k4()
                    .ok_or_else(|| shape(&output.name, "missing raw k4 scales"))?;
                screen.screen_k4(
                    cuda,
                    q,
                    super_scales,
                    sub_scales,
                    blocks_per_row,
                    &scratch.x_quant,
                    &scratch.x_scale,
                    scale,
                    final_logit_softcap,
                    out_id,
                )?;
            }
            ResidentLayout::RawK6 { blocks_per_row } => {
                let (q, super_scales, sub_scales, _) = output
                    .raw_k6()
                    .ok_or_else(|| shape(&output.name, "missing raw k6 scales"))?;
                screen.screen_k6(
                    cuda,
                    q,
                    super_scales,
                    sub_scales,
                    blocks_per_row,
                    &scratch.x_quant,
                    &scratch.x_scale,
                    scale,
                    final_logit_softcap,
                    out_id,
                )?;
            }
            ResidentLayout::RawTable {
                blocks_per_row,
                format: TableFormat::Nq4 { group },
            } => {
                let (q, scales, _, _) = output
                    .raw_table()
                    .ok_or_else(|| shape(&output.name, "missing raw table scales"))?;
                let groups_per_row = output.cols.div_ceil(group);
                screen.screen_nq4(
                    cuda,
                    q,
                    scales,
                    blocks_per_row,
                    groups_per_row,
                    group,
                    &scratch.x_quant,
                    &scratch.x_scale,
                    scale,
                    final_logit_softcap,
                    out_id,
                )?;
            }
            ResidentLayout::RawAq4 {
                blocks_per_row,
                group,
                form,
            } => {
                let (codes, scales, bias, _, _, _) = output
                    .raw_aq4()
                    .ok_or_else(|| shape(&output.name, "missing raw aq4 scales/bias"))?;
                let groups_per_row = output.cols.div_ceil(group);
                screen.screen_aq4(
                    cuda,
                    codes,
                    scales,
                    bias,
                    blocks_per_row,
                    groups_per_row,
                    group,
                    form,
                    &scratch.x_quant,
                    &scratch.x_scale,
                    scale,
                    final_logit_softcap,
                    out_id,
                )?;
            }
            ResidentLayout::DenseBf16 => {
                screen.screen_bf16(
                    cuda,
                    &output.buffers.primary,
                    output.stride,
                    &scratch.norm,
                    &scratch.x_quant,
                    &scratch.x_scale,
                    scale,
                    final_logit_softcap,
                    out_id,
                )?;
            }
            _ => {
                return Err(unsupported(format!(
                    "lm_head screen does not support layout {:?}",
                    output.layout
                )));
            }
        }
        return Ok(true);
    }

    let _p = PhaseScope::new(cuda, Phase::LmHead);
    let _n = span!(
        cuda,
        Op::LmHead,
        cost::matvec(output),
        "lm_head [1x{}->{}]",
        output.cols,
        output.rows
    );
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        output,
        &mut scratch.logits,
        &scratch.norm,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        lm_ready,
    )?;
    if scale != 1.0 {
        scale_f32_in_place(cuda, &mut scratch.logits, scale)?;
    }
    if final_logit_softcap > 0.0 {
        logit_softcap(cuda, &mut scratch.logits, final_logit_softcap)?;
    }
    Ok(false)
}

/// Quantizes `x` for a decode matvec, unless `ready` says a fused kernel already
/// left the blocks of a `cols`-wide activation in `x_quant` and `x_scale`.
pub(super) fn quantise_x(
    cuda: &Cuda,
    ready: Option<usize>,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    x: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    if ready == Some(cols) && blocks_per_row == cols.div_ceil(32) {
        return Ok(());
    }
    quant_decode_quantize_x(cuda, x_quant, x_scale, x, cols, blocks_per_row)
}

/// [`matvec_selected`] where `ready` is the width of an activation already
/// quantized into `x_quant` and `x_scale`.
#[allow(clippy::too_many_arguments)]
pub(super) fn matvec_selected_ready(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    weight: &Resident,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    mantle_engine::profile::mark(Phase::Matvec);
    if mode == Int8Decode::Fast {
        if let Some((q, scales, blocks_per_row)) = weight.cached_int8() {
            quantise_x(
                cuda,
                ready,
                x_quant,
                x_scale,
                x,
                weight.cols,
                blocks_per_row,
            )?;
            quant_decode_dp4a(
                cuda,
                q,
                scales,
                x_quant,
                x_scale,
                out,
                weight.rows,
                blocks_per_row,
                weight.cols,
            )?;
            return Ok(());
        }
        if let Some((q, super_scales, sub_scales, blocks_per_row)) = weight.raw_k4() {
            quantise_x(
                cuda,
                ready,
                x_quant,
                x_scale,
                x,
                weight.cols,
                blocks_per_row,
            )?;
            quant_decode_k4_dp4a(
                cuda,
                q,
                super_scales,
                sub_scales,
                x_quant,
                x_scale,
                out,
                weight.rows,
                blocks_per_row,
                weight.cols,
            )?;
            return Ok(());
        }
        if let Some((q, super_scales, sub_scales, blocks_per_row)) = weight.raw_k6() {
            quantise_x(
                cuda,
                ready,
                x_quant,
                x_scale,
                x,
                weight.cols,
                blocks_per_row,
            )?;
            quant_decode_k6_dp4a(
                cuda,
                q,
                super_scales,
                sub_scales,
                x_quant,
                x_scale,
                out,
                weight.rows,
                blocks_per_row,
                weight.cols,
            )?;
            return Ok(());
        }
        if let Some((codes, scales, bias, blocks_per_row, group, form)) = weight.raw_aq4() {
            quantise_x(
                cuda,
                ready,
                x_quant,
                x_scale,
                x,
                weight.cols,
                blocks_per_row,
            )?;
            aq_matvec_multi_split(
                cuda,
                &mut [AqSegment {
                    codes,
                    scales,
                    bias,
                    y: out,
                    rows: weight.rows,
                }],
                None,
                x_quant,
                x_scale,
                weight.cols,
                blocks_per_row,
                group,
                form,
            )?;
            return Ok(());
        }
        if let Some((q, scales, blocks_per_row, format)) = weight.raw_table() {
            if format.wants_rht64() {
                if !is_rht64_ready(ready, weight.cols, blocks_per_row) {
                    quant_decode_quantize_x_rht64(
                        cuda,
                        x_quant,
                        x_scale,
                        x,
                        weight.cols,
                        blocks_per_row,
                    )?;
                }
            } else {
                quantise_x(
                    cuda,
                    ready,
                    x_quant,
                    x_scale,
                    x,
                    weight.cols,
                    blocks_per_row,
                )?;
            }
            quant_decode_table_dp4a_multi(
                cuda,
                &mut [QuantTableSegment {
                    q,
                    scales,
                    format,
                    y: out,
                    rows: weight.rows,
                }],
                x_quant,
                x_scale,
                weight.cols,
                blocks_per_row,
            )?;
            return Ok(());
        }
    }
    weight.matvec(cuda, blas, out, x, bf16)
}

/// Checks whether `pairs` (`min_len..=6`) can run as one fused DP4A
/// multi-segment launch, returning `(cols, blocks_per_row)`.
fn dp4a_group_spec_min(
    mode: Int8Decode,
    pairs: &[(&Resident, &mut DeviceBuffer)],
    min_len: usize,
) -> Option<(usize, usize)> {
    if mode != Int8Decode::Fast || pairs.len() < min_len || pairs.len() > 6 {
        return None;
    }
    let cols = pairs[0].0.cols;
    let tag = pairs[0].0.layout.tag();
    let bpr = pairs[0].0.layout.blocks_per_row()?;
    let supported = pairs[0].0.cached_int8().is_some()
        || pairs[0].0.raw_k4().is_some()
        || pairs[0].0.raw_k6().is_some()
        || pairs[0].0.raw_table().is_some()
        || pairs[0].0.raw_aq4().is_some();
    if !supported
        || !pairs.iter().all(|(w, _)| {
            w.cols == cols && w.layout.tag() == tag && w.layout.blocks_per_row() == Some(bpr)
        })
    {
        return None;
    }
    if let Some((_, _, _, _, group0, form0)) = pairs[0].0.raw_aq4()
        && !pairs.iter().all(|(w, _)| {
            w.raw_aq4()
                .is_some_and(|(_, _, _, _, g, f)| g == group0 && f == form0)
        })
    {
        return None;
    }
    Some((cols, bpr))
}

/// Dispatches compatible cached-int8, raw-K4, raw-K6, or raw level-table
/// matrices sharing an already-quantized `(x_quant, x_scale)` activation in
/// one launch, optionally splitting segment 0 into `(y, gate)` inline.
fn try_dp4a_group_with_split(
    cuda: &Cuda,
    mode: Int8Decode,
    pairs: &mut [(&Resident, &mut DeviceBuffer)],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    x_quant: &DeviceBuffer,
    x_scale: &DeviceBuffer,
) -> Result<bool, DeviceError> {
    let min_len = if split_q_gate.is_some() { 1 } else { 2 };
    let Some((cols, bpr)) = dp4a_group_spec_min(mode, pairs, min_len) else {
        return Ok(false);
    };
    mantle_engine::profile::mark(Phase::MatvecGroup);
    if pairs[0].0.cached_int8().is_some() {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (q, scales, _) = w.cached_int8().expect("checked above");
            segments.push(QuantSegment {
                q,
                scales,
                y,
                rows: w.rows,
            });
        }
        quant_decode_dp4a_multi_split(
            cuda,
            &mut segments,
            split_q_gate,
            x_quant,
            x_scale,
            cols,
            bpr,
        )?;
    } else if pairs[0].0.raw_k4().is_some() {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (q, super_scales, sub_scales, _) = w.raw_k4().expect("checked above");
            segments.push(QuantK4Segment {
                q,
                super_scales,
                sub_scales,
                y,
                rows: w.rows,
            });
        }
        quant_decode_k4_dp4a_multi_split(
            cuda,
            &mut segments,
            split_q_gate,
            x_quant,
            x_scale,
            cols,
            bpr,
        )?;
    } else if pairs[0].0.raw_k6().is_some() {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (q, super_scales, sub_scales, _) = w.raw_k6().expect("checked above");
            segments.push(QuantK4Segment {
                q,
                super_scales,
                sub_scales,
                y,
                rows: w.rows,
            });
        }
        quant_decode_k6_dp4a_multi_split(
            cuda,
            &mut segments,
            split_q_gate,
            x_quant,
            x_scale,
            cols,
            bpr,
        )?;
    } else if let Some((_, _, _, _, group, form)) = pairs[0].0.raw_aq4() {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (codes, scales, bias, _, _, _) = w.raw_aq4().expect("checked above");
            segments.push(AqSegment {
                codes,
                scales,
                bias,
                y,
                rows: w.rows,
            });
        }
        aq_matvec_multi_split(
            cuda,
            &mut segments,
            split_q_gate,
            x_quant,
            x_scale,
            cols,
            bpr,
            group,
            form,
        )?;
    } else {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (q, scales, _, format) = w.raw_table().expect("checked above");
            segments.push(QuantTableSegment {
                q,
                scales,
                format,
                y,
                rows: w.rows,
            });
        }
        quant_decode_table_dp4a_multi_split(
            cuda,
            &mut segments,
            split_q_gate,
            x_quant,
            x_scale,
            cols,
            bpr,
        )?;
    }
    Ok(true)
}

/// Dispatches 2..=6 compatible cached-int8, raw-K4, raw-K6, or raw level-table
/// matrices sharing an already-quantized `(x_quant, x_scale)` activation in
/// one launch.
pub(super) fn try_dp4a_group_with(
    cuda: &Cuda,
    mode: Int8Decode,
    pairs: &mut [(&Resident, &mut DeviceBuffer)],
    x_quant: &DeviceBuffer,
    x_scale: &DeviceBuffer,
) -> Result<bool, DeviceError> {
    try_dp4a_group_with_split(cuda, mode, pairs, None, x_quant, x_scale)
}

/// Fuses 2..=6 (or 1..=6 when splitting segment 0 into `(y, gate)`) compatible
/// DP4A matrices sharing one activation into a single launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_dp4a_group_split(
    cuda: &Cuda,
    mode: Int8Decode,
    pairs: &mut [(&Resident, &mut DeviceBuffer)],
    split_q_gate: Option<(&mut DeviceBuffer, usize)>,
    x: &DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    ready: Option<usize>,
) -> Result<bool, DeviceError> {
    let min_len = if split_q_gate.is_some() { 1 } else { 2 };
    let Some((cols, bpr)) = dp4a_group_spec_min(mode, pairs, min_len) else {
        return Ok(false);
    };
    let wants_rht64 = pairs[0]
        .0
        .raw_table()
        .is_some_and(|(_, _, _, format)| format.wants_rht64());
    if wants_rht64 {
        if !is_rht64_ready(ready, cols, bpr) {
            quant_decode_quantize_x_rht64(cuda, x_quant, x_scale, x, cols, bpr)?;
        }
    } else {
        quantise_x(cuda, ready, x_quant, x_scale, x, cols, bpr)?;
    }
    try_dp4a_group_with_split(cuda, mode, pairs, split_q_gate, x_quant, x_scale)
}

/// Fuses 2..=6 cached-int8, raw-K4, or raw level-table matrices sharing one
/// activation into a single DP4A launch.
pub(super) fn try_dp4a_group(
    cuda: &Cuda,
    mode: Int8Decode,
    pairs: &mut [(&Resident, &mut DeviceBuffer)],
    x: &DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    ready: Option<usize>,
) -> Result<bool, DeviceError> {
    try_dp4a_group_split(cuda, mode, pairs, None, x, x_quant, x_scale, ready)
}

/// The feed-forward half of one layer: up, gate, gated activation, down.
///
/// A Gemma 4 block rounds both projections to BF16 before the activation, the
/// activation product, and the down projection, as the reference's
/// `roundedDenseFFN` does.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_ffn(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    layer: &DeviceLayer,
    hidden: usize,
    mode: Int8Decode,
    ready: Option<usize>,
    graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    if let DeviceFfn::HostDense(host) = &layer.ffn {
        let _p = PhaseScope::new(cuda, Phase::Ffn);
        let _n = span!(
            cuda,
            Op::GateUp,
            Cost::traffic(0),
            "L{} host_ffn [1x{hidden}]",
            nvtx::layer()
        );
        let mlp_gate_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_gate);
        let mlp_down_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_down);
        return host.run_single_scaled(
            cuda,
            &scratch.norm,
            &mut scratch.proj,
            layer.ffn_activation,
            layer.round_bf16,
            mlp_gate_scale,
            mlp_down_scale,
        );
    }
    if let Some(graphs) = graphs
        && let Some(key) = ffn_graph_key(layer, scratch, hidden, mode, ready)
    {
        return graphs.run(cuda, key, |cuda| {
            run_ffn(cuda, blas, scratch, layer, hidden, mode, ready, None)
        });
    }

    let ffn = layer
        .ffn
        .dense()
        .ok_or_else(|| shape("ffn", "a host-routed layer has no device FFN"))?;
    let up = &ffn.up;
    let gate = &ffn.gate;
    let width = ffn.width;
    let _p = PhaseScope::new(cuda, Phase::GateUp);
    let _n = span!(
        cuda,
        Op::GateUp,
        cost::matvec(up).plus(cost::matvec(gate)),
        "L{} gate_up [1x{hidden}->{width}]",
        nvtx::layer()
    );
    let fused = up
        .cached_int8()
        .zip(gate.cached_int8())
        .filter(|((_, _, up_bpr), (_, _, gate_bpr))| up.cols == gate.cols && up_bpr == gate_bpr);

    if let Some(((up_q, up_scales, bpr), (gate_q, gate_scales, _))) = fused {
        let mut segments = [
            QuantSegment {
                q: up_q,
                scales: up_scales,
                y: &mut scratch.ffn_up,
                rows: up.rows,
            },
            QuantSegment {
                q: gate_q,
                scales: gate_scales,
                y: &mut scratch.ffn_gate,
                rows: gate.rows,
            },
        ];
        if mode == Int8Decode::Fast {
            quantise_x(
                cuda,
                ready,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                &scratch.norm,
                up.cols,
                bpr,
            )?;
            mantle_engine::profile::mark(Phase::MatvecGroup);
            quant_decode_dp4a_multi(
                cuda,
                &mut segments,
                &scratch.x_quant,
                &scratch.x_scale,
                up.cols,
                bpr,
            )?;
        } else {
            quant_matvec_int8_blocks_multi(
                cuda,
                &mut segments,
                &scratch.norm,
                None,
                QuantActivation::None,
                up.cols,
                bpr,
            )?;
        }
    } else if try_dp4a_group(
        cuda,
        mode,
        &mut [(up, &mut scratch.ffn_up), (gate, &mut scratch.ffn_gate)],
        &scratch.norm,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        ready,
    )? {
        // Fused raw-K4 up|gate launch already wrote both outputs.
    } else {
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            up,
            &mut scratch.ffn_up,
            &scratch.norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            ready,
        )?;
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            gate,
            &mut scratch.ffn_gate,
            &scratch.norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            ready,
        )?;
    }

    if layer.round_bf16 {
        round_bf16_n(cuda, &mut scratch.ffn_up, width)?;
        round_bf16_n(cuda, &mut scratch.ffn_gate, width)?;
    }
    if let Some(m) = &layer.mamba
        && m.controls.mlp_gate != 1.0
    {
        scale_f32_in_place_n(cuda, &mut scratch.ffn_gate, m.controls.mlp_gate, width)?;
    }
    drop(_n);
    drop(_p);

    // The down projection quantizes the activation it reads, so the quantise
    // rides in the activation kernel. A Gemma 4 block rounds in between and
    // keeps the separate steps.
    let fused_quant = (mode == Int8Decode::Fast
        && !layer.round_bf16
        && quantised_width(&ffn.down) == Some(width))
    .then_some(width);
    let _p = PhaseScope::new(cuda, Phase::FfnAct);
    let _n = span!(
        cuda,
        if fused_quant.is_some() {
            Op::ActivationQuant
        } else {
            Op::Activation
        },
        cost::elementwise(width, 3).plus(if fused_quant.is_some() {
            Cost::quantize_activations(1, width)
        } else {
            Cost::traffic(0)
        }),
        "L{} ffn_act [{width}]",
        nvtx::layer()
    );
    if fused_quant.is_some() {
        act_mul_quantize(
            cuda,
            match layer.ffn_activation {
                FfnActivation::Silu => GatedActivation::Silu,
                FfnActivation::Gelu => GatedActivation::Gelu,
            },
            &mut scratch.ffn_act,
            &scratch.ffn_gate,
            &scratch.ffn_up,
            QuantTarget {
                xq: &mut scratch.act_quant,
                xs: &mut scratch.act_scale,
                cols: width,
            },
            width,
        )?;
    } else {
        apply_activation_mul(
            cuda,
            layer.ffn_activation,
            &mut scratch.ffn_act,
            &scratch.ffn_gate,
            &scratch.ffn_up,
            width,
        )?;
        if layer.round_bf16 {
            round_bf16_n(cuda, &mut scratch.ffn_act, width)?;
        }
    }
    drop(_n);
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::Down);
    let _n = span!(
        cuda,
        Op::Down,
        cost::matvec(&ffn.down),
        "L{} down [1x{width}->{hidden}]",
        nvtx::layer()
    );
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &ffn.down,
        &mut scratch.proj,
        &scratch.ffn_act,
        &mut scratch.bf16_act,
        &mut scratch.act_quant,
        &mut scratch.act_scale,
        fused_quant,
    )?;
    if layer.round_bf16 {
        round_bf16_n(cuda, &mut scratch.proj, hidden)?;
    }
    if let Some(m) = &layer.mamba
        && m.controls.mlp_down != 1.0
    {
        scale_f32_in_place_n(cuda, &mut scratch.proj, m.controls.mlp_down, hidden)?;
    }
    drop(_n);
    drop(_p);
    Ok(())
}

/// BF16-rounded dense (non-MoE) FFN block: the rounded dense FFN, its residual,
/// the per-layer input residual, and the layer scale.
///
/// Every step rounds to BF16 where the reference does, and the residual uses
/// the reference's unit scale rather than `residual_scale`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_rounded_ffn_block(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    layer: &DeviceLayer,
    tail: &[DeviceLayer],
    per_layer: Option<&DevicePerLayerInputs>,
    index: usize,
    dims: &Dims,
    eps: f32,
    post_eps: f32,
    mode: Int8Decode,
    ready: Option<usize>,
    graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let hidden = dims.hidden;
    if let DeviceFfn::HostDense(host) = &layer.ffn {
        run_host_dense_decode(cuda, blas, scratch, layer, host, index, tail, hidden, mode)?;
    } else {
        run_ffn(cuda, blas, scratch, layer, hidden, mode, ready, graphs)?;
    }

    // Round the branch output, then its post-FFN norm when the layer has one,
    // and round the update as the reference does.
    let span = span!(
        cuda,
        Op::Residual,
        cost::residual(hidden, layer.post_ffn_norm.is_some()),
        "L{index} ffn_residual [1x{hidden}]"
    );
    if let Some(post) = &layer.post_ffn_norm {
        rmsnorm(cuda, &mut scratch.norm, &scratch.proj, post, post_eps)?;
        round_bf16_n(cuda, &mut scratch.norm, hidden)?;
        residual(cuda, &mut scratch.x, &mut scratch.norm, 1.0)?;
    } else {
        residual(cuda, &mut scratch.x, &mut scratch.proj, 1.0)?;
    }
    round_bf16_n(cuda, &mut scratch.x, hidden)?;
    drop(span);

    // Per-layer input residual: gate the rounded residual stream, multiply by
    // this layer's per-layer input, project back, norm, add, round.
    if let (Some(ple), Some(per_layer), Some(ple_input), Some(slice)) = (
        &layer.ple,
        per_layer,
        &scratch.ple_input,
        &mut scratch.ple_slice,
    ) {
        let width = per_layer.hidden_size;
        let start = index * width;
        let _ple_span = span!(
            cuda,
            Op::PerLayerInputs,
            cost::matvec(&ple.input_gate).plus(cost::matvec(&ple.projection)),
            "L{index} per_layer_input [1x{width}]"
        );
        scratch
            .x
            .copy_device_range(cuda, &scratch.norm2, 0, &scratch.x, 0, hidden)?;
        round_bf16_n(cuda, &mut scratch.norm2, hidden)?;
        matvec_selected(
            cuda,
            blas,
            mode,
            &ple.input_gate,
            &mut scratch.ffn_gate,
            &scratch.norm2,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        round_bf16_n(cuda, &mut scratch.ffn_gate, width)?;
        ple_input.copy_device_range(cuda, slice, 0, ple_input, start, width)?;
        apply_activation_mul(
            cuda,
            layer.ffn_activation,
            &mut scratch.ffn_act,
            &scratch.ffn_gate,
            slice,
            width,
        )?;
        round_bf16_n(cuda, &mut scratch.ffn_act, width)?;
        matvec_selected(
            cuda,
            blas,
            mode,
            &ple.projection,
            &mut scratch.proj,
            &scratch.ffn_act,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        round_bf16_n(cuda, &mut scratch.proj, hidden)?;
        rmsnorm(cuda, &mut scratch.norm, &scratch.proj, &ple.post_norm, eps)?;
        round_bf16_n(cuda, &mut scratch.norm, hidden)?;
        residual(cuda, &mut scratch.x, &mut scratch.norm, 1.0)?;
        round_bf16_n(cuda, &mut scratch.x, hidden)?;
    }

    if layer.layer_scale != 0.0 && layer.layer_scale != 1.0 {
        scale_f32_in_place_n(cuda, &mut scratch.x, layer.layer_scale, hidden)?;
        round_bf16_n(cuda, &mut scratch.x, hidden)?;
    }
    Ok(())
}

/// Times one phase group in device time, into the engine's shared counters.
///
/// Every device call is asynchronous, so a scope that wrapped only the launches
/// would measure the enqueue rather than the kernels. This syncs at both ends
/// instead: a `MANTLE_PROFILE=1` run reports kernel time, and a production run
/// pays one branch and no sync at all.
///
/// The table is the one `mantle_engine::profile::dump` prints, so device and CPU
/// phases read the same way.
pub(super) struct PhaseScope<'a> {
    pub(super) cuda: &'a Cuda,
    pub(super) guard: Option<mantle_engine::profile::Guard>,
}

impl<'a> PhaseScope<'a> {
    pub(super) fn new(cuda: &'a Cuda, phase: Phase) -> Self {
        let guard = if mantle_engine::profile::enabled() {
            // A sync failure surfaces on the next device call, which cannot
            // swallow it; a diagnostic scope must not invent an error path.
            let _ = cuda.synchronize();
            mantle_engine::profile::scope(phase)
        } else {
            None
        };
        Self { cuda, guard }
    }
}

impl Drop for PhaseScope<'_> {
    fn drop(&mut self) {
        if let Some(guard) = self.guard.take() {
            let _ = self.cuda.synchronize();
            drop(guard);
        }
    }
}
