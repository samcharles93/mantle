//! Weight and shape validation performed once at model load.

use super::{
    Dims, ForwardError, GdpDims, MambaDims, ZayaDims, moe_quant_scratch, moe_scratch_widths,
    shape_error, streams, unsupported,
};

use mantle_kernels::cpu;
use mantle_kernels::gemm::layout::{is_packed4_dtype, quant_layout};
use mcf::DType;

use crate::runtime::{
    CcaLayer, DeltaNetLayer, GdpLayer, Instance, Layer, LinearBias, LoadedVec, MambaLayer,
    StackedMat, Weight, ZayaMoeLayer,
};

/// Dimensions accumulated while checking every layer, and the quant scratch
/// the widest projection needs.
struct Validator<'a> {
    instance: &'a Instance,
    hidden: usize,
    quant_blocks: usize,
    max_ffn: usize,
    max_head_dim: usize,
    delta_conv: usize,
    delta_value: usize,
    delta_head: usize,
    mamba: MambaDims,
    zaya: ZayaDims,
    gdp: GdpDims,
    has_latent_loop: bool,
}

impl<'a> Validator<'a> {
    fn new(instance: &'a Instance) -> Self {
        Self {
            instance,
            hidden: instance.config.embedding_length,
            quant_blocks: 0,
            max_ffn: 0,
            max_head_dim: 0,
            delta_conv: 0,
            delta_value: 0,
            delta_head: 0,
            mamba: MambaDims::default(),
            zaya: ZayaDims::default(),
            gdp: GdpDims::default(),
            has_latent_loop: instance.config.latent_loop.is_some(),
        }
    }

    fn track(&mut self, weight: &Weight) -> Result<(), ForwardError> {
        self.quant_blocks = self.quant_blocks.max(quant_blocks_of(weight)?);
        Ok(())
    }

    fn track_weights<'w>(
        &mut self,
        weights: impl IntoIterator<Item = &'w Weight>,
    ) -> Result<(), ForwardError> {
        for weight in weights {
            self.track(weight)?;
        }
        Ok(())
    }

    fn track_stacked(&mut self, mat: &StackedMat) -> Result<(), ForwardError> {
        self.quant_blocks = self.quant_blocks.max(stacked_quant_blocks(mat)?);
        Ok(())
    }

    fn linear_bias(
        &mut self,
        lb: &LinearBias,
        rows: usize,
        cols: usize,
        what: &str,
    ) -> Result<(), ForwardError> {
        check_linear_bias(lb, rows, cols, what, &mut self.quant_blocks)
    }

    fn validate_input_and_latent_loop(&mut self) -> Result<(), ForwardError> {
        let instance = self.instance;
        let hidden = self.hidden;
        if let Some(affine) = &instance.input_affine {
            check_vec(&affine.scale, hidden, "input_hidden_states_scale")?;
            check_vec(&affine.bias, hidden, "input_hidden_states_bias")?;
        }
        let Some(lp_cfg) = &instance.config.latent_loop else {
            return Ok(());
        };
        let lp = instance
            .latent_loop
            .as_ref()
            .ok_or_else(|| shape_error("latent_loop", "missing model-level latent-loop weights"))?;
        let lc_dim = lp_cfg.cond_hidden_size;
        if lc_dim == 0 || !lc_dim.is_multiple_of(2) || lp_cfg.max_loops == 0 {
            return Err(shape_error(
                "latent_loop",
                "invalid latent-loop conditioning dimensions",
            ));
        }
        let split_sum = lp_cfg.n_input_layers + lp_cfg.n_recurrent_layers + lp_cfg.n_output_layers;
        if split_sum != instance.layers.len() {
            return Err(shape_error(
                "latent_loop",
                format!(
                    "stage split {split_sum} != layer count {}",
                    instance.layers.len()
                ),
            ));
        }
        self.linear_bias(
            &lp.conditioner.mlp_0,
            lc_dim,
            2 * lc_dim,
            "loop conditioner mlp_0",
        )?;
        self.linear_bias(
            &lp.conditioner.mlp_2,
            lc_dim,
            lc_dim,
            "loop conditioner mlp_2",
        )?;
        check_vec(&lp.seam.entry_norm, hidden, "loop seam entry_norm")?;
        self.linear_bias(
            &lp.seam.entry_gamma,
            hidden,
            lc_dim,
            "loop seam entry_gamma",
        )?;
        self.linear_bias(&lp.seam.entry_beta, hidden, lc_dim, "loop seam entry_beta")?;
        if let Some(mix) = &lp.seam.input_mix {
            self.linear_bias(mix, hidden, lc_dim, "loop seam input_mix")?;
        }
        self.linear_bias(&lp.seam.exit_gate, hidden, lc_dim, "loop seam exit_gate")?;
        self.linear_bias(
            &lp.state_update.proj,
            hidden,
            hidden,
            "loop state_update proj",
        )?;
        check_vec(
            &lp.state_update.base_alpha_raw,
            hidden,
            "loop state_update base_alpha_raw",
        )?;
        Ok(())
    }

    fn validate_layer(&mut self, index: usize, layer: &Layer) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        if layer.mamba.is_some()
            && (layer.short_conv.is_some()
                || layer.delta_net.is_some()
                || layer.gdp.is_some()
                || (layer.is_recurrent
                    && (layer.head_kv != 0
                        || layer.wq.is_some()
                        || layer.wk.is_some()
                        || layer.wv.is_some()
                        || layer.wo.is_some())))
        {
            return Err(shape_error(
                &label("mamba"),
                "incompatible additional mixer on a Mamba layer",
            ));
        }
        if layer.parallel_moe.is_some() {
            return Err(unsupported(
                &label("layer"),
                "gemma4 MoE block is not used by the text models in this unit",
            ));
        }
        if !layer.layer_scale.is_finite() {
            return Err(shape_error(&label("layer"), "layer_scale is not finite"));
        }
        if let Some(ple) = &layer.per_layer_input {
            let hidden_per_layer = self
                .instance
                .per_layer_inputs
                .as_ref()
                .map_or(0, |model| model.hidden_size);
            if hidden_per_layer == 0 {
                return Err(shape_error(
                    &label("per-layer input"),
                    "PLE layer without an instance per-layer input model",
                ));
            }
            check_mat(
                &ple.input_gate,
                hidden_per_layer,
                hidden,
                &label("per_layer_input_gate"),
            )?;
            check_mat(
                &ple.projection,
                hidden,
                hidden_per_layer,
                &label("per_layer_projection"),
            )?;
            check_vec(&ple.post_norm, hidden, "post per-layer input norm")?;
            self.track_weights([&ple.input_gate, &ple.projection])?;
        }
        let head_dim = layer.head_dim;
        if head_dim == 0 {
            return Err(shape_error(&label("layer"), "head_dim is zero"));
        }
        if let Some(indexer) = &layer.qsa_indexer {
            // The selection gathers from the layer's own cache.
            if layer.shared_kv_source.is_some() || layer.delta_net.is_some() || layer.is_recurrent {
                return Err(shape_error(
                    &label("qsa indexer"),
                    "an indexer needs an attention layer with its own KV cache",
                ));
            }
            check_mat(
                &indexer.qk_proj,
                (indexer.heads + 1) * indexer.head_dim,
                hidden,
                &label("qsa indexer"),
            )?;
            self.track(&indexer.qk_proj)?;
        }
        self.max_head_dim = self.max_head_dim.max(head_dim);

        if let Some((attn_norm, ffn_norm)) = layer.single_norms() {
            check_vec(attn_norm, hidden, &label("attn norm"))?;
            if !layer.single_sublayer {
                check_vec(ffn_norm, hidden, &label("ffn norm"))?;
            }
        }
        if let Some(lc) = &layer.loop_conditioning {
            let lc_dim = self
                .instance
                .config
                .latent_loop
                .as_ref()
                .map_or(lc.gamma_head.weight.cols(), |c| c.cond_hidden_size);
            self.linear_bias(&lc.gamma_head, hidden, lc_dim, &label("loop gamma_head"))?;
            self.linear_bias(&lc.beta_head, hidden, lc_dim, &label("loop beta_head"))?;
            self.linear_bias(&lc.gate_head, hidden, lc_dim, &label("loop gate_head"))?;
            if lc.rank > 0 {
                check_mat(&lc.down_proj, lc.rank, hidden, &label("loop down_proj"))?;
                check_mat(&lc.up_proj, hidden, lc.rank, &label("loop up_proj"))?;
                self.track_weights([&lc.down_proj, &lc.up_proj])?;
                self.linear_bias(
                    &lc.adapter_gate,
                    lc.rank,
                    lc_dim,
                    &label("loop adapter_gate"),
                )?;
            }
        }
        for norm in [&layer.post_attn_norm, &layer.post_ffn_norm]
            .into_iter()
            .flatten()
        {
            check_vec(norm, hidden, "post norm")?;
        }

        if let Some(block) = &layer.moe {
            self.quant_blocks = self.quant_blocks.max(moe_quant_scratch(block)?.1);
        }
        self.validate_ffn(index, layer)?;

        if let Some(gdp) = &layer.gdp {
            return self.validate_gdp(index, gdp);
        }
        if layer.single_sublayer && layer.wq.is_none() {
            return Ok(());
        }
        if let Some(delta) = &layer.delta_net {
            return self.validate_delta_net(index, layer, delta);
        }
        if let Some(ml) = &layer.mamba {
            self.validate_mamba(index, ml)?;
            if layer.is_recurrent {
                return Ok(());
            }
        }
        if layer.is_recurrent {
            return self.validate_short_conv(index, layer);
        }
        let (q_dim, kv_stride) = self.validate_attention(index, layer)?;
        if let Some(cca) = &layer.cca {
            self.validate_cca(index, layer, cca, q_dim, kv_stride)?;
        }
        self.validate_residual_scales(index, layer)?;
        if let Some(zmoe) = &layer.zaya_moe {
            self.validate_zaya_moe(index, zmoe)?;
        }
        Ok(())
    }

    fn validate_ffn(&mut self, index: usize, layer: &Layer) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        // A layer has a dense SwiGLU FFN, a routed block, or both.
        match (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down) {
            (Some(up), Some(gate), Some(down)) => {
                let ffn_len = up.rows();
                if ffn_len == 0 {
                    return Err(shape_error(up.name(), "zero FFN width"));
                }
                check_mat(up, ffn_len, hidden, &label("ffn_up"))?;
                check_mat(gate, ffn_len, hidden, &label("ffn_gate"))?;
                check_mat(down, hidden, ffn_len, &label("ffn_down"))?;
                self.max_ffn = self.max_ffn.max(ffn_len);
                self.track_weights([up, gate, down])?;
            }
            (Some(up), None, Some(down))
                if layer.ffn_activation.eq_ignore_ascii_case("relu2") || layer.single_sublayer =>
            {
                let ffn_len = up.rows();
                if ffn_len == 0 {
                    return Err(shape_error(up.name(), "zero FFN width"));
                }
                check_mat(up, ffn_len, hidden, &label("ffn_up"))?;
                check_mat(down, hidden, ffn_len, &label("ffn_down"))?;
                self.max_ffn = self.max_ffn.max(ffn_len);
                self.track_weights([up, down])?;
            }
            (None, None, None)
                if layer.moe.is_some() || layer.zaya_moe.is_some() || layer.single_sublayer =>
            {
                // A model routed on every layer still sizes the FFN scratch.
                if let Some(block) = &layer.moe {
                    self.max_ffn = self.max_ffn.max(moe_scratch_widths(block).0);
                }
                if let Some(zmoe) = &layer.zaya_moe {
                    self.max_ffn = self.max_ffn.max(zmoe.experts.intermediate);
                }
            }
            _ => {
                return Err(shape_error(
                    &label("ffn"),
                    "dense FFN weights are incomplete",
                ));
            }
        }
        Ok(())
    }

    fn validate_gdp(&mut self, index: usize, gdp: &GdpLayer) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        let h_k = gdp.num_key_heads;
        let h_v = gdp.num_value_heads;
        let d_k = gdp.head_key_dim;
        let d_v = gdp.head_value_dim;
        let m = gdp.num_householder;
        if h_k == 0 || h_v == 0 || d_k == 0 || d_v == 0 || m == 0 || !h_v.is_multiple_of(h_k) {
            return Err(shape_error(&label("gdp"), "invalid GDP head shape"));
        }
        let q_dim = gdp.q_dim();
        let k_dim = gdp.k_dim();
        let v_dim = gdp.v_dim();
        let v_proj_dim = gdp.v_proj_dim();
        let b_dim = gdp.b_dim();
        let conv_dim = gdp.conv_dim();
        check_mat(&gdp.q_proj, q_dim, hidden, &label("gdp q_proj"))?;
        check_mat(&gdp.k_proj, k_dim, hidden, &label("gdp k_proj"))?;
        check_mat(&gdp.v_proj, v_proj_dim, hidden, &label("gdp v_proj"))?;
        check_mat(&gdp.z_proj, v_dim, hidden, &label("gdp z_proj"))?;
        check_mat(&gdp.a_proj, h_v, hidden, &label("gdp a_proj"))?;
        check_mat(&gdp.b_proj, b_dim, hidden, &label("gdp b_proj"))?;
        check_mat(&gdp.out_proj, hidden, v_dim, &label("gdp out_proj"))?;
        if gdp.conv.rows != conv_dim || gdp.conv.cols == 0 {
            return Err(shape_error(
                &gdp.conv.name,
                format!(
                    "conv is [{} {}], want [{conv_dim}, kernel]",
                    gdp.conv.rows, gdp.conv.cols
                ),
            ));
        }
        check_vec(&gdp.norm, v_dim, &label("gdp norm"))?;
        check_vec(&gdp.a_log, h_v, &label("gdp a_log"))?;
        check_vec(&gdp.dt_bias, h_v, &label("gdp dt_bias"))?;
        if !self.has_latent_loop {
            let conv_want = conv_state_len(gdp.conv.cols, conv_dim)
                .ok_or_else(|| shape_error(&gdp.conv.name, "conv state size overflow"))?;
            check_state_len(gdp.conv_state.len(), conv_want, &label("gdp"), "conv state")?;
            let state_want = state_len(h_v, d_k, d_v)
                .ok_or_else(|| shape_error(&label("gdp"), "state size overflow"))?;
            check_state_len(
                gdp.recurrent_state.len(),
                state_want,
                &label("gdp"),
                "recurrent state",
            )?;
        }
        self.track_weights([
            &gdp.q_proj,
            &gdp.k_proj,
            &gdp.v_proj,
            &gdp.z_proj,
            &gdp.a_proj,
            &gdp.b_proj,
            &gdp.out_proj,
        ])?;
        self.gdp.conv_dim = self.gdp.conv_dim.max(conv_dim);
        self.gdp.v_dim = self.gdp.v_dim.max(v_dim);
        self.gdp.v_heads = self.gdp.v_heads.max(h_v);
        self.gdp.b_dim = self.gdp.b_dim.max(b_dim);
        Ok(())
    }

    fn validate_delta_net(
        &mut self,
        index: usize,
        layer: &Layer,
        delta: &DeltaNetLayer,
    ) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        if !layer.is_recurrent {
            return Err(shape_error(
                &label("delta"),
                "delta block on a non-recurrent layer",
            ));
        }
        if layer.short_conv.is_some() {
            return Err(shape_error(
                &label("delta"),
                "delta and short-conv blocks are both present",
            ));
        }
        if layer.head_kv != 0 {
            return Err(shape_error(
                &label("delta"),
                format!("head_kv {} on a delta layer", layer.head_kv),
            ));
        }
        let key_heads = delta.num_key_heads;
        let value_heads = delta.num_value_heads;
        let head_key = delta.head_key_dim;
        let head_value = delta.head_value_dim;
        if key_heads == 0
            || value_heads == 0
            || head_key == 0
            || head_value == 0
            || !value_heads.is_multiple_of(key_heads)
        {
            return Err(shape_error(&label("delta"), "invalid DeltaNet head shape"));
        }
        let key_dim = delta.key_dim;
        let value_dim = delta.value_dim;
        let conv_dim = 2 * key_dim + value_dim;
        if key_dim != key_heads * head_key || value_dim != value_heads * head_value {
            return Err(shape_error(
                &label("delta"),
                "DeltaNet key/value width does not match its heads",
            ));
        }
        check_mat(&delta.qkv_proj, conv_dim, hidden, &label("delta qkv_proj"))?;
        check_mat(&delta.a_proj, value_heads, hidden, &label("delta a_proj"))?;
        check_mat(&delta.b_proj, value_heads, hidden, &label("delta b_proj"))?;
        check_mat(&delta.z_proj, value_dim, hidden, &label("delta z_proj"))?;
        check_mat(&delta.out_proj, hidden, value_dim, &label("delta out_proj"))?;
        if delta.conv.rows != conv_dim || delta.conv.cols == 0 {
            return Err(shape_error(
                &delta.conv.name,
                format!(
                    "conv is [{} {}], want [{conv_dim}, kernel]",
                    delta.conv.rows, delta.conv.cols
                ),
            ));
        }
        check_vec(&delta.norm, head_value, &label("delta norm"))?;
        check_vec(&delta.a_log, value_heads, &label("delta a_log"))?;
        check_vec(&delta.dt_bias, value_heads, &label("delta dt_bias"))?;
        let conv_state_want = conv_state_len(delta.conv.cols, conv_dim)
            .ok_or_else(|| shape_error(&delta.conv.name, "conv state size overflow"))?;
        check_state_len(
            delta.conv_state.len(),
            conv_state_want,
            &label("delta"),
            "conv state",
        )?;
        let state_want = state_len(value_heads, head_key, head_value)
            .ok_or_else(|| shape_error(&label("delta"), "state size overflow"))?;
        check_state_len(
            delta.recurrent_state.len(),
            state_want,
            &label("delta"),
            "recurrent state",
        )?;
        self.track_weights([
            &delta.qkv_proj,
            &delta.a_proj,
            &delta.b_proj,
            &delta.z_proj,
            &delta.out_proj,
        ])?;
        self.delta_conv = self.delta_conv.max(conv_dim);
        self.delta_value = self.delta_value.max(value_dim);
        self.delta_head = self.delta_head.max(value_heads).max(head_value);
        Ok(())
    }

    fn validate_short_conv(&mut self, index: usize, layer: &Layer) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        if layer.head_kv != 0 {
            return Err(shape_error(
                &label("recurrent"),
                format!("head_kv {} on a recurrent layer", layer.head_kv),
            ));
        }
        let Some(short_conv) = &layer.short_conv else {
            return Err(shape_error(
                &label("recurrent"),
                "recurrent layer has no short-conv weights",
            ));
        };
        if short_conv.kernel.cols == 0 {
            return Err(shape_error(
                &short_conv.kernel.name,
                "short-conv kernel length is zero",
            ));
        }
        if short_conv.kernel.rows != hidden {
            return Err(shape_error(
                &short_conv.kernel.name,
                format!(
                    "short-conv kernel has {} channels, hidden is {hidden}",
                    short_conv.kernel.rows
                ),
            ));
        }
        let state_want = conv_state_len(short_conv.kernel.cols, hidden)
            .ok_or_else(|| shape_error(&short_conv.kernel.name, "state size overflow"))?;
        check_state_len(
            short_conv.state.len(),
            state_want,
            &short_conv.kernel.name,
            "short-conv state",
        )?;
        let in_rows = hidden
            .checked_mul(3)
            .ok_or_else(|| shape_error(&label("shortconv in_proj"), "3 * hidden overflow"))?;
        check_mat(
            &short_conv.in_proj,
            in_rows,
            hidden,
            &label("shortconv in_proj"),
        )?;
        check_mat(
            &short_conv.out_proj,
            hidden,
            hidden,
            &label("shortconv out_proj"),
        )?;
        self.track_weights([&short_conv.in_proj, &short_conv.out_proj])?;
        Ok(())
    }

    fn validate_attention(
        &mut self,
        index: usize,
        layer: &Layer,
    ) -> Result<(usize, usize), ForwardError> {
        let instance = self.instance;
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        if layer.short_conv.is_some() {
            return Err(shape_error(
                &label("layer"),
                "attention layer also carries short-conv weights",
            ));
        }
        if layer.head_kv == 0 {
            return Err(shape_error(
                &label("attention"),
                "attention layer has zero KV heads",
            ));
        }
        let head_dim = layer.head_dim;
        let q_dim = instance.head_count * head_dim;
        let kv_stride = layer.head_kv * head_dim;

        if !self.has_latent_loop {
            if layer.attn_cache.kv_stride() != kv_stride {
                return Err(shape_error(
                    &label("attention cache"),
                    format!(
                        "cache stride {} differs from kv heads {} * head_dim {head_dim}",
                        layer.attn_cache.kv_stride(),
                        layer.head_kv
                    ),
                ));
            }
            if layer.attn_cache.cache_len() == 0 {
                return Err(shape_error(
                    &label("attention cache"),
                    "cache length is zero",
                ));
            }
        }
        if let Some(source) = layer.shared_kv_source
            && source >= instance.layers.len()
        {
            return Err(shape_error(
                &label("shared KV"),
                format!("source layer {source} is out of range"),
            ));
        }
        if let Some(freq) = &layer.rope_inv_freq
            && (freq.len() * 2 > head_dim || !head_dim.is_multiple_of(2))
        {
            return Err(shape_error(
                &label("rope"),
                format!(
                    "rotary half {} needs an even head_dim at least {}",
                    freq.len(),
                    freq.len() * 2
                ),
            ));
        }
        if !layer.no_rope && !head_dim.is_multiple_of(2) {
            return Err(shape_error(
                &label("rope"),
                format!("head_dim {head_dim} is odd"),
            ));
        }

        let wq = layer
            .wq
            .as_ref()
            .ok_or_else(|| shape_error(&label("q_proj"), "missing attention weights"))?;
        let wk = layer
            .wk
            .as_ref()
            .ok_or_else(|| shape_error(&label("k_proj"), "missing attention weights"))?;
        let wo = layer
            .wo
            .as_ref()
            .ok_or_else(|| shape_error(&label("o_proj"), "missing attention weights"))?;
        let want_q_rows = if layer.fused_q_gate { 2 * q_dim } else { q_dim };
        check_mat(wq, want_q_rows, hidden, &label("q_proj"))?;
        if layer.fused_q_gate && layer.attn_gate.is_some() {
            return Err(shape_error(
                &label("attn gate"),
                "fused q+gate and a standalone gate are both present",
            ));
        }
        check_mat(wk, kv_stride, hidden, &label("k_proj"))?;
        if let Some(wv) = &layer.wv {
            check_mat(wv, kv_stride, hidden, &label("v_proj"))?;
        } else if !layer.value_from_key && layer.cca.is_none() {
            return Err(shape_error(
                &label("v_proj"),
                "missing without value_from_key or CCA",
            ));
        }
        check_mat(wo, hidden, q_dim, &label("o_proj"))?;

        for (bias, want) in [
            (layer.wq_bias.as_ref(), q_dim),
            (layer.wk_bias.as_ref(), kv_stride),
            (layer.wv_bias.as_ref(), kv_stride),
        ] {
            if let Some(bias) = bias {
                check_vec(bias, want, "attention bias")?;
            }
        }

        for norm in [&layer.attn_q_norm, &layer.attn_k_norm]
            .into_iter()
            .flatten()
        {
            check_vec(norm, head_dim, "head norm")?;
        }

        if let Some(gate) = &layer.attn_gate
            && ((gate.rows() != q_dim && gate.rows() != instance.head_count)
                || gate.cols() != hidden)
        {
            return Err(shape_error(
                gate.name(),
                format!(
                    "gate shape [{} {}] is neither [{q_dim} {hidden}] nor [{} {hidden}]",
                    gate.rows(),
                    gate.cols(),
                    instance.head_count
                ),
            ));
        }

        self.track_weights(
            [
                Some(wq),
                Some(wk),
                layer.wv.as_ref(),
                Some(wo),
                layer.attn_gate.as_ref(),
            ]
            .into_iter()
            .flatten(),
        )?;
        Ok((q_dim, kv_stride))
    }

    fn validate_mamba(&mut self, index: usize, ml: &MambaLayer) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let mlabel = |what: &str| format!("layer {index} mamba {what}");
        let inner = ml.inner;
        let head_count = ml.head_count;
        let mamba_head_dim = ml.head_dim;
        let d_state = ml.d_state;
        let groups = ml.groups;
        let conv_channels = ml.conv_channels;
        if inner == 0 || head_count == 0 || mamba_head_dim == 0 || d_state == 0 || groups == 0 {
            return Err(shape_error(&mlabel("block"), "zero Mamba dimension"));
        }
        if head_count.checked_mul(mamba_head_dim) != Some(inner) {
            return Err(shape_error(
                &mlabel("block"),
                "inner width does not match heads * head_dim",
            ));
        }
        if !head_count.is_multiple_of(groups) || ml.group_size != head_count / groups {
            return Err(shape_error(
                &mlabel("block"),
                "group size does not match heads and groups",
            ));
        }
        let groups_dstate = groups
            .checked_mul(d_state)
            .ok_or_else(|| shape_error(&mlabel("block"), "group state size overflow"))?;
        if groups_dstate
            .checked_mul(2)
            .and_then(|n| n.checked_add(inner))
            != Some(conv_channels)
        {
            return Err(shape_error(
                &ml.conv.name,
                format!(
                    "conv channels {conv_channels} do not match inner={inner} groups={groups} d_state={d_state}"
                ),
            ));
        }
        if ml.conv.rows != conv_channels || ml.conv.cols != ml.conv_kernel || ml.conv_kernel == 0 {
            return Err(shape_error(
                &ml.conv.name,
                format!(
                    "conv is [{} {}], want [{conv_channels}, {}]",
                    ml.conv.rows, ml.conv.cols, ml.conv_kernel
                ),
            ));
        }
        let d_in_proj = inner
            .checked_mul(2)
            .and_then(|v| v.checked_add(2 * groups_dstate))
            .and_then(|v| v.checked_add(head_count))
            .ok_or_else(|| shape_error(&mlabel("block"), "in-projection size overflow"))?;
        check_mat(&ml.in_proj, d_in_proj, hidden, &mlabel("in_proj"))?;
        check_mat(&ml.out_proj, hidden, inner, &mlabel("out_proj"))?;
        if let Some(bias) = &ml.conv_bias {
            check_vec(bias, conv_channels, &mlabel("conv bias"))?;
        }
        check_vec(&ml.a_log, head_count, &mlabel("a_log"))?;
        check_vec(&ml.d, head_count, &mlabel("D"))?;
        check_vec(&ml.dt_bias, head_count, &mlabel("dt_bias"))?;
        if self.instance.config.mamba_rms_norm && ml.norm.is_none() {
            return Err(shape_error(&mlabel("norm"), "missing gated RMS norm"));
        }
        if ml.controls.norm_groups == 0 || !inner.is_multiple_of(ml.controls.norm_groups) {
            return Err(shape_error(&mlabel("norm"), "invalid RMS norm groups"));
        }
        if let Some(norm) = &ml.norm {
            check_vec(norm, inner, &mlabel("norm"))?;
        }
        let want_conv_state = conv_state_len(ml.conv_kernel, conv_channels)
            .ok_or_else(|| shape_error(&mlabel("block"), "conv state size overflow"))?;
        check_state_len(
            ml.conv_state.len(),
            want_conv_state,
            &mlabel("block"),
            "conv state",
        )?;
        let want_ssm_state = state_len(head_count, mamba_head_dim, d_state)
            .ok_or_else(|| shape_error(&mlabel("block"), "ssm state size overflow"))?;
        check_state_len(
            ml.ssm_state.len(),
            want_ssm_state,
            &mlabel("block"),
            "ssm state",
        )?;
        self.track_weights([&ml.in_proj, &ml.out_proj])?;
        self.mamba.proj = self.mamba.proj.max(d_in_proj);
        self.mamba.inner = self.mamba.inner.max(inner);
        self.mamba.conv_channels = self.mamba.conv_channels.max(conv_channels);
        self.mamba.groups_dstate = self.mamba.groups_dstate.max(groups_dstate);
        self.mamba.heads = self.mamba.heads.max(head_count);
        Ok(())
    }

    fn validate_cca(
        &mut self,
        index: usize,
        layer: &Layer,
        cca: &CcaLayer,
        q_dim: usize,
        kv_stride: usize,
    ) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        let qk_dim = q_dim + kv_stride;
        let delayed_v_dim = kv_stride / 2;
        if cca.qk_dim != qk_dim
            || cca.delayed_v_dim != delayed_v_dim
            || !kv_stride.is_multiple_of(2)
            || cca.cca_time0 == 0
            || cca.cca_time1 == 0
        {
            return Err(shape_error(&label("cca"), "CCA geometry mismatch"));
        }
        check_mat(
            &cca.v_proj_current,
            delayed_v_dim,
            hidden,
            &label("v_proj_current"),
        )?;
        check_mat(
            &cca.v_proj_delayed,
            delayed_v_dim,
            hidden,
            &label("v_proj_delayed"),
        )?;
        check_vec(
            &cca.conv_qk_depthwise_bias,
            qk_dim,
            &label("conv_qk_depthwise.bias"),
        )?;
        check_vec(
            &cca.conv_qk_grouped_bias,
            qk_dim,
            &label("conv_qk_grouped.bias"),
        )?;
        check_vec(&cca.qk_norm_temp, layer.head_kv, &label("qk_norm.temp"))?;
        self.track_weights([&cca.v_proj_current, &cca.v_proj_delayed])?;
        self.zaya.qk_dim = self.zaya.qk_dim.max(qk_dim);
        self.zaya.conv_mid = self.zaya.conv_mid.max(cca.cca_time1 * qk_dim);
        self.zaya.delayed_v_dim = self.zaya.delayed_v_dim.max(delayed_v_dim);
        Ok(())
    }

    fn validate_residual_scales(&self, index: usize, layer: &Layer) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        for rs in [
            layer.post_attn_residual_scale.as_ref(),
            layer.post_mlp_residual_scale.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            check_vec(&rs.hidden.scale, hidden, &label("residual hidden_scale"))?;
            check_vec(&rs.hidden.bias, hidden, &label("residual hidden_bias"))?;
            check_vec(&rs.residual.scale, hidden, &label("residual scale"))?;
            check_vec(&rs.residual.bias, hidden, &label("residual bias"))?;
        }
        Ok(())
    }

    fn validate_zaya_moe(&mut self, index: usize, zmoe: &ZayaMoeLayer) -> Result<(), ForwardError> {
        let hidden = self.hidden;
        let label = |what: &str| format!("layer {index} {what}");
        let r = &zmoe.router;
        let rh = r.router_hidden;
        let classes = zmoe.experts.experts + 1;
        check_mat(&r.down_proj, rh, hidden, &label("router.down_proj"))?;
        check_vec(&r.down_bias, rh, &label("router.down_proj.bias"))?;
        if let Some(scale) = &r.states_scale {
            check_vec(scale, rh, &label("router_states_scale"))?;
        }
        check_vec(&r.mlp_norm, rh, &label("router_mlp.norm"))?;
        check_mat(&r.fc1, rh, rh, &label("router_mlp.fc1"))?;
        check_vec(&r.fc1_bias, rh, &label("router_mlp.fc1.bias"))?;
        check_mat(&r.fc2, rh, rh, &label("router_mlp.fc2"))?;
        check_vec(&r.fc2_bias, rh, &label("router_mlp.fc2.bias"))?;
        check_mat(&r.out_proj, classes, rh, &label("router_mlp.out_proj"))?;
        check_vec(&r.balancing_biases, classes, &label("balancing_biases"))?;
        self.track_weights([&r.down_proj, &r.fc1, &r.fc2, &r.out_proj])?;
        self.track_stacked(&zmoe.experts.gate_up)?;
        self.track_stacked(&zmoe.experts.down)?;
        self.zaya.router_hidden = self.zaya.router_hidden.max(rh);
        self.zaya.router_classes = self.zaya.router_classes.max(classes);
        self.zaya.expert_gate_up = self.zaya.expert_gate_up.max(2 * zmoe.experts.intermediate);
        Ok(())
    }

    fn validate_per_layer_inputs(&mut self, vocab: usize) -> Result<usize, ForwardError> {
        let Some(model) = &self.instance.per_layer_inputs else {
            return Ok(0);
        };
        let hidden = self.hidden;
        let total = model.total_size();
        if model.layer_count != self.instance.layers.len() || model.hidden_size == 0 {
            return Err(shape_error(
                model.embeddings.name(),
                "per-layer input model does not cover the decoder layers",
            ));
        }
        check_embedding(&model.embeddings, vocab, total)?;
        check_mat(
            &model.projection,
            total,
            hidden,
            "per-layer model projection",
        )?;
        check_vec(
            &model.projection_norm,
            model.hidden_size,
            "per-layer projection norm",
        )?;
        self.track_weights([&model.embeddings, &model.projection])?;
        Ok(total)
    }
}

pub(super) fn validate(instance: &Instance) -> Result<Dims, ForwardError> {
    let cfg = &instance.config;
    let hidden = cfg.embedding_length;
    let vocab = cfg.vocab_size;
    if hidden == 0 || vocab == 0 {
        return Err(shape_error(
            "config",
            "hidden size and vocab size must be positive",
        ));
    }
    if instance.head_count == 0 || instance.head_dim == 0 {
        return Err(shape_error(
            "config",
            "head count and head dim must be positive",
        ));
    }
    if instance.max_context == 0 {
        return Err(shape_error("config", "max context must be positive"));
    }
    if instance.layers.is_empty() {
        return Err(shape_error("config", "model has no decoder layers"));
    }

    check_embedding(&instance.embeddings, vocab, hidden)?;
    if let Some(output_norm) = instance.head_input.norm()
        && output_norm.values.len() != hidden
    {
        return Err(shape_error(
            &output_norm.name,
            format!(
                "output norm has {} values, hidden is {hidden}",
                output_norm.values.len()
            ),
        ));
    }
    check_mat(&instance.output, vocab, hidden, "output projection")?;

    let mut validator = Validator::new(instance);
    validator.validate_input_and_latent_loop()?;
    let mistral5 = if super::mistral5::is_mistral5_instance(instance) {
        super::mistral5::validate_mistral5(
            instance,
            hidden,
            &mut validator.quant_blocks,
            &mut validator.max_ffn,
            &mut validator.max_head_dim,
            &mut validator.gdp,
        )?
    } else {
        for (index, layer) in instance.layers.iter().enumerate() {
            validator.validate_layer(index, layer)?;
        }
        super::Mistral5Dims::default()
    };
    let per_layer_total = validator.validate_per_layer_inputs(vocab)?;
    validator.track(&instance.output)?;
    let streams = streams::validate_streams(instance, hidden, &mut validator.quant_blocks)?;

    let max_ffn = validator.max_ffn;
    let max_head_dim = validator.max_head_dim.max(instance.head_dim);
    let max_q_dim = instance.head_count * max_head_dim;
    let max_kv_stride = instance
        .layers
        .iter()
        .map(|layer| layer.head_kv * layer.head_dim)
        .max()
        .unwrap_or(0);
    if (max_ffn == 0 && validator.gdp.conv_dim == 0 && mistral5.streams == 0)
        || (max_q_dim == 0 && validator.gdp.conv_dim == 0)
        || (max_kv_stride == 0 && validator.gdp.conv_dim == 0 && validator.mamba.inner == 0)
    {
        return Err(shape_error("config", "zero FFN, query or KV width"));
    }

    Ok(Dims {
        hidden,
        vocab,
        max_q_dim,
        max_kv_stride,
        ffn: max_ffn,
        gate: 2 * max_q_dim,
        head_dim: max_head_dim,
        // One window-long score row per head, not per group: the parallel
        // attention split gives every worker its own rows, and a buffer sized
        // for one group would make the split silently impossible above a
        // short window.
        scores: max_q_dim / max_head_dim.max(1) * instance.max_context,
        quant_blocks: validator.quant_blocks,
        per_layer_total,
        delta_conv: validator.delta_conv,
        delta_value: validator.delta_value,
        delta_head: validator.delta_head,
        mamba: validator.mamba,
        streams,
        zaya: validator.zaya,
        gdp: validator.gdp,
        mistral5,
    })
}

/// Checked `(kernel - 1) * channels` length of a causal convolution's state.
fn conv_state_len(kernel: usize, channels: usize) -> Option<usize> {
    kernel.checked_sub(1)?.checked_mul(channels)
}

/// Checked `heads * inner * state` length of a recurrent state buffer.
fn state_len(heads: usize, inner: usize, state: usize) -> Option<usize> {
    heads.checked_mul(inner)?.checked_mul(state)
}

fn check_state_len(have: usize, want: usize, label: &str, what: &str) -> Result<(), ForwardError> {
    if have != want {
        return Err(shape_error(
            label,
            format!("{what} has {have} values, want {want}"),
        ));
    }
    Ok(())
}

pub(super) fn check_linear_bias(
    lb: &LinearBias,
    rows: usize,
    cols: usize,
    what: &str,
    quant_blocks: &mut usize,
) -> Result<(), ForwardError> {
    check_mat(&lb.weight, rows, cols, what)?;
    check_vec(&lb.bias, rows, what)?;
    *quant_blocks = (*quant_blocks).max(quant_blocks_of(&lb.weight)?);
    Ok(())
}

pub(super) fn check_vec(vec: &LoadedVec, want: usize, what: &str) -> Result<(), ForwardError> {
    if vec.values.len() != want {
        return Err(shape_error(
            &vec.name,
            format!("{what} has {} values, want {want}", vec.values.len()),
        ));
    }
    Ok(())
}

pub(super) fn check_embedding(
    weight: &Weight,
    vocab: usize,
    hidden: usize,
) -> Result<(), ForwardError> {
    let mat = weight.mat();
    if mat.rows < vocab || mat.cols != hidden {
        return Err(shape_error(
            weight.name(),
            format!(
                "embedding is [{} {}], want at least [{vocab} {hidden}]",
                mat.rows, mat.cols
            ),
        ));
    }
    match weight {
        Weight::Dense { .. } | Weight::DensePacked { .. } => validate_weight_payload(weight),
        _ if mat.dtype.is_uq() => Err(unsupported(
            weight.name(),
            "UQ embedding lookup is not ported",
        )),
        _ => quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
            .map(|_| ())
            .map_err(|message| shape_error(weight.name(), message)),
    }
}

pub(super) fn check_mat(
    weight: &Weight,
    rows: usize,
    cols: usize,
    what: &str,
) -> Result<(), ForwardError> {
    if weight.rows() != rows || weight.cols() != cols {
        return Err(shape_error(
            weight.name(),
            format!(
                "{what} shape [{} {}], want [{rows} {cols}]",
                weight.rows(),
                weight.cols()
            ),
        ));
    }
    validate_weight_payload(weight)
}

pub(super) fn validate_weight_payload(weight: &Weight) -> Result<(), ForwardError> {
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
            let elem = match mat.dtype {
                DType::F32 => 4,
                DType::BF16 | DType::F16 => 2,
                other => {
                    return Err(unsupported(weight.name(), format!("dense dtype {other}")));
                }
            };
            let want = mat
                .rows
                .checked_mul(mat.stride)
                .and_then(|n| n.checked_mul(elem))
                .ok_or_else(|| shape_error(weight.name(), "payload size overflow"))?;
            if mat.raw().len() < want {
                return Err(shape_error(
                    weight.name(),
                    format!("payload {} bytes, matrix needs {want}", mat.raw().len()),
                ));
            }
            Ok(())
        }
        Weight::Quant { cache, mat, .. } => {
            if !cpu::features().avx2 {
                return Err(unsupported(
                    weight.name(),
                    "quantized matvec needs AVX2; the uncached decode path is not ported",
                ));
            }
            let bpr = cache.blocks_per_row;
            if bpr == 0 || bpr * 32 != mat.cols {
                return Err(unsupported(
                    weight.name(),
                    format!(
                        "quant cache has {bpr} blocks per row for {} columns",
                        mat.cols
                    ),
                ));
            }
            let Some(q_len) = mat.rows.checked_mul(bpr).and_then(|n| n.checked_mul(32)) else {
                return Err(shape_error(weight.name(), "quant cache size overflow"));
            };
            let Some(scale_len) = mat.rows.checked_mul(bpr) else {
                return Err(shape_error(weight.name(), "quant scale size overflow"));
            };
            if cache.q.len() < q_len || cache.scales.len() < scale_len {
                return Err(shape_error(
                    weight.name(),
                    format!("quant cache shorter than {q_len} values"),
                ));
            }
            Ok(())
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. }
            if is_packed4_dtype(mat.dtype) =>
        {
            quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                .map(|_| ())
                .map_err(|message| shape_error(weight.name(), message))
        }
        // Read straight from the mapping, so the payload only has to describe a
        // layout the reader accepts.
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            quant_layout(mat.rows, mat.cols, mat.dtype, mat.raw().len())
                .map(|_| ())
                .map_err(|message| shape_error(weight.name(), message))
        }
        Weight::Packed4 { .. } | Weight::QuantRaw { .. } => Err(unsupported(
            weight.name(),
            "uncached quantized matvec is not ported for this dtype",
        )),
    }
}

pub(crate) fn quant_blocks_of(weight: &Weight) -> Result<usize, ForwardError> {
    match weight {
        Weight::Quant { cache, .. } => Ok(cache.blocks_per_row),
        // Decoded straight from the mapping, which needs the same activation
        // scratch the cached path did.
        Weight::QuantRaw { mat, .. } if !is_packed4_dtype(mat.dtype) => {
            Ok(mat.cols.div_ceil(32).max(1))
        }
        _ => Ok(0),
    }
}

pub(super) fn stacked_quant_blocks(mat: &StackedMat) -> Result<usize, ForwardError> {
    Ok(match mat {
        StackedMat::Quant(quant) => quant.cols.div_ceil(32),
        StackedMat::Dense(_) | StackedMat::Native(_) => 0,
    })
}
