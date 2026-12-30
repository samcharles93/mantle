//! Architecture tensor inventories: the names and shapes a container must hold.
//!
//! An [`ArchSpec`](crate::ArchSpec) that declares an inventory is validated
//! against it by the loader. The safetensors fixtures use the same rules, so a
//! checkpoint and a packed container cannot drift apart.

use crate::arch::HFConfig;

/// How a source stores packed 4-bit expert codes (NVFP4 or MXFP4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorWidth {
    /// One element per slot: dense checkpoints, and every MCF container (the
    /// native expert dtypes record the logical width).
    Logical,
    /// Two NVFP4 codes per byte, as a safetensors checkpoint stores them.
    Nvfp4Packed,
    /// Two MXFP4 codes per byte, as NemoChonk's `experts.*.w*.weight` tensors
    /// store them, with one UE8M0 scale per 32 elements.
    Mxfp4Packed,
}

/// One layer's attention widths, as the loader resolved them from the config.
///
/// The loader derives these once in `build_layer_load_configs`; an inventory
/// checks tensor shapes against them rather than restating the per-type
/// overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerGeometry {
    pub full_attention: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Relative-bias width: the sliding window or `rel_extent`.
    pub rel_bias_extent: usize,
}

/// An architecture's full tensor set.
pub trait TensorInventory: Send + Sync {
    /// Every tensor name the forward reads, sorted and deduplicated.
    fn tensor_names(&self, cfg: &HFConfig) -> Vec<String>;

    /// Tensor names expected inside a packed MCF container, allowing stacked
    /// payloads or folded metadata companions to replace raw safetensors names.
    fn container_tensor_names(
        &self,
        cfg: &HFConfig,
        has_tensor: &dyn Fn(&str) -> bool,
    ) -> Vec<String> {
        let _ = has_tensor;
        self.tensor_names(cfg)
    }

    /// The shape a checkpoint tensor must have.
    ///
    /// `layers` is the per-layer geometry the loader resolved. `width` says
    /// how the source stores expert codes; the caller states it, so an
    /// on-disk checkpoint and an MCF container share these rules instead of
    /// restating them.
    fn expected_shape(
        &self,
        cfg: &HFConfig,
        layers: &[LayerGeometry],
        name: &str,
        width: TensorWidth,
    ) -> Result<Vec<u64>, String>;

    /// Config values the architecture refuses. Default: nothing.
    fn validate_config(&self, _cfg: &HFConfig) -> Result<(), String> {
        Ok(())
    }

    /// True for a name in the architecture's own namespace that the inventory
    /// did not list: a typo or format drift the loader must refuse. Names
    /// outside the namespace (vision towers, the MTP drafter) are allowed.
    fn refuses_unlisted(&self, _cfg: &HFConfig, _name: &str) -> bool {
        false
    }

    /// True for a routed-expert tensor, whose dtype the loader checks against
    /// the formats it can decode.
    fn is_expert_tensor(&self, _cfg: &HFConfig, _name: &str) -> bool {
        false
    }
}

pub(crate) fn is_mlp_expert_tensor(name: &str) -> bool {
    name.contains(".mlp.experts.")
}

/// True for the companion tensors `mantle pack` folds into a native expert
/// payload. A container that still carries them is malformed for the loader.
pub fn is_expert_companion(name: &str) -> bool {
    name.ends_with("_weight_scale")
        || name.ends_with("_weight_amax")
        || name.ends_with("_outer_scale_denominator")
}

/// Checked multiplication for tensor shape arithmetic, formatting a uniform
/// overflow error scoped to `arch`.
pub(crate) fn checked_dim_mul(arch: &str, a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{arch}: {what} dimension overflow ({a} * {b})"))
}

/// Checked addition for tensor shape arithmetic, formatting a uniform
/// overflow error scoped to `arch`.
pub(crate) fn checked_dim_add(arch: &str, a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_add(b)
        .ok_or_else(|| format!("{arch}: {what} dimension overflow ({a} + {b})"))
}

#[cfg(test)]
mod tests {
    use super::is_mlp_expert_tensor;

    #[test]
    fn mlp_expert_names_require_the_namespace_component() {
        assert!(is_mlp_expert_tensor(
            "model.llm.layers.0.mlp.experts.w13_weight"
        ));
        assert!(is_mlp_expert_tensor(
            "mtp.layers.0.mlp.experts.gate_up_proj"
        ));
        assert!(!is_mlp_expert_tensor("model.llm.layers.0.mlp.experts"));
        assert!(!is_mlp_expert_tensor(
            "model.llm.layers.0.mlp.experts_extra.weight"
        ));
        assert!(!is_mlp_expert_tensor("layers.0.experts.0.w1.weight"));
    }
}
