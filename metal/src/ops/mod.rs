//! Low-level Metal compute dispatch wrappers mirroring `metal/shaders/*.metal`.

pub mod attention;
pub mod elementwise;
pub mod matmul;
pub mod norm_rope;
pub mod recurrent;

/// Activation enum matching `apply_gate_act` in `shaders/common.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GateAct {
    Silu = 0,
    GeluTanh = 1,
    Gelu = 2,
    Identity = 3,
}

/// Elementwise op enum matching `elementwise` in `shaders/elementwise.metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ElemOp {
    Add = 0,
    Mul = 1,
    Scale = 2,
    Silu = 3,
    GeluTanh = 4,
    Gelu = 5,
    SwiGlu = 6,
    GeGlu = 7,
    Softcap = 8,
    Bf16Round = 9,
    Copy = 10,
    AddScaled = 11,
}

/// Shared MSL parameter structs (exact field order and width of `shaders/*.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MatvecParams {
    pub rows: u32,
    pub cols: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub act: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct K4Params {
    pub rows: u32,
    pub blocks: u32,
    pub super_blocks: u32,
    pub act: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q8Params {
    pub rows: u32,
    pub cols: u32,
    pub blocks: u32,
    pub act: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Nq4Params {
    pub rows: u32,
    pub cols: u32,
    pub blocks: u32,
    pub act: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RmsNormParams {
    pub dim: u32,
    pub rows: u32,
    pub eps: f32,
    pub add_weight_one: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RopeParams {
    pub head_count: u32,
    pub head_dim: u32,
    pub rope_half: u32,
    pub pos: u32,
    pub attn_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QkPrepParams {
    pub q_heads: u32,
    pub k_heads: u32,
    pub head_dim: u32,
    pub rope_half: u32,
    pub pos: u32,
    pub cache_len: u32,
    pub kv_is_q8: u32,
    pub eps: f32,
    pub attn_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EmbedParams {
    pub hidden: u32,
    pub vocab_size: u32,
    pub count: u32,
    pub dtype: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ElemParams {
    pub n: u32,
    pub op: u32,
    pub scalar: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QuantActParams {
    pub rows: u32,
    pub blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArgmaxParams {
    pub n: u32,
    pub groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KvStoreParams {
    pub head_kv: u32,
    pub head_dim: u32,
    pub cache_len: u32,
    pub pos: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AttnDecodeParams {
    pub head_count: u32,
    pub head_kv: u32,
    pub head_dim: u32,
    pub cache_len: u32,
    pub seq_len: u32,
    pub window: u32,
    pub splits: u32,
    pub scale: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AttnPrefillParams {
    pub head_count: u32,
    pub head_kv: u32,
    pub head_dim: u32,
    pub cache_len: u32,
    pub start_pos: u32,
    pub count: u32,
    pub window: u32,
    pub kv_is_q8: u32,
    pub scale: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ShortConvParams {
    pub embd: u32,
    pub klen: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetParams {
    pub conv_dim: u32,
    pub conv_klen: u32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub head_k_dim: u32,
    pub head_v_dim: u32,
    pub is_sigmoid: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MambaParams {
    pub num_heads: u32,
    pub head_dim: u32,
    pub d_state: u32,
    pub conv_channels: u32,
    pub klen: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeRouterParams {
    pub num_experts: u32,
    pub top_k: u32,
    pub use_sigmoid: u32,
    pub renormalize: u32,
    pub route_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeCombineParams {
    pub hidden: u32,
    pub top_k: u32,
    pub has_shared: u32,
    pub has_shared_gate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StreamMixParams {
    pub hidden: u32,
    pub streams: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QsaParams {
    pub seq_len: u32,
    pub head_dim: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgramParams {
    pub hidden: u32,
    pub klen: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MediaParams {
    pub hidden: u32,
    pub count: u32,
}
