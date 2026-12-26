//! Shared activation and gate/up layout enums for routed MoE.

/// The routed block's gated activation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoutedActivation {
    /// `silu(gate) * up`.
    Silu,
    /// `softcap(gate) * sigmoid(gate) * softcap(up)`, the published Inkling
    /// block's activation.
    SoftcappedSwiglu { gate_cap: f32, up_cap: f32 },
}

impl RoutedActivation {
    pub(super) fn code(self) -> i32 {
        match self {
            Self::Silu => 0,
            Self::SoftcappedSwiglu { .. } => 1,
        }
    }

    pub(super) fn caps(self) -> (f32, f32) {
        match self {
            Self::Silu => (1.0, 1.0),
            Self::SoftcappedSwiglu { gate_cap, up_cap } => (gate_cap, up_cap),
        }
    }
}

/// Gate/up row arrangement for level-table experts on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableGateUpLayout {
    /// Separate `gate` and `up` per-expert matrices, written as `[gate, up]`.
    Halves = 0,
    /// Interleaved `(gate[i], up[i])` rows inside one stacked matrix.
    Interleaved = 1,
}
