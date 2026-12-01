//! The model runner behind the generation loop.
//!
//! One construction point chooses the architecture-specific driver; callers
//! above it use the [`generate::Model`] trait and never branch on the model.

use crate::forward::{ForwardError, Model as DenseModel};
use crate::generate::{Model, SpeculativeDraft};
use crate::inkling::InklingModel;
use crate::runtime::Instance;

/// A loaded model the generation loop can drive.
pub enum Runner {
    Dense(Box<DenseModel>),
    Inkling(Box<InklingModel>),
}

impl Runner {
    /// Build the driver for an instance's architecture.
    pub fn load(instance: Instance) -> Result<Self, ForwardError> {
        if instance.config.arch == "inkling2_loop" {
            InklingModel::new(instance)
                .map(|model| Self::Inkling(Box::new(model)))
                .map_err(|message| ForwardError::Unsupported {
                    tensor: "inkling".to_string(),
                    message,
                })
        } else {
            DenseModel::new(instance).map(|model| Self::Dense(Box::new(model)))
        }
    }

    pub fn instance(&self) -> &Instance {
        match self {
            Self::Dense(model) => model.instance(),
            Self::Inkling(model) => model.instance(),
        }
    }

    /// The dense decoder, for the per-token trace that only it implements.
    pub fn dense_mut(&mut self) -> Option<&mut DenseModel> {
        match self {
            Self::Dense(model) => Some(model.as_mut()),
            Self::Inkling(_) => None,
        }
    }
}

impl Model for Runner {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(model) => model.forward_token(id).map_err(|err| err.to_string()),
            Self::Inkling(model) => model.forward_token(id),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Dense(model) => model.reset(),
            Self::Inkling(model) => model.reset(),
        }
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(model) => model.prefill(ids).map_err(|err| err.to_string()),
            Self::Inkling(model) => model.prefill(ids),
        }
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        match self {
            Self::Dense(model) => model.speculative_draft(),
            Self::Inkling(_) => None,
        }
    }
}
