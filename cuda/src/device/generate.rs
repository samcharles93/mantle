//! The engine's token-generation interface over the device model, so the
//! sampler, stop sets and streaming in `engine::generate` drive CUDA exactly as
//! they drive the CPU forward.

use mantle_engine::generate::Model;

use super::{DeviceError, DeviceModel};

fn token_id(id: i32) -> Result<u32, String> {
    u32::try_from(id).map_err(|_| format!("token id {id} is negative"))
}

impl DeviceModel {
    fn take_reset_error(&mut self) -> Result<(), String> {
        match self.reset_error.take() {
            Some(error) => Err(format!("device reset failed: {error}")),
            None => Ok(()),
        }
    }
}

impl Model for DeviceModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        DeviceModel::forward_token(self, token_id(id)?).map_err(|e| e.to_string())
    }

    fn reset(&mut self) {
        self.reset_error = DeviceModel::reset(self).err();
    }

    /// A pending reset error refuses, so the reset path that follows reports it.
    fn rewind(&mut self, pos: usize) -> bool {
        self.reset_error.is_none() && DeviceModel::rewind(self, pos)
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        let tokens = ids
            .iter()
            .map(|&id| token_id(id))
            .collect::<Result<Vec<u32>, String>>()?;
        DeviceModel::prefill(self, &tokens).map_err(|e: DeviceError| e.to_string())
    }

    fn prefill_fallback(&self) -> Option<String> {
        self.last_prefill().fallback_reason.clone()
    }

    fn forward_token_greedy(&mut self, id: i32) -> Option<Result<i32, String>> {
        Some((|| {
            self.take_reset_error()?;
            let next = DeviceModel::forward_token_argmax(self, token_id(id)?)
                .map_err(|e| e.to_string())?;
            i32::try_from(next).map_err(|_| format!("argmax token id {next} overflows i32"))
        })())
    }
}
