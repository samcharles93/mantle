//! Device-resident Mamba state across prefill, decode, and reset.

use std::path::Path;

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::Instance;
use mantle_testkit::{argmax, max_abs_diff_checked};
use mantle_vulkan::{VulkanDevice, VulkanDeviceOptions, VulkanModel};

fn tiny(arch: &str) -> Instance {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle/mamba")
        .join(format!("{arch}.mcf"));
    let instance = load_model(path, 64, &LoadOptions::default()).unwrap();
    if arch == "granitemoehybrid" {
        assert!(instance.layers.iter().any(|l| l.moe.is_some()));
    }
    instance
}

#[test]
fn gated_mamba_rejects_incomplete_state_before_device_creation() {
    let mut instance = tiny("falcon_h1");
    instance.layers[0].mamba.as_mut().unwrap().ssm_state.clear();
    let err = VulkanModel::from_instance(instance, &VulkanDeviceOptions::default())
        .err()
        .expect("invalid state must be refused");
    assert!(err.to_string().contains("Mamba geometry"), "{err}");
}

#[test]
fn parallel_and_recurrent_mixers_match_cpu_after_reset() {
    let Ok(dev) = VulkanDevice::new() else {
        eprintln!("skipped Mamba device comparison: Vulkan unavailable");
        return;
    };
    drop(dev);
    for arch in ["falcon_h1", "granitemoehybrid"] {
        let mut cpu = Model::new(tiny(arch)).unwrap();
        let mut gpu =
            VulkanModel::from_instance(tiny(arch), &VulkanDeviceOptions::default()).unwrap();
        let prompt = [3, 11, 4, 1];
        let mut expected = vec![cpu.prefill(&prompt).unwrap()];
        for token in [3, 5, 10] {
            expected.push(cpu.forward_token(token).unwrap());
        }
        let mut worst = 0.0f32;
        for _ in 0..2 {
            let mut actual = vec![gpu.prefill(&[3, 11, 4, 1]).unwrap()];
            assert!(!gpu.rewind(2));
            assert!(gpu.forward_block(&[3, 5]).is_none());
            for token in [3, 5, 10] {
                actual.push(gpu.forward_token(token).unwrap());
            }
            for (got, want) in actual.iter().zip(&expected) {
                assert!(got.iter().all(|value| value.is_finite()));
                worst = worst.max(max_abs_diff_checked(got, want, arch));
                assert_eq!(argmax(got), argmax(want));
            }
            gpu.reset();
        }
        let wrong = max_abs_diff_checked(&gpu.forward_token(1).unwrap(), &expected[0], arch);
        eprintln!("{arch}: CPU/device max={worst:.3e}, missing history={wrong:.3e}");
        assert!(worst < 1e-3 && wrong > 1e-2);
    }
}
