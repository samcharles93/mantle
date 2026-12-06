//! Fitting the KV cache to a device memory budget.
//!
//! The budget tests set it explicitly, so the outcome does not depend on what
//! else holds memory on the card; the measured-memory tests read the card. Qwen3-0.6B has no sliding layers, so its KV cache
//! grows by the same number of bytes per position and the fitted context can
//! be predicted exactly from a small reference load.

#![cfg(feature = "full-parity")]

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions, FIT_HEADROOM};

const MODEL: &str = "Qwen3-0.6B.mcf";

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping fit tests: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

fn load(options: &DeviceOptions) -> Option<Result<DeviceModel, DeviceError>> {
    let path = mantle_testkit::model_dir().join(MODEL);
    if !path.exists() {
        mantle_testkit::skip!("skipping {MODEL}: {} does not exist", path.display());
        return None;
    }
    Some(DeviceModel::load(device_or_skip()?, &path, options))
}

#[test]
fn a_tight_budget_fits_the_context_and_a_floor_refuses() {
    let _gpu = mantle_testkit::gpu_lock();
    let reference_context = 256;
    let Some(reference) = load(&DeviceOptions {
        max_context: reference_context,
        ..DeviceOptions::default()
    }) else {
        return;
    };
    let reference = *reference.expect("reference load").residency();
    let per_position = reference.kv_bytes / reference_context;
    assert_eq!(
        per_position * reference_context,
        reference.kv_bytes,
        "uniform layers"
    );
    let fixed = reference.weight_bytes + reference.scratch_bytes;

    // Room for exactly 5000 positions once the headroom is set aside.
    let target = 5000;
    let budget = fixed + FIT_HEADROOM + target * per_position;
    let fitting = DeviceOptions {
        max_context: usize::MAX,
        vram_budget: Some(budget),
        fit_context: Some(1024),
        ..DeviceOptions::default()
    };
    let mut model = load(&fitting).expect("present").expect("fitted load");
    let report = *model.residency();
    let model_max = report
        .requested_context
        .expect("fitting lowered the context");
    assert!(
        model_max > target,
        "the model maximum {model_max} must not fit"
    );
    assert_eq!(report.context, target);
    assert_eq!(model.max_context(), target);
    assert_eq!(report.kv_bytes, target * per_position);
    assert_eq!(report.total_needed, fixed + report.kv_bytes);

    // The fitted model decodes.
    model
        .forward_token(1000)
        .expect("decode at the fitted context");
    drop(model);

    // A floor above what fits refuses with the requested context's breakdown.
    let refused = load(&DeviceOptions {
        fit_context: Some(target + 1),
        ..fitting
    })
    .expect("present");
    match refused {
        Err(DeviceError::InsufficientVram {
            needed,
            free,
            weights,
            kv,
            scratch,
            context,
        }) => {
            assert_eq!(free, budget);
            assert_eq!(context, model_max);
            assert!(weights + scratch >= fixed, "drift only adds to the plan");
            assert_eq!(kv, model_max * per_position);
            assert_eq!(needed, weights + kv + scratch);
        }
        Err(other) => panic!("expected InsufficientVram, got {other}"),
        Ok(_) => panic!("a floor above the fitted context must refuse"),
    }

    // Without fitting the same budget refuses outright.
    let strict = load(&DeviceOptions {
        fit_context: None,
        ..fitting
    })
    .expect("present");
    assert!(matches!(strict, Err(DeviceError::InsufficientVram { .. })));
}

/// Free device memory as an independent observer sees it.
fn free_now() -> usize {
    device_or_skip()
        .expect("device")
        .mem_info()
        .expect("mem_info")
        .0
}

#[test]
fn a_fitted_load_leaves_the_headroom_free_on_the_device() {
    let _gpu = mantle_testkit::gpu_lock();
    let Some(model) = load(&DeviceOptions {
        max_context: usize::MAX,
        fit_context: Some(1024),
        ..DeviceOptions::default()
    }) else {
        return;
    };
    let mut model = model.expect("fitted load");
    let report = *model.residency();
    assert!(
        report.requested_context.is_some(),
        "the model maximum must not fit this card, so fitting has to lower it"
    );
    model
        .forward_token(1000)
        .expect("decode at the fitted context");

    // The context was chosen from memory measured after the weights went up,
    // so what is left is the headroom, give or take the last position.
    let slack = 16 << 20;
    assert!(
        report.free_after + slack >= FIT_HEADROOM,
        "free after load {} is short of the headroom {FIT_HEADROOM}",
        report.free_after
    );
    let free = free_now();
    assert!(
        free + slack >= FIT_HEADROOM,
        "device reports {free} free after load, short of the headroom {FIT_HEADROOM}"
    );
}

#[test]
fn an_explicit_context_past_measured_memory_is_refused_not_a_cuda_error() {
    let _gpu = mantle_testkit::gpu_lock();
    let reference_context = 256;
    let Some(reference) = load(&DeviceOptions {
        max_context: reference_context,
        ..DeviceOptions::default()
    }) else {
        return;
    };
    let reference = *reference.expect("reference load").residency();
    let per_position = reference.kv_bytes / reference_context;
    let fixed = reference.weight_bytes + reference.scratch_bytes;
    let drift = reference.actual_resident_bytes.saturating_sub(fixed);
    if drift < 4 * per_position {
        mantle_testkit::skip!("skipping: the plan matches the upload to within {drift} bytes");
        return;
    }

    // The plan says this fits in free memory, but the upload takes `drift`
    // more than planned, so only the measurement can tell it does not.
    let free = free_now();
    let context = (free - fixed - drift / 2) / per_position;
    let refused = load(&DeviceOptions {
        max_context: context,
        ..DeviceOptions::default()
    })
    .expect("present");
    match refused {
        Err(DeviceError::InsufficientVram {
            needed,
            free: reported,
            weights,
            kv,
            scratch,
            context: asked,
        }) => {
            assert_eq!(asked, context);
            assert_eq!(kv, context * per_position);
            assert_eq!(needed, weights + kv + scratch);
            assert!(
                needed > reported,
                "needed {needed} must exceed free {reported}"
            );
            assert!(weights + scratch >= fixed + drift / 2);
        }
        Err(other) => panic!("expected InsufficientVram, got {other}"),
        Ok(_) => panic!("a context that only fits the plan must be refused"),
    }
}
