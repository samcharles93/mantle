//! End-to-end model parity tests comparing `VulkanModel` against the CPU reference.

#[cfg(feature = "full-parity")]
mod real_models {
    use std::path::Path;

    use mantle_engine::generate::Model;
    use mantle_engine::kv::KvDtype;
    use mantle_engine::loader::{LoadOptions, load_model_from_set};
    use mantle_engine::runner::Runner;
    use mantle_vulkan::{VulkanDeviceOptions, VulkanKvType, VulkanModel};

    fn check_model_parity(path: &str, prompt_tokens: &[i32], gen_steps: usize, tol: f32) {
        let p = Path::new(path);
        if !p.exists() {
            eprintln!("skipping {path} (not present)");
            return;
        }
        let set = mcf::ContainerSet::map(p).expect("map mcf");
        let cpu_inst = load_model_from_set(
            &set,
            path,
            512,
            &LoadOptions {
                build_quant_cache: true,
                cache_q8: false,
                cache_type: KvDtype::F32,
                disable_swa: false,
                load_mtp: false,
            },
        )
        .expect("load cpu");
        let mut cpu = Runner::load(cpu_inst).expect("runner");

        let mut vk = VulkanModel::load_from_set(
            &set,
            path,
            &VulkanDeviceOptions {
                max_context: 512,
                kv_type: VulkanKvType::F16,
                ..Default::default()
            },
        )
        .expect("load vulkan");

        let cpu_logits = cpu.prefill(prompt_tokens).expect("cpu prefill");
        let vk_logits = Model::prefill(&mut vk, prompt_tokens).expect("vk prefill");
        assert_eq!(cpu_logits.len(), vk_logits.len());

        let max_diff = cpu_logits
            .iter()
            .zip(&vk_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("{path} prefill max_abs_diff = {max_diff:.6}");
        assert!(max_diff < tol, "{path} prefill diff {max_diff} >= {tol}");

        let mut next = vk_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        let cpu_next = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        assert_eq!(next, cpu_next, "{path} first token mismatch");

        for step in 0..gen_steps {
            let cl = cpu.forward_token(next).expect("cpu step");
            let vl = Model::forward_token(&mut vk, next).expect("vk step");
            let step_diff = cl
                .iter()
                .zip(&vl)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ct = cl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as i32;
            let vt = vl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as i32;
            assert!(
                step_diff < tol,
                "{path} step {step} diff {step_diff} >= {tol}"
            );
            assert_eq!(
                vt, ct,
                "{path} step {step} greedy mismatch: vk={vt} cpu={ct}"
            );

            // Also verify forward_token_greedy agrees on a fresh check?
            // We already verified argmax in kernel_parity; here we advance with vt.
            next = vt;
        }
        println!("{path}: {gen_steps} greedy tokens matched 100%!");
    }

    #[test]
    fn qwen3_0_6b_parity() {
        check_model_parity(
            "/content/drive/MyDrive/MCF/Qwen3-0.6B.mcf",
            &[
                151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198,
            ],
            32,
            0.05,
        );
    }

    #[test]
    fn llama_3_2_1b_parity() {
        check_model_parity(
            "/content/drive/MyDrive/MCF/Llama-3.2-1B-Instruct.mcf",
            &[
                128000, 128006, 882, 128007, 271, 3923, 374, 220, 17, 10, 17, 30, 128009,
            ],
            32,
            0.05,
        );
    }

    #[test]
    fn gemma_3_270m_parity() {
        check_model_parity(
            "/content/drive/MyDrive/MCF/gemma-3-270m-it.mcf",
            &[
                2, 105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778, 236881, 106, 107,
            ],
            32,
            0.15,
        );
    }

    #[test]
    fn gemma_3_4b_parity() {
        check_model_parity(
            "/content/drive/MyDrive/MCF/gemma-3-4b-it.mcf",
            &[
                2, 105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778, 236881, 106, 107,
            ],
            32,
            0.25,
        );
    }

    #[test]
    fn lfm3_1_7b_parity() {
        check_model_parity(
            "/content/drive/MyDrive/MCF/LFM3-1.7B.mcf",
            &[
                124894, 6, 6423, 708, 3689, 364, 528, 325, 317, 528, 327, 7, 6401,
            ],
            32,
            0.05,
        );
    }

    #[test]
    fn qwen35_0_8b_parity() {
        check_model_parity(
            "/content/drive/MyDrive/MCF/Qwen3.5-0.8B.mcf",
            &[
                248045, 74785, 198, 3838, 374, 220, 17, 10, 17, 30, 248046, 198, 248045, 144575,
                198,
            ],
            32,
            0.08,
        );
    }
}
