//! Parity gates for D1 System One execution (`engine::d1` + `prefill::forward_slots`).
//!
//! - Default tier: verifies `visible_key_ranges`, causal parity against
//!   `Model::prefill`, and `Causal` vs `Set` discrimination on the tiny
//!   `qwen3_5` fixture (hybrid DeltaNet + full attention).
//! - Full-parity tier (`--features full-parity`): loads `/work/models/mcf/d1-2B.mcf`
//!   and checks every System One primitive (`noul`, packed `set` multi-question,
//!   `choice`, `score`, `multiple`, pointer `text`/`number`/`date`, `estimate`)
//!   against the committed float32 HF reference in `oracle/d1_2b/oracle.json`.

use std::path::{Path, PathBuf};

use mantle_engine::d1::{DecisionMask, visible_key_ranges};
use mantle_engine::forward::Model as ForwardModel;
use mantle_engine::generate::Model as GenerateModel;
use mantle_engine::loader::{LoadOptions, load_model};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn visible_key_ranges_cover_causal_state_prompt_and_packed_set() {
    let causal = visible_key_ranges(&DecisionMask::Causal, 4).expect("causal");
    assert_eq!(
        causal,
        vec![
            [(0, 1), (0, 0)],
            [(0, 2), (0, 0)],
            [(0, 3), (0, 0)],
            [(0, 4), (0, 0)],
        ]
    );

    let state = visible_key_ranges(&DecisionMask::State { state_len: 2 }, 4).expect("state");
    assert_eq!(
        state,
        vec![
            [(0, 2), (0, 0)],
            [(0, 2), (0, 0)],
            [(0, 3), (0, 0)],
            [(0, 4), (0, 0)],
        ]
    );

    // State [0..2), q1 [2..4), q2 [4..6)
    let question = [-1, -1, 1, 1, 2, 2];
    let set = visible_key_ranges(
        &DecisionMask::Set {
            state_len: 2,
            question: &question,
        },
        6,
    )
    .expect("set");
    assert_eq!(
        set,
        vec![
            [(0, 6), (0, 0)], // state token 0 sees whole packed sequence
            [(0, 6), (0, 0)], // state token 1 sees whole packed sequence
            [(0, 4), (0, 0)], // q1 sees state + q1 (contiguous)
            [(0, 4), (0, 0)],
            [(0, 2), (4, 6)], // q2 sees state + q2 (two disjoint spans)
            [(0, 2), (4, 6)],
        ]
    );
}

#[test]
fn forward_slots_causal_matches_prefill_and_discriminates_set_mask() {
    let tokens: Vec<i32> = (0..12).map(|i| (i * 5) % 50 + 2).collect();

    let mut ref_model = ForwardModel::new(
        load_model(fixture("qwen3_5"), 64, &LoadOptions::default()).expect("load"),
    )
    .expect("model");
    let want_last = ref_model.prefill(&tokens).expect("ref prefill");

    let mut slot_model = ForwardModel::new(
        load_model(fixture("qwen3_5"), 64, &LoadOptions::default()).expect("load"),
    )
    .expect("model");
    let causal_out = slot_model
        .forward_slots(
            &tokens,
            &DecisionMask::Causal,
            &[tokens.len() - 1],
            &[3, 7],
            6,
        )
        .expect("causal forward_slots");
    assert_eq!(causal_out.code_logits.len(), 1);
    assert_eq!(causal_out.pointer_hidden.len(), 2 * causal_out.hidden_size);
    assert_eq!(causal_out.state_hidden.len(), 6 * causal_out.hidden_size);

    let causal_err = relative(&causal_out.code_logits[0], &want_last);

    let question = [-1, -1, -1, -1, -1, -1, 1, 1, 1, 2, 2, 2];
    let set_out = slot_model
        .forward_slots(
            &tokens,
            &DecisionMask::Set {
                state_len: 6,
                question: &question,
            },
            &[8, 11],
            &[],
            0,
        )
        .expect("set forward_slots");
    let set_vs_causal = relative(&set_out.code_logits[1], &want_last);
    eprintln!(
        "qwen3_5 forward_slots: causal_err={causal_err:.2e}, set_vs_causal={set_vs_causal:.2e}"
    );
    assert!(
        causal_err < 1e-5,
        "causal slot logits drifted: {causal_err:.2e}"
    );
    assert!(
        set_vs_causal > 1e-2,
        "set mask did not diverge from causal ({set_vs_causal:.2e})"
    );
}

#[cfg(feature = "full-parity")]
mod full_parity {
    use super::*;
    use mantle_engine::d1::prompt::{
        D1Config, DecisionTokenizer, SystemOneOptions, parse_question, run_system_one,
    };
    use mantle_model::arch::load_hf_config_bytes;
    use mantle_tokenizer::Tokenizer;
    use serde_json::Value;

    struct MantleTokenizerAdapter {
        tok: Tokenizer,
        specials: Vec<String>,
        bos: Option<String>,
    }

    impl MantleTokenizerAdapter {
        fn from_mcf(file: &mcf::File) -> Self {
            let tok_sec = file
                .section(mcf::SectionType::TOKENIZER_JSON)
                .expect("TOKENIZER_JSON");
            let tok_bytes = file.read_section(tok_sec).expect("read tokenizer.json");
            let cfg_bytes = file
                .section(mcf::SectionType::TOKENIZER_CONFIG_JSON)
                .map(|s| file.read_section(s).expect("read tokenizer_config.json"))
                .unwrap_or_default();
            let tok = Tokenizer::from_slices(&tok_bytes, &cfg_bytes).expect("Tokenizer");
            let specials = tok.special_tokens();
            let bos = tok.bos_id().map(|id| tok.token_string(id).to_string());
            Self { tok, specials, bos }
        }
    }

    impl DecisionTokenizer for MantleTokenizerAdapter {
        fn encode_raw(&self, text: &str) -> Result<Vec<i32>, String> {
            self.tok
                .encode_raw(text)
                .map(|v| v.into_iter().map(|id| id as i32).collect())
                .map_err(|e| e.to_string())
        }

        fn decode_bytes(&self, ids: &[i32]) -> Result<Vec<u8>, String> {
            let u32s: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
            self.tok.decode_bytes(&u32s).map_err(|e| e.to_string())
        }

        fn special_tokens(&self) -> Vec<String> {
            self.specials.clone()
        }

        fn bos_token(&self) -> Option<String> {
            self.bos.clone()
        }
    }

    #[test]
    fn d1_2b_matches_hf_float32_oracle_across_all_system_one_primitives() {
        let model_path = PathBuf::from(
            std::env::var("MANTLE_D1_MODEL")
                .unwrap_or_else(|_| "/work/models/mcf/d1-2B.mcf".to_string()),
        );
        if !model_path.exists() {
            eprintln!("skip: {} not present", model_path.display());
            return;
        }

        let oracle_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/d1_2b/oracle.json");
        let oracle: Value = serde_json::from_slice(
            &std::fs::read(&oracle_path).expect("read oracle/d1_2b/oracle.json"),
        )
        .expect("parse oracle");

        let mcf_file = mcf::File::open(&model_path).expect("open d1-2B.mcf");
        let hf_sec = mcf_file
            .section(mcf::SectionType::HF_CONFIG_JSON)
            .expect("HF_CONFIG_JSON");
        let hf_bytes = mcf_file.read_section(hf_sec).expect("read HF config");
        let hf_cfg = load_hf_config_bytes(&hf_bytes).expect("parse HF config");
        assert!(hf_cfg.is_d1_model(), "d1-2B must be detected as D1Model");
        assert_eq!(hf_cfg.d1_attention_mode(), "set");
        assert_eq!(hf_cfg.d1_effective_codes(), 2);
        assert!(hf_cfg.d1_numbers);
        assert_eq!(hf_cfg.d1_effective_set_size(), 16);

        let cal_bytes = mcf::read_aux_entry_bytes(&mcf_file, mcf::CALIBRATION_ENTRY_NAME)
            .expect("read calibration aux entry");
        assert!(
            cal_bytes.is_some(),
            "d1-2B.mcf must embed calibration.json in AuxData"
        );
        let d1_cfg = D1Config::from_hf(&hf_cfg, cal_bytes.as_deref()).expect("D1Config");
        let tok = MantleTokenizerAdapter::from_mcf(&mcf_file);

        let instance = load_model(&model_path, 4096, &LoadOptions::default()).expect("load d1-2B");
        let mut model = ForwardModel::new(instance).expect("ForwardModel");

        let cases = oracle["cases"].as_array().expect("cases");
        let mut max_prob_diff = 0.0f64;

        for case in cases {
            let name = case["name"].as_str().expect("name");
            let state = &case["state"];
            let q_obj = case["questions"].as_object().expect("questions");
            let mut qs = Vec::with_capacity(q_obj.len());
            for (q_name, q_val) in q_obj {
                qs.push((
                    q_name.clone(),
                    parse_question(q_val).expect("parse question"),
                ));
            }
            let got = run_system_one(
                &tok,
                &d1_cfg,
                state,
                &qs,
                SystemOneOptions::default(),
                |ids, mask, code_slots, ptr_slots, state_w| {
                    model.forward_slots(ids, mask, code_slots, ptr_slots, state_w)
                },
            )
            .unwrap_or_else(|e| panic!("case {name} failed: {e}"));

            let want_resp = &case["response"];
            let want_tokens = want_resp["usage"]["input_tokens"].as_u64().unwrap() as usize;
            eprintln!(
                "d1-2B case {name}: input_tokens got={} want={}",
                got.input_tokens, want_tokens
            );
            assert_eq!(
                got.input_tokens, want_tokens,
                "case {name}: prompt tokenization length diverged from HF"
            );

            let want_answers = want_resp["answers"].as_object().unwrap();
            for (q_name, want_ans) in want_answers {
                let got_ans = got
                    .answers
                    .get(q_name)
                    .unwrap_or_else(|| panic!("case {name}: missing answer {q_name}"));
                eprintln!("  {name}.{q_name}: got={got_ans} | want={want_ans}");
                assert_eq!(got_ans["type"], want_ans["type"]);
                match want_ans["type"].as_str().unwrap() {
                    "noul" => {
                        let d = (got_ans["noul"].as_f64().unwrap()
                            - want_ans["noul"].as_f64().unwrap())
                        .abs();
                        max_prob_diff = max_prob_diff.max(d);
                        assert!(d < 5e-3, "{name}.{q_name}: noul diff {d:.4e}");
                    }
                    "choice" if want_ans.get("choices").is_some() => {
                        assert_eq!(got_ans["choices"], want_ans["choices"]);
                        for (k, wp) in want_ans["probabilities"].as_object().unwrap() {
                            let d = (got_ans["probabilities"][k].as_f64().unwrap()
                                - wp.as_f64().unwrap())
                            .abs();
                            max_prob_diff = max_prob_diff.max(d);
                            assert!(d < 1e-2, "{name}.{q_name}.{k}: multi diff {d:.4e}");
                        }
                    }
                    "choice" => {
                        assert_eq!(got_ans["choice"], want_ans["choice"]);
                        for (k, wp) in want_ans["probabilities"].as_object().unwrap() {
                            let d = (got_ans["probabilities"][k].as_f64().unwrap()
                                - wp.as_f64().unwrap())
                            .abs();
                            max_prob_diff = max_prob_diff.max(d);
                            assert!(d < 1e-2, "{name}.{q_name}.{k}: choice diff {d:.4e}");
                        }
                    }
                    "score" => {
                        assert_eq!(got_ans["score"], want_ans["score"]);
                        for (k, wp) in want_ans["probabilities"].as_object().unwrap() {
                            let d = (got_ans["probabilities"][k].as_f64().unwrap()
                                - wp.as_f64().unwrap())
                            .abs();
                            max_prob_diff = max_prob_diff.max(d);
                            assert!(d < 1e-2, "{name}.{q_name}.{k}: score diff {d:.4e}");
                        }
                    }
                    "text" | "date" => {
                        assert_eq!(
                            got_ans[want_ans["type"].as_str().unwrap()],
                            want_ans[want_ans["type"].as_str().unwrap()]
                        );
                        assert_eq!(got_ans["span"], want_ans["span"]);
                        assert_eq!(got_ans.get("path"), want_ans.get("path"));
                        let d = (got_ans["found"].as_f64().unwrap()
                            - want_ans["found"].as_f64().unwrap())
                        .abs();
                        max_prob_diff = max_prob_diff.max(d);
                        assert!(d < 2e-2, "{name}.{q_name}: found diff {d:.4e}");
                    }
                    "number" if want_ans.get("interval").is_some() => {
                        assert_eq!(got_ans["number"], want_ans["number"]);
                        assert_eq!(got_ans["interval"], want_ans["interval"]);
                    }
                    "number" => {
                        assert_eq!(got_ans["number"], want_ans["number"]);
                        assert_eq!(got_ans["span"], want_ans["span"]);
                        assert_eq!(got_ans["text"], want_ans["text"]);
                        assert_eq!(got_ans.get("path"), want_ans.get("path"));
                    }
                    other => panic!("unexpected type {other}"),
                }
            }
        }

        // Wrong-mask discrimination check: running `packed_set_three_questions`
        // under a causal mask instead of `set` must move probabilities noticeably.
        let set_case = &cases[1];
        let mut qs = Vec::new();
        for (q_name, q_val) in set_case["questions"].as_object().unwrap() {
            qs.push((q_name.clone(), parse_question(q_val).unwrap()));
        }
        let mut wrong_cfg = d1_cfg.clone();
        wrong_cfg.attention = "causal".to_string();
        let wrong = run_system_one(
            &tok,
            &wrong_cfg,
            &set_case["state"],
            &qs,
            SystemOneOptions::default(),
            |ids, mask, code_slots, ptr_slots, state_w| {
                model.forward_slots(ids, mask, code_slots, ptr_slots, state_w)
            },
        )
        .expect("wrong causal run");
        let want_billing = set_case["response"]["answers"]["team"]["probabilities"]["billing"]
            .as_f64()
            .unwrap();
        let wrong_billing = wrong.answers["team"]["probabilities"]["billing"]
            .as_f64()
            .unwrap();
        let wrong_diff = (wrong_billing - want_billing).abs();
        eprintln!(
            "d1-2B CPU parity summary: max_prob_diff={max_prob_diff:.4e}, wrong_causal_mask_diff={wrong_diff:.4e}"
        );
        assert!(
            wrong_diff > 2e-2,
            "causal wrong-mask control did not discriminate ({wrong_diff:.4e})"
        );
    }
}
