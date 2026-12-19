//! Adversarial container, index, quantization, and safetensors security tests.

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use mcf::{
    DType, File, MAX_SECTION_COUNT, MAX_TENSOR_RANK, McfError, QUANT_INFO_VERSION, QuantDomain,
    QuantInfo, QuantRecord, SAFETENSORS_INDEX_FILE, SECTION_SIZE, SafetensorsModel, SectionType,
    TENSOR_INDEX_FLAG_SORTED_BY_NAME, TENSOR_INDEX_VERSION, TensorIndex, TensorIndexRecord, Writer,
    decode_audio_tokenizer_section, encode_audio_tokenizer_section, encode_quant_info_section,
    encode_tensor_index_section, validate_tensor_store,
};

fn put_u16(data: &mut [u8], off: usize, value: u16) {
    data[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(data: &mut [u8], off: usize, value: u32) {
    data[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(data: &mut [u8], off: usize, value: u64) {
    data[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mantle-mcf-sec-{tag}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

#[test]
fn duplicate_section_types_are_rejected() {
    // Two distinct non-overlapping sections sharing SectionType::HF_CONFIG_JSON.
    let mut data = vec![0u8; 104];
    data[0..4].copy_from_slice(b"MCF\0");
    put_u16(&mut data, 4, 1);
    put_u16(&mut data, 6, 2);
    put_u32(&mut data, 8, 40);
    put_u32(&mut data, 12, 2);
    put_u64(&mut data, 16, 56);
    put_u64(&mut data, 24, 104);
    for (index, offset) in [40u64, 48u64].iter().enumerate() {
        let base = 56 + index * SECTION_SIZE;
        put_u32(&mut data, base, SectionType::HF_CONFIG_JSON.0);
        put_u32(&mut data, base + 4, 1);
        put_u64(&mut data, base + 8, *offset);
        put_u64(&mut data, base + 16, 4);
    }
    let err = File::from_bytes(data).err().expect("duplicate section");
    assert!(matches!(err, McfError::Corrupt(msg) if msg.contains("duplicate")));
}

#[test]
fn non_standard_v1_header_size_is_rejected() {
    let mut data = vec![0u8; 80];
    data[0..4].copy_from_slice(b"MCF\0");
    put_u16(&mut data, 4, 1);
    put_u16(&mut data, 6, 2);
    put_u32(&mut data, 8, 48); // > 40 trailing covert bytes
    put_u32(&mut data, 12, 1);
    put_u64(&mut data, 16, 56);
    put_u64(&mut data, 24, 80);
    put_u32(&mut data, 56, SectionType::HF_CONFIG_JSON.0);
    put_u32(&mut data, 60, 1);
    put_u64(&mut data, 64, 48);
    put_u64(&mut data, 72, 4);
    assert!(matches!(File::from_bytes(data), Err(McfError::Corrupt(_))));
}

#[test]
fn excessive_section_count_is_rejected() {
    let mut data = vec![0u8; 72];
    data[0..4].copy_from_slice(b"MCF\0");
    put_u16(&mut data, 4, 1);
    put_u16(&mut data, 6, 2);
    put_u32(&mut data, 8, 40);
    put_u32(&mut data, 12, MAX_SECTION_COUNT + 1);
    put_u64(&mut data, 16, 48);
    put_u64(&mut data, 24, 72);
    assert!(matches!(File::from_bytes(data), Err(McfError::Corrupt(_))));
}

#[test]
fn bounded_section_read_rejects_oversized_payload() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, &[b'a'; 128])
        .expect("write");
    writer.finalise().expect("finalise");
    let file = File::from_bytes(writer.into_inner().into_inner()).expect("parse");
    let section = file.section(SectionType::HF_CONFIG_JSON).expect("sec");
    assert!(file.read_section_bounded(section, 64).is_err());
    assert!(file.section_data_bounded(section, 64).is_err());
    assert_eq!(
        file.read_section_bounded(section, 128).expect("ok").len(),
        128
    );
}

#[test]
fn tensor_index_rejects_table_overlap_duplicates_spoofed_sort_and_reserved() {
    let records = vec![
        TensorIndexRecord {
            name: "a".to_string(),
            dtype: DType::F32,
            shape: vec![2],
            shard_index: 0,
            data_off: 40,
            data_size: 8,
        },
        TensorIndexRecord {
            name: "b".to_string(),
            dtype: DType::F32,
            shape: vec![2],
            shard_index: 0,
            data_off: 48,
            data_size: 8,
        },
    ];
    let good = encode_tensor_index_section(&records).expect("encode");
    assert!(TensorIndex::parse(&good).is_ok());

    // 1) entries_off overlapping the 48-byte index header.
    let mut overlap_hdr = good.clone();
    put_u64(&mut overlap_hdr, 16, 0);
    assert!(TensorIndex::parse(&overlap_hdr).is_err());

    // 2) dims_off overlapping entries table.
    let mut overlap_tables = good.clone();
    put_u64(&mut overlap_tables, 24, 48);
    assert!(TensorIndex::parse(&overlap_tables).is_err());

    // 3) Duplicate tensor name (both sorted and unsorted).
    let strings_off = u64::from_le_bytes(good[32..40].try_into().unwrap()) as usize;
    let mut dup_sorted = good.clone();
    dup_sorted[strings_off + 1] = b'a';
    assert!(TensorIndex::parse(&dup_sorted).is_err());

    let mut dup_unsorted = dup_sorted.clone();
    let flags = u32::from_le_bytes(dup_unsorted[4..8].try_into().unwrap());
    put_u32(
        &mut dup_unsorted,
        4,
        flags & !TENSOR_INDEX_FLAG_SORTED_BY_NAME,
    );
    assert!(TensorIndex::parse(&dup_unsorted).is_err());

    // 4) Spoofed sorted flag when entries are actually descending ("b", "a").
    let mut spoofed_sort = good.clone();
    spoofed_sort[strings_off] = b'z';
    assert!(TensorIndex::parse(&spoofed_sort).is_err());

    // 5) Non-zero reserved bytes at entry offset 20..24.
    let mut bad_reserved = good.clone();
    put_u32(&mut bad_reserved, 48 + 20, 1);
    assert!(TensorIndex::parse(&bad_reserved).is_err());

    // 6) Encoder rejects duplicate names and excessive rank.
    let dup_records = vec![records[0].clone(), records[0].clone()];
    assert!(encode_tensor_index_section(&dup_records).is_err());
    let mut huge_rank = records[0].clone();
    huge_rank.shape = vec![1; (MAX_TENSOR_RANK + 1) as usize];
    assert!(encode_tensor_index_section(&[huge_rank]).is_err());
}

#[test]
fn quant_info_and_audio_tokenizer_reject_trailing_and_invalid_values() {
    let rec = QuantRecord {
        tensor_index: 0,
        method: DType::Q8.0 as u8,
        domain: QuantDomain::Weights as u8,
        block_size: 32,
        super_size: 0,
        min_clip: -1.0,
        max_clip: 1.0,
    };
    let mut bytes = encode_quant_info_section(&[rec]).expect("encode");
    bytes.push(0);
    assert!(QuantInfo::parse(&bytes).is_err(), "trailing bytes rejected");

    let dup = encode_quant_info_section(&[rec, rec]).expect("encode dup");
    assert!(
        QuantInfo::parse(&dup).is_err(),
        "duplicate tensor_index rejected"
    );

    let mut nan_rec = rec;
    nan_rec.min_clip = f32::NAN;
    let nan_bytes = encode_quant_info_section(&[nan_rec]).expect("encode nan");
    assert!(QuantInfo::parse(&nan_bytes).is_err(), "NaN clip rejected");

    let mut audio = encode_audio_tokenizer_section(b"{}", b"st");
    audio.push(0);
    assert!(decode_audio_tokenizer_section(&audio).is_err());
}

#[test]
fn tensor_store_rejects_partial_overlap_but_allows_exact_dedup() {
    let build = |off_b: u64, size_b: u64| -> File {
        let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin");
        let base = td.current_abs_offset().expect("off");
        td.write_all(&[0u8; 32]).expect("data");
        td.end().expect("end");
        let records = vec![
            TensorIndexRecord {
                name: "a".to_string(),
                dtype: DType::F32,
                shape: vec![4],
                shard_index: 0,
                data_off: base,
                data_size: 16,
            },
            TensorIndexRecord {
                name: "b".to_string(),
                dtype: DType::F32,
                shape: vec![4],
                shard_index: 0,
                data_off: base + off_b,
                data_size: size_b,
            },
        ];
        let idx = encode_tensor_index_section(&records).expect("index");
        writer
            .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
            .expect("write idx");
        writer.finalise().expect("finalise");
        File::from_bytes(writer.into_inner().into_inner()).expect("parse")
    };

    // Exact dedup sharing [base, base+16) is allowed.
    let dedup = build(0, 16);
    let idx = TensorIndex::parse(
        dedup
            .section_data(dedup.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap(),
    )
    .unwrap();
    assert!(validate_tensor_store(&dedup, &idx).is_ok());

    // Partial overlap [base+8, base+24) is rejected.
    let partial = build(8, 16);
    let idx = TensorIndex::parse(
        partial
            .section_data(partial.section(SectionType::TENSOR_INDEX).unwrap())
            .unwrap(),
    )
    .unwrap();
    let err = validate_tensor_store(&partial, &idx).expect_err("partial overlap");
    assert!(err.to_string().contains("overlap"), "{err}");

    let _ = QUANT_INFO_VERSION;
}

#[test]
fn safetensors_index_blocks_path_traversal_and_symlink_escape() {
    let root = temp_dir("st-traversal");
    let ckpt = root.join("ckpt");
    fs::create_dir_all(&ckpt).expect("mkdir ckpt");

    // Create a valid safetensors file OUTSIDE ckpt.
    let outside = root.join("secret.safetensors");
    let hdr = r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(hdr.as_bytes());
    raw.push(42);
    fs::write(&outside, &raw).expect("write outside");

    // 1) Relative traversal `../secret.safetensors`
    fs::write(
        ckpt.join(SAFETENSORS_INDEX_FILE),
        r#"{"weight_map":{"x":"../secret.safetensors"}}"#,
    )
    .expect("write index");
    assert!(SafetensorsModel::open(&ckpt).is_err());

    // 2) Absolute path
    fs::write(
        ckpt.join(SAFETENSORS_INDEX_FILE),
        format!(
            r#"{{"weight_map":{{"x":{:?}}}}}"#,
            outside.to_string_lossy()
        ),
    )
    .expect("write abs index");
    assert!(SafetensorsModel::open(&ckpt).is_err());

    // 3) Symlink inside ckpt pointing outside
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, ckpt.join("escape.safetensors")).expect("symlink");
        fs::write(
            ckpt.join(SAFETENSORS_INDEX_FILE),
            r#"{"weight_map":{"x":"escape.safetensors"}}"#,
        )
        .expect("write symlink index");
        assert!(SafetensorsModel::open(&ckpt).is_err());
    }

    let _ = fs::remove_dir_all(&root);
}

/// Writes a small container with an `integrity.v1` manifest (plus optional
/// `provenance.v1` and `extra` aux entries) to `path`; returns the manifest
/// and the weights' file offset.
fn write_integrity_container_with_provenance(
    path: &std::path::Path,
    provenance: Option<&mcf::Provenance>,
    extra: &[mcf::AuxEntryRecord],
) -> (mcf::IntegrityManifest, u64) {
    let mut writer = Writer::new(fs::File::create(path).expect("create")).expect("writer");
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, br#"{"model_type":"qwen3"}"#)
        .expect("cfg");
    writer
        .write_section(
            SectionType::TOKENIZER_CONFIG_JSON,
            1,
            br#"{"chat_template":"{{ messages }}"}"#,
        )
        .expect("tok_cfg");
    let mut td = writer
        .begin_section(SectionType::TENSOR_DATA, 1)
        .expect("td");
    let off = td.current_abs_offset().expect("off");
    let weights = vec![0x3Cu8; 256];
    td.write_all(&weights).expect("weights");
    td.end().expect("end td");
    let idx = encode_tensor_index_section(&[TensorIndexRecord {
        name: "w".to_string(),
        dtype: DType::F32,
        shape: vec![64],
        shard_index: 0,
        data_off: off,
        data_size: 256,
    }])
    .expect("idx");
    writer
        .write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
        .expect("write idx");

    let readback = fs::File::open(path).expect("readback");
    let manifest = mcf::build_integrity_from_file(
        &readback,
        writer.minor(),
        writer.flags(),
        writer.sections(),
    )
    .expect("build integrity");
    let aux = mcf::encode_integrity_aux_section(&manifest, provenance, extra).expect("aux");
    writer
        .write_section(SectionType::AUX_DATA, mcf::AUX_DATA_VERSION, &aux)
        .expect("write aux");
    writer.finalise().expect("finalise");

    (manifest, off)
}

/// Writes a small container with an `integrity.v1` manifest (plus `extra` aux
/// entries) to `path`; returns the manifest and the weights' file offset.
fn write_integrity_container(
    path: &std::path::Path,
    extra: &[mcf::AuxEntryRecord],
) -> (mcf::IntegrityManifest, u64) {
    write_integrity_container_with_provenance(path, None, extra)
}

#[test]
fn integrity_manifest_detects_metadata_header_and_weight_tampering() {
    let dir = temp_dir("integrity-tamper");
    let path = dir.join("model.mcf");

    let (manifest, off) = write_integrity_container(&path, &[]);

    // 1) Clean container passes both Fast and Full verification (file-backed and mapped).
    let file_open = File::open(&path).expect("open");
    let fast = mcf::verify_container(&file_open, mcf::VerifyMode::Fast).expect("fast ok");
    assert_eq!(fast.status, mcf::IntegrityStatus::VerifiedFast);
    assert_eq!(fast.tensor_chunks_checked, 0);
    assert_eq!(fast.tensor_chunks_total, 1);

    let file_map = File::map(&path).expect("map");
    let full = mcf::verify_container(&file_map, mcf::VerifyMode::Full).expect("full ok");
    assert_eq!(full.status, mcf::IntegrityStatus::VerifiedFull);
    assert_eq!(full.tensor_chunks_checked, 1);
    assert_eq!(
        full.root_digest.as_deref(),
        Some(manifest.root_digest.as_str())
    );

    let original_bytes = fs::read(&path).expect("read bytes");

    // 2) Flip 1 byte in TOKENIZER_CONFIG_JSON (e.g., tampering chat_template):
    //    caught immediately by BOTH Fast and Full modes.
    let tok_sec = *file_open
        .section(SectionType::TOKENIZER_CONFIG_JSON)
        .unwrap();
    let mut tampered_tpl = original_bytes.clone();
    tampered_tpl[tok_sec.offset as usize] ^= 0x01;
    let f = File::from_bytes(tampered_tpl).expect("still structurally valid");
    let err = mcf::verify_container(&f, mcf::VerifyMode::Fast).expect_err("must detect tpl flip");
    assert!(matches!(err, McfError::Integrity(_)), "{err}");

    // 3) Flip 1 byte inside TensorData weights: caught by Full mode.
    let mut tampered_weight = original_bytes.clone();
    tampered_weight[off as usize + 17] ^= 0x80;
    let f = File::from_bytes(tampered_weight).expect("still structurally valid");
    let err =
        mcf::verify_container(&f, mcf::VerifyMode::Full).expect_err("must detect weight flip");
    assert!(
        matches!(err, McfError::Integrity(ref msg) if msg.contains("chunk 0")),
        "{err}"
    );

    // 4) Flip header flags bit: caught by header_binding in Fast mode.
    let mut tampered_hdr = original_bytes.clone();
    tampered_hdr[32] ^= 0x02;
    let f = File::from_bytes(tampered_hdr).expect("still structurally valid");
    let err = mcf::verify_container(&f, mcf::VerifyMode::Fast).expect_err("must detect flag flip");
    assert!(matches!(err, McfError::Integrity(_)), "{err}");

    // 5) Detached Ed25519 sign + verify with OpenSSL PKCS#8/SPKI PEM and hex,
    //    plus wrong-key rejection (RFC 8410 §10.3 & RFC 8032 §7.1 test vectors).
    const PRIV_PEM: &str = "\
-----BEGIN PRIVATE KEY-----
MC4CAQAwBQYDK2VwBCIEINTuctv5E1hK1bbY8fdp+K06/nwoy/HU++CXqI9EdVhC
-----END PRIVATE KEY-----
";
    const PUB_PEM: &str = "\
-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAGb9ECWmEzf6FQbrBZ9w7lshQhqowtrbLDFw4rXAxZuE=
-----END PUBLIC KEY-----
";
    const OTHER_PUB_HEX: &str = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";

    let sk = mcf::parse_secret_key(PRIV_PEM).expect("sk pem");
    let (pk, _) = mcf::parse_public_key(PUB_PEM).expect("pk pem");
    let bundle = mcf::sign_container_file(&path, &sk, None).expect("sign");
    mcf::verify_signature_bundle(&bundle, &pk, &manifest.root_digest, Some(&path))
        .expect("signature verifies");

    let (other_pk, _) = mcf::parse_public_key(OTHER_PUB_HEX).expect("other pk hex");
    assert!(
        mcf::verify_signature_bundle(&bundle, &other_pk, &manifest.root_digest, Some(&path))
            .is_err(),
        "wrong public key must fail"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn integrity_verifies_with_an_aux_entry_of_unknown_kind() {
    let dir = temp_dir("integrity-unknown-kind");
    let path = dir.join("model.mcf");
    let provenance = mcf::Provenance {
        source_repo: Some("example/model".to_string()),
        tool: Some("mantle-test".to_string()),
        operation: Some("pack".to_string()),
        ..Default::default()
    };
    let extra = [
        mcf::AuxEntryRecord {
            name: "custom.note".to_string(),
            kind: mcf::AuxKind::Bytes,
            payload: b"opaque-metadata".to_vec(),
        },
        mcf::AuxEntryRecord {
            name: "zz.future".to_string(),
            kind: mcf::AuxKind::Bytes,
            payload: vec![1, 2, 3],
        },
    ];
    let (manifest, _) = write_integrity_container_with_provenance(&path, Some(&provenance), &extra);

    // Rewrite the second unknown entry's kind byte to one this reader does not
    // define, as a newer writer would. The kind byte sits 12 bytes before the
    // name.
    let mut bytes = fs::read(&path).expect("read");
    let name_at = bytes
        .windows(9)
        .position(|w| w == b"zz.future")
        .expect("entry name");
    assert_eq!(bytes[name_at - 12], mcf::AuxKind::Bytes.to_u8());
    bytes[name_at - 12] = 0x77;

    let f = File::from_bytes(bytes).expect("open");
    let (parsed_manifest, parsed_prov) =
        mcf::read_integrity_metadata(&f).expect("read integrity + provenance");
    assert_eq!(parsed_manifest.as_ref(), Some(&manifest));
    assert_eq!(parsed_prov.as_ref(), Some(&provenance));

    let report = mcf::verify_container(&f, mcf::VerifyMode::Full).expect("verify");
    assert_eq!(report.status, mcf::IntegrityStatus::VerifiedFull);
    assert_eq!(
        report.root_digest.as_deref(),
        Some(manifest.root_digest.as_str())
    );
    assert_eq!(report.provenance.as_ref(), Some(&provenance));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn provenance_wrong_kind_and_malformed_json_are_rejected() {
    let dir = temp_dir("provenance-errors");

    // 1) provenance.v1 with non-JSON kind (AuxKind::Bytes) must error.
    let bytes_path = dir.join("prov-bytes.mcf");
    let bad_kind = [mcf::AuxEntryRecord {
        name: mcf::PROVENANCE_ENTRY_NAME.to_string(),
        kind: mcf::AuxKind::Bytes,
        payload: br#"{"tool":"mantle"}"#.to_vec(),
    }];
    write_integrity_container(&bytes_path, &bad_kind);
    let bytes_raw = fs::read(&bytes_path).expect("read");
    let f = File::from_bytes(bytes_raw.clone()).expect("open");
    let err = mcf::read_integrity_metadata(&f).expect_err("non-JSON provenance must fail");
    assert!(
        matches!(err, McfError::Integrity(ref msg) if msg.contains("provenance.v1") && msg.contains("JSON kind")),
        "{err}"
    );
    let err = mcf::verify_container(&f, mcf::VerifyMode::Fast)
        .expect_err("verify_container must reject non-JSON provenance");
    assert!(matches!(err, McfError::Integrity(_)), "{err}");

    // 2) provenance.v1 with an unknown kind byte must also error (standard
    //    entry kind mismatch, not silently skipped).
    let mut unknown_kind = bytes_raw;
    let name_bytes = mcf::PROVENANCE_ENTRY_NAME.as_bytes();
    let name_at = unknown_kind
        .windows(name_bytes.len())
        .position(|w| w == name_bytes)
        .expect("provenance.v1 name");
    assert_eq!(unknown_kind[name_at - 12], mcf::AuxKind::Bytes.to_u8());
    unknown_kind[name_at - 12] = 0x77;
    let f = File::from_bytes(unknown_kind).expect("open");
    let err = mcf::read_integrity_metadata(&f).expect_err("unknown-kind provenance must fail");
    assert!(
        matches!(err, McfError::Integrity(ref msg) if msg.contains("provenance.v1") && msg.contains("JSON kind")),
        "{err}"
    );

    // 3) provenance.v1 with AuxKind::Json but malformed JSON must error.
    let bad_json_path = dir.join("prov-bad-json.mcf");
    let bad_json = [mcf::AuxEntryRecord {
        name: mcf::PROVENANCE_ENTRY_NAME.to_string(),
        kind: mcf::AuxKind::Json,
        payload: b"{not valid json".to_vec(),
    }];
    write_integrity_container(&bad_json_path, &bad_json);
    let f = File::open(&bad_json_path).expect("open");
    let err = mcf::read_integrity_metadata(&f).expect_err("malformed provenance JSON must fail");
    assert!(
        matches!(err, McfError::Integrity(ref msg) if msg.contains("parse provenance.v1")),
        "{err}"
    );
    let err = mcf::verify_container(&f, mcf::VerifyMode::Fast)
        .expect_err("verify_container must reject malformed provenance JSON");
    assert!(matches!(err, McfError::Integrity(_)), "{err}");

    // 4) provenance.v1 with valid JSON of wrong field type must also error.
    let wrong_type_path = dir.join("prov-wrong-type.mcf");
    let wrong_type = [mcf::AuxEntryRecord {
        name: mcf::PROVENANCE_ENTRY_NAME.to_string(),
        kind: mcf::AuxKind::Json,
        payload: br#"{"source_repo":123}"#.to_vec(),
    }];
    write_integrity_container(&wrong_type_path, &wrong_type);
    let f = File::open(&wrong_type_path).expect("open");
    let err = mcf::read_integrity_metadata(&f).expect_err("wrong-schema provenance JSON must fail");
    assert!(
        matches!(err, McfError::Integrity(ref msg) if msg.contains("parse provenance.v1")),
        "{err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn audio_tokenizer_directory_version_must_match_payload() {
    let golden = include_bytes!("../fixtures/golden.mcf").to_vec();
    let file = File::from_bytes(golden.clone()).expect("golden opens");
    let position = file
        .sections()
        .iter()
        .position(|s| s.ty == SectionType::AUDIO_TOKENIZER)
        .expect("golden has an audio tokenizer");
    assert!(file.audio_tokenizer_payload().expect("decodes").is_some());

    let mut bytes = golden;
    let version_at = file.header().section_dir_offset as usize + position * SECTION_SIZE + 4;
    put_u32(&mut bytes, version_at, 2);
    let file = File::from_bytes(bytes).expect("the rest of the container still opens");
    let err = file
        .audio_tokenizer_payload()
        .expect_err("directory version 2 with a version 1 payload");
    assert!(
        matches!(err, McfError::AudioTokenizer(ref m) if m.contains("directory version")),
        "{err}"
    );
    assert!(file.section(SectionType::TENSOR_INDEX).is_some());
}
