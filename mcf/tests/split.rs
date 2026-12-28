//! Split container (`0x0005 SplitManifest`, MCF v1.7) unit, adversarial,
//! integrity, and signing tests.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use ed25519_dalek::SigningKey;
use mcf::{
    AUX_DATA_VERSION, ContainerSet, DType, File, IntegrityStatus, McfError,
    SPLIT_MANIFEST_FLAG_PRIMARY, SPLIT_MANIFEST_HEADER_SIZE, SPLIT_MANIFEST_VERSION,
    SPLIT_MIN_MINOR, SectionType, SplitManifest, SplitShardEntry, TENSOR_INDEX_FLAG_SHARDED,
    TENSOR_INDEX_VERSION, TensorIndex, TensorIndexRecord, VerifyMode, Writer,
    build_integrity_from_file, compute_split_set_id, encode_integrity_aux_section,
    encode_split_manifest, encode_tensor_index_section, file_sha256, parse_split_shard_name,
    sign_container_file, split_shard_filename, split_shard_stem, validate_split_tensor_store,
    validate_tensor_store, verify_container, verify_container_set, verify_signature_bundle,
};

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mantle-mcf-split-{tag}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn decode_hex32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).expect("hex");
    }
    out
}

fn build_split_set_on_disk(
    dir: &std::path::Path,
    stem: &str,
) -> (PathBuf, PathBuf, Vec<u8>, Vec<u8>) {
    let p0 = dir.join(split_shard_filename(stem, 0, 2).unwrap());
    let p1 = dir.join(split_shard_filename(stem, 1, 2).unwrap());

    let t0_bytes: Vec<u8> = (0u8..64).collect();
    let t1_bytes: Vec<u8> = (64u8..128).collect();

    // Shard 0
    let mut w0 = Writer::new(fs::File::create(&p0).unwrap()).unwrap();
    w0.require_minor(SPLIT_MIN_MINOR).unwrap();
    w0.write_section(SectionType::HF_CONFIG_JSON, 1, br#"{"model_type":"qwen3"}"#)
        .unwrap();
    let mut td0 = w0.begin_section(SectionType::TENSOR_DATA, 1).unwrap();
    let off0 = td0.current_abs_offset().unwrap();
    td0.write_all(&t0_bytes).unwrap();
    td0.end().unwrap();

    // Shard 1
    let mut w1 = Writer::new(fs::File::create(&p1).unwrap()).unwrap();
    w1.require_minor(SPLIT_MIN_MINOR).unwrap();
    let mut td1 = w1.begin_section(SectionType::TENSOR_DATA, 1).unwrap();
    let off1 = td1.current_abs_offset().unwrap();
    td1.write_all(&t1_bytes).unwrap();
    td1.end().unwrap();

    let records = vec![
        TensorIndexRecord {
            name: "a.weight".to_string(),
            dtype: DType::U8,
            shape: vec![64],
            shard_index: 0,
            data_off: off0,
            data_size: t0_bytes.len() as u64,
        },
        TensorIndexRecord {
            name: "b.weight".to_string(),
            dtype: DType::U8,
            shape: vec![64],
            shard_index: 1,
            data_off: off1,
            data_size: t1_bytes.len() as u64,
        },
    ];
    let set_id = compute_split_set_id(2, &records);

    let m1 = SplitManifest {
        version: SPLIT_MANIFEST_VERSION,
        flags: 0,
        set_id,
        shard_index: 1,
        shard_count: 2,
        shards: Vec::new(),
    };
    w1.write_section(
        SectionType::SPLIT_MANIFEST,
        SPLIT_MANIFEST_VERSION,
        &encode_split_manifest(&m1).unwrap(),
    )
    .unwrap();
    w1.finalise().unwrap();

    let (sha1_hex, size1) = file_sha256(&p1).unwrap();
    let m0 = SplitManifest {
        version: SPLIT_MANIFEST_VERSION,
        flags: SPLIT_MANIFEST_FLAG_PRIMARY,
        set_id,
        shard_index: 0,
        shard_count: 2,
        shards: vec![
            SplitShardEntry {
                shard_index: 0,
                name: split_shard_filename(stem, 0, 2).unwrap(),
                file_size: 0,
                sha256: [0u8; 32],
            },
            SplitShardEntry {
                shard_index: 1,
                name: split_shard_filename(stem, 1, 2).unwrap(),
                file_size: size1,
                sha256: decode_hex32(&sha1_hex),
            },
        ],
    };
    w0.write_section(
        SectionType::SPLIT_MANIFEST,
        SPLIT_MANIFEST_VERSION,
        &encode_split_manifest(&m0).unwrap(),
    )
    .unwrap();
    let idx = encode_tensor_index_section(&records).unwrap();
    w0.write_section(SectionType::TENSOR_INDEX, TENSOR_INDEX_VERSION, &idx)
        .unwrap();
    let handle0 = fs::File::open(&p0).unwrap();
    let integrity =
        build_integrity_from_file(&handle0, w0.minor(), w0.flags(), w0.sections()).unwrap();
    let aux = encode_integrity_aux_section(&integrity, None, &[]).unwrap();
    w0.write_section(SectionType::AUX_DATA, AUX_DATA_VERSION, &aux)
        .unwrap();
    w0.finalise().unwrap();

    (p0, p1, t0_bytes, t1_bytes)
}

#[test]
fn split_manifest_round_trip_and_adversarial_rejections() {
    let primary = SplitManifest {
        version: SPLIT_MANIFEST_VERSION,
        flags: SPLIT_MANIFEST_FLAG_PRIMARY,
        set_id: [0xAB; 32],
        shard_index: 0,
        shard_count: 2,
        shards: vec![
            SplitShardEntry {
                shard_index: 0,
                name: "m-00001-of-00002.mcf".to_string(),
                file_size: 0,
                sha256: [0u8; 32],
            },
            SplitShardEntry {
                shard_index: 1,
                name: "m-00002-of-00002.mcf".to_string(),
                file_size: 4096,
                sha256: [0xCD; 32],
            },
        ],
    };
    let encoded = encode_split_manifest(&primary).unwrap();
    let decoded = SplitManifest::parse(&encoded).unwrap();
    assert_eq!(decoded, primary);

    let secondary = SplitManifest {
        version: SPLIT_MANIFEST_VERSION,
        flags: 0,
        set_id: [0xAB; 32],
        shard_index: 1,
        shard_count: 2,
        shards: Vec::new(),
    };
    let sec_bytes = encode_split_manifest(&secondary).unwrap();
    assert_eq!(sec_bytes.len(), SPLIT_MANIFEST_HEADER_SIZE);
    assert_eq!(SplitManifest::parse(&sec_bytes).unwrap(), secondary);

    // Bad version
    let mut bad_ver = encoded.clone();
    bad_ver[0..4].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        SplitManifest::parse(&bad_ver),
        Err(McfError::UnsupportedMinor(2))
    ));

    // Unknown flags
    let mut bad_flags = encoded.clone();
    bad_flags[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(SplitManifest::parse(&bad_flags).is_err());

    // shard_count < 2
    let mut bad_count = sec_bytes.clone();
    bad_count[44..48].copy_from_slice(&1u32.to_le_bytes());
    assert!(SplitManifest::parse(&bad_count).is_err());

    // Trailing bytes on secondary and primary
    let mut sec_trail = sec_bytes.clone();
    sec_trail.push(0);
    assert!(SplitManifest::parse(&sec_trail).is_err());
    let mut pri_trail = encoded.clone();
    pri_trail.push(0);
    assert!(SplitManifest::parse(&pri_trail).is_err());

    // Non-zero padding on entry ("m-00001-of-00002.mcf" is 20 bytes -> 4 bytes pad)
    let mut bad_pad = encoded.clone();
    let last = bad_pad.len() - 1;
    bad_pad[last] = 1;
    assert!(SplitManifest::parse(&bad_pad).is_err());

    // Path traversal / invalid basenames rejected by encoder & parser
    for bad_name in [
        "../evil.mcf",
        "sub/a.mcf",
        "sub\\a.mcf",
        "/tmp/a.mcf",
        ".",
        "..",
    ] {
        let mut bad = primary.clone();
        bad.shards[1].name = bad_name.to_string();
        assert!(encode_split_manifest(&bad).is_err(), "{bad_name}");
    }

    // Duplicate shard name
    let mut dup = primary.clone();
    dup.shards[1].name = dup.shards[0].name.clone();
    assert!(encode_split_manifest(&dup).is_err());

    // Non-zero shard-0 file_size or sha256
    let mut bad_s0_size = primary.clone();
    bad_s0_size.shards[0].file_size = 1;
    assert!(encode_split_manifest(&bad_s0_size).is_err());
    let mut bad_s0_hash = primary.clone();
    bad_s0_hash.shards[0].sha256[0] = 1;
    assert!(encode_split_manifest(&bad_s0_hash).is_err());

    // Out-of-order shard_index
    let mut bad_order = primary.clone();
    bad_order.shards[1].shard_index = 0;
    assert!(encode_split_manifest(&bad_order).is_err());
}

#[test]
fn filename_helpers_handle_stems_and_utf8() {
    assert_eq!(
        parse_split_shard_name("model-00001-of-00004.mcf"),
        Some(("model", 0, 4))
    );
    assert_eq!(
        parse_split_shard_name("модель-00002-of-00004.mcf"),
        Some(("модель", 1, 4))
    );
    assert_eq!(parse_split_shard_name("model-00005-of-00004.mcf"), None);
    assert_eq!(parse_split_shard_name("model-00001-of-00001.mcf"), None);
    assert_eq!(parse_split_shard_name("model.mcf"), None);

    let (dir, stem) =
        split_shard_stem(std::path::Path::new("/tmp/foo-00001-of-00003.mcf")).unwrap();
    assert_eq!(dir, PathBuf::from("/tmp"));
    assert_eq!(stem, "foo");
    assert_eq!(
        split_shard_filename("foo", 0, 3).unwrap(),
        "foo-00001-of-00003.mcf"
    );
}

#[test]
fn tensor_index_sharded_vs_non_sharded_reserved_bytes() {
    let sharded = encode_tensor_index_section(&[
        TensorIndexRecord {
            name: "a".to_string(),
            dtype: DType::F32,
            shape: vec![2],
            shard_index: 0,
            data_off: 64,
            data_size: 8,
        },
        TensorIndexRecord {
            name: "b".to_string(),
            dtype: DType::F32,
            shape: vec![2],
            shard_index: 2,
            data_off: 64,
            data_size: 8,
        },
    ])
    .unwrap();
    let idx = TensorIndex::parse(&sharded).unwrap();
    assert!(idx.is_sharded());
    assert_ne!(idx.flags() & TENSOR_INDEX_FLAG_SHARDED, 0);
    assert_eq!(idx.entry(0).unwrap().shard_index, 0);
    assert_eq!(idx.entry(1).unwrap().shard_index, 2);

    let non_sharded = encode_tensor_index_section(&[TensorIndexRecord {
        name: "a".to_string(),
        dtype: DType::F32,
        shape: vec![2],
        shard_index: 0,
        data_off: 64,
        data_size: 8,
    }])
    .unwrap();
    let idx_ns = TensorIndex::parse(&non_sharded).unwrap();
    assert!(!idx_ns.is_sharded());
    assert_eq!(idx_ns.flags() & TENSOR_INDEX_FLAG_SHARDED, 0);
}

#[test]
fn container_set_reads_verifies_signs_and_rejects_tampering() {
    let dir = temp_dir("roundtrip");
    let (p0, p1, t0_bytes, t1_bytes) = build_split_set_on_disk(&dir, "demo");

    // 1. Handle mode (Read + Seek, no mmap)
    let set_open = ContainerSet::open(&p0).unwrap();
    assert!(set_open.is_split());
    assert_eq!(set_open.shard_count(), 2);
    let idx_bytes = set_open
        .primary()
        .read_metadata_section(SectionType::TENSOR_INDEX)
        .unwrap()
        .unwrap();
    let index = TensorIndex::parse(&idx_bytes).unwrap();
    assert_eq!(set_open.read_tensor_data(&index, 0).unwrap(), t0_bytes);
    assert_eq!(set_open.read_tensor_data(&index, 1).unwrap(), t1_bytes);
    assert!(validate_split_tensor_store(&set_open, &index).is_ok());

    // Single-file validator rejects sharded index / SplitManifest
    assert!(validate_tensor_store(set_open.primary(), &index).is_err());
    assert!(verify_container(set_open.primary(), VerifyMode::Fast).is_err());

    // 2. Mmap mode
    let set_map = ContainerSet::map(&p0).unwrap();
    assert_eq!(set_map.tensor_data(&index, 0).unwrap(), t0_bytes.as_slice());
    assert_eq!(set_map.tensor_data(&index, 1).unwrap(), t1_bytes.as_slice());
    // Windows will not truncate a shard while a mapped view is live.
    drop(set_map);

    // 3. In-memory from_files mode
    let b0 = fs::read(&p0).unwrap();
    let b1 = fs::read(&p1).unwrap();
    let set_mem = ContainerSet::from_files(vec![
        File::from_bytes(b0).unwrap(),
        File::from_bytes(b1.clone()).unwrap(),
    ])
    .unwrap();
    assert_eq!(set_mem.tensor_data(&index, 1).unwrap(), t1_bytes.as_slice());

    // 4. Integrity & Ed25519 signing
    let report_fast = verify_container_set(&set_open, VerifyMode::Fast).unwrap();
    assert_eq!(report_fast.status, IntegrityStatus::VerifiedFast);
    let report_full = verify_container_set(&set_open, VerifyMode::Full).unwrap();
    assert_eq!(report_full.status, IntegrityStatus::VerifiedFull);

    let sk = SigningKey::from_bytes(&[0x42; 32]);
    let pk = sk.verifying_key().to_bytes();
    let bundle = sign_container_file(&p0, &sk, None).unwrap();
    verify_signature_bundle(
        &bundle,
        &pk,
        report_full.root_digest.as_deref().unwrap(),
        Some(&p0),
    )
    .unwrap();

    // 5. Opening secondary shard directly is rejected
    let sec_err = ContainerSet::open(&p1)
        .err()
        .expect("secondary open rejected");
    assert!(sec_err.to_string().contains("shard 1"), "{sec_err}");

    // 6. Tamper 1 byte inside secondary shard TensorData -> Full catches SHA-256 mismatch
    let mut tampered = b1.clone();
    tampered[50] ^= 0xFF;
    fs::write(&p1, &tampered).unwrap();
    let set_tampered = ContainerSet::open(&p0).unwrap();
    assert!(verify_container_set(&set_tampered, VerifyMode::Full).is_err());

    // 7. Wrong secondary shard file size -> caught by Fast / shard()
    tampered.push(0);
    fs::write(&p1, &tampered).unwrap();
    let set_resized = ContainerSet::open(&p0).unwrap();
    assert!(verify_container_set(&set_resized, VerifyMode::Fast).is_err());

    // 8. Missing secondary shard -> rejected
    fs::remove_file(&p1).unwrap();
    let set_missing = ContainerSet::open(&p0).unwrap();
    assert!(set_missing.shard(1).is_err());

    let _ = fs::remove_dir_all(&dir);
}
