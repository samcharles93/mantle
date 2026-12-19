//! Tensor index parsing, lookup and malformed-input tests.

use mcf::{
    DType, McfError, TENSOR_INDEX_FLAG_NAMES_UTF8, TENSOR_INDEX_FLAG_SORTED_BY_NAME, TensorIndex,
    TensorIndexRecord, encode_tensor_index_section,
};

fn sample_records() -> Vec<TensorIndexRecord> {
    vec![
        TensorIndexRecord {
            name: "z.weight".to_string(),
            dtype: DType::F32,
            shape: vec![2, 3],
            shard_index: 0,
            data_off: 100,
            data_size: 24,
        },
        TensorIndexRecord {
            name: "a.weight".to_string(),
            dtype: DType::Q4,
            shape: vec![8, 64],
            shard_index: 0,
            data_off: 128,
            data_size: 320,
        },
        TensorIndexRecord {
            name: "scalar".to_string(),
            dtype: DType::BF16,
            shape: vec![],
            shard_index: 0,
            data_off: 512,
            data_size: 2,
        },
    ]
}

fn sample_section() -> Vec<u8> {
    encode_tensor_index_section(&sample_records()).expect("encode")
}

#[test]
fn tensor_index_round_trip() {
    let bytes = sample_section();
    let index = TensorIndex::parse(&bytes).expect("parse");
    assert_eq!(index.count(), 3);
    assert_eq!(
        index.flags() & TENSOR_INDEX_FLAG_SORTED_BY_NAME,
        TENSOR_INDEX_FLAG_SORTED_BY_NAME
    );
    assert_eq!(
        index.flags() & TENSOR_INDEX_FLAG_NAMES_UTF8,
        TENSOR_INDEX_FLAG_NAMES_UTF8
    );
    assert_eq!(index.name(0).expect("name"), "a.weight");
    assert_eq!(index.name(1).expect("name"), "scalar");
    assert_eq!(index.name(2).expect("name"), "z.weight");
    assert_eq!(index.shape(0).expect("shape"), vec![8, 64]);
    assert_eq!(index.shape(1).expect("shape"), Vec::<u64>::new());
    let entry = index.entry(0).expect("entry");
    assert_eq!(entry.dtype, DType::Q4);
    assert_eq!(entry.data_off, 128);
    assert_eq!(entry.data_size, 320);
    assert_eq!(index.find("scalar"), Some(1));
    assert_eq!(index.find("a.weight"), Some(0));
    assert_eq!(index.find("z.weight"), Some(2));
    assert_eq!(index.find("missing"), None);
    assert!(index.entry(3).is_err());
    assert!(index.name(3).is_err());
    assert!(index.shape(3).is_err());
    assert_eq!(index.header().tensor_count, 3);
    assert_eq!(index.header().dims_count, 4);
}

#[test]
fn encode_is_deterministic_and_sorted() {
    let records = sample_records();
    let mut reversed = records.clone();
    reversed.reverse();
    let a = encode_tensor_index_section(&records).expect("encode");
    let b = encode_tensor_index_section(&reversed).expect("encode");
    assert_eq!(a, b);
}

#[test]
fn unsorted_index_uses_linear_scan() {
    let mut bytes = sample_section();
    let flags = u32::from_le_bytes(bytes[4..8].try_into().expect("flags"));
    bytes[4..8].copy_from_slice(&(flags & !TENSOR_INDEX_FLAG_SORTED_BY_NAME).to_le_bytes());
    let index = TensorIndex::parse(&bytes).expect("parse");
    assert!(!index.is_sorted_by_name());
    assert_eq!(index.find("scalar"), Some(1));
    assert_eq!(index.find("missing"), None);
}

#[test]
fn encode_rejects_bad_records() {
    assert!(encode_tensor_index_section(&[]).is_err());
    let mut records = sample_records();
    records[0].name.clear();
    assert!(encode_tensor_index_section(&records).is_err());
}

#[test]
fn parse_rejects_corrupt_header() {
    let good = sample_section();

    assert!(matches!(
        TensorIndex::parse(&good[..47]),
        Err(McfError::Corrupt(_))
    ));

    let mut version = good.clone();
    version[0..4].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        TensorIndex::parse(&version),
        Err(McfError::UnsupportedMinor(2))
    ));

    let mut no_entries = good.clone();
    no_entries[8..12].copy_from_slice(&0u32.to_le_bytes());
    assert!(TensorIndex::parse(&no_entries).is_err());

    let mut entries_out = good.clone();
    entries_out[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(TensorIndex::parse(&entries_out).is_err());

    let mut count_too_large = good.clone();
    count_too_large[8..12].copy_from_slice(&10u32.to_le_bytes());
    assert!(TensorIndex::parse(&count_too_large).is_err());

    let mut dims_out = good.clone();
    dims_out[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(TensorIndex::parse(&dims_out).is_err());

    let mut strings_out = good.clone();
    strings_out[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(TensorIndex::parse(&strings_out).is_err());
}

#[test]
fn parse_rejects_out_of_range_entries() {
    let good = sample_section();
    let entries_off = u64::from_le_bytes(good[16..24].try_into().expect("entries off")) as usize;

    let mut bad_name = good.clone();
    bad_name[entries_off..entries_off + 4].copy_from_slice(&1000u32.to_le_bytes());
    assert!(TensorIndex::parse(&bad_name).is_err());

    let mut bad_dim = good.clone();
    bad_dim[entries_off + 16..entries_off + 20].copy_from_slice(&7u32.to_le_bytes());
    assert!(TensorIndex::parse(&bad_dim).is_err());

    let mut bad_dtype = good.clone();
    bad_dtype[entries_off + 8..entries_off + 12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
    assert!(TensorIndex::parse(&bad_dtype).is_err());
}

#[test]
fn non_utf8_names_are_reported_by_name_but_bytes_work() {
    let mut bytes = sample_section();
    let strings_off = u64::from_le_bytes(bytes[32..40].try_into().expect("strings off")) as usize;
    bytes[strings_off] = 0xFF;
    // The mutation breaks sorted order, so look up with the linear path.
    let flags = u32::from_le_bytes(bytes[4..8].try_into().expect("flags"));
    bytes[4..8].copy_from_slice(&(flags & !TENSOR_INDEX_FLAG_SORTED_BY_NAME).to_le_bytes());
    let index = TensorIndex::parse(&bytes).expect("parse");
    let name = index.name_bytes(0).expect("bytes");
    assert_eq!(name[0], 0xFF);
    assert_eq!(index.find_bytes(name), Some(0));
    assert!(matches!(index.name(0), Err(McfError::InvalidUtf8(_))));
}

#[test]
fn unknown_dtype_values_are_tolerated() {
    let mut records = sample_records();
    records[0].dtype = DType(0x00FF);
    let bytes = encode_tensor_index_section(&records).expect("encode");
    let index = TensorIndex::parse(&bytes).expect("parse");
    let position = index.find("z.weight").expect("z.weight");
    assert_eq!(index.entry(position).expect("entry").dtype, DType(0x00FF));
}
