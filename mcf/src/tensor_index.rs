//! Tensor index section (0x0003), version 1.

use std::cmp::Ordering;
use std::collections::HashSet;

use crate::dtype::DType;
use crate::error::{McfError, Result};
use crate::le;
use crate::reader::File;

/// On-disk version of the tensor index payload.
pub const TENSOR_INDEX_VERSION: u32 = 1;
/// Fixed payload header size.
pub const TENSOR_INDEX_HEADER_SIZE: usize = 48;
/// Fixed entry size.
pub const TENSOR_INDEX_ENTRY_SIZE: usize = 40;
/// Maximum tensor rank accepted on read or write.
pub const MAX_TENSOR_RANK: u32 = 16;

/// Entries are sorted by raw name bytes ascending.
pub const TENSOR_INDEX_FLAG_SORTED_BY_NAME: u32 = 1 << 0;
/// Names are valid UTF-8 (advisory).
pub const TENSOR_INDEX_FLAG_NAMES_UTF8: u32 = 1 << 1;
/// Entries carry a 0-based `shard_index` in bytes `20..24` (MCF v1.7).
pub const TENSOR_INDEX_FLAG_SHARDED: u32 = 1 << 2;

/// Parsed tensor index header. Offsets are relative to the section payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorIndexHeader {
    pub version: u32,
    pub flags: u32,
    pub tensor_count: u32,
    pub dims_count: u32,
    pub entries_off: u64,
    pub dims_off: u64,
    pub strings_off: u64,
    pub strings_size: u64,
}

/// One fixed-size tensor index record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorIndexEntry {
    pub name_off: u32,
    pub name_len: u32,
    pub dtype: DType,
    pub rank: u32,
    pub dim_off: u32,
    /// 0-based shard index when `TENSOR_INDEX_FLAG_SHARDED` is set; 0 otherwise.
    pub shard_index: u32,
    /// Absolute file offset within `shard_index`, not section-relative.
    pub data_off: u64,
    pub data_size: u64,
}

/// Input to [`encode_tensor_index_section`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorIndexRecord {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub shard_index: u32,
    pub data_off: u64,
    pub data_size: u64,
}

/// A validated, borrowed view over a tensor index section payload.
#[derive(Clone, Copy, Debug)]
pub struct TensorIndex<'a> {
    raw: &'a [u8],
    header: TensorIndexHeader,
}

impl<'a> TensorIndex<'a> {
    /// Validates the header and every entry's name/shape bounds.
    pub fn parse(section: &'a [u8]) -> Result<Self> {
        if section.len() < TENSOR_INDEX_HEADER_SIZE {
            return Err(McfError::Corrupt("tensor index header truncated"));
        }
        let header = TensorIndexHeader {
            version: le::u32_at(section, 0).ok_or(McfError::Corrupt("tensor index header"))?,
            flags: le::u32_at(section, 4).ok_or(McfError::Corrupt("tensor index header"))?,
            tensor_count: le::u32_at(section, 8).ok_or(McfError::Corrupt("tensor index header"))?,
            dims_count: le::u32_at(section, 12).ok_or(McfError::Corrupt("tensor index header"))?,
            entries_off: le::u64_at(section, 16).ok_or(McfError::Corrupt("tensor index header"))?,
            dims_off: le::u64_at(section, 24).ok_or(McfError::Corrupt("tensor index header"))?,
            strings_off: le::u64_at(section, 32).ok_or(McfError::Corrupt("tensor index header"))?,
            strings_size: le::u64_at(section, 40)
                .ok_or(McfError::Corrupt("tensor index header"))?,
        };

        if header.version != TENSOR_INDEX_VERSION {
            return Err(McfError::UnsupportedMinor(header.version));
        }
        if header.tensor_count == 0 {
            return Err(McfError::Corrupt("tensor index has no entries"));
        }

        let section_len = section.len() as u64;
        let entries_bytes = u64::from(header.tensor_count)
            .checked_mul(TENSOR_INDEX_ENTRY_SIZE as u64)
            .ok_or(McfError::Corrupt("tensor index entries overflow"))?;
        let dims_bytes = u64::from(header.dims_count)
            .checked_mul(8)
            .ok_or(McfError::Corrupt("tensor index dims overflow"))?;

        let entries_end = check_table(header.entries_off, entries_bytes, section_len)?;
        let dims_end = check_table(header.dims_off, dims_bytes, section_len)?;
        let strings_end = check_table(header.strings_off, header.strings_size, section_len)?;

        // Sub-tables must not overlap one another (empty tables are harmless).
        let mut table_spans: Vec<(u64, u64)> = Vec::with_capacity(3);
        if entries_bytes > 0 {
            table_spans.push((header.entries_off, entries_end));
        }
        if dims_bytes > 0 {
            table_spans.push((header.dims_off, dims_end));
        }
        if header.strings_size > 0 {
            table_spans.push((header.strings_off, strings_end));
        }
        table_spans.sort_unstable();
        for pair in table_spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(McfError::Corrupt("tensor index tables overlap"));
            }
        }

        let index = Self {
            raw: section,
            header,
        };
        let sorted_flag = index.is_sorted_by_name();
        let mut prev_name: Option<&'a [u8]> = None;
        let mut seen_names: HashSet<&'a [u8]> = if sorted_flag {
            HashSet::new()
        } else {
            HashSet::with_capacity(header.tensor_count as usize)
        };
        for i in 0..header.tensor_count {
            let entry = index.read_entry(i)?;
            if entry.name_len == 0 {
                return Err(McfError::Corrupt("tensor name is empty"));
            }
            if entry.rank > MAX_TENSOR_RANK {
                return Err(McfError::Corrupt("tensor rank exceeds maximum"));
            }
            let name_end = u64::from(entry.name_off)
                .checked_add(u64::from(entry.name_len))
                .ok_or(McfError::Corrupt("tensor name range overflow"))?;
            if name_end > header.strings_size {
                return Err(McfError::Corrupt("tensor name out of bounds"));
            }
            if entry.rank > 0 {
                let dim_end = u64::from(entry.dim_off)
                    .checked_add(u64::from(entry.rank))
                    .ok_or(McfError::Corrupt("tensor shape range overflow"))?;
                if dim_end > u64::from(header.dims_count) {
                    return Err(McfError::Corrupt("tensor shape out of bounds"));
                }
            }
            let name = index.name_bytes(i as usize)?;
            if sorted_flag {
                if let Some(prev) = prev_name {
                    match prev.cmp(name) {
                        Ordering::Less => {}
                        Ordering::Equal => {
                            return Err(McfError::Corrupt("duplicate tensor name in index"));
                        }
                        Ordering::Greater => {
                            return Err(McfError::Corrupt(
                                "tensor index claims sorted flag but entries are out of order",
                            ));
                        }
                    }
                }
                prev_name = Some(name);
            } else if !seen_names.insert(name) {
                return Err(McfError::Corrupt("duplicate tensor name in index"));
            }
        }
        Ok(index)
    }

    pub fn header(&self) -> TensorIndexHeader {
        self.header
    }

    pub fn count(&self) -> usize {
        self.header.tensor_count as usize
    }

    pub fn flags(&self) -> u32 {
        self.header.flags
    }

    pub fn is_sorted_by_name(&self) -> bool {
        self.header.flags & TENSOR_INDEX_FLAG_SORTED_BY_NAME != 0
    }

    pub fn is_sharded(&self) -> bool {
        self.header.flags & TENSOR_INDEX_FLAG_SHARDED != 0
    }

    pub fn entry(&self, index: usize) -> Result<TensorIndexEntry> {
        let index =
            u32::try_from(index).map_err(|_| McfError::Corrupt("tensor index out of range"))?;
        if index >= self.header.tensor_count {
            return Err(McfError::Corrupt("tensor index out of range"));
        }
        self.read_entry(index)
    }

    /// Raw name bytes. Tensor names are byte strings on disk.
    pub fn name_bytes(&self, index: usize) -> Result<&'a [u8]> {
        let entry = self.entry(index)?;
        let start = self
            .header
            .strings_off
            .checked_add(u64::from(entry.name_off))
            .ok_or(McfError::Corrupt("tensor name offset overflow"))?;
        let end = start
            .checked_add(u64::from(entry.name_len))
            .ok_or(McfError::Corrupt("tensor name offset overflow"))?;
        let strings_end = self
            .header
            .strings_off
            .checked_add(self.header.strings_size)
            .ok_or(McfError::Corrupt("tensor string table overflow"))?;
        if end > strings_end || end > self.raw.len() as u64 {
            return Err(McfError::Corrupt("tensor name out of bounds"));
        }
        let start =
            usize::try_from(start).map_err(|_| McfError::Corrupt("tensor name out of bounds"))?;
        let end =
            usize::try_from(end).map_err(|_| McfError::Corrupt("tensor name out of bounds"))?;
        self.raw
            .get(start..end)
            .ok_or(McfError::Corrupt("tensor name out of bounds"))
    }

    /// Name as UTF-8. Use [`TensorIndex::name_bytes`] when names may be
    /// arbitrary bytes.
    pub fn name(&self, index: usize) -> Result<&'a str> {
        Ok(std::str::from_utf8(self.name_bytes(index)?)?)
    }

    pub fn shape(&self, index: usize) -> Result<Vec<u64>> {
        let entry = self.entry(index)?;
        if entry.rank == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(entry.rank as usize);
        for dim in 0..entry.rank {
            let dim_index = entry
                .dim_off
                .checked_add(dim)
                .ok_or(McfError::Corrupt("tensor shape offset overflow"))?;
            out.push(self.dim_at(dim_index)?);
        }
        Ok(out)
    }

    pub fn dim_at(&self, dim_index: u32) -> Result<u64> {
        if dim_index >= self.header.dims_count {
            return Err(McfError::Corrupt("tensor dim out of range"));
        }
        let base = self
            .header
            .dims_off
            .checked_add(u64::from(dim_index) * 8)
            .ok_or(McfError::Corrupt("tensor dim offset overflow"))?;
        let end = base
            .checked_add(8)
            .ok_or(McfError::Corrupt("tensor dim offset overflow"))?;
        if end > self.raw.len() as u64 {
            return Err(McfError::Corrupt("tensor dim out of bounds"));
        }
        let base =
            usize::try_from(base).map_err(|_| McfError::Corrupt("tensor dim out of bounds"))?;
        le::u64_at(self.raw, base).ok_or(McfError::Corrupt("tensor dim out of bounds"))
    }

    /// Finds a tensor by UTF-8 name.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.find_bytes(name.as_bytes())
    }

    /// Finds a tensor by raw name bytes. Binary search when the sorted flag is
    /// set, linear scan otherwise.
    pub fn find_bytes(&self, key: &[u8]) -> Option<usize> {
        if self.is_sorted_by_name() {
            let mut lo = 0usize;
            let mut hi = self.count();
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let at_or_after = match self.name_bytes(mid) {
                    Ok(bytes) => bytes.cmp(key) != Ordering::Less,
                    Err(_) => true,
                };
                if at_or_after {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            if lo < self.count()
                && let Ok(bytes) = self.name_bytes(lo)
                && bytes == key
            {
                return Some(lo);
            }
            None
        } else {
            for index in 0..self.count() {
                match self.name_bytes(index) {
                    Ok(bytes) if bytes == key => return Some(index),
                    Ok(_) => {}
                    Err(_) => return None,
                }
            }
            None
        }
    }

    /// Borrowed tensor payload from an in-memory container.
    pub fn tensor_data<'f>(&self, file: &'f File, index: usize) -> Result<&'f [u8]> {
        let data = file.data().ok_or(McfError::Corrupt(
            "tensor data requires an in-memory container",
        ))?;
        let entry = self.entry(index)?;
        let end = entry
            .data_off
            .checked_add(entry.data_size)
            .ok_or(McfError::Corrupt("tensor data range overflow"))?;
        if end > data.len() as u64 {
            return Err(McfError::Corrupt("tensor data out of bounds"));
        }
        let start = usize::try_from(entry.data_off)
            .map_err(|_| McfError::Corrupt("tensor data out of bounds"))?;
        let end =
            usize::try_from(end).map_err(|_| McfError::Corrupt("tensor data out of bounds"))?;
        data.get(start..end)
            .ok_or(McfError::Corrupt("tensor data out of bounds"))
    }

    /// Copies a tensor payload out of any container backing.
    pub fn read_tensor_data(&self, file: &File, index: usize) -> Result<Vec<u8>> {
        let entry = self.entry(index)?;
        file.read_range(entry.data_off, entry.data_size)
    }

    fn read_entry(&self, index: u32) -> Result<TensorIndexEntry> {
        let base = self
            .header
            .entries_off
            .checked_add(u64::from(index) * TENSOR_INDEX_ENTRY_SIZE as u64)
            .ok_or(McfError::Corrupt("tensor entry offset overflow"))?;
        let end = base
            .checked_add(TENSOR_INDEX_ENTRY_SIZE as u64)
            .ok_or(McfError::Corrupt("tensor entry offset overflow"))?;
        if end > self.raw.len() as u64 {
            return Err(McfError::Corrupt("tensor entry out of bounds"));
        }
        let base =
            usize::try_from(base).map_err(|_| McfError::Corrupt("tensor entry out of bounds"))?;
        let raw = self
            .raw
            .get(base..base + TENSOR_INDEX_ENTRY_SIZE)
            .ok_or(McfError::Corrupt("tensor entry out of bounds"))?;

        let dtype_raw = le::u32_at(raw, 8).ok_or(McfError::Corrupt("tensor entry truncated"))?;
        let dtype = u16::try_from(dtype_raw)
            .map_err(|_| McfError::Corrupt("tensor dtype does not fit u16"))?;
        let shard_index = le::u32_at(raw, 20).ok_or(McfError::Corrupt("tensor entry truncated"))?;
        if !self.is_sharded() && shard_index != 0 {
            return Err(McfError::Corrupt(
                "tensor entry reserved bytes are not zero",
            ));
        }
        Ok(TensorIndexEntry {
            name_off: le::u32_at(raw, 0).ok_or(McfError::Corrupt("tensor entry truncated"))?,
            name_len: le::u32_at(raw, 4).ok_or(McfError::Corrupt("tensor entry truncated"))?,
            dtype: DType(dtype),
            rank: le::u32_at(raw, 12).ok_or(McfError::Corrupt("tensor entry truncated"))?,
            dim_off: le::u32_at(raw, 16).ok_or(McfError::Corrupt("tensor entry truncated"))?,
            shard_index,
            data_off: le::u64_at(raw, 24).ok_or(McfError::Corrupt("tensor entry truncated"))?,
            data_size: le::u64_at(raw, 32).ok_or(McfError::Corrupt("tensor entry truncated"))?,
        })
    }
}

fn check_table(offset: u64, size: u64, section_len: u64) -> Result<u64> {
    if offset < TENSOR_INDEX_HEADER_SIZE as u64 || offset > section_len {
        return Err(McfError::Corrupt("tensor index table offset out of bounds"));
    }
    let end = offset
        .checked_add(size)
        .ok_or(McfError::Corrupt("tensor index table size overflow"))?;
    if end > section_len {
        return Err(McfError::Corrupt("tensor index table out of bounds"));
    }
    Ok(end)
}

/// Builds a tensor index payload (v1). Records are sorted by name and the
/// sorted/UTF-8 flags are set.
pub fn encode_tensor_index_section(records: &[TensorIndexRecord]) -> Result<Vec<u8>> {
    if records.is_empty() {
        return Err(McfError::InvalidInput(
            "mcf: tensor index requires at least one record",
        ));
    }

    let mut sorted: Vec<&TensorIndexRecord> = records.iter().collect();
    sorted.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));

    let mut dims: Vec<u64> = Vec::new();
    let mut strings: Vec<u8> = Vec::new();
    let mut entries: Vec<TensorIndexEntry> = Vec::with_capacity(sorted.len());

    for pair in sorted.windows(2) {
        if pair[0].name == pair[1].name {
            return Err(McfError::InvalidInput("mcf: duplicate tensor name"));
        }
    }

    for record in &sorted {
        if record.name.is_empty() {
            return Err(McfError::InvalidInput("mcf: tensor name must be non-empty"));
        }
        let rank = u32::try_from(record.shape.len())
            .map_err(|_| McfError::InvalidInput("mcf: tensor rank too large"))?;
        if rank > MAX_TENSOR_RANK {
            return Err(McfError::InvalidInput("mcf: tensor rank exceeds maximum"));
        }
        let name_off = u32::try_from(strings.len())
            .map_err(|_| McfError::InvalidInput("mcf: tensor index string table too large"))?;
        let name_len = u32::try_from(record.name.len())
            .map_err(|_| McfError::InvalidInput("mcf: tensor name too large"))?;
        strings.extend_from_slice(record.name.as_bytes());

        let dim_off = u32::try_from(dims.len())
            .map_err(|_| McfError::InvalidInput("mcf: tensor index dims table too large"))?;
        dims.extend_from_slice(&record.shape);

        entries.push(TensorIndexEntry {
            name_off,
            name_len,
            dtype: record.dtype,
            rank,
            dim_off,
            shard_index: record.shard_index,
            data_off: record.data_off,
            data_size: record.data_size,
        });
    }

    let is_sharded = entries.iter().any(|e| e.shard_index != 0);
    let entries_off = TENSOR_INDEX_HEADER_SIZE as u64;
    let dims_off = entries_off
        .checked_add(
            (entries.len() as u64)
                .checked_mul(TENSOR_INDEX_ENTRY_SIZE as u64)
                .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?,
        )
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    let strings_off = dims_off
        .checked_add(
            (dims.len() as u64)
                .checked_mul(8)
                .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?,
        )
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    let strings_size = strings.len() as u64;
    let total = strings_off
        .checked_add(strings_size)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    let total = usize::try_from(total)
        .map_err(|_| McfError::InvalidInput("mcf: tensor index too large for this platform"))?;

    let mut flags = TENSOR_INDEX_FLAG_SORTED_BY_NAME | TENSOR_INDEX_FLAG_NAMES_UTF8;
    if is_sharded {
        flags |= TENSOR_INDEX_FLAG_SHARDED;
    }
    let header = TensorIndexHeader {
        version: TENSOR_INDEX_VERSION,
        flags,
        tensor_count: u32::try_from(entries.len())
            .map_err(|_| McfError::InvalidInput("mcf: too many tensor records"))?,
        dims_count: u32::try_from(dims.len())
            .map_err(|_| McfError::InvalidInput("mcf: too many tensor dims"))?,
        entries_off,
        dims_off,
        strings_off,
        strings_size,
    };

    let mut out = vec![0u8; total];
    le::set_u32(&mut out, 0, header.version)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    le::set_u32(&mut out, 4, header.flags)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    le::set_u32(&mut out, 8, header.tensor_count)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    le::set_u32(&mut out, 12, header.dims_count)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    le::set_u64(&mut out, 16, header.entries_off)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    le::set_u64(&mut out, 24, header.dims_off)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    le::set_u64(&mut out, 32, header.strings_off)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    le::set_u64(&mut out, 40, header.strings_size)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;

    let mut offset = usize::try_from(entries_off)
        .map_err(|_| McfError::InvalidInput("mcf: tensor index too large"))?;
    for entry in &entries {
        le::set_u32(&mut out, offset, entry.name_off)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        le::set_u32(&mut out, offset + 4, entry.name_len)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        le::set_u32(&mut out, offset + 8, u32::from(entry.dtype.0))
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        le::set_u32(&mut out, offset + 12, entry.rank)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        le::set_u32(&mut out, offset + 16, entry.dim_off)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        le::set_u32(&mut out, offset + 20, entry.shard_index)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        le::set_u64(&mut out, offset + 24, entry.data_off)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        le::set_u64(&mut out, offset + 32, entry.data_size)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        offset += TENSOR_INDEX_ENTRY_SIZE;
    }

    let mut dim_offset = usize::try_from(dims_off)
        .map_err(|_| McfError::InvalidInput("mcf: tensor index too large"))?;
    for dim in &dims {
        le::set_u64(&mut out, dim_offset, *dim)
            .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
        dim_offset += 8;
    }

    let strings_start = usize::try_from(strings_off)
        .map_err(|_| McfError::InvalidInput("mcf: tensor index too large"))?;
    let strings_end = strings_start
        .checked_add(strings.len())
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?;
    out.get_mut(strings_start..strings_end)
        .ok_or(McfError::InvalidInput("mcf: tensor index too large"))?
        .copy_from_slice(&strings);

    Ok(out)
}
