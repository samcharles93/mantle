//! Bounds-checked little-endian field access.
//!
//! Every on-disk multi-byte field in MCF is little-endian. These helpers never
//! index a slice without checking the range first; callers turn `None` into an
//! `McfError::Corrupt`.

pub(crate) fn u16_at(data: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let bytes = data.get(off..end)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub(crate) fn u32_at(data: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let bytes = data.get(off..end)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub(crate) fn u64_at(data: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let bytes = data.get(off..end)?;
    Some(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

pub(crate) fn f32_at(data: &[u8], off: usize) -> Option<f32> {
    u32_at(data, off).map(f32::from_bits)
}

pub(crate) fn set_u8(data: &mut [u8], off: usize, value: u8) -> Option<()> {
    *data.get_mut(off)? = value;
    Some(())
}

pub(crate) fn set_u16(data: &mut [u8], off: usize, value: u16) -> Option<()> {
    let end = off.checked_add(2)?;
    let bytes = data.get_mut(off..end)?;
    bytes.copy_from_slice(&value.to_le_bytes());
    Some(())
}

pub(crate) fn set_u32(data: &mut [u8], off: usize, value: u32) -> Option<()> {
    let end = off.checked_add(4)?;
    let bytes = data.get_mut(off..end)?;
    bytes.copy_from_slice(&value.to_le_bytes());
    Some(())
}

pub(crate) fn set_u64(data: &mut [u8], off: usize, value: u64) -> Option<()> {
    let end = off.checked_add(8)?;
    let bytes = data.get_mut(off..end)?;
    bytes.copy_from_slice(&value.to_le_bytes());
    Some(())
}

pub(crate) fn set_f32(data: &mut [u8], off: usize, value: f32) -> Option<()> {
    set_u32(data, off, value.to_bits())
}
