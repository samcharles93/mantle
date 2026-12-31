//! VRAM slab sub-allocator for small weight buffers.
//!
//! CUDA `cudaMalloc` allocations are rounded up to a 2 MiB granule, so
//! hundreds of 2 MiB to 24 MiB weight matrices each waste up to almost 2 MiB.
//! A `DeviceSlabPool` bumps slices out of large `DeviceBuffer` slabs aligned
//! to 256 bytes, which removes both the per-tensor granule rounding and the
//! driver allocation overhead while keeping every slice independently usable
//! as a `DeviceBuffer` view.

use std::ffi::c_void;
use std::fmt;
use std::mem::ManuallyDrop;
use std::rc::Rc;

use crate::{Cuda, CudaError, DType, DeviceBuffer};

/// Byte alignment of every slice handed out by a slab.
pub const DEFAULT_SLAB_ALIGN: usize = 256;

/// Default slab capacity in bytes (64 MiB).
pub const DEFAULT_SLAB_CHUNK_BYTES: usize = 64 << 20;

/// Minimum buffer size considered for slab packing (2 MiB CUDA granule).
pub const SLAB_MIN_BYTES: usize = 2 << 20;

/// Maximum buffer size considered for slab packing (32 MiB; huge weights
/// such as an 800 MiB LM head allocate directly).
pub const SLAB_MAX_BYTES: usize = 32 << 20;

/// True when `bytes` falls in the slab-packing range and would otherwise waste
/// part of a 2 MiB `cudaMalloc` granule.
pub const fn slab_eligible_bytes(bytes: usize) -> bool {
    bytes >= SLAB_MIN_BYTES && bytes <= SLAB_MAX_BYTES && !bytes.is_multiple_of(SLAB_MIN_BYTES)
}

fn round_up(value: usize, unit: usize) -> Option<usize> {
    if unit == 0 {
        return None;
    }
    let rem = value % unit;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(unit - rem)
    }
}

/// One slice placement inside a slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabRegion {
    /// Index of the slab that owns the slice.
    pub slab_index: usize,
    /// Byte offset of the slice inside the slab.
    pub offset: usize,
    /// Slice length in bytes.
    pub len: usize,
}

/// Pure planner that packs tensor byte sizes into aligned slab regions.
///
/// The planner greedily fills a slab up to `chunk_bytes`; a tensor that does
/// not fit opens the next slab at offset zero. Each slab's allocated capacity
/// is tightened to the aligned end of its last tensor, so the final plan does
/// not pay for a full chunk when only part of it is used.
#[derive(Debug, Clone, Copy)]
pub struct SlabPlanner {
    align: usize,
    chunk_bytes: usize,
}

impl SlabPlanner {
    /// Creates a planner. Panics on zero alignment or chunk size.
    pub fn new(align: usize, chunk_bytes: usize) -> Self {
        assert!(align > 0, "slab alignment must be greater than zero");
        assert!(chunk_bytes > 0, "slab chunk size must be greater than zero");
        Self { align, chunk_bytes }
    }

    /// Planner matching the pool defaults (256-byte alignment, 64 MiB chunks).
    pub fn default_pool() -> Self {
        Self::new(DEFAULT_SLAB_ALIGN, DEFAULT_SLAB_CHUNK_BYTES)
    }

    /// Byte alignment applied to every region offset.
    pub fn align(&self) -> usize {
        self.align
    }

    /// Maximum slab capacity before a new slab opens.
    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    fn pack(&self, sizes: &[usize]) -> (Vec<usize>, Vec<SlabRegion>) {
        let mut used_ends: Vec<usize> = Vec::new();
        let mut regions: Vec<SlabRegion> = Vec::with_capacity(sizes.len());
        let mut current: Option<usize> = None;
        let mut cursor = 0usize;

        for &len in sizes {
            let offset_in_current =
                round_up(cursor, self.align).expect("slab planning offset overflows usize");
            if len == 0 {
                let slab_index = current.unwrap_or(0);
                let offset = if current.is_some() {
                    offset_in_current
                } else {
                    0
                };
                regions.push(SlabRegion {
                    slab_index,
                    offset,
                    len: 0,
                });
                continue;
            }
            let end_in_current = offset_in_current
                .checked_add(len)
                .expect("slab planning size overflows usize");
            let fits = current.is_some() && end_in_current <= self.chunk_bytes;
            if fits {
                let index = current.unwrap();
                cursor = end_in_current;
                used_ends[index] = cursor;
                regions.push(SlabRegion {
                    slab_index: index,
                    offset: offset_in_current,
                    len,
                });
            } else {
                used_ends.push(len);
                let index = used_ends.len() - 1;
                current = Some(index);
                cursor = len;
                regions.push(SlabRegion {
                    slab_index: index,
                    offset: 0,
                    len,
                });
            }
        }

        let capacities = used_ends
            .into_iter()
            .map(|end| round_up(end, self.align).expect("slab capacity overflows usize"))
            .collect();
        (capacities, regions)
    }

    /// Region placements for `sizes`, in input order.
    pub fn regions(&self, sizes: &[usize]) -> Vec<SlabRegion> {
        self.pack(sizes).1
    }

    /// Allocated capacity of each slab, in slab order.
    pub fn slab_capacities(&self, sizes: &[usize]) -> Vec<usize> {
        self.pack(sizes).0
    }

    /// Total bytes of slab allocation needed to hold `sizes`.
    pub fn plan_bytes(&self, sizes: &[usize]) -> usize {
        self.pack(sizes)
            .0
            .into_iter()
            .try_fold(0usize, |acc, capacity| acc.checked_add(capacity))
            .expect("slab plan total overflows usize")
    }

    /// Bytes saved compared with one `granule`-rounded allocation per tensor.
    pub fn granule_waste_saved(&self, sizes: &[usize], granule: usize) -> usize {
        assert!(granule > 0, "granule must be greater than zero");
        let granule_total = sizes
            .iter()
            .try_fold(0usize, |acc, &len| acc.checked_add(round_up(len, granule)?))
            .expect("granule-rounded total overflows usize");
        let slab_total = self.plan_bytes(sizes);
        granule_total.saturating_sub(slab_total)
    }
}

/// Total slab bytes needed for `sizes` at `align` with the default 64 MiB chunk.
pub fn plan_slab_bytes(sizes: &[usize], align: usize) -> usize {
    SlabPlanner::new(align, DEFAULT_SLAB_CHUNK_BYTES).plan_bytes(sizes)
}

/// Bytes saved compared with rounding each tensor up to `granule` bytes.
pub fn granule_waste_saved(sizes: &[usize], granule: usize, align: usize) -> usize {
    SlabPlanner::new(align, DEFAULT_SLAB_CHUNK_BYTES).granule_waste_saved(sizes, granule)
}

/// Bump allocator over one contiguous `DeviceBuffer` of `U8` bytes.
#[derive(Debug)]
pub struct DeviceSlab {
    buffer: Rc<DeviceBuffer>,
    slab_index: usize,
    align: usize,
    cursor: usize,
}

impl DeviceSlab {
    /// Allocates a single slab of `capacity_bytes` rounded up to `align`.
    pub fn new(
        cuda: &Cuda,
        capacity_bytes: usize,
        align: usize,
        slab_index: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "DeviceSlab::new";
        if align == 0 {
            return Err(CudaError::invalid(
                OP,
                "alignment must be greater than zero",
            ));
        }
        if capacity_bytes == 0 {
            return Err(CudaError::invalid(
                OP,
                "slab capacity must be greater than zero",
            ));
        }
        let capacity = round_up(capacity_bytes, align)
            .ok_or_else(|| CudaError::invalid(OP, "slab capacity overflows usize"))?;
        let buffer = cuda.alloc_typed(DType::U8, capacity)?;
        Ok(Self {
            buffer: Rc::new(buffer),
            slab_index,
            align,
            cursor: 0,
        })
    }

    /// Index of this slab within its pool.
    pub fn slab_index(&self) -> usize {
        self.slab_index
    }

    /// Byte alignment of slices from this slab.
    pub fn align(&self) -> usize {
        self.align
    }

    /// Allocated capacity in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.buffer.byte_len()
    }

    /// Bytes consumed by allocations so far (without alignment tail padding).
    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    /// Bytes still available for an aligned allocation.
    pub fn remaining_bytes(&self) -> usize {
        let offset = match round_up(self.cursor, self.align) {
            Some(offset) => offset,
            None => return 0,
        };
        self.capacity_bytes().saturating_sub(offset)
    }

    /// Backing device buffer.
    pub fn buffer(&self) -> &Rc<DeviceBuffer> {
        &self.buffer
    }

    /// Reserves `bytes` aligned bytes from this slab.
    pub fn alloc_bytes(&mut self, bytes: usize) -> Result<SlabSlice, CudaError> {
        const OP: &str = "DeviceSlab::alloc_bytes";
        if bytes == 0 {
            return Err(CudaError::invalid(
                OP,
                "allocation length must be greater than zero",
            ));
        }
        let offset = round_up(self.cursor, self.align)
            .ok_or_else(|| CudaError::invalid(OP, "allocation offset overflows usize"))?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| CudaError::invalid(OP, "allocation size overflows usize"))?;
        let capacity = self.capacity_bytes();
        if end > capacity {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "slab {} has {capacity} bytes, aligned allocation needs {end}",
                    self.slab_index
                ),
            ));
        }
        self.cursor = end;
        Ok(SlabSlice {
            buffer: Rc::clone(&self.buffer),
            region: SlabRegion {
                slab_index: self.slab_index,
                offset,
                len: bytes,
            },
        })
    }
}

/// A slice reserved inside a slab, holding an `Rc` to the backing buffer.
///
/// Keeping the pool alive is not required for the slice to remain valid, and
/// the backing slab is released when the pool and every slice are dropped.
#[derive(Clone)]
pub struct SlabSlice {
    buffer: Rc<DeviceBuffer>,
    region: SlabRegion,
}

/// Alias used by pool allocation call sites.
pub type SlabAlloc = SlabSlice;

impl SlabSlice {
    /// Slab index, offset, and length of this slice.
    pub fn region(&self) -> SlabRegion {
        self.region
    }

    /// Slab that owns this slice.
    pub fn slab_index(&self) -> usize {
        self.region.slab_index
    }

    /// Byte offset inside the owning slab.
    pub fn offset(&self) -> usize {
        self.region.offset
    }

    /// Slice length in bytes.
    pub fn len(&self) -> usize {
        self.region.len
    }

    /// Always false; allocations reject zero bytes.
    pub fn is_empty(&self) -> bool {
        self.region.len == 0
    }

    /// Slice length in bytes.
    pub fn byte_len(&self) -> usize {
        self.region.len
    }

    /// Device address of the first byte of the slice.
    pub fn pointer(&self) -> *mut c_void {
        (self.buffer.raw_pointer() as usize + self.region.offset) as *mut c_void
    }

    /// Backing slab buffer.
    pub fn buffer(&self) -> &Rc<DeviceBuffer> {
        &self.buffer
    }

    /// Non-owning `DeviceBuffer` view of this slice. The caller must keep the
    /// slice (or its buffer) alive while the view is in use.
    pub fn device_view(&self) -> Result<ManuallyDrop<DeviceBuffer>, CudaError> {
        self.buffer.view(self.region.offset, self.region.len)
    }
}

impl fmt::Debug for SlabSlice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlabSlice")
            .field("slab_index", &self.region.slab_index)
            .field("offset", &self.region.offset)
            .field("len", &self.region.len)
            .field("pointer", &self.pointer())
            .finish()
    }
}

/// Pool of contiguous VRAM slabs shared by many small tensor allocations.
#[derive(Debug)]
pub struct DeviceSlabPool {
    slabs: Vec<Rc<DeviceBuffer>>,
    align: usize,
    chunk_bytes: usize,
    active: usize,
    cursor: usize,
}

impl Default for DeviceSlabPool {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceSlabPool {
    /// Pool with default 256-byte alignment and 64 MiB chunks.
    pub fn new() -> Self {
        Self::with_layout(DEFAULT_SLAB_ALIGN, DEFAULT_SLAB_CHUNK_BYTES)
    }

    /// Pool with default alignment and a custom chunk size.
    pub fn with_chunk_bytes(chunk_bytes: usize) -> Self {
        Self::with_layout(DEFAULT_SLAB_ALIGN, chunk_bytes)
    }

    /// Pool with explicit alignment and chunk size. Panics on zero values.
    pub fn with_layout(align: usize, chunk_bytes: usize) -> Self {
        assert!(align > 0, "slab alignment must be greater than zero");
        assert!(chunk_bytes > 0, "slab chunk size must be greater than zero");
        Self {
            slabs: Vec::new(),
            align,
            chunk_bytes,
            active: 0,
            cursor: 0,
        }
    }

    /// Byte alignment of slices handed out by the pool.
    pub fn align(&self) -> usize {
        self.align
    }

    /// Maximum slab capacity before the pool allocates another slab.
    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    /// Number of slabs currently allocated.
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    /// Backing slabs in allocation order.
    pub fn slabs(&self) -> &[Rc<DeviceBuffer>] {
        &self.slabs
    }

    /// Total VRAM bytes held by all slabs.
    pub fn total_allocated_bytes(&self) -> usize {
        self.slabs
            .iter()
            .fold(0usize, |acc, slab| acc.saturating_add(slab.byte_len()))
    }

    /// Pre-allocates tightly sized slabs for `sizes` so later `alloc_bytes`
    /// calls match the planner's regions without paying for unused chunk tail.
    ///
    /// Only valid while the pool is empty.
    pub fn reserve(&mut self, cuda: &Cuda, sizes: &[usize]) -> Result<(), CudaError> {
        const OP: &str = "DeviceSlabPool::reserve";
        if !self.slabs.is_empty() {
            return Err(CudaError::invalid(OP, "reserve requires an empty pool"));
        }
        let planner = SlabPlanner::new(self.align, self.chunk_bytes);
        let capacities = planner.slab_capacities(sizes);
        if capacities.is_empty() {
            return Ok(());
        }
        let mut slabs = Vec::with_capacity(capacities.len());
        for capacity in capacities {
            slabs.push(Rc::new(cuda.alloc_typed(DType::U8, capacity)?));
        }
        self.slabs = slabs;
        self.active = 0;
        self.cursor = 0;
        Ok(())
    }

    /// Reserves `bytes` aligned bytes, opening a new slab when the current one
    /// cannot fit the request.
    pub fn alloc_bytes(&mut self, cuda: &Cuda, bytes: usize) -> Result<SlabAlloc, CudaError> {
        const OP: &str = "DeviceSlabPool::alloc_bytes";
        if bytes == 0 {
            return Err(CudaError::invalid(
                OP,
                "allocation length must be greater than zero",
            ));
        }
        if let Some(slab) = self.slabs.get(self.active) {
            let offset = round_up(self.cursor, self.align)
                .ok_or_else(|| CudaError::invalid(OP, "allocation offset overflows usize"))?;
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| CudaError::invalid(OP, "allocation size overflows usize"))?;
            if end <= slab.byte_len() {
                let slab_index = self.active;
                self.cursor = end;
                return Ok(SlabSlice {
                    buffer: Rc::clone(slab),
                    region: SlabRegion {
                        slab_index,
                        offset,
                        len: bytes,
                    },
                });
            }
        }
        let mut next = self.active + 1;
        while next < self.slabs.len() {
            let slab = &self.slabs[next];
            if bytes <= slab.byte_len() {
                self.active = next;
                self.cursor = bytes;
                return Ok(SlabSlice {
                    buffer: Rc::clone(slab),
                    region: SlabRegion {
                        slab_index: next,
                        offset: 0,
                        len: bytes,
                    },
                });
            }
            next += 1;
        }
        let required = round_up(bytes, self.align)
            .ok_or_else(|| CudaError::invalid(OP, "allocation size overflows usize"))?;
        let slab_bytes = if bytes > self.chunk_bytes {
            required
        } else {
            round_up(self.chunk_bytes, self.align)
                .ok_or_else(|| CudaError::invalid(OP, "slab chunk size overflows usize"))?
        };
        let slab = Rc::new(cuda.alloc_typed(DType::U8, slab_bytes)?);
        let slab_index = self.slabs.len();
        self.slabs.push(Rc::clone(&slab));
        self.active = slab_index;
        self.cursor = bytes;
        Ok(SlabSlice {
            buffer: slab,
            region: SlabRegion {
                slab_index,
                offset: 0,
                len: bytes,
            },
        })
    }

    /// Reserves `len` elements of `dtype` and returns a real typed
    /// [`DeviceBuffer`] backed by the slab's `Rc<DeviceBuffer>`.
    pub fn alloc_typed(
        &mut self,
        cuda: &Cuda,
        dtype: DType,
        len: usize,
    ) -> Result<DeviceBuffer, CudaError> {
        let bytes = len.checked_mul(dtype.size()).ok_or_else(|| {
            CudaError::invalid("DeviceSlabPool::alloc_typed", "size overflows usize")
        })?;
        let slice = self.alloc_bytes(cuda, bytes)?;
        DeviceBuffer::from_slab_slice(slice.buffer(), slice.offset(), len, dtype)
    }
}
