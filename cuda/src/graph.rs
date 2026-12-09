//! Static CUDA graph replay for fixed device-pointer kernel sequences.

use std::fmt;

use crate::{Cuda, CudaError, ffi};

struct CudaGraph {
    handle: ffi::CudaGraph,
}

impl CudaGraph {
    fn instantiate(&self) -> Result<CudaGraphExec, CudaError> {
        Ok(CudaGraphExec {
            handle: Cuda::instantiate_graph(self.handle)?,
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if let Err(error) = Cuda::destroy_graph(self.handle) {
            eprintln!("{error}");
        }
    }
}

pub(crate) struct CudaGraphExec {
    handle: ffi::CudaGraphExec,
}

impl CudaGraphExec {
    pub(crate) fn launch(&self, cuda: &Cuda) -> Result<(), CudaError> {
        cuda.launch_graph(self.handle)
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if let Err(error) = Cuda::destroy_graph_exec(self.handle) {
            eprintln!("{error}");
        }
    }
}

fn capture_only<F, E>(cuda: &Cuda, launch_sequence: &mut F) -> Result<CudaGraphExec, String>
where
    F: FnMut(&Cuda) -> Result<(), E>,
    E: fmt::Display,
{
    // Lazy kernel and cuBLAS setup must happen before the stream is capturing.
    cuda.synchronize()
        .map_err(|error| format!("warm-up synchronize: {error}"))?;
    cuda.begin_graph_capture()
        .map_err(|error| format!("begin capture: {error}"))?;

    let launch_result = launch_sequence(cuda);
    let graph_result = cuda.end_graph_capture();
    let graph = match (launch_result, graph_result) {
        (Ok(()), Ok(handle)) => CudaGraph { handle },
        (Err(error), Ok(handle)) => {
            drop(CudaGraph { handle });
            return Err(format!("capture: {error}"));
        }
        (Ok(()), Err(error)) => return Err(format!("end capture: {error}")),
        (Err(error), Err(end_error)) => {
            return Err(format!("capture: {error}; end capture: {end_error}"));
        }
    };
    let exec = graph
        .instantiate()
        .map_err(|error| format!("instantiate: {error}"))?;
    drop(graph);
    Ok(exec)
}

/// Records one launch sequence after warming it up outside capture mode.
///
/// The caller launches the returned executable once to produce the output the
/// captured sequence would have written.
pub(crate) fn capture_graph<F, E>(
    cuda: &Cuda,
    launch_sequence: &mut F,
) -> Result<CudaGraphExec, String>
where
    F: FnMut(&Cuda) -> Result<(), E>,
    E: fmt::Display,
{
    launch_sequence(cuda).map_err(|error| format!("warm-up: {error}"))?;
    capture_only(cuda, launch_sequence)
}

/// Records a launch sequence that must NOT run twice per step during capture
/// (for instance, whole-token or recurrent-layer graphs that advance state).
///
/// The caller must have warmed up CUDA / cuBLAS kernels on an earlier step
/// before invoking this function, and must launch the returned executable
/// once for the current step.
pub(crate) fn capture_graph_no_warmup<F, E>(
    cuda: &Cuda,
    launch_sequence: &mut F,
) -> Result<CudaGraphExec, String>
where
    F: FnMut(&Cuda) -> Result<(), E>,
    E: fmt::Display,
{
    capture_only(cuda, launch_sequence)
}
