use super::{CommandBuffer, CommandQueue, Executable, MetalBuffer, TensorData};
use apple_metal::command_buffer_status;
use serde_json::{Value, json};
use std::ffi::{CStr, c_char, c_void};
use std::ops::AddAssign;
use std::ptr;

type Id = *mut c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Id;
    fn objc_retain(object: Id) -> Id;
    fn objc_release(object: Id);
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
}

fn selector(name: &CStr) -> Id {
    // SAFETY: CStr provides the NUL-terminated Objective-C selector name.
    unsafe { sel_registerName(name.as_ptr()) }
}

struct AutoreleasePool(Id);

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        // SAFETY: This pool was pushed on the current thread.
        unsafe { objc_autoreleasePoolPop(self.0) };
    }
}

#[repr(C)]
struct NSRange {
    location: usize,
    length: usize,
}

pub(super) struct GpuTimeline {
    first: CommandBuffer,
    last: Id,
}

struct GpuSample {
    timeline_seconds: f64,
    split: bool,
    between_boundary_buffers_seconds: Option<f64>,
}

impl Drop for GpuTimeline {
    fn drop(&mut self) {
        // SAFETY: submit retained this Metal command buffer.
        unsafe { objc_release(self.last) };
    }
}

impl GpuTimeline {
    pub(super) fn submit(
        queue: &CommandQueue,
        executable: &Executable,
        inputs: &[&TensorData],
        outputs: &[&TensorData],
        marker: &MetalBuffer,
    ) -> Result<Self, String> {
        let first = queue
            .new_command_buffer()
            .ok_or("Metal timing command buffer unavailable")?;
        let start = first
            .new_blit_command_encoder()
            .ok_or("Metal timing start marker unavailable")?;
        let marked = start.fill_buffer(marker, 0..4, 0);
        start.end_encoding();
        if !marked {
            return Err("Metal timing start marker failed".into());
        }

        // SAFETY: The Metal and MPSGraph handles stay live through encoding. The
        // Objective-C calls use public SDK selectors and their native signatures.
        unsafe {
            let _pool = AutoreleasePool(objc_autoreleasePoolPush());
            let wrap: unsafe extern "C" fn(Id, Id, Id) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let mps = wrap(
                objc_getClass(c"MPSCommandBuffer".as_ptr()),
                selector(c"commandBufferWithCommandBuffer:"),
                first.as_ptr(),
            );
            if mps.is_null() {
                return Err("Metal timing MPS command buffer unavailable".into());
            }
            let array: unsafe extern "C" fn(Id, Id, *const Id, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let nsarray = objc_getClass(c"NSArray".as_ptr());
            let input_ids: Vec<_> = inputs.iter().map(|tensor| tensor.as_ptr()).collect();
            let output_ids: Vec<_> = outputs.iter().map(|tensor| tensor.as_ptr()).collect();
            let input_array = array(
                nsarray,
                selector(c"arrayWithObjects:count:"),
                input_ids.as_ptr(),
                input_ids.len(),
            );
            let output_array = array(
                nsarray,
                selector(c"arrayWithObjects:count:"),
                output_ids.as_ptr(),
                output_ids.len(),
            );
            let encode: unsafe extern "C" fn(Id, Id, Id, Id, Id, Id) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let result = encode(
                executable.as_ptr(),
                selector(c"encodeToCommandBuffer:inputsArray:resultsArray:executionDescriptor:"),
                mps,
                input_array,
                output_array,
                ptr::null_mut(),
            );
            let get: unsafe extern "C" fn(Id, Id) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let send: unsafe extern "C" fn(Id, Id) = std::mem::transmute(objc_msgSend as *const ());
            let last = get(mps, selector(c"rootCommandBuffer"));
            if last.is_null() {
                return Err("Metal timing final command buffer unavailable".into());
            }
            if last != first.as_ptr() {
                // MPSGraph may leave an empty final buffer after committing an earlier buffer.
                let blit = get(last, selector(c"blitCommandEncoder"));
                if blit.is_null() {
                    return Err("Metal timing end marker unavailable".into());
                }
                let fill: unsafe extern "C" fn(Id, Id, Id, NSRange, u8) =
                    std::mem::transmute(objc_msgSend as *const ());
                fill(
                    blit,
                    selector(c"fillBuffer:range:value:"),
                    marker.as_ptr(),
                    NSRange {
                        location: 0,
                        length: 4,
                    },
                    1,
                );
                send(blit, selector(c"endEncoding"));
            }
            let last = objc_retain(last);
            send(mps, selector(c"commit"));
            if result.is_null() {
                // Keep the caller's tensor resources alive through any partial execution.
                send(last, selector(c"waitUntilCompleted"));
                objc_release(last);
                return Err("Metal timing MPSGraph encoding failed".into());
            }
            Ok(Self { first, last })
        }
    }

    pub(super) fn wait(&self) {
        // SAFETY: last is retained and has been committed by submit.
        unsafe {
            let send: unsafe extern "C" fn(Id, Id) = std::mem::transmute(objc_msgSend as *const ());
            send(self.last, selector(c"waitUntilCompleted"));
        }
    }

    fn sample(&self) -> Option<GpuSample> {
        // SAFETY: Both command buffers remain live. The caller has waited for execution.
        unsafe {
            let status: unsafe extern "C" fn(Id, Id) -> usize =
                std::mem::transmute(objc_msgSend as *const ());
            if self.first.status() != command_buffer_status::COMPLETED
                || status(self.last, selector(c"status")) != command_buffer_status::COMPLETED
            {
                return None;
            }
            let timestamp: unsafe extern "C" fn(Id, Id) -> f64 =
                std::mem::transmute(objc_msgSend as *const ());
            let gpu_start = selector(c"GPUStartTime");
            let gpu_end = selector(c"GPUEndTime");
            let start = timestamp(self.first.as_ptr(), gpu_start);
            let end = timestamp(self.last, gpu_end);
            if !start.is_finite() || !end.is_finite() || start <= 0.0 || end <= start {
                return None;
            }
            let split = self.first.as_ptr() != self.last;
            let between_boundary_buffers_seconds = if split {
                let first_end = timestamp(self.first.as_ptr(), gpu_end);
                let last_start = timestamp(self.last, gpu_start);
                let span = start..=end;
                (span.contains(&first_end) && span.contains(&last_start))
                    .then_some((last_start - first_end).max(0.0))
            } else {
                Some(0.0)
            };
            Some(GpuSample {
                timeline_seconds: end - start,
                split,
                between_boundary_buffers_seconds,
            })
        }
    }
}

#[derive(Default)]
pub(super) struct GpuTimingStats {
    timed: u64,
    missing: u64,
    split_timed: u64,
    boundary_timed: u64,
    timeline_seconds: f64,
    split_timeline_seconds: f64,
    boundary_buffer_seconds: f64,
    between_boundary_buffers_seconds: f64,
}

impl AddAssign<&Self> for GpuTimingStats {
    fn add_assign(&mut self, other: &Self) {
        self.timed += other.timed;
        self.missing += other.missing;
        self.split_timed += other.split_timed;
        self.boundary_timed += other.boundary_timed;
        self.timeline_seconds += other.timeline_seconds;
        self.split_timeline_seconds += other.split_timeline_seconds;
        self.boundary_buffer_seconds += other.boundary_buffer_seconds;
        self.between_boundary_buffers_seconds += other.between_boundary_buffers_seconds;
    }
}

impl GpuTimingStats {
    pub(super) fn record(&mut self, timeline: &GpuTimeline) {
        if let Some(sample) = timeline.sample() {
            self.timed += 1;
            self.timeline_seconds += sample.timeline_seconds;
            if sample.split {
                self.split_timed += 1;
                self.split_timeline_seconds += sample.timeline_seconds;
            }
            if let Some(between) = sample.between_boundary_buffers_seconds {
                self.boundary_timed += 1;
                self.boundary_buffer_seconds += sample.timeline_seconds - between;
                self.between_boundary_buffers_seconds += between;
            }
        } else {
            self.missing += 1;
        }
    }

    pub(super) fn report(&self, stride: u64) -> Value {
        json!({
            "enabled": stride > 0,
            "stride": stride,
            "method": "metal_command_buffer_gpu_timestamps_with_blit_markers",
            "timed_dispatches": self.timed,
            "missing_dispatches": self.missing,
            "timeline_seconds": (self.timed > 0).then_some(self.timeline_seconds),
            "split_timed_dispatches": self.split_timed,
            "split_timeline_seconds": (self.split_timed > 0).then_some(self.split_timeline_seconds),
            "boundary_timed_dispatches": self.boundary_timed,
            "boundary_buffer_seconds": (self.boundary_timed > 0).then_some(self.boundary_buffer_seconds),
            "between_boundary_buffers_seconds": (self.boundary_timed > 0).then_some(self.between_boundary_buffers_seconds),
        })
    }
}
