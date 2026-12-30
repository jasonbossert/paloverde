//! Stage 4: `ir::physical::PhysicalPlan` ──▶ `CompiledPlan` (native Cranelift JIT functions).

mod helpers;
mod raster;
mod scalar;

use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::default_libcall_names;

use crate::error::{PaloverdeError, Result};
use crate::ir::physical::{OutputTarget, PhysicalPlan, Segment};
use crate::ir::semantic::GridSpec;

/// Uniform C-ABI descriptor for raster value + validity buffers passed to JIT kernels.
///
/// `valid` may be null (meaning all cells are valid); `stride` is in elements, not bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BufferDesc {
    pub vals: *mut f32,
    pub valid: *mut u8,
    pub stride: usize,
}

/// Shape-polymorphic raster kernel entry point:
/// `(inputs, outputs, scalars, rows, cols)`.
pub type RasterKernelFn =
    unsafe extern "C" fn(*const BufferDesc, *mut BufferDesc, *const f32, usize, usize);

/// Scalar-only kernel entry point.
pub type ScalarKernelFn = unsafe extern "C" fn(*const f32) -> f32;

/// Compiled native code and execution metadata for a `PhysicalPlan`.
pub struct CompiledPlan {
    module: Option<JITModule>,
    pub(crate) plan: PhysicalPlan,
    pub(crate) segment_fns: Vec<RasterKernelFn>,
    pub(crate) scalar_fn: Option<ScalarKernelFn>,
}

impl CompiledPlan {
    /// Returns the lowered `PhysicalPlan` compiled into this plan.
    pub fn plan(&self) -> &PhysicalPlan {
        &self.plan
    }

    /// Iterates over named raster input buffers and their template `GridSpec`s.
    pub fn input_buffers(&self) -> impl Iterator<Item = (&str, GridSpec)> {
        self.plan.input_buffers()
    }

    /// Resolves the output raster `GridSpec` for an optional runtime `input_grid`.
    pub fn output_grid_for(&self, input_grid: Option<GridSpec>) -> Result<GridSpec> {
        self.plan.output_grid_for(input_grid)
    }

    /// Returns all scalar input names referenced by this plan, deduplicated in
    /// encounter order.
    pub fn scalar_input_names(&self) -> Vec<String> {
        self.plan.scalar_input_names()
    }
}

impl std::fmt::Debug for CompiledPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledPlan")
            .field("segments", &self.segment_fns.len())
            .field("has_scalar_fn", &self.scalar_fn.is_some())
            .finish()
    }
}

// SAFETY: Finalized `JITModule` code pages are immutable and safe to invoke
// concurrently with per-invocation stack/buffer arguments, and `CompiledPlan`
// owns `module` exclusively until `Drop` (when no `&CompiledPlan` references remain).
unsafe impl Send for CompiledPlan {}
// SAFETY: Same as `Send` above—finalized JIT code is read-only and stateless.
unsafe impl Sync for CompiledPlan {}

impl Drop for CompiledPlan {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: `CompiledPlan` owns `module` exclusively, is being dropped
            // (so no `&CompiledPlan` or function pointers derived from it can still
            // be invoked), and `free_memory` is called at most once via `take()`.
            unsafe {
                module.free_memory();
            }
        }
    }
}

/// Compiles a `PhysicalPlan` into native machine code via Cranelift (`opt_level = "speed"`).
pub fn compile_plan(plan: &PhysicalPlan) -> Result<CompiledPlan> {
    #[cfg(any(debug_assertions, test))]
    let flags: &[(&str, &str)] = &[("opt_level", "speed"), ("enable_verifier", "true")];
    #[cfg(not(any(debug_assertions, test)))]
    let flags: &[(&str, &str)] = &[("opt_level", "speed")];

    let builder = JITBuilder::with_flags(flags, default_libcall_names())
        .map_err(|e| PaloverdeError::Compile(format!("cranelift JITBuilder error: {e}")))?;
    let mut module = JITModule::new(builder);
    let mut fb_ctx = FunctionBuilderContext::new();

    let mut segment_fn_ids = Vec::with_capacity(plan.segments.len());
    for (idx, seg) in plan.segments.iter().enumerate() {
        match seg {
            Segment::Jit(jit_seg) => {
                let func_id =
                    raster::compile_raster_segment(&mut module, &mut fb_ctx, idx, jit_seg)?;
                segment_fn_ids.push(func_id);
            }
        }
    }

    let scalar_fn_id = match &plan.output {
        OutputTarget::Scalar {
            scalar_inputs,
            ops,
            result_op,
        } => Some(scalar::compile_scalar_kernel(
            &mut module,
            &mut fb_ctx,
            scalar_inputs.len(),
            ops,
            *result_op,
        )?),
        OutputTarget::Raster(_) => None,
    };

    module
        .finalize_definitions()
        .map_err(|e| PaloverdeError::Compile(format!("cranelift finalize error: {e}")))?;

    let segment_fns = segment_fn_ids
        .into_iter()
        // SAFETY: `id` was compiled in `module` with signature `RasterKernelFn`
        // (`extern "C" fn(...)`) and `finalize_definitions()` succeeded, so the
        // pointer refers to valid executable code with matching ABI for `module`'s lifetime.
        .map(|id| unsafe {
            std::mem::transmute::<*const u8, RasterKernelFn>(module.get_finalized_function(id))
        })
        .collect();

    // SAFETY: `id` was compiled in `module` with signature `ScalarKernelFn`
    // (`extern "C" fn(*const f32) -> f32`) and `finalize_definitions()` succeeded,
    // so the pointer refers to valid executable code with matching ABI for `module`'s lifetime.
    let scalar_fn = scalar_fn_id.map(|id| unsafe {
        std::mem::transmute::<*const u8, ScalarKernelFn>(module.get_finalized_function(id))
    });

    Ok(CompiledPlan {
        module: Some(module),
        plan: plan.clone(),
        segment_fns,
        scalar_fn,
    })
}
