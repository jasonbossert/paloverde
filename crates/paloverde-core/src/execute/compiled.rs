//! Runtime execution for compiled Cranelift plans.

use std::collections::HashMap;

use crate::compile::{BufferDesc, CompiledPlan, RasterKernelFn};
use crate::error::{PaloverdeError, Result};
use crate::ir::physical::{BufferRole, JitSegment, OutputTarget, PhysicalPlan, Segment};
use crate::ir::semantic::{GridSpec, Layout};
use crate::raster::{RasterBuffer, RasterView, RuntimeValue};

use super::{EvalResult, collect_scalars};

/// Executes a `CompiledPlan` against runtime scalar and raster inputs.
///
/// The compiled Cranelift kernels are shape-polymorphic: a single `CompiledPlan`
/// can be executed across different `(rows, cols)` shapes without recompilation,
/// provided all runtime raster inputs share the same shape, `layout`, and `data_type`.
pub fn execute_compiled(
    compiled: &CompiledPlan,
    inputs: &HashMap<String, RuntimeValue<'_>>,
) -> Result<EvalResult> {
    let plan = &compiled.plan;
    match &plan.output {
        OutputTarget::Scalar { scalar_inputs, .. } => {
            let scalar_fn = compiled.scalar_fn.ok_or_else(|| {
                PaloverdeError::Execution("missing compiled scalar kernel".to_string())
            })?;
            let scalars = collect_scalars(scalar_inputs, inputs)?;
            // SAFETY: `scalar_fn` was compiled for `scalar_inputs.len()` parameters and
            // `collect_scalars` returns a `Vec<f32>` of that exact length; `scalars` stays
            // live and valid for reads for the duration of the call.
            let out = unsafe { scalar_fn(scalars.as_ptr()) };
            Ok(EvalResult::ScalarF32(out))
        }
        OutputTarget::Raster(out_buf_id) => {
            let (input_views, runtime_shape) = resolve_input_views(plan, inputs)?;
            let out_template = plan.buffers[out_buf_id.0].grid();
            let shape = runtime_shape.unwrap_or(out_template.shape);
            let out_grid = GridSpec::new(out_template.layout(), out_template.data_type(), shape);
            if !matches!(out_grid.layout(), Layout::RowMajor) {
                return Err(PaloverdeError::Execution(format!(
                    "unsupported output layout {:?}; only RowMajor is supported",
                    out_grid.layout()
                )));
            }
            let out_len = out_grid.checked_len().ok_or_else(|| {
                PaloverdeError::Execution(format!(
                    "output grid shape {:?} overflows cell count",
                    out_grid.shape
                ))
            })?;
            if out_len.checked_mul(std::mem::size_of::<f32>()).is_none() {
                return Err(PaloverdeError::Execution(format!(
                    "output grid shape {:?} overflows byte size",
                    out_grid.shape
                )));
            }

            let mut owned_bufs = allocate_output_buffers(plan, &input_views, out_grid);

            for (seg_idx, seg) in plan.segments.iter().enumerate() {
                match seg {
                    Segment::Jit(jit_seg) => run_jit_segment(
                        compiled.segment_fns[seg_idx],
                        jit_seg,
                        &input_views,
                        &mut owned_bufs,
                        inputs,
                        shape,
                    )?,
                }
            }

            let out_buf = owned_bufs[out_buf_id.0]
                .take()
                .ok_or_else(|| PaloverdeError::Execution("missing output buffer".to_string()))?;
            Ok(EvalResult::Raster(out_buf))
        }
    }
}

type ResolvedInputs<'a> = (Vec<Option<RasterView<'a>>>, Option<(usize, usize)>);

fn resolve_input_views<'a>(
    plan: &PhysicalPlan,
    inputs: &'a HashMap<String, RuntimeValue<'a>>,
) -> Result<ResolvedInputs<'a>> {
    let mut runtime_shape: Option<(usize, usize)> = None;
    let mut input_views: Vec<Option<RasterView<'a>>> = vec![None; plan.buffers.len()];

    for (idx, role) in plan.buffers.iter().enumerate() {
        let BufferRole::Input { name, grid } = role else {
            continue;
        };
        let Some(RuntimeValue::Raster(view)) = inputs.get(name) else {
            return Err(PaloverdeError::Execution(format!(
                "missing or mismatched raster runtime input `{name}`"
            )));
        };
        let view = *view;
        if !matches!(view.grid.layout(), Layout::RowMajor) {
            return Err(PaloverdeError::Execution(format!(
                "unsupported layout {:?} for `{name}`; only RowMajor is supported",
                view.grid.layout()
            )));
        }
        if !view.grid.matches_schema(grid) {
            return Err(PaloverdeError::Execution(format!(
                "runtime layout/dtype mismatch for `{name}`: expected {grid}, got {}",
                view.grid
            )));
        }
        let expected_len = view.grid.checked_len().ok_or_else(|| {
            PaloverdeError::Execution(format!(
                "runtime grid shape {:?} for `{name}` overflows cell count",
                view.grid.shape
            ))
        })?;
        if expected_len
            .checked_mul(std::mem::size_of::<f32>())
            .is_none()
        {
            return Err(PaloverdeError::Execution(format!(
                "runtime grid shape {:?} for `{name}` overflows byte size",
                view.grid.shape
            )));
        }
        if view.values.len() != expected_len {
            return Err(PaloverdeError::Execution(format!(
                "runtime buffer length mismatch for `{name}`: values len {} != expected {expected_len}",
                view.values.len()
            )));
        }
        if let Some(mask) = view.valid
            && mask.len() != expected_len
        {
            return Err(PaloverdeError::Execution(format!(
                "runtime validity mask length mismatch for `{name}`: mask len {} != expected {expected_len}",
                mask.len()
            )));
        }
        match runtime_shape {
            Some(s) if s != view.grid.shape => {
                return Err(PaloverdeError::Execution(format!(
                    "runtime shape mismatch for `{name}`: expected {s:?}, got {:?}",
                    view.grid.shape
                )));
            }
            None => runtime_shape = Some(view.grid.shape),
            _ => {}
        }
        input_views[idx] = Some(view);
    }

    Ok((input_views, runtime_shape))
}

fn allocate_output_buffers(
    plan: &PhysicalPlan,
    input_views: &[Option<RasterView<'_>>],
    out_grid: GridSpec,
) -> Vec<Option<RasterBuffer>> {
    let any_mask = input_views.iter().flatten().any(|b| b.valid.is_some());
    plan.buffers
        .iter()
        .map(|role| match role {
            BufferRole::Input { .. } => None,
            BufferRole::Intermediate { .. } | BufferRole::Output { .. } => {
                Some(RasterBuffer::zeros(out_grid, any_mask))
            }
        })
        .collect()
}

fn run_jit_segment(
    kernel_fn: RasterKernelFn,
    jit_seg: &JitSegment,
    input_views: &[Option<RasterView<'_>>],
    owned_bufs: &mut [Option<RasterBuffer>],
    inputs: &HashMap<String, RuntimeValue<'_>>,
    (rows, cols): (usize, usize),
) -> Result<()> {
    let scalars = collect_scalars(&jit_seg.scalar_inputs, inputs)?;

    let in_descs: Vec<BufferDesc> = jit_seg
        .inputs
        .iter()
        .map(|bid| {
            let view = input_views[bid.0]
                .or_else(|| owned_bufs[bid.0].as_ref().map(RasterBuffer::as_view))
                .expect("input buffer present");
            BufferDesc {
                vals: view.values.as_ptr() as *mut f32,
                valid: view
                    .valid
                    .map_or(std::ptr::null_mut(), |v| v.as_ptr() as *mut u8),
                stride: cols,
            }
        })
        .collect();

    let mut out_descs: Vec<BufferDesc> = jit_seg
        .outputs
        .iter()
        .map(|(bid, _)| {
            let buf = owned_bufs[bid.0].as_mut().expect("output buffer allocated");
            BufferDesc {
                vals: buf.values.as_mut_ptr(),
                valid: buf
                    .valid
                    .as_mut()
                    .map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()),
                stride: cols,
            }
        })
        .collect();

    // SAFETY:
    // - `in_descs`, `out_descs`, and `scalars` match the segment's compiled arity
    //   and remain live for the duration of the call.
    // - Each `BufferDesc` points to a valid `vals` (and optional `valid`) slice of
    //   at least `rows * cols` elements (`stride == cols`).
    // - `out_descs` point to disjoint, uniquely borrowed `owned_bufs` allocations,
    //   distinct from `in_descs`.
    unsafe {
        kernel_fn(
            in_descs.as_ptr(),
            out_descs.as_mut_ptr(),
            scalars.as_ptr(),
            rows,
            cols,
        );
    }
    Ok(())
}
