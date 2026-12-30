//! Cranelift compilation for fused 2D raster kernel segments.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};

use crate::error::{PaloverdeError, Result};
use crate::ir::physical::{BufferId, JitSegment};

use super::helpers::{HoistedBuffer, KernelCx, compile_local_fn};

pub(super) fn compile_raster_segment(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    seg_idx: usize,
    seg: &JitSegment,
) -> Result<FuncId> {
    let ptr_ty = module.target_config().pointer_type();
    let fn_name = format!("paloverde_seg_{seg_idx}");
    let params = [ptr_ty; 5]; // inputs, outputs, scalars, rows, cols

    compile_local_fn(module, fb_ctx, &fn_name, &params, &[], |cx, args| {
        let [inputs_ptr, outputs_ptr, scalars_ptr, rows, cols] = args[..5] else {
            unreachable!()
        };

        let in_bufs = HoistedBuffer::load_descs(cx, inputs_ptr, seg.inputs.len())?;
        let out_bufs = HoistedBuffer::load_descs(cx, outputs_ptr, seg.outputs.len())?;
        let scalar_vals = cx.load_scalar_inputs(scalars_ptr, seg.scalar_inputs.len())?;

        let zero = cx.zero_idx();
        let has_rows = cx.bcx.ins().icmp(IntCC::UnsignedLessThan, zero, rows);
        let has_cols = cx.bcx.ins().icmp(IntCC::UnsignedLessThan, zero, cols);
        let non_empty = cx.bcx.ins().band(has_rows, has_cols);

        cx.if_then(non_empty, |cx| {
            cx.for_range(zero, rows, |cx, r| {
                let in_row_bases: Vec<_> = in_bufs.iter().map(|b| b.row_base(cx, r)).collect();
                let out_row_bases: Vec<_> = out_bufs.iter().map(|b| b.row_base(cx, r)).collect();

                cx.for_range(zero, cols, |cx, c| {
                    let all_valid = combine_input_masks(cx, &in_bufs, &in_row_bases, c);

                    let ssa = cx.emit_kernel_ops(&seg.ops, &scalar_vals, |cx, k| {
                        let buf = in_bufs.get(k).ok_or_else(|| {
                            PaloverdeError::Compile(format!(
                                "KernelOp::LoadCell({k}) out of bounds (inputs={})",
                                in_bufs.len()
                            ))
                        })?;
                        Ok(buf.load_f32(cx, in_row_bases[k], c))
                    })?;

                    store_masked_outputs(
                        cx,
                        &seg.outputs,
                        &out_bufs,
                        &out_row_bases,
                        c,
                        &ssa,
                        all_valid,
                    )
                })
            })
        })?;

        cx.return_(&[]);
        Ok(())
    })
}

fn combine_input_masks(
    cx: &mut KernelCx<'_>,
    in_bufs: &[HoistedBuffer],
    in_row_bases: &[Value],
    col: Value,
) -> Value {
    let zero_i8 = cx.zero_i8();
    let one_i8 = cx.one_i8();
    let mut all_valid = one_i8;

    for (buf, &row_base) in in_bufs.iter().zip(in_row_bases) {
        all_valid = cx.if_else_val(buf.has_mask, types::I8, all_valid, |cx| {
            let v_byte = buf.load_valid_byte(cx, row_base, col);
            let is_nz = cx.bcx.ins().icmp(IntCC::NotEqual, v_byte, zero_i8);
            let mask_bit = cx.bcx.ins().select(is_nz, one_i8, zero_i8);
            cx.bcx.ins().band(all_valid, mask_bit)
        });
    }

    all_valid
}

fn store_masked_outputs(
    cx: &mut KernelCx<'_>,
    outputs: &[(BufferId, usize)],
    out_bufs: &[HoistedBuffer],
    out_row_bases: &[Value],
    col: Value,
    ssa: &[Value],
    all_valid: Value,
) -> Result<()> {
    let zero_f32 = cx.zero_f32();
    let zero_i8 = cx.zero_i8();
    let is_valid_bool = cx.bcx.ins().icmp(IntCC::NotEqual, all_valid, zero_i8);

    for (m, &(_, out_ssa)) in outputs.iter().enumerate() {
        let out_val = *ssa.get(out_ssa).ok_or_else(|| {
            PaloverdeError::Compile(format!(
                "segment output SSA index {out_ssa} out of bounds (ops={})",
                ssa.len()
            ))
        })?;
        let masked_val = cx.bcx.ins().select(is_valid_bool, out_val, zero_f32);
        out_bufs[m].store_f32(cx, out_row_bases[m], col, masked_val);

        cx.if_then(out_bufs[m].has_mask, |cx| {
            out_bufs[m].store_valid_byte(cx, out_row_bases[m], col, all_valid);
            Ok(())
        })?;
    }
    Ok(())
}
