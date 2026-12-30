//! Cranelift compilation for scalar-only kernels.

use cranelift_codegen::ir::types;
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};

use crate::error::{PaloverdeError, Result};
use crate::ir::physical::KernelOp;

use super::helpers::compile_local_fn;

pub(super) fn compile_scalar_kernel(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    num_scalars: usize,
    ops: &[KernelOp],
    result_op: usize,
) -> Result<FuncId> {
    let ptr_ty = module.target_config().pointer_type();

    compile_local_fn(
        module,
        fb_ctx,
        "paloverde_scalar_kernel",
        &[ptr_ty],
        &[types::F32],
        |cx, args| {
            let scalar_vals = cx.load_scalar_inputs(args[0], num_scalars)?;
            let ssa = cx.emit_kernel_ops(ops, &scalar_vals, |_, _| {
                Err(PaloverdeError::Compile(
                    "unexpected LoadCell in scalar kernel".to_string(),
                ))
            })?;

            let out = *ssa.get(result_op).ok_or_else(|| {
                PaloverdeError::Compile(format!(
                    "scalar result SSA index {result_op} out of bounds (ops={})",
                    ssa.len()
                ))
            })?;
            cx.return_(&[out]);
            Ok(())
        },
    )
}
