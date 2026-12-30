//! Reusable Cranelift IR building blocks, control-flow helpers, and buffer accessors.

use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MachMemFlags, Type, Value, types};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};

use crate::error::{PaloverdeError, Result};
use crate::ir::physical::KernelOp;

use super::BufferDesc;

/// Per-function Cranelift codegen context wrapping `FunctionBuilder` and target config.
pub(super) struct KernelCx<'a> {
    pub(super) bcx: FunctionBuilder<'a>,
    target_config: TargetFrontendConfig,
}

impl<'a> KernelCx<'a> {
    /// Creates a `KernelCx` and enters/seals the function's entry block.
    fn enter(
        func: &'a mut cranelift_codegen::ir::Function,
        fb_ctx: &'a mut FunctionBuilderContext,
        target_config: TargetFrontendConfig,
    ) -> (Self, Vec<Value>) {
        let mut bcx = FunctionBuilder::new(func, fb_ctx);
        let entry = bcx.create_block();
        bcx.append_block_params_for_function_params(entry);
        bcx.switch_to_block(entry);
        bcx.seal_block(entry);
        let params = bcx.block_params(entry).to_vec();
        (Self { bcx, target_config }, params)
    }

    #[inline]
    pub(super) fn ptr_ty(&self) -> Type {
        self.target_config.pointer_type()
    }

    #[inline]
    pub(super) fn zero_idx(&mut self) -> Value {
        let ty = self.ptr_ty();
        self.bcx.ins().iconst(ty, 0)
    }

    #[inline]
    pub(super) fn one_idx(&mut self) -> Value {
        let ty = self.ptr_ty();
        self.bcx.ins().iconst(ty, 1)
    }

    #[inline]
    pub(super) fn zero_i8(&mut self) -> Value {
        self.bcx.ins().iconst(types::I8, 0)
    }

    #[inline]
    pub(super) fn one_i8(&mut self) -> Value {
        self.bcx.ins().iconst(types::I8, 1)
    }

    #[inline]
    pub(super) fn zero_f32(&mut self) -> Value {
        self.bcx.ins().f32const(0.0)
    }

    /// Emits a `for idx in start..end` unsigned loop over `ptr_ty` indices.
    pub(super) fn for_range(
        &mut self,
        start: Value,
        end: Value,
        mut body: impl FnMut(&mut Self, Value) -> Result<()>,
    ) -> Result<()> {
        let ptr_ty = self.ptr_ty();
        let header = self.bcx.create_block();
        self.bcx.append_block_param(header, ptr_ty);
        let body_blk = self.bcx.create_block();
        let exit = self.bcx.create_block();

        self.bcx.ins().jump(header, &[start.into()]);

        self.bcx.switch_to_block(header);
        let idx = self.bcx.block_params(header)[0];
        let cond = self.bcx.ins().icmp(IntCC::UnsignedLessThan, idx, end);
        self.bcx.ins().brif(cond, body_blk, &[], exit, &[]);

        self.bcx.switch_to_block(body_blk);
        self.bcx.seal_block(body_blk);
        body(self, idx)?;
        let one = self.one_idx();
        let next_idx = self.bcx.ins().iadd(idx, one);
        self.bcx.ins().jump(header, &[next_idx.into()]);
        self.bcx.seal_block(header);

        self.bcx.switch_to_block(exit);
        self.bcx.seal_block(exit);
        Ok(())
    }

    /// Emits a conditional block `if cond { then_fn() }`.
    pub(super) fn if_then(
        &mut self,
        cond: Value,
        then_fn: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let then_blk = self.bcx.create_block();
        let merge_blk = self.bcx.create_block();
        self.bcx.ins().brif(cond, then_blk, &[], merge_blk, &[]);

        self.bcx.switch_to_block(then_blk);
        self.bcx.seal_block(then_blk);
        then_fn(self)?;
        self.bcx.ins().jump(merge_blk, &[]);

        self.bcx.switch_to_block(merge_blk);
        self.bcx.seal_block(merge_blk);
        Ok(())
    }

    /// Emits a conditional expression `if cond { then_fn() } else { else_val }`.
    pub(super) fn if_else_val(
        &mut self,
        cond: Value,
        ty: Type,
        else_val: Value,
        then_fn: impl FnOnce(&mut Self) -> Value,
    ) -> Value {
        let then_blk = self.bcx.create_block();
        let join_blk = self.bcx.create_block();
        self.bcx.append_block_param(join_blk, ty);
        self.bcx
            .ins()
            .brif(cond, then_blk, &[], join_blk, &[else_val.into()]);

        self.bcx.switch_to_block(then_blk);
        self.bcx.seal_block(then_blk);
        let then_val = then_fn(self);
        self.bcx.ins().jump(join_blk, &[then_val.into()]);

        self.bcx.switch_to_block(join_blk);
        self.bcx.seal_block(join_blk);
        self.bcx.block_params(join_blk)[0]
    }

    /// Loads `count` `f32` scalar arguments from `scalars_ptr`.
    pub(super) fn load_scalar_inputs(
        &mut self,
        scalars_ptr: Value,
        count: usize,
    ) -> Result<Vec<Value>> {
        let mut vals = Vec::with_capacity(count);
        for idx in 0..count {
            let byte_off = idx
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|o| i32::try_from(o).ok())
                .ok_or_else(|| {
                    PaloverdeError::Compile(format!("scalar input offset overflow at index {idx}"))
                })?;
            vals.push(self.bcx.ins().load(
                types::F32,
                MachMemFlags::trusted(),
                scalars_ptr,
                byte_off,
            ));
        }
        Ok(vals)
    }

    /// Lowers a topologically ordered slice of `KernelOp`s into Cranelift SSA `Value`s.
    pub(super) fn emit_kernel_ops(
        &mut self,
        ops: &[KernelOp],
        scalar_vals: &[Value],
        mut load_cell: impl FnMut(&mut Self, usize) -> Result<Value>,
    ) -> Result<Vec<Value>> {
        let mut ssa = Vec::with_capacity(ops.len());
        for (op_idx, op) in ops.iter().enumerate() {
            let val = match op {
                KernelOp::ConstF32(v) => self.bcx.ins().f32const(*v),
                KernelOp::ScalarInput(idx) => *scalar_vals.get(*idx).ok_or_else(|| {
                    PaloverdeError::Compile(format!(
                        "KernelOp::ScalarInput({idx}) out of bounds (len={})",
                        scalar_vals.len()
                    ))
                })?,
                KernelOp::LoadCell(k) => load_cell(self, *k)?,
                KernelOp::Add(l, r) => {
                    let lv = *ssa.get(*l).ok_or_else(|| {
                        PaloverdeError::Compile(format!(
                            "KernelOp::Add lhs {l} out of bounds at op {op_idx}"
                        ))
                    })?;
                    let rv = *ssa.get(*r).ok_or_else(|| {
                        PaloverdeError::Compile(format!(
                            "KernelOp::Add rhs {r} out of bounds at op {op_idx}"
                        ))
                    })?;
                    self.bcx.ins().fadd(lv, rv)
                }
                KernelOp::Mul(l, r) => {
                    let lv = *ssa.get(*l).ok_or_else(|| {
                        PaloverdeError::Compile(format!(
                            "KernelOp::Mul lhs {l} out of bounds at op {op_idx}"
                        ))
                    })?;
                    let rv = *ssa.get(*r).ok_or_else(|| {
                        PaloverdeError::Compile(format!(
                            "KernelOp::Mul rhs {r} out of bounds at op {op_idx}"
                        ))
                    })?;
                    self.bcx.ins().fmul(lv, rv)
                }
            };
            ssa.push(val);
        }
        Ok(ssa)
    }

    #[inline]
    pub(super) fn return_(&mut self, vals: &[Value]) {
        self.bcx.ins().return_(vals);
    }

    fn finalize(self) {
        self.bcx.finalize(self.target_config);
    }
}

/// Declares, builds, verifies, and defines a local JIT function in `module`.
pub(super) fn compile_local_fn(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    name: &str,
    params: &[Type],
    returns: &[Type],
    build: impl FnOnce(&mut KernelCx<'_>, &[Value]) -> Result<()>,
) -> Result<FuncId> {
    let target_config = module.target_config();
    let mut ctx = module.make_context();
    for &ty in params {
        ctx.func.signature.params.push(AbiParam::new(ty));
    }
    for &ty in returns {
        ctx.func.signature.returns.push(AbiParam::new(ty));
    }

    let func_id = module
        .declare_function(name, Linkage::Local, &ctx.func.signature)
        .map_err(|e| PaloverdeError::Compile(format!("declare_function error: {e}")))?;

    {
        let (mut cx, entry_params) = KernelCx::enter(&mut ctx.func, fb_ctx, target_config);
        build(&mut cx, &entry_params)?;
        cx.finalize();
    }

    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| PaloverdeError::Compile(format!("define_function error: {e}")))?;
    module.clear_context(&mut ctx);
    Ok(func_id)
}

/// Hoisted Cranelift SSA values for a `BufferDesc` passed into a raster kernel.
#[derive(Clone, Copy)]
pub(super) struct HoistedBuffer {
    pub(super) vals: Value,
    pub(super) valid: Value,
    pub(super) has_mask: Value,
    pub(super) stride: Value,
}

impl HoistedBuffer {
    /// Loads `count` `BufferDesc` structs from `descs_ptr` into hoisted SSA values.
    pub(super) fn load_descs(
        cx: &mut KernelCx<'_>,
        descs_ptr: Value,
        count: usize,
    ) -> Result<Vec<Self>> {
        let ptr_ty = cx.ptr_ty();
        let zero = cx.zero_idx();
        let desc_size = std::mem::size_of::<BufferDesc>();
        let vals_off = offset_of!(BufferDesc, vals);
        let valid_off = offset_of!(BufferDesc, valid);
        let stride_off = offset_of!(BufferDesc, stride);

        let mut bufs = Vec::with_capacity(count);
        for k in 0..count {
            let base = k.checked_mul(desc_size).ok_or_else(|| {
                PaloverdeError::Compile(format!("BufferDesc offset overflow at index {k}"))
            })?;
            let vals_byte_off = base
                .checked_add(vals_off)
                .and_then(|o| i32::try_from(o).ok())
                .ok_or_else(|| {
                    PaloverdeError::Compile(format!("BufferDesc vals offset overflow at {k}"))
                })?;
            let valid_byte_off = base
                .checked_add(valid_off)
                .and_then(|o| i32::try_from(o).ok())
                .ok_or_else(|| {
                    PaloverdeError::Compile(format!("BufferDesc valid offset overflow at {k}"))
                })?;
            let stride_byte_off = base
                .checked_add(stride_off)
                .and_then(|o| i32::try_from(o).ok())
                .ok_or_else(|| {
                    PaloverdeError::Compile(format!("BufferDesc stride offset overflow at {k}"))
                })?;

            let vals = cx
                .bcx
                .ins()
                .load(ptr_ty, MachMemFlags::trusted(), descs_ptr, vals_byte_off);
            let valid =
                cx.bcx
                    .ins()
                    .load(ptr_ty, MachMemFlags::trusted(), descs_ptr, valid_byte_off);
            let has_mask = cx.bcx.ins().icmp(IntCC::NotEqual, valid, zero);
            let stride =
                cx.bcx
                    .ins()
                    .load(ptr_ty, MachMemFlags::trusted(), descs_ptr, stride_byte_off);
            bufs.push(Self {
                vals,
                valid,
                has_mask,
                stride,
            });
        }
        Ok(bufs)
    }

    #[inline]
    pub(super) fn row_base(&self, cx: &mut KernelCx<'_>, row: Value) -> Value {
        cx.bcx.ins().imul(row, self.stride)
    }

    #[inline]
    pub(super) fn load_f32(&self, cx: &mut KernelCx<'_>, row_base: Value, col: Value) -> Value {
        let addr = self.f32_addr(cx, row_base, col);
        cx.bcx
            .ins()
            .load(types::F32, MachMemFlags::trusted(), addr, 0)
    }

    #[inline]
    pub(super) fn store_f32(&self, cx: &mut KernelCx<'_>, row_base: Value, col: Value, val: Value) {
        let addr = self.f32_addr(cx, row_base, col);
        cx.bcx.ins().store(MachMemFlags::trusted(), val, addr, 0);
    }

    #[inline]
    pub(super) fn load_valid_byte(
        &self,
        cx: &mut KernelCx<'_>,
        row_base: Value,
        col: Value,
    ) -> Value {
        let elem_idx = cx.bcx.ins().iadd(row_base, col);
        let addr = cx.bcx.ins().iadd(self.valid, elem_idx);
        cx.bcx
            .ins()
            .load(types::I8, MachMemFlags::trusted(), addr, 0)
    }

    #[inline]
    pub(super) fn store_valid_byte(
        &self,
        cx: &mut KernelCx<'_>,
        row_base: Value,
        col: Value,
        valid: Value,
    ) {
        let elem_idx = cx.bcx.ins().iadd(row_base, col);
        let addr = cx.bcx.ins().iadd(self.valid, elem_idx);
        cx.bcx.ins().store(MachMemFlags::trusted(), valid, addr, 0);
    }

    #[inline]
    fn f32_addr(&self, cx: &mut KernelCx<'_>, row_base: Value, col: Value) -> Value {
        let elem_idx = cx.bcx.ins().iadd(row_base, col);
        let byte_off = cx.bcx.ins().ishl_imm_u(elem_idx, 2);
        cx.bcx.ins().iadd(self.vals, byte_off)
    }
}
