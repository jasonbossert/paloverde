//! Physical IR: scheduled execution segments, buffer roles, and SSA kernel ops.

use crate::ir::semantic::{GridSpec, MathMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(pub usize);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferRole {
    Input { name: String, grid: GridSpec },
    Intermediate { grid: GridSpec },
    Output { grid: GridSpec },
}

impl BufferRole {
    pub fn grid(&self) -> GridSpec {
        match self {
            BufferRole::Input { grid, .. }
            | BufferRole::Intermediate { grid }
            | BufferRole::Output { grid } => *grid,
        }
    }
}

/// Topologically ordered scalar SSA operation inside a fused `JitSegment`.
#[derive(Debug, Clone, PartialEq)]
pub enum KernelOp {
    ConstF32(f32),
    /// Index into `JitSegment::scalar_inputs` / runtime `scalars: *const f32`.
    ScalarInput(usize),
    /// Load current cell from `JitSegment::inputs[buf_idx]`.
    LoadCell(usize),
    Add(usize, usize),
    Mul(usize, usize),
}

/// A fused pointwise kernel segment compiled to native code.
#[derive(Debug, Clone, PartialEq)]
pub struct JitSegment {
    pub inputs: Vec<BufferId>,
    /// Pairs of `(target_buffer, ssa_op_index)` into `self.ops`.
    pub outputs: Vec<(BufferId, usize)>,
    pub scalar_inputs: Vec<String>,
    pub ops: Vec<KernelOp>,
    pub math_mode: MathMode,
}

/// Execution segment in a `PhysicalPlan`.
///
/// Additional variants (e.g. `Barrier(GlobalOp)`) can be added here without
/// changing the `JitSegment` ABI or `PhysicalPlan` orchestration.
#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    Jit(JitSegment),
}

/// Final output target of a `PhysicalPlan`.
#[derive(Debug, Clone, PartialEq)]
pub enum OutputTarget {
    Raster(BufferId),
    Scalar {
        scalar_inputs: Vec<String>,
        ops: Vec<KernelOp>,
        result_op: usize,
    },
}

/// Lowered execution plan ready for compilation and execution.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalPlan {
    pub buffers: Vec<BufferRole>,
    pub segments: Vec<Segment>,
    pub output: OutputTarget,
    pub math_mode: MathMode,
}
