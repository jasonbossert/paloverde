//! Stage 3: validated `ir::semantic::Graph` ──▶ `ir::physical::PhysicalPlan`.
//! Fuses connected `RasterOp::Map` nodes into `JitSegment`s with linear `KernelOp` SSA.

use std::collections::HashMap;

use crate::error::{PaloverdeError, Result};
use crate::ir::physical::{
    BufferId, BufferRole, JitSegment, KernelOp, OutputTarget, PhysicalPlan, Segment,
};
use crate::ir::semantic::{Graph, GraphNode, Layout, MathMode, NodeId, RasterOp, ScalarOp};

/// Lowers a validated `semantic::Graph` into a `PhysicalPlan`.
///
/// Fuses connected `RasterOp::Map` nodes into a single `JitSegment` while
/// preserving DAG sharing via SSA memoization.
pub fn lower(graph: &Graph, math_mode: MathMode) -> Result<PhysicalPlan> {
    let root = graph.validate()?;
    let node = graph
        .get(root)
        .ok_or_else(|| PaloverdeError::Lowering(format!("missing root node {root}")))?;

    match node {
        GraphNode::Scalar(_) => lower_scalar_root(graph, root, math_mode),
        GraphNode::Raster(_) => RasterLowerer::new(graph).lower_root(root, math_mode),
    }
}

fn lower_scalar_root(graph: &Graph, root: NodeId, math_mode: MathMode) -> Result<PhysicalPlan> {
    let mut builder = KernelBuilder::new(graph);
    let result_op = builder.lower_scalar(root, &[])?;
    Ok(PhysicalPlan {
        buffers: Vec::new(),
        segments: Vec::new(),
        output: OutputTarget::Scalar {
            scalar_inputs: builder.scalar_inputs,
            ops: builder.ops,
            result_op,
        },
        math_mode,
    })
}

struct RasterLowerer<'a> {
    graph: &'a Graph,
    buffers: Vec<BufferRole>,
    input_buf_by_node: HashMap<NodeId, BufferId>,
    segment_inputs: Vec<BufferId>,
    local_input_idx: HashMap<BufferId, usize>,
    raster_ssa: HashMap<NodeId, usize>,
    kernel: KernelBuilder<'a>,
}

impl<'a> RasterLowerer<'a> {
    fn new(graph: &'a Graph) -> Self {
        Self {
            graph,
            buffers: Vec::new(),
            input_buf_by_node: HashMap::new(),
            segment_inputs: Vec::new(),
            local_input_idx: HashMap::new(),
            raster_ssa: HashMap::new(),
            kernel: KernelBuilder::new(graph),
        }
    }

    fn lower_root(mut self, root: NodeId, math_mode: MathMode) -> Result<PhysicalPlan> {
        let root_ssa = self.lower_node(root)?;
        let out_grid = self
            .graph
            .get(root)
            .and_then(GraphNode::grid)
            .ok_or_else(|| PaloverdeError::Lowering("raster root missing GridSpec".to_string()))?;

        let out_buf = BufferId(self.buffers.len());
        self.buffers.push(BufferRole::Output { grid: out_grid });

        let segment = JitSegment {
            inputs: self.segment_inputs,
            outputs: vec![(out_buf, root_ssa)],
            scalar_inputs: self.kernel.scalar_inputs,
            ops: self.kernel.ops,
        };

        Ok(PhysicalPlan {
            buffers: self.buffers,
            segments: vec![Segment::Jit(segment)],
            output: OutputTarget::Raster(out_buf),
            math_mode,
        })
    }

    fn lower_node(&mut self, id: NodeId) -> Result<usize> {
        if let Some(&ssa) = self.raster_ssa.get(&id) {
            return Ok(ssa);
        }

        let node = self
            .graph
            .get(id)
            .ok_or_else(|| PaloverdeError::Lowering(format!("missing raster node {id}")))?;

        let ssa = match node {
            GraphNode::Raster(RasterOp::Input { name, grid, .. }) => {
                if !matches!(grid.layout, Layout::RowMajor) {
                    return Err(PaloverdeError::Lowering(format!(
                        "unsupported layout {:?} for raster `{name}`; only RowMajor is supported",
                        grid.layout
                    )));
                }
                let buf_id = *self.input_buf_by_node.entry(id).or_insert_with(|| {
                    let bid = BufferId(self.buffers.len());
                    self.buffers.push(BufferRole::Input {
                        name: name.clone(),
                        grid: *grid,
                    });
                    bid
                });
                let seg_in = *self.local_input_idx.entry(buf_id).or_insert_with(|| {
                    let idx = self.segment_inputs.len();
                    self.segment_inputs.push(buf_id);
                    idx
                });
                self.kernel.push_op(KernelOp::LoadCell(seg_in))
            }
            GraphNode::Raster(RasterOp::Map {
                inputs, body, grid, ..
            }) => {
                if !matches!(grid.layout, Layout::RowMajor) {
                    return Err(PaloverdeError::Lowering(format!(
                        "unsupported layout {:?}; only RowMajor is supported",
                        grid.layout
                    )));
                }
                let mut param_ssa = Vec::with_capacity(inputs.len());
                for &in_id in inputs {
                    param_ssa.push(self.lower_node(in_id)?);
                }
                self.kernel.lower_scalar(*body, &param_ssa)?
            }
            GraphNode::Scalar(_) => {
                return Err(PaloverdeError::Lowering(format!(
                    "expected raster node at {id}, found scalar"
                )));
            }
        };

        self.raster_ssa.insert(id, ssa);
        Ok(ssa)
    }
}

struct KernelBuilder<'a> {
    graph: &'a Graph,
    ops: Vec<KernelOp>,
    scalar_inputs: Vec<String>,
    scalar_idx_by_name: HashMap<String, usize>,
}

impl<'a> KernelBuilder<'a> {
    fn new(graph: &'a Graph) -> Self {
        Self {
            graph,
            ops: Vec::new(),
            scalar_inputs: Vec::new(),
            scalar_idx_by_name: HashMap::new(),
        }
    }

    fn push_op(&mut self, op: KernelOp) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        idx
    }

    fn lower_scalar(&mut self, id: NodeId, params: &[usize]) -> Result<usize> {
        let mut local_memo = HashMap::new();
        self.lower_scalar_inner(id, params, &mut local_memo)
    }

    fn lower_scalar_inner(
        &mut self,
        id: NodeId,
        params: &[usize],
        local_memo: &mut HashMap<NodeId, usize>,
    ) -> Result<usize> {
        if let Some(&ssa) = local_memo.get(&id) {
            return Ok(ssa);
        }

        let node = self
            .graph
            .get(id)
            .ok_or_else(|| PaloverdeError::Lowering(format!("missing scalar node {id}")))?;
        let GraphNode::Scalar(op) = node else {
            return Err(PaloverdeError::Lowering(format!(
                "expected scalar node at {id}, found raster"
            )));
        };

        let ssa = match op {
            ScalarOp::ConstF32(v) => self.push_op(KernelOp::ConstF32(*v)),
            ScalarOp::ScalarInput { name, .. } => {
                let s_idx = if let Some(&idx) = self.scalar_idx_by_name.get(name) {
                    idx
                } else {
                    let idx = self.scalar_inputs.len();
                    self.scalar_inputs.push(name.clone());
                    self.scalar_idx_by_name.insert(name.clone(), idx);
                    idx
                };
                self.push_op(KernelOp::ScalarInput(s_idx))
            }
            ScalarOp::CellParam(p_idx) => *params.get(*p_idx).ok_or_else(|| {
                PaloverdeError::Lowering(format!(
                    "CellParam({p_idx}) out of bounds during lowering"
                ))
            })?,
            ScalarOp::Add(lhs, rhs) => {
                let l = self.lower_scalar_inner(*lhs, params, local_memo)?;
                let r = self.lower_scalar_inner(*rhs, params, local_memo)?;
                self.push_op(KernelOp::Add(l, r))
            }
            ScalarOp::Mul(lhs, rhs) => {
                let l = self.lower_scalar_inner(*lhs, params, local_memo)?;
                let r = self.lower_scalar_inner(*rhs, params, local_memo)?;
                self.push_op(KernelOp::Mul(l, r))
            }
        };

        local_memo.insert(id, ssa);
        Ok(ssa)
    }
}
