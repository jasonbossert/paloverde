//! Hash-consed DAG rewriting (GVN, DCE, constant folding, identity-map elimination, and guarded `Fast` folds).

use std::collections::HashMap;

use crate::ir::BinOp;
use crate::ir::semantic::{
    DataType, Graph, GraphNode, GridSpec, MathMode, NodeId, RasterOp, ScalarOp,
};

use super::analysis::{NodeMeta, compute_meta, eval_scalar_meta};

/// Canonical hash-cons key for Global Value Numbering (GVN).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum NodeKey {
    ConstF32(u32),
    ScalarInput(String, DataType),
    CellParam(usize),
    Binary(BinOp, NodeId, NodeId),
    RasterInput(String, GridSpec),
    RasterMap {
        inputs: Vec<NodeId>,
        body: NodeId,
        grid: GridSpec,
    },
}

impl From<&GraphNode> for NodeKey {
    fn from(node: &GraphNode) -> Self {
        match node {
            GraphNode::Scalar(ScalarOp::ConstF32(v)) => Self::ConstF32(v.to_bits()),
            GraphNode::Scalar(ScalarOp::Input { name, dtype }) => {
                Self::ScalarInput(name.clone(), *dtype)
            }
            GraphNode::Scalar(ScalarOp::CellParam(idx)) => Self::CellParam(*idx),
            GraphNode::Scalar(ScalarOp::Binary(op, l, r)) => Self::Binary(*op, *l, *r),
            GraphNode::Raster(RasterOp::Input { name, grid }) => {
                Self::RasterInput(name.clone(), *grid)
            }
            GraphNode::Raster(RasterOp::Map { inputs, body, grid }) => Self::RasterMap {
                inputs: inputs.clone(),
                body: *body,
                grid: *grid,
            },
        }
    }
}

/// Append-only `Graph` builder that deduplicates structurally identical nodes.
struct GvnGraph {
    graph: Graph,
    intern: HashMap<NodeKey, NodeId>,
}

impl GvnGraph {
    fn new() -> Self {
        Self {
            graph: Graph::new(),
            intern: HashMap::new(),
        }
    }

    fn intern(&mut self, node: GraphNode) -> NodeId {
        let key = NodeKey::from(&node);
        if let Some(&id) = self.intern.get(&key) {
            return id;
        }
        let id = match node {
            GraphNode::Scalar(op) => self.graph.push_scalar(op),
            GraphNode::Raster(op) => self.graph.push_raster(op),
        };
        self.intern.insert(key, id);
        id
    }

    fn get(&self, id: NodeId) -> Option<&GraphNode> {
        self.graph.get(id)
    }

    fn into_graph(mut self, root: NodeId) -> Graph {
        self.graph.root = Some(root);
        self.graph
    }
}

struct Rewriter<'a> {
    src: &'a Graph,
    meta: Option<&'a [NodeMeta]>,
    math_mode: MathMode,
    builder: GvnGraph,
    memo: HashMap<NodeId, NodeId>,
    applied_rewrite: bool,
}

impl<'a> Rewriter<'a> {
    fn new(src: &'a Graph, meta: Option<&'a [NodeMeta]>, math_mode: MathMode) -> Self {
        Self {
            src,
            meta,
            math_mode,
            builder: GvnGraph::new(),
            memo: HashMap::new(),
            applied_rewrite: false,
        }
    }

    fn const_val(&self, id: NodeId) -> Option<f32> {
        match self.builder.get(id) {
            Some(GraphNode::Scalar(ScalarOp::ConstF32(v))) => Some(*v),
            _ => None,
        }
    }

    fn is_const(&self, id: NodeId, target: f32) -> bool {
        self.const_val(id) == Some(target)
    }

    /// Exact IEEE-754 constant folding for `Binary(op, ConstF32(a), ConstF32(b))`.
    ///
    /// Valid in both `Strict` and `Fast` modes: preserves bit-exact parity with
    /// `eval_reference` (including `-0.0`, `NaN`, `Inf`, and overflow).
    fn try_fold_const(&mut self, op: BinOp, new_l: NodeId, new_r: NodeId) -> Option<NodeId> {
        let (a, b) = (self.const_val(new_l)?, self.const_val(new_r)?);
        let folded = op.eval_f32(a, b);
        Some(
            self.builder
                .intern(GraphNode::Scalar(ScalarOp::ConstF32(folded))),
        )
    }

    fn try_fold_add(&self, new_l: NodeId, new_r: NodeId) -> Option<NodeId> {
        if self.math_mode != MathMode::Fast {
            return None;
        }
        if self.is_const(new_r, 0.0) {
            Some(new_l)
        } else if self.is_const(new_l, 0.0) {
            Some(new_r)
        } else {
            None
        }
    }

    fn try_fold_mul(
        &mut self,
        src_l: NodeId,
        src_r: NodeId,
        new_l: NodeId,
        new_r: NodeId,
        out_dt: DataType,
        map_inputs: &[NodeId],
    ) -> Option<NodeId> {
        if self.math_mode != MathMode::Fast {
            return None;
        }
        if self.is_const(new_r, 1.0) {
            return Some(new_l);
        }
        if self.is_const(new_l, 1.0) {
            return Some(new_r);
        }

        let graph_meta = self.meta?;
        let other_src = if self.is_const(new_r, 0.0) {
            src_l
        } else if self.is_const(new_l, 0.0) {
            src_r
        } else {
            return None;
        };

        let other_meta = eval_scalar_meta(self.src, other_src, map_inputs, graph_meta, out_dt);
        if other_meta.can_fold_mul_zero(out_dt) {
            Some(
                self.builder
                    .intern(GraphNode::Scalar(ScalarOp::ConstF32(0.0))),
            )
        } else {
            None
        }
    }

    /// Identity Map elimination is sound in both `Strict` and `Fast` modes:
    /// it preserves values, NaNs, and the NoData mask verbatim.
    fn try_elim_identity_map(
        &self,
        new_inputs: &[NodeId],
        new_body: NodeId,
        grid: GridSpec,
    ) -> Option<NodeId> {
        let [only_in] = new_inputs else {
            return None;
        };
        let is_identity_body = matches!(
            self.builder.get(new_body),
            Some(GraphNode::Scalar(ScalarOp::CellParam(0)))
        );
        let same_grid = self.builder.get(*only_in).and_then(GraphNode::grid) == Some(grid);
        if is_identity_body && same_grid {
            Some(*only_in)
        } else {
            None
        }
    }

    fn rewrite_scalar(
        &mut self,
        src_id: NodeId,
        map_inputs: &[NodeId],
        scalar_memo: &mut HashMap<NodeId, NodeId>,
    ) -> NodeId {
        if let Some(&mapped) = scalar_memo.get(&src_id) {
            return mapped;
        }

        let node = self.src.get(src_id).expect("validated graph node");
        let out_dt = node.dtype();

        let out_id = match node {
            GraphNode::Scalar(
                ScalarOp::ConstF32(_) | ScalarOp::Input { .. } | ScalarOp::CellParam(_),
            ) => self.builder.intern(node.clone()),
            GraphNode::Scalar(ScalarOp::Binary(op, src_l, src_r)) => {
                let new_l = self.rewrite_scalar(*src_l, map_inputs, scalar_memo);
                let new_r = self.rewrite_scalar(*src_r, map_inputs, scalar_memo);

                let folded = match op {
                    BinOp::Add => self.try_fold_add(new_l, new_r),
                    BinOp::Mul => {
                        self.try_fold_mul(*src_l, *src_r, new_l, new_r, out_dt, map_inputs)
                    }
                }
                .or_else(|| self.try_fold_const(*op, new_l, new_r));
                if let Some(folded) = folded {
                    self.applied_rewrite = true;
                    folded
                } else {
                    self.builder
                        .intern(GraphNode::Scalar(ScalarOp::Binary(*op, new_l, new_r)))
                }
            }
            GraphNode::Raster(_) => unreachable!("scalar body cannot reference raster node"),
        };

        scalar_memo.insert(src_id, out_id);
        out_id
    }

    fn rewrite_node(&mut self, src_id: NodeId) -> NodeId {
        if let Some(&mapped) = self.memo.get(&src_id) {
            return mapped;
        }

        let node = self.src.get(src_id).expect("validated graph node");
        let out_id = match node {
            GraphNode::Raster(RasterOp::Input { .. }) => self.builder.intern(node.clone()),
            GraphNode::Raster(RasterOp::Map { inputs, body, grid }) => {
                let new_inputs: Vec<NodeId> = inputs
                    .iter()
                    .map(|&in_id| self.rewrite_node(in_id))
                    .collect();
                let mut body_memo = HashMap::new();
                let new_body = self.rewrite_scalar(*body, inputs, &mut body_memo);

                if let Some(passthrough) = self.try_elim_identity_map(&new_inputs, new_body, *grid)
                {
                    self.applied_rewrite = true;
                    passthrough
                } else {
                    self.builder.intern(GraphNode::Raster(RasterOp::Map {
                        inputs: new_inputs,
                        body: new_body,
                        grid: *grid,
                    }))
                }
            }
            GraphNode::Scalar(_) => {
                let mut scalar_memo = HashMap::new();
                self.rewrite_scalar(src_id, &[], &mut scalar_memo)
            }
        };

        self.memo.insert(src_id, out_id);
        out_id
    }
}

/// Runs one reachable-only rewrite + GVN pass from `root`.
///
/// Unreachable nodes are omitted automatically (DCE).
pub(crate) fn rewrite_pass(
    graph: &Graph,
    root: NodeId,
    math_mode: MathMode,
) -> (Graph, NodeId, bool) {
    let meta = (math_mode == MathMode::Fast).then(|| compute_meta(graph));
    let mut rewriter = Rewriter::new(graph, meta.as_deref(), math_mode);
    let new_root = rewriter.rewrite_node(root);
    let changed = rewriter.applied_rewrite;
    (rewriter.builder.into_graph(new_root), new_root, changed)
}
