//! Static metadata and finite-range analysis for guarded `MathMode::Fast` rewrites.

use std::collections::HashMap;

use crate::ir::BinOp;
use crate::ir::semantic::{DataType, Graph, GraphNode, NodeId, RasterOp, ScalarOp};

/// Closed interval known to stay finite when evaluated in `f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FiniteRange {
    lo: f64,
    hi: f64,
}

impl FiniteRange {
    fn from_bounds(lo: f64, hi: f64) -> Option<Self> {
        if (lo as f32).is_finite() && (hi as f32).is_finite() {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    fn exact_f32(v: f32) -> Option<Self> {
        let x = f64::from(v);
        Self::from_bounds(x, x)
    }

    fn add(self, rhs: Self) -> Option<Self> {
        Self::from_bounds(self.lo + rhs.lo, self.hi + rhs.hi)
    }

    fn mul(self, rhs: Self) -> Option<Self> {
        let products = [
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ];
        let lo = products.into_iter().fold(f64::INFINITY, f64::min);
        let hi = products.into_iter().fold(f64::NEG_INFINITY, f64::max);
        Self::from_bounds(lo, hi)
    }
}

/// Proven static facts for a single `GraphNode`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NodeMeta {
    dtype: DataType,
    nodata_free: bool,
    range: Option<FiniteRange>,
}

impl NodeMeta {
    fn unknown(dtype: DataType) -> Self {
        Self {
            dtype,
            nodata_free: false,
            range: None,
        }
    }

    fn const_f32(v: f32) -> Self {
        Self {
            dtype: DataType::F32,
            nodata_free: true,
            range: FiniteRange::exact_f32(v),
        }
    }

    fn add(self, rhs: Self) -> Self {
        Self {
            dtype: self.dtype,
            nodata_free: self.nodata_free && rhs.nodata_free,
            range: self.range.zip(rhs.range).and_then(|(l, r)| l.add(r)),
        }
    }

    fn mul(self, rhs: Self) -> Self {
        Self {
            dtype: self.dtype,
            nodata_free: self.nodata_free && rhs.nodata_free,
            range: self.range.zip(rhs.range).and_then(|(l, r)| l.mul(r)),
        }
    }

    pub(crate) fn can_fold_mul_zero(self, out_dt: DataType) -> bool {
        self.dtype.is_float() && out_dt.is_float() && self.nodata_free && self.range.is_some()
    }
}

fn lookup(meta: &[NodeMeta], id: NodeId, fallback_dt: DataType) -> NodeMeta {
    meta.get(id.0)
        .copied()
        .unwrap_or_else(|| NodeMeta::unknown(fallback_dt))
}

/// Bottom-up metadata analysis over `graph`.
///
/// Unknown inputs default conservatively to `nodata_free = false` and
/// `range = None` so rewrite guards only fire on proven facts.
pub(crate) fn compute_meta(graph: &Graph) -> Vec<NodeMeta> {
    let mut meta = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let m = match node {
            GraphNode::Scalar(ScalarOp::ConstF32(v)) => NodeMeta::const_f32(*v),
            GraphNode::Scalar(ScalarOp::Input { dtype, .. }) => NodeMeta::unknown(*dtype),
            GraphNode::Scalar(ScalarOp::CellParam(_)) => NodeMeta::unknown(DataType::F32),
            GraphNode::Scalar(ScalarOp::Binary(BinOp::Add, l, r)) => {
                lookup(&meta, *l, DataType::F32).add(lookup(&meta, *r, DataType::F32))
            }
            GraphNode::Scalar(ScalarOp::Binary(BinOp::Mul, l, r)) => {
                lookup(&meta, *l, DataType::F32).mul(lookup(&meta, *r, DataType::F32))
            }
            GraphNode::Raster(RasterOp::Input { grid, .. }) => NodeMeta::unknown(grid.data_type),
            GraphNode::Raster(RasterOp::Map { inputs, body, grid }) => {
                eval_scalar_meta(graph, *body, inputs, &meta, grid.data_type)
            }
        };
        meta.push(m);
    }
    meta
}

/// Evaluates metadata for a scalar subgraph, binding `CellParam(i)` to `map_inputs[i]`.
pub(crate) fn eval_scalar_meta(
    graph: &Graph,
    id: NodeId,
    map_inputs: &[NodeId],
    graph_meta: &[NodeMeta],
    fallback_dt: DataType,
) -> NodeMeta {
    if map_inputs.is_empty() {
        return lookup(graph_meta, id, fallback_dt);
    }
    let mut memo = HashMap::new();
    eval_map_body_meta(graph, id, map_inputs, graph_meta, fallback_dt, &mut memo)
}

fn eval_map_body_meta(
    graph: &Graph,
    id: NodeId,
    map_inputs: &[NodeId],
    graph_meta: &[NodeMeta],
    fallback_dt: DataType,
    memo: &mut HashMap<NodeId, NodeMeta>,
) -> NodeMeta {
    if let Some(&cached) = memo.get(&id) {
        return cached;
    }

    let result = match graph.get(id) {
        Some(GraphNode::Scalar(ScalarOp::ConstF32(v))) => NodeMeta::const_f32(*v),
        Some(GraphNode::Scalar(ScalarOp::Input { dtype, .. })) => NodeMeta::unknown(*dtype),
        Some(GraphNode::Scalar(ScalarOp::CellParam(idx))) => map_inputs
            .get(*idx)
            .and_then(|in_id| graph_meta.get(in_id.0))
            .copied()
            .unwrap_or_else(|| NodeMeta::unknown(fallback_dt)),
        Some(GraphNode::Scalar(ScalarOp::Binary(BinOp::Add, l, r))) => {
            let lm = eval_map_body_meta(graph, *l, map_inputs, graph_meta, fallback_dt, memo);
            let rm = eval_map_body_meta(graph, *r, map_inputs, graph_meta, fallback_dt, memo);
            lm.add(rm)
        }
        Some(GraphNode::Scalar(ScalarOp::Binary(BinOp::Mul, l, r))) => {
            let lm = eval_map_body_meta(graph, *l, map_inputs, graph_meta, fallback_dt, memo);
            let rm = eval_map_body_meta(graph, *r, map_inputs, graph_meta, fallback_dt, memo);
            lm.mul(rm)
        }
        Some(GraphNode::Raster(_)) | None => NodeMeta::unknown(fallback_dt),
    };

    memo.insert(id, result);
    result
}
