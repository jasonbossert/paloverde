//! Direct Rust DAG optimization passes

use std::collections::HashMap;
use std::time::Instant;

use crate::error::Result;
use crate::ir::semantic::{
    DataType, Graph, GraphNode, GridSpec, MathMode, NodeId, RasterOp, ScalarOp,
};

/// Resource limits for `DirectPassOptimizer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DirectBudget {
    pub max_fixpoint_iters: usize,
    pub max_compile_ms: u64,
}

impl Default for DirectBudget {
    fn default() -> Self {
        Self {
            max_fixpoint_iters: 6,
            max_compile_ms: 100,
        }
    }
}

/// Output and telemetry from `DirectPassOptimizer`.
#[derive(Debug, Clone)]
pub(crate) struct DirectOptResult {
    pub graph: Graph,
    pub passes_run: usize,
    pub fixpoint_iters: usize,
    pub fell_back: bool,
    pub fallback_reason: Option<String>,
}

/// Direct hash-consed DAG optimizer with guarded `MathMode::Fast` rewrites.
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectPassOptimizer;

impl DirectPassOptimizer {
    pub(crate) fn run(
        &self,
        graph: &Graph,
        math_mode: MathMode,
        budget: DirectBudget,
    ) -> Result<DirectOptResult> {
        let root = graph.validate()?;

        if budget.max_fixpoint_iters == 0 {
            return Ok(DirectOptResult {
                graph: graph.clone(),
                passes_run: 0,
                fixpoint_iters: 0,
                fell_back: false,
                fallback_reason: None,
            });
        }

        let start = Instant::now();
        let mut current = graph.clone();
        let mut current_root = root;
        let mut passes_run = 0;
        let mut fixpoint_iters = 0;

        for iter in 0..budget.max_fixpoint_iters {
            if start.elapsed().as_millis() as u64 > budget.max_compile_ms {
                return Ok(DirectOptResult {
                    graph: graph.clone(),
                    passes_run,
                    fixpoint_iters,
                    fell_back: true,
                    fallback_reason: Some(format!(
                        "compile budget ({} ms) exceeded before iter {iter}",
                        budget.max_compile_ms
                    )),
                });
            }

            let meta = compute_meta(&current);
            let (next_graph, next_root, changed) =
                rewrite_pass(&current, current_root, &meta, math_mode);

            passes_run += 1;
            fixpoint_iters += 1;

            if !changed {
                current = next_graph;
                break;
            }

            current = next_graph;
            current_root = next_root;
        }

        // Always end with a single reachable-only copy? `rewrite_pass` already
        // traverses from `current_root`, so unreachable nodes are dropped (DCE).
        Ok(DirectOptResult {
            graph: current,
            passes_run,
            fixpoint_iters,
            fell_back: false,
            fallback_reason: None,
        })
    }
}

/// Conservative value interval over `f64` for proving finiteness.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Interval {
    lo: f64,
    hi: f64,
    finite: bool,
}

impl Interval {
    const UNKNOWN: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        finite: false,
    };

    fn exact_f32(v: f32) -> Self {
        if v.is_finite() {
            let x = f64::from(v);
            Self {
                lo: x,
                hi: x,
                finite: true,
            }
        } else {
            Self::UNKNOWN
        }
    }

    fn add(self, rhs: Self) -> Self {
        if !self.finite || !rhs.finite {
            return Self::UNKNOWN;
        }
        let lo = self.lo + rhs.lo;
        let hi = self.hi + rhs.hi;
        if lo.is_finite() && hi.is_finite() {
            Self {
                lo,
                hi,
                finite: true,
            }
        } else {
            Self::UNKNOWN
        }
    }

    fn mul(self, rhs: Self) -> Self {
        if !self.finite || !rhs.finite {
            return Self::UNKNOWN;
        }
        let candidates = [
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ];
        if candidates.iter().any(|v| !v.is_finite()) {
            return Self::UNKNOWN;
        }
        let lo = candidates.into_iter().fold(f64::INFINITY, f64::min);
        let hi = candidates.into_iter().fold(f64::NEG_INFINITY, f64::max);
        Self {
            lo,
            hi,
            finite: true,
        }
    }
}

/// Proven static facts for a single `GraphNode`.
#[derive(Debug, Clone, Copy)]
struct NodeMeta {
    dtype: DataType,
    nodata_free: bool,
    interval: Interval,
}

impl NodeMeta {
    fn unknown(dtype: DataType) -> Self {
        Self {
            dtype,
            nodata_free: false,
            interval: Interval::UNKNOWN,
        }
    }
}

fn is_float(dt: DataType) -> bool {
    matches!(dt, DataType::F32)
}

/// Bottom-up metadata analysis over `graph`.
///
/// Unknown inputs default conservatively to `nodata_free = false` and
/// `interval = Interval::UNKNOWN` so rewrite guards only fire on proven facts.
fn compute_meta(graph: &Graph) -> Vec<NodeMeta> {
    let mut meta = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let m = match node {
            GraphNode::Scalar(ScalarOp::ConstF32(v)) => NodeMeta {
                dtype: DataType::F32,
                nodata_free: true,
                interval: Interval::exact_f32(*v),
            },
            GraphNode::Scalar(ScalarOp::ScalarInput { dtype, .. }) => NodeMeta::unknown(*dtype),
            GraphNode::Scalar(ScalarOp::CellParam(_)) => NodeMeta::unknown(DataType::F32),
            GraphNode::Scalar(ScalarOp::Add(l, r)) => {
                let lm = meta
                    .get(l.0)
                    .copied()
                    .unwrap_or(NodeMeta::unknown(DataType::F32));
                let rm = meta
                    .get(r.0)
                    .copied()
                    .unwrap_or(NodeMeta::unknown(DataType::F32));
                NodeMeta {
                    dtype: lm.dtype,
                    nodata_free: lm.nodata_free && rm.nodata_free,
                    interval: lm.interval.add(rm.interval),
                }
            }
            GraphNode::Scalar(ScalarOp::Mul(l, r)) => {
                let lm = meta
                    .get(l.0)
                    .copied()
                    .unwrap_or(NodeMeta::unknown(DataType::F32));
                let rm = meta
                    .get(r.0)
                    .copied()
                    .unwrap_or(NodeMeta::unknown(DataType::F32));
                NodeMeta {
                    dtype: lm.dtype,
                    nodata_free: lm.nodata_free && rm.nodata_free,
                    interval: lm.interval.mul(rm.interval),
                }
            }
            GraphNode::Raster(RasterOp::Input { grid, .. }) => NodeMeta::unknown(grid.data_type),
            GraphNode::Raster(RasterOp::Map { inputs, body, grid }) => {
                eval_map_body_meta(graph, *body, inputs, &meta, grid.data_type)
            }
        };
        meta.push(m);
    }
    meta
}

/// Evaluates metadata for a `Map` body with `CellParam(i)` bound to `inputs[i]`.
fn eval_map_body_meta(
    graph: &Graph,
    id: NodeId,
    inputs: &[NodeId],
    graph_meta: &[NodeMeta],
    fallback_dt: DataType,
) -> NodeMeta {
    let Some(node) = graph.get(id) else {
        return NodeMeta::unknown(fallback_dt);
    };
    match node {
        GraphNode::Scalar(ScalarOp::ConstF32(v)) => NodeMeta {
            dtype: DataType::F32,
            nodata_free: true,
            interval: Interval::exact_f32(*v),
        },
        GraphNode::Scalar(ScalarOp::ScalarInput { dtype, .. }) => NodeMeta::unknown(*dtype),
        GraphNode::Scalar(ScalarOp::CellParam(idx)) => inputs
            .get(*idx)
            .and_then(|in_id| graph_meta.get(in_id.0))
            .copied()
            .unwrap_or_else(|| NodeMeta::unknown(fallback_dt)),
        GraphNode::Scalar(ScalarOp::Add(l, r)) => {
            let lm = eval_map_body_meta(graph, *l, inputs, graph_meta, fallback_dt);
            let rm = eval_map_body_meta(graph, *r, inputs, graph_meta, fallback_dt);
            NodeMeta {
                dtype: lm.dtype,
                nodata_free: lm.nodata_free && rm.nodata_free,
                interval: lm.interval.add(rm.interval),
            }
        }
        GraphNode::Scalar(ScalarOp::Mul(l, r)) => {
            let lm = eval_map_body_meta(graph, *l, inputs, graph_meta, fallback_dt);
            let rm = eval_map_body_meta(graph, *r, inputs, graph_meta, fallback_dt);
            NodeMeta {
                dtype: lm.dtype,
                nodata_free: lm.nodata_free && rm.nodata_free,
                interval: lm.interval.mul(rm.interval),
            }
        }
        GraphNode::Raster(_) => NodeMeta::unknown(fallback_dt),
    }
}

/// Canonical hash-cons key for Global Value Numbering (GVN).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum NodeKey {
    ConstF32(u32),
    ScalarInput(String, DataType),
    CellParam(usize),
    Add(NodeId, NodeId),
    Mul(NodeId, NodeId),
    RasterInput(String, GridSpec),
    RasterMap {
        inputs: Vec<NodeId>,
        body: NodeId,
        grid: GridSpec,
    },
}

/// Append-only `Graph` builder that deduplicates structurally identical nodes.
struct GvnBuilder {
    graph: Graph,
    intern: HashMap<NodeKey, NodeId>,
}

impl GvnBuilder {
    fn new() -> Self {
        Self {
            graph: Graph::new(),
            intern: HashMap::new(),
        }
    }

    fn push_scalar(&mut self, key: NodeKey, op: ScalarOp) -> NodeId {
        if let Some(&id) = self.intern.get(&key) {
            return id;
        }
        let id = self.graph.push_scalar(op);
        self.intern.insert(key, id);
        id
    }

    fn push_raster(&mut self, key: NodeKey, op: RasterOp) -> NodeId {
        if let Some(&id) = self.intern.get(&key) {
            return id;
        }
        let id = self.graph.push_raster(op);
        self.intern.insert(key, id);
        id
    }

    fn const_f32(&mut self, v: f32) -> NodeId {
        self.push_scalar(NodeKey::ConstF32(v.to_bits()), ScalarOp::ConstF32(v))
    }

    fn scalar_input(&mut self, name: String, dtype: DataType) -> NodeId {
        self.push_scalar(
            NodeKey::ScalarInput(name.clone(), dtype),
            ScalarOp::ScalarInput { name, dtype },
        )
    }

    fn cell_param(&mut self, idx: usize) -> NodeId {
        self.push_scalar(NodeKey::CellParam(idx), ScalarOp::CellParam(idx))
    }

    fn add(&mut self, l: NodeId, r: NodeId) -> NodeId {
        self.push_scalar(NodeKey::Add(l, r), ScalarOp::Add(l, r))
    }

    fn mul(&mut self, l: NodeId, r: NodeId) -> NodeId {
        self.push_scalar(NodeKey::Mul(l, r), ScalarOp::Mul(l, r))
    }

    fn raster_input(&mut self, name: String, grid: GridSpec) -> NodeId {
        self.push_raster(
            NodeKey::RasterInput(name.clone(), grid),
            RasterOp::Input { name, grid },
        )
    }

    fn raster_map(&mut self, inputs: Vec<NodeId>, body: NodeId, grid: GridSpec) -> NodeId {
        let key = NodeKey::RasterMap {
            inputs: inputs.clone(),
            body,
            grid,
        };
        self.push_raster(key, RasterOp::Map { inputs, body, grid })
    }
}

struct PassRewriter<'a> {
    src: &'a Graph,
    meta: &'a [NodeMeta],
    math_mode: MathMode,
    builder: GvnBuilder,
    memo: HashMap<NodeId, NodeId>,
    changed: bool,
}

impl<'a> PassRewriter<'a> {
    fn new(src: &'a Graph, meta: &'a [NodeMeta], math_mode: MathMode) -> Self {
        Self {
            src,
            meta,
            math_mode,
            builder: GvnBuilder::new(),
            memo: HashMap::new(),
            changed: false,
        }
    }

    fn const_val(&self, id: NodeId) -> Option<f32> {
        match self.builder.graph.get(id) {
            Some(GraphNode::Scalar(ScalarOp::ConstF32(v))) => Some(*v),
            _ => None,
        }
    }

    fn can_fold_mul_zero(&self, x_meta: NodeMeta, out_dt: DataType) -> bool {
        is_float(x_meta.dtype) && is_float(out_dt) && x_meta.nodata_free && x_meta.interval.finite
    }

    fn rewrite_scalar(&mut self, id: NodeId, map_inputs: &[NodeId]) -> NodeId {
        let node = self.src.get(id).expect("validated graph node");
        let out_dt = node.dtype();

        match node {
            GraphNode::Scalar(ScalarOp::ConstF32(v)) => self.builder.const_f32(*v),
            GraphNode::Scalar(ScalarOp::ScalarInput { name, dtype }) => {
                self.builder.scalar_input(name.clone(), *dtype)
            }
            GraphNode::Scalar(ScalarOp::CellParam(idx)) => self.builder.cell_param(*idx),
            GraphNode::Scalar(ScalarOp::Add(l, r)) => {
                let nl = self.rewrite_scalar(*l, map_inputs);
                let nr = self.rewrite_scalar(*r, map_inputs);

                if self.math_mode == MathMode::Fast {
                    if self.const_val(nr) == Some(0.0) {
                        self.changed = true;
                        return nl;
                    }
                    if self.const_val(nl) == Some(0.0) {
                        self.changed = true;
                        return nr;
                    }
                }

                self.builder.add(nl, nr)
            }
            GraphNode::Scalar(ScalarOp::Mul(l, r)) => {
                let nl = self.rewrite_scalar(*l, map_inputs);
                let nr = self.rewrite_scalar(*r, map_inputs);

                if self.math_mode == MathMode::Fast {
                    if self.const_val(nr).is_some_and(|v| v == 1.0) {
                        self.changed = true;
                        return nl;
                    }
                    if self.const_val(nl).is_some_and(|v| v == 1.0) {
                        self.changed = true;
                        return nr;
                    }
                    if self.const_val(nr).is_some_and(|v| v == 0.0) {
                        let lm = eval_map_body_meta(self.src, *l, map_inputs, self.meta, out_dt);
                        if self.can_fold_mul_zero(lm, out_dt) {
                            self.changed = true;
                            return self.builder.const_f32(0.0);
                        }
                    }
                    if self.const_val(nl).is_some_and(|v| v == 0.0) {
                        let rm = eval_map_body_meta(self.src, *r, map_inputs, self.meta, out_dt);
                        if self.can_fold_mul_zero(rm, out_dt) {
                            self.changed = true;
                            return self.builder.const_f32(0.0);
                        }
                    }
                }

                self.builder.mul(nl, nr)
            }
            GraphNode::Raster(_) => unreachable!("scalar body cannot reference raster node"),
        }
    }

    fn rewrite_node(&mut self, id: NodeId) -> NodeId {
        if let Some(&mapped) = self.memo.get(&id) {
            return mapped;
        }

        let node = self.src.get(id).expect("validated graph node");
        let out_id = match node {
            GraphNode::Raster(RasterOp::Input { name, grid }) => {
                self.builder.raster_input(name.clone(), *grid)
            }
            GraphNode::Raster(RasterOp::Map { inputs, body, grid }) => {
                let new_inputs: Vec<NodeId> = inputs
                    .iter()
                    .map(|&in_id| self.rewrite_node(in_id))
                    .collect();
                let new_body = self.rewrite_scalar(*body, inputs);

                // Identity Map elimination is sound in both Strict and Fast modes:
                // it preserves values, NaNs, and the NoData mask verbatim.
                if let ([only_in], Some(GraphNode::Scalar(ScalarOp::CellParam(0)))) =
                    (new_inputs.as_slice(), self.builder.graph.get(new_body))
                    && self.builder.graph.get(*only_in).and_then(GraphNode::grid) == Some(*grid)
                {
                    self.changed = true;
                    *only_in
                } else {
                    self.builder.raster_map(new_inputs, new_body, *grid)
                }
            }
            GraphNode::Scalar(_) => self.rewrite_scalar(id, &[]),
        };

        self.memo.insert(id, out_id);
        out_id
    }
}

/// Runs one reachable-only rewrite + GVN pass from `root`.
///
/// Unreachable nodes are omitted automatically (DCE).
fn rewrite_pass(
    graph: &Graph,
    root: NodeId,
    meta: &[NodeMeta],
    math_mode: MathMode,
) -> (Graph, NodeId, bool) {
    let mut rewriter = PassRewriter::new(graph, meta, math_mode);
    let new_root = rewriter.rewrite_node(root);
    rewriter.builder.graph.root = Some(new_root);

    let structural_change =
        rewriter.changed || rewriter.builder.graph.nodes.len() != graph.nodes.len();
    (rewriter.builder.graph, new_root, structural_change)
}
