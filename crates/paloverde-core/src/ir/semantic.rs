//! Semantic GIS IR definition.

use std::collections::HashSet;
use std::fmt;

use crate::error::{
    PaloverdeError, Result, SourceSpan, ValidationError, ValidationErrorKind, ValidationReport,
};
use crate::ir::BinOp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    RowMajor,
    Tiled { shape: (usize, usize) },
}

impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Layout::RowMajor => write!(f, "row_major"),
            Layout::Tiled {
                shape: (rows, cols),
            } => write!(f, "tiled:{rows}x{cols}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    F32,
}

impl DataType {
    pub const fn as_str(self) -> &'static str {
        match self {
            DataType::F32 => "float32",
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, DataType::F32)
    }
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Controls whether algebraic rewrites may assume fast-math identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MathMode {
    /// Preserves exact IEEE-754 evaluation order.
    #[default]
    Strict,

    /// Enables algebraic identities in `optimize` (e.g. `x * 0 -> 0`, `x * 1 -> x`).
    Fast,
}

/// Layout and element type schema for a raster grid (shape-independent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridSchema {
    pub layout: Layout,
    pub data_type: DataType,
}

impl GridSchema {
    pub const fn new(layout: Layout, data_type: DataType) -> Self {
        Self { layout, data_type }
    }
}

/// Metadata for a raster grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridSpec {
    pub schema: GridSchema,
    pub shape: (usize, usize),
}

impl GridSpec {
    pub fn new(layout: Layout, data_type: DataType, shape: (usize, usize)) -> Self {
        Self {
            schema: GridSchema { layout, data_type },
            shape,
        }
    }

    #[inline]
    pub fn layout(&self) -> Layout {
        self.schema.layout
    }

    #[inline]
    pub fn data_type(&self) -> DataType {
        self.schema.data_type
    }

    #[inline]
    pub fn schema(&self) -> GridSchema {
        self.schema
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.shape.0
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.shape.1
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.checked_len()
            .expect("grid shape cell count overflows usize")
    }

    #[inline]
    pub fn checked_len(&self) -> Option<usize> {
        self.shape.0.checked_mul(self.shape.1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.shape.0 == 0 || self.shape.1 == 0
    }

    /// Returns `true` if `self` and `other` share the same layout and dtype
    /// (ignoring `(rows, cols)` shape).
    #[inline]
    pub fn matches_schema(&self, other: &Self) -> bool {
        self.schema == other.schema
    }

    /// Validates that this grid uses `Layout::RowMajor`, returning an
    /// `Execution` error naming `context` otherwise.
    pub fn require_row_major(&self, context: &str) -> Result<()> {
        self.require_row_major_with(context, PaloverdeError::Execution)
    }

    /// Validates that this grid uses `Layout::RowMajor`, constructing the error
    /// via `make_err` (e.g. `PaloverdeError::Lowering` or `PaloverdeError::Execution`).
    pub fn require_row_major_with(
        &self,
        context: &str,
        make_err: impl FnOnce(String) -> PaloverdeError,
    ) -> Result<()> {
        if matches!(self.schema.layout, Layout::RowMajor) {
            Ok(())
        } else {
            Err(make_err(format!(
                "unsupported layout {:?} for {context}; only RowMajor is supported",
                self.schema.layout
            )))
        }
    }
}

impl fmt::Display for GridSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "shape={:?}, dtype={}, layout={}",
            self.shape, self.schema.data_type, self.schema.layout
        )
    }
}

/// Distinguishes between a concrete, bound raster grid and a symbolic tracing
/// grid whose `(rows, cols)` shape is not yet known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GridMeta {
    Concrete(GridSpec),
    Symbolic(GridSchema),
}

impl GridMeta {
    #[inline]
    pub fn shape(&self) -> Option<(usize, usize)> {
        match self {
            GridMeta::Concrete(grid) => Some(grid.shape),
            GridMeta::Symbolic(_) => None,
        }
    }

    #[inline]
    pub fn rows(&self) -> Option<usize> {
        self.shape().map(|(r, _)| r)
    }

    #[inline]
    pub fn cols(&self) -> Option<usize> {
        self.shape().map(|(_, c)| c)
    }

    #[inline]
    pub fn schema(&self) -> GridSchema {
        match self {
            GridMeta::Concrete(grid) => grid.schema,
            GridMeta::Symbolic(schema) => *schema,
        }
    }

    #[inline]
    pub fn dtype(&self) -> DataType {
        self.schema().data_type
    }

    #[inline]
    pub fn layout(&self) -> Layout {
        self.schema().layout
    }

    /// Checks whether `self` and `other` are compatible for an elementwise binary operation.
    ///
    /// When both sides are concrete, compares full `GridSpec` (shape, dtype, and layout).
    /// When either side is symbolic, compares `GridSchema` (dtype and layout).
    pub fn check_compatible(
        self,
        other: GridMeta,
        left_name: Option<&str>,
        right_name: Option<&str>,
        span: Option<SourceSpan>,
    ) -> Option<ValidationError> {
        let kind = match (self, other) {
            (GridMeta::Concrete(l), GridMeta::Concrete(r)) => {
                (l != r).then(|| ValidationErrorKind::GridMismatch {
                    left: l,
                    right: r,
                    left_name: left_name.map(str::to_owned),
                    right_name: right_name.map(str::to_owned),
                })?
            }
            _ => {
                let (ls, rs) = (self.schema(), other.schema());
                if ls.data_type != rs.data_type {
                    ValidationErrorKind::DTypeMismatch {
                        left: ls.data_type,
                        right: rs.data_type,
                        left_name: left_name.map(str::to_owned),
                        right_name: right_name.map(str::to_owned),
                    }
                } else if ls.layout != rs.layout {
                    ValidationErrorKind::LayoutMismatch {
                        left: ls.layout,
                        right: rs.layout,
                        left_name: left_name.map(str::to_owned),
                        right_name: right_name.map(str::to_owned),
                    }
                } else {
                    return None;
                }
            }
        };

        Some(ValidationError { kind, span })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetadataBinding {
    Grid(GridSpec),
    Scalar(DataType),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarOp {
    ConstF32(f32),
    /// Named runtime scalar input (e.g. `var("scale")`).
    Input {
        name: String,
        dtype: DataType,
    },
    /// Positional cell input inside a `RasterOp::Map` body, indexing into `Map::inputs`.
    CellParam(usize),
    Binary(BinOp, NodeId, NodeId),
}

#[derive(Debug, Clone, PartialEq)]
pub enum RasterOp {
    Input {
        name: String,
        grid: GridSpec,
    },
    /// Fused pointwise raster operation over one or more aligned input rasters.
    Map {
        inputs: Vec<NodeId>,
        body: NodeId,
        grid: GridSpec,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum GraphNode {
    Raster(RasterOp),
    Scalar(ScalarOp),
}

impl GraphNode {
    pub fn is_raster(&self) -> bool {
        matches!(self, GraphNode::Raster(_))
    }

    pub fn is_scalar(&self) -> bool {
        matches!(self, GraphNode::Scalar(_))
    }

    pub fn grid(&self) -> Option<GridSpec> {
        match self {
            GraphNode::Raster(RasterOp::Input { grid, .. })
            | GraphNode::Raster(RasterOp::Map { grid, .. }) => Some(*grid),
            GraphNode::Scalar(_) => None,
        }
    }

    pub fn dtype(&self) -> DataType {
        match self {
            GraphNode::Raster(RasterOp::Input { grid, .. })
            | GraphNode::Raster(RasterOp::Map { grid, .. }) => grid.data_type(),
            GraphNode::Scalar(ScalarOp::ConstF32(_)) => DataType::F32,
            GraphNode::Scalar(ScalarOp::Input { dtype, .. }) => *dtype,
            GraphNode::Scalar(ScalarOp::CellParam(_))
            | GraphNode::Scalar(ScalarOp::Binary(_, _, _)) => DataType::F32,
        }
    }
}

/// Arena-backed semantic IR DAG.
///
/// `NodeId`s index `nodes` within this `Graph` only. `bind` records type/grid issues
/// into `deferred_errors` so `validate()` can report all errors reachable from `root`.
///
/// `Graph` is append-only and does not need to worry about deletion and empty-pointer tracking
/// within the arena.
#[derive(Debug, Default, Clone)]
pub struct Graph {
    pub nodes: Vec<GraphNode>,
    pub root: Option<NodeId>,
    pub deferred_errors: Vec<(NodeId, ValidationError)>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_raster(&mut self, op: RasterOp) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(GraphNode::Raster(op));
        id
    }

    pub fn push_scalar(&mut self, op: ScalarOp) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(GraphNode::Scalar(op));
        id
    }

    pub fn record_error(&mut self, node: NodeId, err: ValidationError) {
        self.deferred_errors.push((node, err));
    }

    pub fn get(&self, id: NodeId) -> Option<&GraphNode> {
        self.nodes.get(id.0)
    }

    /// Validates the graph from `self.root`, filtering `deferred_errors` to
    /// only those nodes reachable from the root.
    pub fn validate(&self) -> Result<NodeId> {
        let Some(root) = self.root else {
            return Err(ValidationReport {
                errors: vec![(
                    NodeId(0),
                    ValidationError::new(ValidationErrorKind::EmptyGraph),
                )],
            }
            .into());
        };

        if root.0 >= self.nodes.len() {
            return Err(ValidationReport {
                errors: vec![(
                    root,
                    ValidationError::new(ValidationErrorKind::InvalidNode(root)),
                )],
            }
            .into());
        }

        let reachable = self.reachable_from(root);
        let errors: Vec<(NodeId, ValidationError)> = self
            .deferred_errors
            .iter()
            .filter(|(id, _)| reachable.contains(id))
            .cloned()
            .collect();

        if errors.is_empty() {
            Ok(root)
        } else {
            Err(ValidationReport { errors }.into())
        }
    }

    fn reachable_from(&self, root: NodeId) -> HashSet<NodeId> {
        let mut visited = HashSet::new();
        let mut stack = vec![root];

        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            let Some(node) = self.get(id) else {
                continue;
            };
            match node {
                GraphNode::Raster(RasterOp::Input { .. }) => {}
                GraphNode::Raster(RasterOp::Map { inputs, body, .. }) => {
                    stack.extend(inputs.iter().copied());
                    stack.push(*body);
                }
                GraphNode::Scalar(ScalarOp::ConstF32(_))
                | GraphNode::Scalar(ScalarOp::Input { .. })
                | GraphNode::Scalar(ScalarOp::CellParam(_)) => {}
                GraphNode::Scalar(ScalarOp::Binary(_, lhs, rhs)) => {
                    stack.push(*lhs);
                    stack.push(*rhs);
                }
            }
        }

        visited
    }
}
