//! Semantic GIS IR definition.

use std::collections::HashSet;
use std::fmt;

use crate::error::{Result, ValidationError, ValidationErrorKind, ValidationReport};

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

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataType::F32 => write!(f, "float32"),
        }
    }
}

impl DataType {
    pub fn is_float(self) -> bool {
        matches!(self, DataType::F32)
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

/// Metadata for a raster grid
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridSpec {
    pub layout: Layout,
    pub data_type: DataType,
    pub shape: (usize, usize),
}

impl GridSpec {
    pub fn new(layout: Layout, data_type: DataType, shape: (usize, usize)) -> Self {
        Self {
            layout,
            data_type,
            shape,
        }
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
        self.layout == other.layout && self.data_type == other.data_type
    }
}

impl fmt::Display for GridSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "shape={:?}, dtype={}, layout={}",
            self.shape, self.data_type, self.layout
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScalarMetadata {
    pub data_type: DataType,
}

impl ScalarMetadata {
    pub fn new(data_type: DataType) -> Self {
        Self { data_type }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetadataBinding {
    Grid(GridSpec),
    Scalar(ScalarMetadata),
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
    ScalarInput {
        name: String,
        dtype: DataType,
    },
    /// Positional cell input inside a `RasterOp::Map` body, indexing into `Map::inputs`.
    CellParam(usize),
    Add(NodeId, NodeId),
    Mul(NodeId, NodeId),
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
            | GraphNode::Raster(RasterOp::Map { grid, .. }) => grid.data_type,
            GraphNode::Scalar(ScalarOp::ConstF32(_)) => DataType::F32,
            GraphNode::Scalar(ScalarOp::ScalarInput { dtype, .. }) => *dtype,
            GraphNode::Scalar(ScalarOp::CellParam(_))
            | GraphNode::Scalar(ScalarOp::Add(_, _))
            | GraphNode::Scalar(ScalarOp::Mul(_, _)) => DataType::F32,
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
                | GraphNode::Scalar(ScalarOp::ScalarInput { .. })
                | GraphNode::Scalar(ScalarOp::CellParam(_)) => {}
                GraphNode::Scalar(ScalarOp::Add(lhs, rhs))
                | GraphNode::Scalar(ScalarOp::Mul(lhs, rhs)) => {
                    stack.push(*lhs);
                    stack.push(*rhs);
                }
            }
        }

        visited
    }
}
