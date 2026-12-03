//! Lower `semantic::Graph` into an `egglog` program with `(let ...)` DAG sharing.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{Graph, GraphNode, GridSpec, NodeId, RasterOp, ScalarOp};

pub(super) struct EgglogEmitter<'a> {
    graph: &'a Graph,
    pub(super) grids: Vec<GridSpec>,
    grid_to_id: HashMap<GridSpec, i64>,
    emitted: HashSet<NodeId>,
    pub(super) program: String,
}

impl<'a> EgglogEmitter<'a> {
    pub(super) fn new(graph: &'a Graph, preamble: &str) -> Self {
        Self {
            graph,
            grids: Vec::new(),
            grid_to_id: HashMap::new(),
            emitted: HashSet::new(),
            program: String::from(preamble),
        }
    }

    fn intern_grid(&mut self, grid: GridSpec) -> i64 {
        if let Some(&id) = self.grid_to_id.get(&grid) {
            return id;
        }
        let id = self.grids.len() as i64;
        self.grids.push(grid);
        self.grid_to_id.insert(grid, id);
        id
    }

    pub(super) fn emit(&mut self, id: NodeId) -> Result<()> {
        if !self.emitted.insert(id) {
            return Ok(());
        }
        let node = self
            .graph
            .get(id)
            .ok_or_else(|| PaloverdeError::Optimize(format!("missing node {id} during emit")))?;

        let expr_str = match node {
            GraphNode::Scalar(ScalarOp::ConstF32(v)) => {
                format!("(SConstBits {})", v.to_bits() as i64)
            }
            GraphNode::Scalar(ScalarOp::RuntimeScalar { name, .. }) => {
                format!("(SInput {:?})", name)
            }
            GraphNode::Scalar(ScalarOp::MapCellInput(idx)) => format!("(SParam {idx})"),
            GraphNode::Scalar(ScalarOp::Add(l, r)) => {
                self.emit(*l)?;
                self.emit(*r)?;
                format!("(SAdd __n{} __n{})", l.0, r.0)
            }
            GraphNode::Scalar(ScalarOp::Mul(l, r)) => {
                self.emit(*l)?;
                self.emit(*r)?;
                format!("(SMul __n{} __n{})", l.0, r.0)
            }
            GraphNode::Raster(RasterOp::Input { name, grid, .. }) => {
                let gid = self.intern_grid(*grid);
                format!("(RInput {:?} {gid})", name)
            }
            GraphNode::Raster(RasterOp::Map {
                inputs, body, grid, ..
            }) => {
                for &in_id in inputs {
                    self.emit(in_id)?;
                }
                self.emit(*body)?;
                let gid = self.intern_grid(*grid);
                match inputs.as_slice() {
                    [a] => format!("(RMap1 __n{} __n{} {gid})", a.0, body.0),
                    [a, b] => format!("(RMap2 __n{} __n{} __n{} {gid})", a.0, b.0, body.0),
                    _ => {
                        return Err(PaloverdeError::Optimize(format!(
                            "egglog lowering supports 1 or 2 Map inputs, got {}",
                            inputs.len()
                        )));
                    }
                }
            }
        };

        let _ = writeln!(self.program, "(let __n{} {expr_str})", id.0);
        Ok(())
    }
}
