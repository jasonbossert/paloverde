//! Stage 1: `ir::ast::Expr` + `MetadataBinding`s ──▶ `ir::semantic::Graph`.
//! Preserves `Rc` DAG sharing and defers type/grid errors onto `Graph` for `validate()`.

use std::collections::HashMap;

use crate::error::ValidationError;
use crate::ir::ast::{Expr, ExprKind};
use crate::ir::semantic::{
    Graph, GraphNode, GridSpec, MetadataBinding, NodeId, RasterOp, ScalarOp,
};

/// Binds an `Expr` DAG against named metadata bindings, producing a `Graph`
/// with `root` set and any type/grid/binding issues recorded in `deferred_errors`.
///
/// Call `graph.validate()` before optimization or execution.
pub fn bind(expr: &Expr, bindings: &HashMap<String, MetadataBinding>) -> Graph {
    let mut binder = Binder {
        bindings,
        graph: Graph::new(),
        memo: HashMap::new(),
        raster_inputs: HashMap::new(),
    };
    let root = binder.bind_expr(expr);
    binder.graph.root = Some(root);
    binder.graph
}

struct Binder<'a> {
    bindings: &'a HashMap<String, MetadataBinding>,
    graph: Graph,
    memo: HashMap<usize, NodeId>,
    raster_inputs: HashMap<String, NodeId>,
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Mul,
}

impl<'a> Binder<'a> {
    fn bind_expr(&mut self, expr: &Expr) -> NodeId {
        let key = expr.ptr_id();
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }

        let id = match expr.kind() {
            ExprKind::ConstF32(v) => self.graph.push_scalar(ScalarOp::ConstF32(*v)),
            ExprKind::Var(name) => self.bind_var(name),
            ExprKind::Raster(name) => self.bind_raster(name),
            ExprKind::Add(lhs, rhs) => self.bind_binop(BinOp::Add, lhs, rhs),
            ExprKind::Mul(lhs, rhs) => self.bind_binop(BinOp::Mul, lhs, rhs),
        };

        self.memo.insert(key, id);
        id
    }

    fn record_placeholder_error(&mut self, err: ValidationError) -> NodeId {
        let id = self.graph.push_scalar(ScalarOp::ConstF32(0.0));
        self.graph.record_error(id, err);
        id
    }

    fn bind_var(&mut self, name: &str) -> NodeId {
        match self.bindings.get(name) {
            Some(MetadataBinding::Scalar(meta)) => self.graph.push_scalar(ScalarOp::ScalarInput {
                name: name.to_string(),
                dtype: meta.data_type,
            }),
            Some(MetadataBinding::Grid(_)) => {
                self.record_placeholder_error(ValidationError::KindMismatch {
                    name: name.to_string(),
                    expected: "scalar",
                    found: "grid",
                })
            }
            None => self.record_placeholder_error(ValidationError::UnboundSymbol(name.to_string())),
        }
    }

    fn bind_raster(&mut self, name: &str) -> NodeId {
        if let Some(&id) = self.raster_inputs.get(name) {
            return id;
        }
        match self.bindings.get(name) {
            Some(MetadataBinding::Grid(grid)) => {
                let id = self.graph.push_raster(RasterOp::Input {
                    name: name.to_string(),
                    grid: *grid,
                });
                self.raster_inputs.insert(name.to_string(), id);
                id
            }
            Some(MetadataBinding::Scalar(_)) => {
                self.record_placeholder_error(ValidationError::KindMismatch {
                    name: name.to_string(),
                    expected: "grid",
                    found: "scalar",
                })
            }
            None => self.record_placeholder_error(ValidationError::UnboundSymbol(name.to_string())),
        }
    }

    fn bind_binop(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr) -> NodeId {
        let lhs_id = self.bind_expr(lhs);
        let rhs_id = self.bind_expr(rhs);

        let lhs_grid = self.graph.get(lhs_id).and_then(GraphNode::grid);
        let rhs_grid = self.graph.get(rhs_id).and_then(GraphNode::grid);

        match (lhs_grid, rhs_grid) {
            (None, None) => self.push_scalar_binop(op, lhs_id, rhs_id),
            (Some(l_grid), Some(r_grid)) => {
                let p0 = self.graph.push_scalar(ScalarOp::CellParam(0));
                let p1 = self.graph.push_scalar(ScalarOp::CellParam(1));
                let body = self.push_scalar_binop(op, p0, p1);
                let out_id = self.graph.push_raster(RasterOp::Map {
                    inputs: vec![lhs_id, rhs_id],
                    body,
                    grid: l_grid,
                });
                if l_grid != r_grid {
                    self.graph.record_error(
                        out_id,
                        ValidationError::GridMismatch {
                            left: l_grid,
                            right: r_grid,
                        },
                    );
                }
                out_id
            }
            (Some(grid), None) => {
                let p0 = self.graph.push_scalar(ScalarOp::CellParam(0));
                let body = self.push_scalar_binop(op, p0, rhs_id);
                self.push_unary_map(lhs_id, body, grid)
            }
            (None, Some(grid)) => {
                let p0 = self.graph.push_scalar(ScalarOp::CellParam(0));
                let body = self.push_scalar_binop(op, lhs_id, p0);
                self.push_unary_map(rhs_id, body, grid)
            }
        }
    }

    fn push_unary_map(&mut self, input: NodeId, body: NodeId, grid: GridSpec) -> NodeId {
        self.graph.push_raster(RasterOp::Map {
            inputs: vec![input],
            body,
            grid,
        })
    }

    fn push_scalar_binop(&mut self, op: BinOp, lhs: NodeId, rhs: NodeId) -> NodeId {
        match op {
            BinOp::Add => self.graph.push_scalar(ScalarOp::Add(lhs, rhs)),
            BinOp::Mul => self.graph.push_scalar(ScalarOp::Mul(lhs, rhs)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::PaloverdeError;
    use crate::ir::ast::{raster, var};
    use crate::ir::semantic::{DataType, Layout};

    #[test]
    fn validation_reports_unbound_and_grid_mismatch() {
        let expr = raster("a") + raster("b");
        let g1 = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
        let g2 = GridSpec::new(Layout::RowMajor, DataType::F32, (3, 2));
        let bindings = HashMap::from([
            ("a".to_string(), MetadataBinding::Grid(g1)),
            ("b".to_string(), MetadataBinding::Grid(g2)),
        ]);
        let graph = bind(&expr, &bindings);
        let err = graph.validate().unwrap_err();
        match err {
            PaloverdeError::Validation(report) => {
                assert_eq!(report.errors.len(), 1);
                assert!(matches!(
                    report.errors[0].1,
                    ValidationError::GridMismatch { .. }
                ));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let unbound = bind(&var("missing"), &HashMap::new());
        let err = unbound.validate().unwrap_err();
        match err {
            PaloverdeError::Validation(report) => {
                assert!(matches!(
                    report.errors[0].1,
                    ValidationError::UnboundSymbol(ref s) if s == "missing"
                ));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn deduplicates_repeated_raster_inputs_by_name() {
        let expr = raster("dem") + raster("dem");
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
        let bindings = HashMap::from([("dem".to_string(), MetadataBinding::Grid(grid))]);
        let graph = bind(&expr, &bindings);

        let input_count = graph
            .nodes
            .iter()
            .filter(|n| matches!(n, GraphNode::Raster(RasterOp::Input { .. })))
            .count();
        assert_eq!(input_count, 1);
    }
}
