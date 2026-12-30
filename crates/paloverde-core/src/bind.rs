//! Stage 1: `ir::ast::Expr` + `MetadataBinding`s ──▶ `ir::semantic::Graph`.
//! Preserves `Arc` DAG sharing and defers type/grid errors onto `Graph` for `validate()`.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{SourceSpan, ValidationError, ValidationErrorKind};
use crate::ir::ast::{CompiledCall, Expr, ExprKind};
use crate::ir::semantic::{
    Graph, GraphNode, GridSpec, MetadataBinding, NodeId, RasterOp, ScalarOp,
};
use crate::raster::DataSource;

/// Bound runtime input collected while lowering an `Expr` DAG.
#[derive(Debug, Clone)]
pub enum BoundSource {
    Data(DataSource),
    Compiled(Arc<CompiledCall>),
}

/// Binds an `Expr` DAG against named metadata bindings, producing a `Graph`
/// with `root` set and any type/grid/binding issues recorded in `deferred_errors`.
///
/// Call `graph.validate()` before optimization or execution.
pub fn bind(expr: &Expr, bindings: &HashMap<String, MetadataBinding>) -> Graph {
    bind_with_sources(expr, bindings).0
}

pub fn bind_with_sources(
    expr: &Expr,
    bindings: &HashMap<String, MetadataBinding>,
) -> (Graph, Vec<BoundSource>) {
    let mut binder = Binder::from_bindings(bindings);
    let root = binder.bind_expr(expr);
    binder.graph.root = Some(root);
    (binder.graph, binder.bound_sources)
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Mul,
}

struct Binder<'a> {
    bindings: &'a HashMap<String, MetadataBinding>,
    graph: Graph,
    memo: HashMap<usize, NodeId>,
    symbolic_inputs: HashMap<String, NodeId>,
    symbolic_scalars: HashMap<String, NodeId>,
    bound_inputs: HashMap<usize, NodeId>,
    bound_sources: Vec<BoundSource>,
    next_bound_idx: usize,
}

impl<'a> Binder<'a> {
    fn from_bindings(bindings: &'a HashMap<String, MetadataBinding>) -> Self {
        Self {
            bindings,
            graph: Graph::new(),
            memo: HashMap::new(),
            symbolic_inputs: HashMap::new(),
            symbolic_scalars: HashMap::new(),
            bound_inputs: HashMap::new(),
            bound_sources: Vec::new(),
            next_bound_idx: 0,
        }
    }

    fn next_bound_name(&mut self) -> String {
        loop {
            let name = format!("__src_{}", self.next_bound_idx);
            self.next_bound_idx += 1;
            if !self.bindings.contains_key(&name) {
                return name;
            }
        }
    }
}

impl<'a> Binder<'a> {
    fn bind_expr(&mut self, expr: &Expr) -> NodeId {
        let key = expr.source_id();
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }

        let id = match expr.kind() {
            ExprKind::ConstF32(v) => self.graph.push_scalar(ScalarOp::ConstF32(*v)),
            ExprKind::Var(name) => self.bind_var(name, expr.span()),
            ExprKind::Raster(name) => self.bind_symbolic_raster(name, expr.span()),
            ExprKind::BoundRaster(data_source) => self.bind_bound_raster(data_source),
            ExprKind::CompiledCall(call) => self.bind_compiled_call(call),
            ExprKind::Add(lhs, rhs) => self.bind_binop(BinOp::Add, lhs, rhs, expr.span()),
            ExprKind::Mul(lhs, rhs) => self.bind_binop(BinOp::Mul, lhs, rhs, expr.span()),
        };

        self.memo.insert(key, id);
        id
    }

    fn record_placeholder_error(&mut self, err: ValidationError) -> NodeId {
        let id = self.graph.push_scalar(ScalarOp::ConstF32(0.0));
        self.graph.record_error(id, err);
        id
    }

    fn bind_var(&mut self, name: &str, span: Option<&SourceSpan>) -> NodeId {
        if let Some(&id) = self.symbolic_scalars.get(name) {
            return id;
        }
        match self.bindings.get(name) {
            Some(MetadataBinding::Scalar(meta)) => {
                let id = self.graph.push_scalar(ScalarOp::ScalarInput {
                    name: name.to_string(),
                    dtype: meta.data_type,
                });
                self.symbolic_scalars.insert(name.to_string(), id);
                id
            }
            Some(MetadataBinding::Grid(_)) => self.record_placeholder_error(ValidationError {
                kind: ValidationErrorKind::KindMismatch {
                    name: name.to_string(),
                    expected: "scalar",
                    found: "grid",
                },
                span: span.cloned(),
            }),
            None => self.record_placeholder_error(ValidationError {
                kind: ValidationErrorKind::UnboundSymbol(name.to_string()),
                span: span.cloned(),
            }),
        }
    }

    fn bind_bound_raster(&mut self, data_source: &DataSource) -> NodeId {
        let key = data_source.source_id();
        if let Some(&id) = self.bound_inputs.get(&key) {
            return id;
        }

        let name = self.next_bound_name();
        let id = self.graph.push_raster(RasterOp::Input {
            name,
            grid: data_source.grid(),
        });
        self.bound_inputs.insert(key, id);
        self.bound_sources
            .push(BoundSource::Data(data_source.clone()));
        id
    }

    fn bind_compiled_call(&mut self, call: &Arc<CompiledCall>) -> NodeId {
        let key = Arc::as_ptr(call) as usize;
        if let Some(&id) = self.bound_inputs.get(&key) {
            return id;
        }

        let name = self.next_bound_name();
        let id = self.graph.push_raster(RasterOp::Input {
            name,
            grid: call.grid,
        });
        self.bound_inputs.insert(key, id);
        self.bound_sources
            .push(BoundSource::Compiled(Arc::clone(call)));
        id
    }

    fn bind_symbolic_raster(&mut self, name: &str, span: Option<&SourceSpan>) -> NodeId {
        if let Some(&id) = self.symbolic_inputs.get(name) {
            return id;
        }
        match self.bindings.get(name) {
            Some(MetadataBinding::Grid(grid)) => {
                let id = self.graph.push_raster(RasterOp::Input {
                    name: name.to_string(),
                    grid: *grid,
                });
                self.symbolic_inputs.insert(name.to_string(), id);
                id
            }
            Some(MetadataBinding::Scalar(_)) => self.record_placeholder_error(ValidationError {
                kind: ValidationErrorKind::KindMismatch {
                    name: name.to_string(),
                    expected: "grid",
                    found: "scalar",
                },
                span: span.cloned(),
            }),
            None => self.record_placeholder_error(ValidationError {
                kind: ValidationErrorKind::UnboundSymbol(name.to_string()),
                span: span.cloned(),
            }),
        }
    }

    fn bind_binop(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        span: Option<&SourceSpan>,
    ) -> NodeId {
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
                        ValidationError {
                            kind: ValidationErrorKind::GridMismatch {
                                left: l_grid,
                                right: r_grid,
                                left_name: None,
                                right_name: None,
                            },
                            span: span.cloned(),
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
                    report.errors[0].1.kind,
                    ValidationErrorKind::GridMismatch { .. }
                ));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let unbound = bind(&var("missing"), &HashMap::new());
        let err = unbound.validate().unwrap_err();
        match err {
            PaloverdeError::Validation(report) => {
                assert!(matches!(
                    report.errors[0].1.kind,
                    ValidationErrorKind::UnboundSymbol(ref s) if s == "missing"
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
