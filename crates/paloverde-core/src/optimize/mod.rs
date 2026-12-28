//! Stage 2 (optional): `ir::semantic::Graph` ──▶ `ir::semantic::Graph`.
//! Runs direct DAG optimization passes (GVN, guarded `MathMode::Fast` rewrites,
//! and DCE) behind the pluggable `Optimizer` trait.

mod direct;

use crate::error::Result;
use crate::ir::semantic::{Graph, MathMode};

pub use direct::DirectPassOptimizer;

/// Resource limits for an `Optimizer` run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptBudget {
    pub max_fixpoint_iters: usize,
    pub max_compile_ms: u64,
}

impl Default for OptBudget {
    fn default() -> Self {
        Self {
            max_fixpoint_iters: 6,
            max_compile_ms: 100,
        }
    }
}

/// Output and backend-agnostic telemetry from an `Optimizer` run.
#[derive(Debug, Clone)]
pub struct OptResult {
    pub graph: Graph,
    pub passes_run: usize,
    pub fixpoint_iters: usize,
    pub fell_back: bool,
    pub fallback_reason: Option<String>,
}

/// Pluggable optimizer seam over a validated `semantic::Graph`.
pub trait Optimizer: Send + Sync {
    fn optimize(&self, graph: &Graph, math_mode: MathMode, budget: OptBudget) -> Result<OptResult>;
}

/// Runs the default optimizer (`DirectPassOptimizer`) over a validated `semantic::Graph`.
pub fn optimize(graph: &Graph, math_mode: MathMode, budget: OptBudget) -> Result<OptResult> {
    DirectPassOptimizer.optimize(graph, math_mode, budget)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::bind::bind;
    use crate::compile::compile_plan;
    use crate::execute::{eval_reference, execute_compiled};
    use crate::ir::ast::{lit, raster, var};
    use crate::ir::semantic::{
        DataType, GraphNode, GridSpec, Layout, MetadataBinding, RasterOp, ScalarMetadata,
    };
    use crate::lower::lower;
    use crate::raster::{RasterBuffer, RuntimeValue};

    #[test]
    fn fast_mode_eliminates_identity_map_and_preserves_dag_sharing() {
        let id_expr = raster("dem") * lit(1.0) + lit(0.0);
        let shared = &id_expr + &raster("bias");
        let expr = &shared * &shared;

        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
        let bindings = HashMap::from([
            ("dem".to_string(), MetadataBinding::Grid(grid)),
            ("bias".to_string(), MetadataBinding::Grid(grid)),
        ]);
        let graph = bind(&expr, &bindings);

        let strict_res = optimize(&graph, MathMode::Strict, OptBudget::default()).unwrap();
        let fast_res = optimize(&graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert!(!strict_res.fell_back);
        assert!(!fast_res.fell_back);

        let count_maps = |g: &Graph| {
            g.nodes
                .iter()
                .filter(|n| matches!(n, GraphNode::Raster(RasterOp::Map { .. })))
                .count()
        };
        let strict_maps = count_maps(&strict_res.graph);
        let fast_maps = count_maps(&fast_res.graph);
        assert!(
            fast_maps < strict_maps,
            "expected Fast mode to eliminate identity Maps (strict={strict_maps}, fast={fast_maps})"
        );
        assert_eq!(fast_maps, 2);

        let plan = lower(&fast_res.graph, MathMode::Fast).unwrap();
        let compiled = compile_plan(&plan).unwrap();

        let dem = RasterBuffer::from_vec(grid, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let bias = RasterBuffer::from_vec(grid, vec![0.5, -1.0, 2.0, 0.0]).unwrap();
        let inputs = HashMap::from([
            ("dem".to_string(), RuntimeValue::from(&dem)),
            ("bias".to_string(), RuntimeValue::from(&bias)),
        ]);
        let ref_out = eval_reference(&graph, &inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        let jit_out = execute_compiled(&compiled, &inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        assert_eq!(jit_out.values, ref_out.values);
    }

    #[test]
    fn budget_zero_iters_skips_optimization() {
        let expr = var("a") * lit(1.0) + lit(0.0);
        let bindings = HashMap::from([(
            "a".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        )]);
        let graph = bind(&expr, &bindings);
        let res = optimize(
            &graph,
            MathMode::Fast,
            OptBudget {
                max_fixpoint_iters: 0,
                max_compile_ms: 100,
            },
        )
        .unwrap();
        assert!(!res.fell_back);
        assert!(res.fallback_reason.is_none());
        assert_eq!(res.passes_run, 0);
        assert_eq!(res.graph.nodes, graph.nodes);
    }
}
