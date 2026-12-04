//! Stage 2 (optional): `ir::semantic::Graph` ──▶ `ir::semantic::Graph`.
//! Runs bounded `egglog` rewrites (algebraic identities in `MathMode::Fast`) and falls back on budget.

mod egglog_emit;
mod egglog_extract;

use std::time::Instant;

use egglog::EGraph;
use egglog::prelude::exprs;

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{Graph, MathMode};

use egglog_emit::EgglogEmitter;
use egglog_extract::reconstruct_dag;

/// Hard resource limits for `egglog` saturation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptBudget {
    pub max_alg_iters: usize,
    pub max_egraph_tuples: usize,
    pub max_compile_ms: u64,
}

impl Default for OptBudget {
    fn default() -> Self {
        Self {
            max_alg_iters: 2,
            max_egraph_tuples: 50_000,
            max_compile_ms: 100,
        }
    }
}

/// Output and telemetry from `optimize`.
#[derive(Debug, Clone)]
pub struct OptResult {
    pub graph: Graph,
    pub egraph_tuples: usize,
    pub serialized_nodes: usize,
    pub serialized_eclasses: usize,
    pub fell_back: bool,
    pub fallback_reason: Option<String>,
}

const EGGLOG_SCHEMA: &str = r#"
(datatype ScalarExpr
    (SConstBits i64)
    (SInput String)
    (SParam i64)
    (SAdd ScalarExpr ScalarExpr)
    (SMul ScalarExpr ScalarExpr))

(datatype RasterExpr
    (RInput String i64)
    (RMap1 RasterExpr ScalarExpr i64)
    (RMap2 RasterExpr RasterExpr ScalarExpr i64))

(ruleset algebraic)
"#;

// `0` = +0.0_f32.to_bits(), `1065353216` = 1.0_f32.to_bits()
const EGGLOG_FAST_RULES: &str = r#"
(rewrite (SAdd x (SConstBits 0)) x :ruleset algebraic)
(rewrite (SAdd (SConstBits 0) x) x :ruleset algebraic)
(rewrite (SMul x (SConstBits 1065353216)) x :ruleset algebraic)
(rewrite (SMul (SConstBits 1065353216) x) x :ruleset algebraic)
(rewrite (SMul x (SConstBits 0)) (SConstBits 0) :ruleset algebraic)
(rewrite (SMul (SConstBits 0) x) (SConstBits 0) :ruleset algebraic)
(rewrite (RMap1 r (SParam 0) g) r :ruleset algebraic)
"#;

/// Runs bounded `egglog` optimization over a validated `semantic::Graph`.
///
/// Emits `(let __nK ...)` bindings to preserve DAG sharing, gates algebraic
/// identities on `MathMode::Fast`, and falls back to `graph.clone()` if
/// `budget` is exceeded.
pub fn optimize(graph: &Graph, math_mode: MathMode, budget: OptBudget) -> Result<OptResult> {
    let root = graph.validate()?;

    if budget.max_alg_iters == 0 {
        return Ok(OptResult {
            graph: graph.clone(),
            egraph_tuples: 0,
            serialized_nodes: 0,
            serialized_eclasses: 0,
            fell_back: false,
            fallback_reason: None,
        });
    }

    let start = Instant::now();
    let mut emitter = EgglogEmitter::new(graph, EGGLOG_SCHEMA);
    emitter.emit(root)?;

    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, &emitter.program)
        .map_err(|e| PaloverdeError::Optimize(format!("egglog build error: {e}")))?;

    // Strict mode skips algebraic rewrites but still round-trips through egglog.
    if math_mode == MathMode::Fast {
        eg.parse_and_run_program(None, EGGLOG_FAST_RULES)
            .map_err(|e| PaloverdeError::Optimize(format!("egglog rules error: {e}")))?;

        for iter in 0..budget.max_alg_iters {
            if start.elapsed().as_millis() as u64 > budget.max_compile_ms
                || eg.num_tuples() > budget.max_egraph_tuples
            {
                return Ok(OptResult {
                    graph: graph.clone(),
                    egraph_tuples: eg.num_tuples(),
                    serialized_nodes: 0,
                    serialized_eclasses: 0,
                    fell_back: true,
                    fallback_reason: Some(format!("budget exceeded at iter {iter}")),
                });
            }
            eg.parse_and_run_program(None, "(run algebraic 1)")
                .map_err(|e| PaloverdeError::Optimize(format!("egglog run error: {e}")))?;
        }
    }

    let root_sym = format!("__n{}", root.0);
    let (root_sort, root_val) = eg
        .eval_expr(&exprs::var(root_sym.as_str()))
        .map_err(|e| PaloverdeError::Optimize(format!("egglog eval root error: {e}")))?;

    let ser = eg.serialize(egglog::SerializeConfig {
        root_eclasses: vec![(root_sort, root_val)],
        ..Default::default()
    });

    let opt_graph = reconstruct_dag(&ser, &emitter.grids)?;

    Ok(OptResult {
        graph: opt_graph,
        egraph_tuples: eg.num_tuples(),
        serialized_nodes: ser.egraph.nodes.len(),
        serialized_eclasses: ser.egraph.class_data.len(),
        fell_back: false,
        fallback_reason: None,
    })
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
    fn budget_fallback_returns_unoptimized_graph() {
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
                max_alg_iters: 2,
                max_egraph_tuples: 1,
                max_compile_ms: 100,
            },
        )
        .unwrap();
        assert!(res.fell_back);
        assert!(res.fallback_reason.is_some());
        assert_eq!(res.graph.nodes, graph.nodes);
    }
}
