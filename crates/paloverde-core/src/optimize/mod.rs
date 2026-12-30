//! Stage 2 (optional): `ir::semantic::Graph` ──▶ `ir::semantic::Graph`.
//! Runs hash-consed DAG optimization passes (GVN, DCE, constant folding, identity-map elimination,
//! and guarded `MathMode::Fast` algebraic identities).

mod analysis;
mod rewrite;

use std::time::{Duration, Instant};

use crate::error::Result;
use crate::ir::semantic::{Graph, MathMode};

/// Resource limits for an `optimize` run.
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

/// Output and telemetry from an `optimize` run.
#[derive(Debug, Clone)]
pub struct OptResult {
    pub graph: Graph,
    pub fixpoint_iters: usize,
    pub stop_reason: Option<String>,
}

/// Pluggable logical DAG optimizer interface (`semantic::Graph` ──▶ `semantic::Graph`).
pub trait Optimizer {
    fn optimize(&self, graph: &Graph, math_mode: MathMode, budget: OptBudget) -> Result<OptResult>;
}

/// Default bounded direct Rust DAG optimizer (GVN, DCE, constant folding, identity-map elimination,
/// and guarded `MathMode::Fast` algebraic identities).
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectPassOptimizer;

impl Optimizer for DirectPassOptimizer {
    fn optimize(&self, graph: &Graph, math_mode: MathMode, budget: OptBudget) -> Result<OptResult> {
        let mut current_root = graph.validate()?;
        let start = Instant::now();
        let max_duration = Duration::from_millis(budget.max_compile_ms);
        let mut current = graph.clone();
        let mut fixpoint_iters = 0;
        let mut last_changed = false;

        for iter in 0..budget.max_fixpoint_iters {
            if start.elapsed() > max_duration {
                return Ok(OptResult {
                    graph: current,
                    fixpoint_iters,
                    stop_reason: Some(format!(
                        "compile budget ({} ms) exceeded before iter {iter}",
                        budget.max_compile_ms
                    )),
                });
            }

            let (next_graph, next_root, changed) =
                rewrite::rewrite_pass(&current, current_root, math_mode);

            fixpoint_iters += 1;
            current = next_graph;
            current_root = next_root;
            last_changed = changed;

            if !changed {
                break;
            }
        }

        let stop_reason = (budget.max_fixpoint_iters > 0 && last_changed).then(|| {
            format!(
                "max fixpoint iterations ({}) reached before convergence",
                budget.max_fixpoint_iters
            )
        });

        Ok(OptResult {
            graph: current,
            fixpoint_iters,
            stop_reason,
        })
    }
}

/// Runs bounded DAG optimization passes over a validated `semantic::Graph`
/// using the default [`DirectPassOptimizer`].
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
    use crate::ir::BinOp;
    use crate::ir::ast::{Expr, lit, raster, var};
    use crate::ir::semantic::{
        DataType, GraphNode, GridSpec, Layout, MetadataBinding, RasterOp, ScalarMetadata, ScalarOp,
    };
    use crate::lower::lower;
    use crate::raster::{RasterBuffer, RuntimeValue};

    fn test_grid() -> GridSpec {
        GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2))
    }

    fn count_maps(g: &Graph) -> usize {
        g.nodes
            .iter()
            .filter(|n| matches!(n, GraphNode::Raster(RasterOp::Map { .. })))
            .count()
    }

    fn count_muls(g: &Graph) -> usize {
        g.nodes
            .iter()
            .filter(|n| matches!(n, GraphNode::Scalar(ScalarOp::Binary(BinOp::Mul, _, _))))
            .count()
    }

    fn assert_raster_eq_bits(a: &RasterBuffer, b: &RasterBuffer) {
        assert_eq!(a.valid, b.valid);
        assert_eq!(a.values.len(), b.values.len());
        for (i, (&x, &y)) in a.values.iter().zip(b.values.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "mismatch at cell {i}: lhs={x}, rhs={y}"
            );
        }
    }

    #[test]
    fn fast_mode_eliminates_identity_map_and_preserves_dag_sharing() {
        let id_expr = raster("dem") * lit(1.0) + lit(0.0);
        let shared = &id_expr + &raster("bias");
        let expr = &shared * &shared;

        let grid = test_grid();
        let bindings = HashMap::from([
            ("dem".to_string(), MetadataBinding::Grid(grid)),
            ("bias".to_string(), MetadataBinding::Grid(grid)),
        ]);
        let graph = bind(&expr, &bindings);

        let strict_res = optimize(&graph, MathMode::Strict, OptBudget::default()).unwrap();
        let fast_res = optimize(&graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert!(strict_res.stop_reason.is_none());
        assert!(fast_res.stop_reason.is_none());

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
    fn strict_mode_collapses_identity_map_and_preserves_dag_sharing() {
        let grid = test_grid();
        let mut graph = Graph::new();
        let dem = graph.push_raster(RasterOp::Input {
            name: "dem".to_string(),
            grid,
        });
        let p0 = graph.push_scalar(ScalarOp::CellParam(0));
        let id_map = graph.push_raster(RasterOp::Map {
            inputs: vec![dem],
            body: p0,
            grid,
        });
        let bias = graph.push_raster(RasterOp::Input {
            name: "bias".to_string(),
            grid,
        });
        let p0_s = graph.push_scalar(ScalarOp::CellParam(0));
        let p1_s = graph.push_scalar(ScalarOp::CellParam(1));
        let add_body = graph.push_scalar(ScalarOp::Binary(BinOp::Add, p0_s, p1_s));
        let shared = graph.push_raster(RasterOp::Map {
            inputs: vec![id_map, bias],
            body: add_body,
            grid,
        });
        let p0_sq = graph.push_scalar(ScalarOp::CellParam(0));
        let sq_body = graph.push_scalar(ScalarOp::Binary(BinOp::Mul, p0_sq, p0_sq));
        let root = graph.push_raster(RasterOp::Map {
            inputs: vec![shared],
            body: sq_body,
            grid,
        });
        graph.root = Some(root);

        let res = optimize(&graph, MathMode::Strict, OptBudget::default()).unwrap();
        assert!(res.stop_reason.is_none());
        assert_eq!(count_maps(&res.graph), 2);
    }

    #[test]
    fn gvn_deduplicates_identical_subgraphs_and_drops_unreachable_nodes() {
        let mut graph = Graph::new();
        let a = graph.push_scalar(ScalarOp::Input {
            name: "a".to_string(),
            dtype: DataType::F32,
        });
        let b = graph.push_scalar(ScalarOp::Input {
            name: "b".to_string(),
            dtype: DataType::F32,
        });
        let sum1 = graph.push_scalar(ScalarOp::Binary(BinOp::Add, a, b));
        let sum2 = graph.push_scalar(ScalarOp::Binary(BinOp::Add, a, b));
        let _dead = graph.push_scalar(ScalarOp::ConstF32(999.0));
        let root = graph.push_scalar(ScalarOp::Binary(BinOp::Mul, sum1, sum2));
        graph.root = Some(root);

        let res = optimize(&graph, MathMode::Strict, OptBudget::default()).unwrap();
        assert!(res.stop_reason.is_none());
        // Only a, b, Add(a, b), Mul(sum, sum) remain.
        assert_eq!(res.graph.nodes.len(), 4);
    }

    #[test]
    fn fast_only_identities_add_zero_and_mul_one() {
        let grid = test_grid();
        let expr = raster("dem") * lit(1.0) + lit(0.0);
        let bindings = HashMap::from([("dem".to_string(), MetadataBinding::Grid(grid))]);
        let graph = bind(&expr, &bindings);

        let strict = optimize(&graph, MathMode::Strict, OptBudget::default()).unwrap();
        let fast = optimize(&graph, MathMode::Fast, OptBudget::default()).unwrap();

        assert_eq!(count_maps(&strict.graph), 2);
        assert_eq!(count_maps(&fast.graph), 0);

        let dem = RasterBuffer::from_vec(grid, vec![1.0, -2.5, 0.0, 4.0]).unwrap();
        let inputs = HashMap::from([("dem".to_string(), RuntimeValue::from(&dem))]);
        let ref_out = eval_reference(&graph, &inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        let opt_out = eval_reference(&fast.graph, &inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        assert_raster_eq_bits(&ref_out, &opt_out);
    }

    #[test]
    fn fast_mode_blocks_mul_zero_on_unknown_nodata_nan_and_inf() {
        // Scalar unknown input: Mul must be retained and match reference on NaN / Inf / -Inf.
        let s_expr = var("a") * lit(0.0);
        let s_bindings = HashMap::from([(
            "a".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        )]);
        let s_graph = bind(&s_expr, &s_bindings);
        let s_fast = optimize(&s_graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert_eq!(count_muls(&s_fast.graph), 1);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let inputs = HashMap::from([("a".to_string(), RuntimeValue::ScalarF32(bad))]);
            let ref_out = eval_reference(&s_graph, &inputs)
                .unwrap()
                .into_scalar_f32()
                .unwrap();
            let opt_out = eval_reference(&s_fast.graph, &inputs)
                .unwrap()
                .into_scalar_f32()
                .unwrap();
            assert!(
                ref_out.is_nan() && opt_out.is_nan(),
                "expected NaN parity for {bad} * 0.0, got ref={ref_out}, opt={opt_out}"
            );
        }

        // Raster input with NoData, NaN, and Inf: Mul must be retained.
        let grid = test_grid();
        let r_expr = raster("dem") * lit(0.0);
        let r_bindings = HashMap::from([("dem".to_string(), MetadataBinding::Grid(grid))]);
        let r_graph = bind(&r_expr, &r_bindings);
        let r_fast = optimize(&r_graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert_eq!(count_muls(&r_fast.graph), 1);

        let dem = RasterBuffer::with_valid(
            grid,
            vec![1.0, f32::NAN, f32::INFINITY, 42.0],
            vec![1, 1, 1, 0],
        )
        .unwrap();
        let r_inputs = HashMap::from([("dem".to_string(), RuntimeValue::from(&dem))]);
        let ref_out = eval_reference(&r_graph, &r_inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        let opt_out = eval_reference(&r_fast.graph, &r_inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        assert_raster_eq_bits(&ref_out, &opt_out);

        // Proven-finite, NoData-free constant expression SHOULD fold x * 0 -> 0.
        let c_expr = (lit(2.0) + lit(3.0)) * lit(0.0);
        let c_graph = bind(&c_expr, &HashMap::new());
        let c_fast = optimize(&c_graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert_eq!(count_muls(&c_fast.graph), 0);
        let root = c_fast.graph.get(c_fast.graph.root.unwrap()).unwrap();
        assert!(matches!(root, GraphNode::Scalar(ScalarOp::ConstF32(0.0))));
    }

    #[test]
    fn fast_mode_blocks_mul_zero_on_f32_overflow() {
        let expr = (lit(f32::MAX) + lit(f32::MAX)) * lit(0.0);
        let graph = bind(&expr, &HashMap::new());
        let fast = optimize(&graph, MathMode::Fast, OptBudget::default()).unwrap();

        // Finite-range overflow guard must block `x * 0 -> 0`; exact constant folding
        // evaluates `(Inf) * 0.0 -> NaN` instead.
        assert!(fast.stop_reason.is_none());
        assert_eq!(count_muls(&fast.graph), 0);
        assert_eq!(fast.graph.nodes.len(), 1);
        let ref_out = eval_reference(&graph, &HashMap::new())
            .unwrap()
            .into_scalar_f32()
            .unwrap();
        let opt_out = eval_reference(&fast.graph, &HashMap::new())
            .unwrap()
            .into_scalar_f32()
            .unwrap();
        assert!(ref_out.is_nan() && opt_out.is_nan());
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
        assert!(res.stop_reason.is_none());
        assert_eq!(res.fixpoint_iters, 0);
        assert_eq!(res.graph.nodes, graph.nodes);
    }

    #[test]
    fn const_f32_gvn_distinguishes_signed_zero() {
        let mut graph = Graph::new();
        let a = graph.push_scalar(ScalarOp::Input {
            name: "a".to_string(),
            dtype: DataType::F32,
        });
        let pos = graph.push_scalar(ScalarOp::ConstF32(0.0));
        let neg = graph.push_scalar(ScalarOp::ConstF32(-0.0));
        let add_pos = graph.push_scalar(ScalarOp::Binary(BinOp::Add, a, pos));
        let add_neg = graph.push_scalar(ScalarOp::Binary(BinOp::Add, a, neg));
        let root = graph.push_scalar(ScalarOp::Binary(BinOp::Mul, add_pos, add_neg));
        graph.root = Some(root);

        let res = optimize(&graph, MathMode::Strict, OptBudget::default()).unwrap();
        assert_eq!(res.graph.nodes.len(), 6);
    }

    #[test]
    fn constant_folding_nested_and_inside_raster_map() {
        // Nested constant expression folds to a single ConstF32 in both Strict and Fast modes.
        let expr = (lit(2.0) + lit(3.0)) * (lit(4.0) + lit(5.0));
        let graph = bind(&expr, &HashMap::new());
        for mode in [MathMode::Strict, MathMode::Fast] {
            let res = optimize(&graph, mode, OptBudget::default()).unwrap();
            assert!(res.stop_reason.is_none());
            assert_eq!(res.graph.nodes.len(), 1);
            assert!(matches!(
                res.graph.get(res.graph.root.unwrap()),
                Some(GraphNode::Scalar(ScalarOp::ConstF32(v))) if *v == 45.0
            ));
        }

        // Constant subexpression inside a raster Map folds in both Strict and Fast modes,
        // and in Fast mode `dem * (0.5 + 0.5)` collapses to `dem`.
        let grid = test_grid();
        let bindings = HashMap::from([("dem".to_string(), MetadataBinding::Grid(grid))]);
        let id_scaled = raster("dem") * (lit(0.5) + lit(0.5));
        let map_graph = bind(&id_scaled, &bindings);

        let strict_res = optimize(&map_graph, MathMode::Strict, OptBudget::default()).unwrap();
        assert!(strict_res.stop_reason.is_none());
        assert_eq!(count_maps(&strict_res.graph), 1);
        assert!(
            !strict_res
                .graph
                .nodes
                .iter()
                .any(|n| matches!(n, GraphNode::Scalar(ScalarOp::Binary(BinOp::Add, _, _)))),
            "expected inner 0.5 + 0.5 to fold in Strict mode"
        );

        let fast_res = optimize(&map_graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert!(fast_res.stop_reason.is_none());
        assert_eq!(count_maps(&fast_res.graph), 0);
    }

    #[test]
    fn constant_folding_strict_preserves_ieee754_edge_cases() {
        let cases: Vec<(Expr, &str)> = vec![
            (lit(-0.0) + lit(0.0), "-0.0 + 0.0 -> +0.0"),
            (lit(-0.0) + lit(-0.0), "-0.0 + -0.0 -> -0.0"),
            (lit(-0.0) * lit(1.0), "-0.0 * 1.0 -> -0.0"),
            (lit(-0.0) * lit(-1.0), "-0.0 * -1.0 -> +0.0"),
            (lit(-2.0) * lit(0.0), "-2.0 * 0.0 -> -0.0"),
            (lit(f32::INFINITY) + lit(1.0), "Inf + 1.0 -> Inf"),
            (
                lit(f32::INFINITY) + lit(f32::NEG_INFINITY),
                "Inf + -Inf -> NaN",
            ),
            (lit(f32::INFINITY) * lit(0.0), "Inf * 0.0 -> NaN"),
            (lit(f32::NEG_INFINITY) * lit(2.0), "-Inf * 2.0 -> -Inf"),
            (lit(f32::NAN) + lit(1.0), "NaN + 1.0 -> NaN"),
            (lit(f32::NAN) * lit(0.0), "NaN * 0.0 -> NaN"),
            (lit(f32::MAX) + lit(f32::MAX), "MAX + MAX -> Inf"),
            (lit(f32::MAX) * lit(2.0), "MAX * 2.0 -> Inf"),
            (lit(-f32::MAX) * lit(2.0), "-MAX * 2.0 -> -Inf"),
        ];

        for (expr, label) in cases {
            let graph = bind(&expr, &HashMap::new());
            let ref_val = eval_reference(&graph, &HashMap::new())
                .unwrap()
                .into_scalar_f32()
                .unwrap();

            let res = optimize(&graph, MathMode::Strict, OptBudget::default()).unwrap();
            assert!(res.stop_reason.is_none(), "{label}: did not converge");
            assert_eq!(res.graph.nodes.len(), 1, "{label}: expected 1 folded node");

            let opt_val = eval_reference(&res.graph, &HashMap::new())
                .unwrap()
                .into_scalar_f32()
                .unwrap();
            if ref_val.is_nan() {
                assert!(opt_val.is_nan(), "{label}: expected NaN, got {opt_val}");
            } else {
                assert_eq!(
                    opt_val.to_bits(),
                    ref_val.to_bits(),
                    "{label}: bit mismatch (opt={opt_val}, ref={ref_val})"
                );
            }
        }
    }

    #[test]
    fn constant_folding_fast_edge_cases() {
        // Fast algebraic `x + 0 -> x` preserves -0.0 for (-0.0) + 0.0.
        let neg_zero_graph = bind(&(lit(-0.0) + lit(0.0)), &HashMap::new());
        let neg_zero_res = optimize(&neg_zero_graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert!(neg_zero_res.stop_reason.is_none());
        assert_eq!(neg_zero_res.graph.nodes.len(), 1);
        let v = eval_reference(&neg_zero_res.graph, &HashMap::new())
            .unwrap()
            .into_scalar_f32()
            .unwrap();
        assert_eq!(v.to_bits(), (-0.0_f32).to_bits());

        // Non-finite and overflow cases still fold accurately without turning Inf/NaN * 0 into 0.
        for (expr, expect_nan, expected_bits) in [
            (lit(f32::INFINITY) * lit(0.0), true, 0),
            (lit(f32::NAN) * lit(0.0), true, 0),
            (lit(f32::INFINITY) + lit(f32::NEG_INFINITY), true, 0),
            (
                lit(f32::MAX) + lit(f32::MAX),
                false,
                f32::INFINITY.to_bits(),
            ),
            (lit(f32::MAX) * lit(2.0), false, f32::INFINITY.to_bits()),
            (
                lit(-f32::MAX) * lit(2.0),
                false,
                f32::NEG_INFINITY.to_bits(),
            ),
        ] {
            let graph = bind(&expr, &HashMap::new());
            let res = optimize(&graph, MathMode::Fast, OptBudget::default()).unwrap();
            assert!(res.stop_reason.is_none());
            assert_eq!(res.graph.nodes.len(), 1);
            let out = eval_reference(&res.graph, &HashMap::new())
                .unwrap()
                .into_scalar_f32()
                .unwrap();
            if expect_nan {
                assert!(out.is_nan(), "expected NaN, got {out}");
            } else {
                assert_eq!(out.to_bits(), expected_bits);
            }
        }
    }

    #[test]
    fn deep_shared_scalar_dag_rewrites_in_linear_time() {
        let mut graph = Graph::new();
        let mut cur = graph.push_scalar(ScalarOp::Input {
            name: "a".to_string(),
            dtype: DataType::F32,
        });
        for _ in 0..40 {
            cur = graph.push_scalar(ScalarOp::Binary(BinOp::Add, cur, cur));
        }
        graph.root = Some(cur);

        let res = optimize(&graph, MathMode::Fast, OptBudget::default()).unwrap();
        assert!(res.stop_reason.is_none());
        assert_eq!(res.graph.nodes.len(), 41);
    }
}
