//! Differential property-based parity tests (`eval_reference` vs `optimize` vs `CraneliftBackend`).

#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::HashMap;

use proptest::prelude::*;

use crate::bind::bind;
use crate::compile::{CraneliftBackend, JitBackend};
use crate::ir::ast::{Expr, ExprKind, lit, raster, var};
use crate::ir::semantic::{
    DataType, GridSpec, Layout, MathMode, MetadataBinding, RasterOp, ScalarMetadata, ScalarOp,
};
use crate::lower::lower;
use crate::optimize::{OptBudget, optimize};
use crate::raster::{RasterBuffer, RuntimeValue};

use super::{EvalResult, eval_reference, execute_compiled};

/// Compile-time guard: adding a new `ExprKind`, `ScalarOp`, or `RasterOp` variant
/// fails compilation here until the `proptest` DAG generator is updated to cover it.
#[allow(dead_code)]
fn assert_all_ops_covered(kind: &ExprKind, scalar: &ScalarOp, raster_op: &RasterOp) {
    match kind {
        ExprKind::ConstF32(_)
        | ExprKind::Var(_)
        | ExprKind::Raster(_)
        | ExprKind::Add(_, _)
        | ExprKind::Mul(_, _) => {}
    }
    match scalar {
        ScalarOp::ConstF32(_)
        | ScalarOp::RuntimeScalar { .. }
        | ScalarOp::MapCellInput(_)
        | ScalarOp::Add(_, _)
        | ScalarOp::Mul(_, _) => {}
    }
    match raster_op {
        RasterOp::Input { .. } | RasterOp::Map { .. } => {}
    }
}

#[derive(Debug, Clone)]
enum StepChoice {
    Lit(f32),
    Var(usize),
    Raster(usize),
    Add(usize, usize),
    Mul(usize, usize),
}

fn build_dag(steps: &[StepChoice]) -> Expr {
    let mut nodes: Vec<Expr> = Vec::with_capacity(steps.len());
    for step in steps {
        let expr = match *step {
            StepChoice::Lit(v) => lit(v),
            StepChoice::Var(idx) => var(if idx % 2 == 0 { "s0" } else { "s1" }),
            StepChoice::Raster(idx) => raster(if idx % 2 == 0 { "r0" } else { "r1" }),
            StepChoice::Add(a, b) => {
                let n = nodes.len();
                &nodes[a % n] + &nodes[b % n]
            }
            StepChoice::Mul(a, b) => {
                let n = nodes.len();
                &nodes[a % n] * &nodes[b % n]
            }
        };
        nodes.push(expr);
    }
    nodes.pop().expect("non-empty steps")
}

fn arb_f32_strict() -> BoxedStrategy<f32> {
    prop_oneof![
        4 => -50.0_f32..50.0_f32,
        1 => Just(0.0_f32),
        1 => Just(-0.0_f32),
        1 => Just(1.0_f32),
        1 => Just(-1.0_f32),
        1 => Just(f32::NAN),
        1 => Just(f32::INFINITY),
        1 => Just(f32::NEG_INFINITY),
    ]
    .boxed()
}

fn arb_f32_finite() -> BoxedStrategy<f32> {
    prop_oneof![
        5 => -50.0_f32..50.0_f32,
        1 => Just(0.0_f32),
        1 => Just(1.0_f32),
        1 => Just(-1.0_f32),
    ]
    .boxed()
}

fn arb_dag(finite_only: bool, allow_rasters: bool) -> BoxedStrategy<Expr> {
    let val_1 = if finite_only {
        arb_f32_finite()
    } else {
        arb_f32_strict()
    };
    let val_2 = if finite_only {
        arb_f32_finite()
    } else {
        arb_f32_strict()
    };

    let leaf = if allow_rasters {
        prop_oneof![
            val_1.prop_map(StepChoice::Lit),
            (0usize..2).prop_map(StepChoice::Var),
            (0usize..2).prop_map(StepChoice::Raster),
        ]
        .boxed()
    } else {
        prop_oneof![
            val_1.prop_map(StepChoice::Lit),
            (0usize..2).prop_map(StepChoice::Var),
        ]
        .boxed()
    };

    let any_step = if allow_rasters {
        prop_oneof![
            1 => val_2.prop_map(StepChoice::Lit),
            1 => (0usize..2).prop_map(StepChoice::Var),
            1 => (0usize..2).prop_map(StepChoice::Raster),
            2 => (any::<usize>(), any::<usize>()).prop_map(|(a, b)| StepChoice::Add(a, b)),
            2 => (any::<usize>(), any::<usize>()).prop_map(|(a, b)| StepChoice::Mul(a, b)),
        ]
        .boxed()
    } else {
        prop_oneof![
            1 => val_2.prop_map(StepChoice::Lit),
            1 => (0usize..2).prop_map(StepChoice::Var),
            2 => (any::<usize>(), any::<usize>()).prop_map(|(a, b)| StepChoice::Add(a, b)),
            2 => (any::<usize>(), any::<usize>()).prop_map(|(a, b)| StepChoice::Mul(a, b)),
        ]
        .boxed()
    };

    (leaf, prop::collection::vec(any_step, 0..12))
        .prop_map(|(first, rest)| {
            let mut steps = Vec::with_capacity(1 + rest.len());
            steps.push(first);
            steps.extend(rest);
            build_dag(&steps)
        })
        .boxed()
}

fn assert_eval_equal(a: &EvalResult, b: &EvalResult, strict_bits: bool, ctx: &str) {
    match (a, b) {
        (EvalResult::ScalarF32(x), EvalResult::ScalarF32(y)) => {
            if strict_bits {
                if x.is_nan() && y.is_nan() {
                    return;
                }
                assert_eq!(x.to_bits(), y.to_bits(), "{ctx}: scalar {x} != {y}");
            } else {
                let diff = (x - y).abs();
                let tol = 1e-4_f32 * x.abs().max(y.abs()).max(1.0);
                assert!(
                    diff <= tol || (x.is_nan() && y.is_nan()),
                    "{ctx}: scalar {x} != {y} (diff={diff}, tol={tol})"
                );
            }
        }
        (EvalResult::Raster(ra), EvalResult::Raster(rb)) => {
            assert_eq!(ra.grid, rb.grid, "{ctx}: grid mismatch");
            assert_eq!(ra.valid, rb.valid, "{ctx}: valid mask mismatch");
            assert_eq!(ra.values.len(), rb.values.len(), "{ctx}: len mismatch");
            for (idx, (&x, &y)) in ra.values.iter().zip(rb.values.iter()).enumerate() {
                if !ra.is_valid(idx) {
                    continue;
                }
                if strict_bits {
                    if x.is_nan() && y.is_nan() {
                        continue;
                    }
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{ctx}: cell {idx} mismatch ({x} vs {y})"
                    );
                } else {
                    let diff = (x - y).abs();
                    let tol = 1e-4_f32 * x.abs().max(y.abs()).max(1.0);
                    assert!(
                        diff <= tol || (x.is_nan() && y.is_nan()),
                        "{ctx}: cell {idx} mismatch ({x} vs {y}, diff={diff}, tol={tol})"
                    );
                }
            }
        }
        _ => panic!("{ctx}: variant mismatch ({a:?} vs {b:?})"),
    }
}

fn run_pipeline_parity(
    expr: &Expr,
    grid: GridSpec,
    r0: &RasterBuffer,
    r1: &RasterBuffer,
    s0: f32,
    s1: f32,
    math_mode: MathMode,
) {
    let bindings = HashMap::from([
        ("r0".to_string(), MetadataBinding::Grid(grid)),
        ("r1".to_string(), MetadataBinding::Grid(grid)),
        (
            "s0".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
        (
            "s1".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
    ]);
    let inputs = HashMap::from([
        ("r0".to_string(), RuntimeValue::Raster(r0)),
        ("r1".to_string(), RuntimeValue::Raster(r1)),
        ("s0".to_string(), RuntimeValue::ScalarF32(s0)),
        ("s1".to_string(), RuntimeValue::ScalarF32(s1)),
    ]);

    let graph = bind(expr, &bindings);
    let ref_out = eval_reference(&graph, &inputs).expect("eval_reference(graph)");

    let opt_res = optimize(&graph, math_mode, OptBudget::default()).expect("optimize");
    let opt_ref_out = eval_reference(&opt_res.graph, &inputs).expect("eval_reference(opt)");

    let plan = lower(&opt_res.graph, math_mode).expect("lower");
    let compiled = CraneliftBackend.compile_plan(&plan).expect("compile");
    let jit_out = execute_compiled(&compiled, &inputs).expect("execute_compiled");

    match math_mode {
        MathMode::Strict => {
            assert_eval_equal(&ref_out, &opt_ref_out, true, "Strict ref vs opt_ref");
            assert_eval_equal(&opt_ref_out, &jit_out, true, "Strict opt_ref vs jit");
        }
        MathMode::Fast => {
            assert_eval_equal(&opt_ref_out, &jit_out, true, "Fast opt_ref vs jit");
            assert_eval_equal(&ref_out, &jit_out, false, "Fast ref vs jit");
        }
    }
}

fn make_raster(
    grid: GridSpec,
    vals: Vec<f32>,
    mask: Option<Vec<u8>>,
) -> RasterBuffer {
    match mask {
        Some(m) => RasterBuffer::with_valid(grid, vals, m).expect("valid raster"),
        None => RasterBuffer::from_vec(grid, vals).expect("raster"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn prop_strict_scalar_dag_parity(
        expr in arb_dag(false, false),
        s0 in arb_f32_strict(),
        s1 in arb_f32_strict(),
    ) {
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (1, 1));
        let empty = RasterBuffer::zeros(grid, false);
        run_pipeline_parity(&expr, grid, &empty, &empty, s0, s1, MathMode::Strict);
    }

    #[test]
    fn prop_strict_raster_dag_parity(
        expr in arb_dag(false, true),
        rows in 0usize..=5,
        cols in 0usize..=5,
        s0 in arb_f32_strict(),
        s1 in arb_f32_strict(),
        has_m0 in any::<bool>(),
        has_m1 in any::<bool>(),
        seed_vals in prop::collection::vec(arb_f32_strict(), 25),
        seed_vals2 in prop::collection::vec(arb_f32_strict(), 25),
        seed_m0 in prop::collection::vec(0u8..=1, 25),
        seed_m1 in prop::collection::vec(0u8..=1, 25),
    ) {
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (rows, cols));
        let len = grid.len();
        let r0 = make_raster(
            grid,
            seed_vals[..len].to_vec(),
            has_m0.then(|| seed_m0[..len].to_vec()),
        );
        let r1 = make_raster(
            grid,
            seed_vals2[..len].to_vec(),
            has_m1.then(|| seed_m1[..len].to_vec()),
        );
        run_pipeline_parity(&expr, grid, &r0, &r1, s0, s1, MathMode::Strict);
    }

    #[test]
    fn prop_fast_raster_dag_parity(
        expr in arb_dag(true, true),
        rows in 0usize..=5,
        cols in 0usize..=5,
        s0 in arb_f32_finite(),
        s1 in arb_f32_finite(),
        has_m0 in any::<bool>(),
        seed_vals in prop::collection::vec(arb_f32_finite(), 25),
        seed_vals2 in prop::collection::vec(arb_f32_finite(), 25),
        seed_m0 in prop::collection::vec(0u8..=1, 25),
    ) {
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (rows, cols));
        let len = grid.len();
        let r0 = make_raster(
            grid,
            seed_vals[..len].to_vec(),
            has_m0.then(|| seed_m0[..len].to_vec()),
        );
        let r1 = make_raster(grid, seed_vals2[..len].to_vec(), None);
        run_pipeline_parity(&expr, grid, &r0, &r1, s0, s1, MathMode::Fast);
    }
}
