//! End-to-end tests for the `bind -> lower -> compile -> execute` pipeline.

use std::collections::HashMap;

use paloverde_core::bind::bind;
use paloverde_core::compile::compile_plan;
use paloverde_core::execute::{eval_reference, execute_compiled};
use paloverde_core::ir::ast::{lit, raster, var};
use paloverde_core::ir::semantic::{
    DataType, GraphNode, GridSpec, Layout, MathMode, MetadataBinding, RasterOp, ScalarMetadata,
};
use paloverde_core::lower::lower;
use paloverde_core::raster::{RasterBuffer, RuntimeValue};

#[test]
fn eval_scalar_expression() {
    let expr = var("a") * lit(2.0) + var("b");
    let bindings = HashMap::from([
        (
            "a".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
        (
            "b".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
    ]);
    let graph = bind(&expr, &bindings);
    let inputs = HashMap::from([
        ("a".to_string(), RuntimeValue::ScalarF32(3.5)),
        ("b".to_string(), RuntimeValue::ScalarF32(1.25)),
    ]);
    let out = eval_reference(&graph, &inputs)
        .unwrap()
        .into_scalar_f32()
        .unwrap();
    assert_eq!(out, 8.25);
}

#[test]
fn eval_raster_scalar_dag_with_sharing_and_nodata() {
    let shared = raster("dem") * var("scale") + raster("bias");
    let expr = &shared * &shared;

    let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
    let bindings = HashMap::from([
        ("dem".to_string(), MetadataBinding::Grid(grid)),
        ("bias".to_string(), MetadataBinding::Grid(grid)),
        (
            "scale".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
    ]);
    let graph = bind(&expr, &bindings);

    let map_count = graph
        .nodes
        .iter()
        .filter(|n| matches!(n, GraphNode::Raster(RasterOp::Map { .. })))
        .count();
    assert_eq!(map_count, 3, "expected scale, +bias, and square Map nodes");

    let dem = RasterBuffer::with_valid(grid, vec![1.0, 2.0, 99.0, 4.0], vec![1, 1, 0, 1]).unwrap();
    let bias = RasterBuffer::from_vec(grid, vec![0.5, 1.0, 2.0, -1.0]).unwrap();
    let inputs = HashMap::from([
        ("dem".to_string(), RuntimeValue::from(&dem)),
        ("bias".to_string(), RuntimeValue::from(&bias)),
        ("scale".to_string(), RuntimeValue::ScalarF32(2.0)),
    ]);

    let out = eval_reference(&graph, &inputs)
        .unwrap()
        .into_raster()
        .unwrap();
    assert_eq!(out.as_f32_slice().unwrap(), &[6.25, 25.0, 0.0, 49.0]);
    assert_eq!(out.valid_mask(), Some(&[1, 1, 0, 1][..]));
}

#[test]
fn jit_matches_reference_scalar_and_polymorphic_raster() {
    // 1. Scalar-only JIT vs reference
    let scalar_expr = var("a") * lit(2.0) + var("b");
    let scalar_bindings = HashMap::from([
        (
            "a".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
        (
            "b".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
    ]);
    let scalar_graph = bind(&scalar_expr, &scalar_bindings);
    let scalar_plan = lower(&scalar_graph, MathMode::Strict).unwrap();
    let compiled_scalar = compile_plan(&scalar_plan).unwrap();

    let scalar_inputs = HashMap::from([
        ("a".to_string(), RuntimeValue::ScalarF32(-3.5)),
        ("b".to_string(), RuntimeValue::ScalarF32(1.25)),
    ]);
    let ref_s = eval_reference(&scalar_graph, &scalar_inputs)
        .unwrap()
        .into_scalar_f32()
        .unwrap();
    let jit_s = execute_compiled(&compiled_scalar, &scalar_inputs)
        .unwrap()
        .into_scalar_f32()
        .unwrap();
    assert_eq!(jit_s.to_bits(), ref_s.to_bits());

    // 2. Fused raster DAG with sharing + NoData, compiled ONCE and run on multiple shapes.
    let shared = raster("dem") * var("scale") + raster("bias");
    let expr = &shared * &shared;

    let compile_grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
    let bindings = HashMap::from([
        ("dem".to_string(), MetadataBinding::Grid(compile_grid)),
        ("bias".to_string(), MetadataBinding::Grid(compile_grid)),
        (
            "scale".to_string(),
            MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
        ),
    ]);
    let graph = bind(&expr, &bindings);
    let plan = lower(&graph, MathMode::Strict).unwrap();
    assert_eq!(plan.segments.len(), 1, "expected single fused JitSegment");

    let compiled = compile_plan(&plan).unwrap();

    for shape in [(0, 0), (2, 2), (5, 3), (17, 13)] {
        let grid = GridSpec::new(Layout::RowMajor, DataType::F32, shape);
        let len = grid.len();
        let dem_vals: Vec<f32> = (0..len).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let dem_valid: Vec<u8> = (0..len).map(|i| u8::from(i % 5 != 2)).collect();
        let bias_vals: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 + 1.0).collect();

        let dem = RasterBuffer::with_valid(grid, dem_vals, dem_valid).unwrap();
        let bias = RasterBuffer::from_vec(grid, bias_vals).unwrap();
        let rt_inputs = HashMap::from([
            ("dem".to_string(), RuntimeValue::from(&dem)),
            ("bias".to_string(), RuntimeValue::from(&bias)),
            ("scale".to_string(), RuntimeValue::ScalarF32(1.5)),
        ]);

        let ref_bindings = HashMap::from([
            ("dem".to_string(), MetadataBinding::Grid(grid)),
            ("bias".to_string(), MetadataBinding::Grid(grid)),
            (
                "scale".to_string(),
                MetadataBinding::Scalar(ScalarMetadata::new(DataType::F32)),
            ),
        ]);
        let ref_graph = bind(&expr, &ref_bindings);
        let ref_out = eval_reference(&ref_graph, &rt_inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        let jit_out = execute_compiled(&compiled, &rt_inputs)
            .unwrap()
            .into_raster()
            .unwrap();

        assert_eq!(
            jit_out.valid_mask(),
            ref_out.valid_mask(),
            "valid mask mismatch for {shape:?}"
        );
        let jit_bits: Vec<u32> = jit_out
            .as_f32_slice()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let ref_bits: Vec<u32> = ref_out
            .as_f32_slice()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            jit_bits, ref_bits,
            "to_bits() parity mismatch for {shape:?}"
        );
    }
}

#[test]
fn execute_compiled_rejects_mismatched_slice_len_and_tiled_layout() {
    use paloverde_core::raster::RasterView;

    let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
    let expr = raster("dem") * lit(2.0);
    let bindings = HashMap::from([("dem".to_string(), MetadataBinding::Grid(grid))]);
    let graph = bind(&expr, &bindings);
    let plan = lower(&graph, MathMode::Strict).unwrap();
    let compiled = compile_plan(&plan).unwrap();

    // Short values slice must fail safely instead of reading out of bounds.
    let bad_view = RasterView {
        grid,
        values: &[1.0_f32],
        valid: None,
    };
    let inputs = HashMap::from([("dem".to_string(), RuntimeValue::Raster(bad_view))]);
    let err = execute_compiled(&compiled, &inputs).unwrap_err();
    assert!(
        err.to_string().contains("length mismatch"),
        "unexpected error: {err}"
    );

    // Short validity mask must fail safely.
    let bad_mask_view = RasterView {
        grid,
        values: &[1.0_f32, 2.0, 3.0, 4.0],
        valid: Some(&[1_u8, 1]),
    };
    let inputs = HashMap::from([("dem".to_string(), RuntimeValue::Raster(bad_mask_view))]);
    let err = execute_compiled(&compiled, &inputs).unwrap_err();
    assert!(
        err.to_string().contains("mask length mismatch"),
        "unexpected error: {err}"
    );

    // Tiled layout is rejected explicitly rather than silently run as RowMajor.
    let tiled_grid = GridSpec::new(Layout::Tiled { shape: (2, 2) }, DataType::F32, (2, 2));
    let tiled_bindings = HashMap::from([("dem".to_string(), MetadataBinding::Grid(tiled_grid))]);
    let tiled_graph = bind(&expr, &tiled_bindings);
    assert!(lower(&tiled_graph, MathMode::Strict).is_err());
    let tiled_buf = RasterBuffer::from_vec(tiled_grid, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let tiled_inputs = HashMap::from([("dem".to_string(), RuntimeValue::from(&tiled_buf))]);
    assert!(eval_reference(&tiled_graph, &tiled_inputs).is_err());
}

#[test]
fn eval_reference_handles_deep_shared_scalar_dag_in_linear_time() {
    use paloverde_core::ir::BinOp;
    use paloverde_core::ir::semantic::{Graph, ScalarOp};

    let mut graph = Graph::new();
    let mut cur = graph.push_scalar(ScalarOp::ConstF32(1.0));
    for _ in 0..40 {
        cur = graph.push_scalar(ScalarOp::Binary(BinOp::Add, cur, cur));
    }
    graph.root = Some(cur);

    let out = eval_reference(&graph, &HashMap::new())
        .unwrap()
        .into_scalar_f32()
        .unwrap();
    assert_eq!(out, (2.0_f32).powi(40));
}

#[test]
fn optimizer_trait_reports_iteration_budget_exhaustion_and_symbolic_validate_checks_layout() {
    use paloverde_core::handle::Raster;
    use paloverde_core::optimize::{DirectPassOptimizer, OptBudget, Optimizer};

    // Nested identity maps need >1 iteration to fully converge; budget=1 reports stop_reason.
    let expr = (raster("dem") * lit(1.0) + lit(0.0)) * lit(1.0);
    let grid = GridSpec::new(Layout::RowMajor, DataType::F32, (2, 2));
    let bindings = HashMap::from([("dem".to_string(), MetadataBinding::Grid(grid))]);
    let graph = bind(&expr, &bindings);
    let res = DirectPassOptimizer
        .optimize(
            &graph,
            MathMode::Fast,
            OptBudget {
                max_fixpoint_iters: 1,
                max_compile_ms: 100,
            },
        )
        .unwrap();
    assert!(res.stop_reason.is_some());

    // Valid symbolic raster validates cleanly; mismatched symbolic layouts fail validation.
    let sym_rm = Raster::symbolic("a", DataType::F32, Layout::RowMajor);
    assert!(sym_rm.validate().is_ok());
    let sym_tiled = Raster::symbolic("b", DataType::F32, Layout::Tiled { shape: (8, 8) });
    assert!((&sym_rm + &sym_tiled).validate().is_err());
}
