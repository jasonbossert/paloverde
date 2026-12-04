//! Stage 5: Evaluates a `CompiledPlan` (`execute_compiled`) or a `semantic::Graph` directly
//! (`eval_reference`, the ground-truth oracle for testing optimization and JIT parity).

mod compiled;
#[cfg(test)]
mod parity_tests;
mod reference;

use std::collections::HashMap;

use crate::error::{PaloverdeError, Result};
use crate::raster::{RasterBuffer, RuntimeValue};

pub use compiled::execute_compiled;
pub use reference::eval_reference;

/// Result of evaluating a validated semantic IR `Graph`.
#[derive(Debug, Clone, PartialEq)]
pub enum EvalResult {
    ScalarF32(f32),
    Raster(RasterBuffer),
}

impl EvalResult {
    pub fn into_raster(self) -> Result<RasterBuffer> {
        match self {
            EvalResult::Raster(buf) => Ok(buf),
            EvalResult::ScalarF32(_) => Err(PaloverdeError::Execution(
                "expected raster result, found scalar".to_string(),
            )),
        }
    }

    pub fn into_scalar_f32(self) -> Result<f32> {
        match self {
            EvalResult::ScalarF32(v) => Ok(v),
            EvalResult::Raster(_) => Err(PaloverdeError::Execution(
                "expected scalar result, found raster".to_string(),
            )),
        }
    }
}

pub(super) fn collect_scalars(
    names: &[String],
    inputs: &HashMap<String, RuntimeValue<'_>>,
) -> Result<Vec<f32>> {
    names
        .iter()
        .map(|name| match inputs.get(name) {
            Some(RuntimeValue::ScalarF32(v)) => Ok(*v),
            _ => Err(PaloverdeError::Execution(format!(
                "missing or mismatched scalar runtime input `{name}`"
            ))),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::bind;
    use crate::compile::{CraneliftBackend, JitBackend};
    use crate::error::{PaloverdeError, ValidationError};
    use crate::ir::ast::{lit, raster, var};
    use crate::ir::semantic::{
        DataType, GraphNode, GridSpec, Layout, MathMode, MetadataBinding, RasterOp, ScalarMetadata,
    };
    use crate::lower::lower;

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

        let dem =
            RasterBuffer::with_valid(grid, vec![1.0, 2.0, 99.0, 4.0], vec![1, 1, 0, 1]).unwrap();
        let bias = RasterBuffer::from_vec(grid, vec![0.5, 1.0, 2.0, -1.0]).unwrap();
        let inputs = HashMap::from([
            ("dem".to_string(), RuntimeValue::Raster(&dem)),
            ("bias".to_string(), RuntimeValue::Raster(&bias)),
            ("scale".to_string(), RuntimeValue::ScalarF32(2.0)),
        ]);

        let out = eval_reference(&graph, &inputs)
            .unwrap()
            .into_raster()
            .unwrap();
        assert_eq!(out.values, vec![6.25, 25.0, 0.0, 49.0]);
        assert_eq!(out.valid, Some(vec![1, 1, 0, 1]));
    }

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
        let compiled_scalar = CraneliftBackend.compile_plan(&scalar_plan).unwrap();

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

        let compiled = CraneliftBackend.compile_plan(&plan).unwrap();

        for shape in [(0, 0), (2, 2), (5, 3), (17, 13)] {
            let grid = GridSpec::new(Layout::RowMajor, DataType::F32, shape);
            let len = grid.len();
            let dem_vals: Vec<f32> = (0..len).map(|i| (i as f32) * 0.5 - 3.0).collect();
            let dem_valid: Vec<u8> = (0..len).map(|i| u8::from(i % 5 != 2)).collect();
            let bias_vals: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 + 1.0).collect();

            let dem = RasterBuffer::with_valid(grid, dem_vals, dem_valid).unwrap();
            let bias = RasterBuffer::from_vec(grid, bias_vals).unwrap();
            let rt_inputs = HashMap::from([
                ("dem".to_string(), RuntimeValue::Raster(&dem)),
                ("bias".to_string(), RuntimeValue::Raster(&bias)),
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
                jit_out.valid, ref_out.valid,
                "valid mask mismatch for {shape:?}"
            );
            let jit_bits: Vec<u32> = jit_out.values.iter().map(|v| v.to_bits()).collect();
            let ref_bits: Vec<u32> = ref_out.values.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                jit_bits, ref_bits,
                "to_bits() parity mismatch for {shape:?}"
            );
        }
    }
}
