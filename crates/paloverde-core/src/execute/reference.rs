//! Pure-Rust reference interpreter over `semantic::Graph`.
#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{Graph, GraphNode, Layout, NodeId, RasterOp, ScalarOp};
use crate::raster::{RasterBuffer, RuntimeValue};

use super::EvalResult;

/// Pure-Rust reference interpreter over `semantic::Graph`.
///
/// Serves as the ground-truth oracle for verifying DAG optimization and
/// Cranelift JIT execution bit-for-bit (`to_bits()` + `valid` mask parity).
pub fn eval_reference(
    graph: &Graph,
    inputs: &HashMap<String, RuntimeValue<'_>>,
) -> Result<EvalResult> {
    let root = graph.validate()?;
    let mut interp = ReferenceInterpreter {
        graph,
        inputs,
        cache: HashMap::new(),
    };
    match interp.eval_node(root)? {
        CachedEval::ScalarF32(v) => Ok(EvalResult::ScalarF32(v)),
        CachedEval::Raster(buf) => Ok(EvalResult::Raster(Arc::unwrap_or_clone(buf))),
    }
}

#[derive(Clone)]
enum CachedEval {
    ScalarF32(f32),
    Raster(Arc<RasterBuffer>),
}

impl CachedEval {
    fn into_raster(self) -> Result<Arc<RasterBuffer>> {
        match self {
            CachedEval::Raster(buf) => Ok(buf),
            CachedEval::ScalarF32(_) => Err(PaloverdeError::Execution(
                "expected raster result, found scalar".to_string(),
            )),
        }
    }
}

struct ReferenceInterpreter<'a> {
    graph: &'a Graph,
    inputs: &'a HashMap<String, RuntimeValue<'a>>,
    cache: HashMap<NodeId, CachedEval>,
}

impl<'a> ReferenceInterpreter<'a> {
    fn eval_node(&mut self, id: NodeId) -> Result<CachedEval> {
        if let Some(cached) = self.cache.get(&id) {
            return Ok(cached.clone());
        }

        let node = self
            .graph
            .get(id)
            .ok_or_else(|| PaloverdeError::Execution(format!("missing node {id}")))?;

        let result = match node {
            GraphNode::Scalar(_) => {
                let mut memo = HashMap::new();
                CachedEval::ScalarF32(self.eval_scalar(id, None, &mut memo)?)
            }
            GraphNode::Raster(RasterOp::Input { name, grid }) => {
                if !matches!(grid.layout, Layout::RowMajor) {
                    return Err(PaloverdeError::Execution(format!(
                        "unsupported layout {:?} for `{name}`; only RowMajor is supported",
                        grid.layout
                    )));
                }
                let Some(RuntimeValue::Raster(view)) = self.inputs.get(name) else {
                    return Err(PaloverdeError::Execution(format!(
                        "missing or mismatched raster runtime input `{name}`"
                    )));
                };
                if view.grid != *grid {
                    return Err(PaloverdeError::Execution(format!(
                        "runtime grid mismatch for `{name}`: expected {:?}, got {:?}",
                        grid, view.grid
                    )));
                }
                let expected_len = grid.checked_len().ok_or_else(|| {
                    PaloverdeError::Execution(format!(
                        "runtime grid shape {:?} for `{name}` overflows cell count",
                        grid.shape
                    ))
                })?;
                if view.values.len() != expected_len {
                    return Err(PaloverdeError::Execution(format!(
                        "runtime buffer length mismatch for `{name}`: values len {} != expected {expected_len}",
                        view.values.len()
                    )));
                }
                if let Some(mask) = view.valid
                    && mask.len() != expected_len
                {
                    return Err(PaloverdeError::Execution(format!(
                        "runtime validity mask length mismatch for `{name}`: mask len {} != expected {expected_len}",
                        mask.len()
                    )));
                }
                CachedEval::Raster(Arc::new(view.to_buffer()))
            }
            GraphNode::Raster(RasterOp::Map {
                inputs, body, grid, ..
            }) => {
                if !matches!(grid.layout, Layout::RowMajor) {
                    return Err(PaloverdeError::Execution(format!(
                        "unsupported layout {:?}; only RowMajor is supported",
                        grid.layout
                    )));
                }
                let len = grid.checked_len().ok_or_else(|| {
                    PaloverdeError::Execution(format!(
                        "grid shape {:?} overflows cell count",
                        grid.shape
                    ))
                })?;
                let mut input_bufs = Vec::with_capacity(inputs.len());
                for &in_id in inputs {
                    input_bufs.push(self.eval_node(in_id)?.into_raster()?);
                }

                let has_mask = input_bufs.iter().any(|b| b.valid.is_some());
                let mut out = RasterBuffer::zeros(*grid, has_mask);
                let mut params = vec![0.0_f32; input_bufs.len()];
                let mut scalar_memo = HashMap::new();

                for idx in 0..len {
                    if !input_bufs.iter().all(|b| b.is_valid(idx)) {
                        if let Some(mask) = out.valid.as_mut() {
                            mask[idx] = 0;
                        }
                        continue;
                    }
                    for (p_idx, buf) in input_bufs.iter().enumerate() {
                        params[p_idx] = buf.values[idx];
                    }
                    scalar_memo.clear();
                    out.values[idx] = self.eval_scalar(*body, Some(&params), &mut scalar_memo)?;
                }

                CachedEval::Raster(Arc::new(out))
            }
        };

        self.cache.insert(id, result.clone());
        Ok(result)
    }

    fn eval_scalar(
        &self,
        id: NodeId,
        params: Option<&[f32]>,
        memo: &mut HashMap<NodeId, f32>,
    ) -> Result<f32> {
        if let Some(&val) = memo.get(&id) {
            return Ok(val);
        }

        let node = self
            .graph
            .get(id)
            .ok_or_else(|| PaloverdeError::Execution(format!("missing scalar node {id}")))?;
        let GraphNode::Scalar(op) = node else {
            return Err(PaloverdeError::Execution(format!(
                "expected scalar node at {id}, found raster"
            )));
        };

        let val = match op {
            ScalarOp::ConstF32(v) => *v,
            ScalarOp::ScalarInput { name, .. } => match self.inputs.get(name) {
                Some(RuntimeValue::ScalarF32(v)) => *v,
                _ => {
                    return Err(PaloverdeError::Execution(format!(
                        "missing or mismatched scalar runtime input `{name}`"
                    )));
                }
            },
            ScalarOp::CellParam(idx) => {
                let Some(p) = params else {
                    return Err(PaloverdeError::Execution(format!(
                        "unexpected CellParam({idx}) outside RasterOp::Map"
                    )));
                };
                p.get(*idx).copied().ok_or_else(|| {
                    PaloverdeError::Execution(format!("CellParam({idx}) out of bounds"))
                })?
            }
            ScalarOp::Add(lhs, rhs) => {
                self.eval_scalar(*lhs, params, memo)? + self.eval_scalar(*rhs, params, memo)?
            }
            ScalarOp::Mul(lhs, rhs) => {
                self.eval_scalar(*lhs, params, memo)? * self.eval_scalar(*rhs, params, memo)?
            }
        };

        memo.insert(id, val);
        Ok(val)
    }
}
