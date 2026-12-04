//! Pure-Rust reference interpreter over `semantic::Graph`.
#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::HashMap;

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{Graph, GraphNode, NodeId, RasterOp, ScalarOp};
use crate::raster::{RasterBuffer, RuntimeValue};

use super::EvalResult;

/// Pure-Rust reference interpreter over `semantic::Graph`.
///
/// Serves as the ground-truth oracle for verifying `egglog` optimization and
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
    interp.eval_node(root)
}

struct ReferenceInterpreter<'a> {
    graph: &'a Graph,
    inputs: &'a HashMap<String, RuntimeValue<'a>>,
    cache: HashMap<NodeId, EvalResult>,
}

impl<'a> ReferenceInterpreter<'a> {
    fn eval_node(&mut self, id: NodeId) -> Result<EvalResult> {
        if let Some(cached) = self.cache.get(&id) {
            return Ok(cached.clone());
        }

        let node = self
            .graph
            .get(id)
            .ok_or_else(|| PaloverdeError::Execution(format!("missing node {id}")))?;

        let result = match node {
            GraphNode::Scalar(_) => EvalResult::ScalarF32(self.eval_scalar(id, None)?),
            GraphNode::Raster(RasterOp::Input { name, grid, .. }) => {
                let Some(RuntimeValue::Raster(buf)) = self.inputs.get(name) else {
                    return Err(PaloverdeError::Execution(format!(
                        "missing or mismatched raster runtime input `{name}`"
                    )));
                };
                if buf.grid != *grid {
                    return Err(PaloverdeError::Execution(format!(
                        "runtime grid mismatch for `{name}`: expected {:?}, got {:?}",
                        grid, buf.grid
                    )));
                }
                EvalResult::Raster((*buf).clone())
            }
            GraphNode::Raster(RasterOp::Map {
                inputs, body, grid, ..
            }) => {
                let mut input_bufs = Vec::with_capacity(inputs.len());
                for &in_id in inputs {
                    input_bufs.push(self.eval_node(in_id)?.into_raster()?);
                }

                let has_mask = input_bufs.iter().any(|b| b.valid.is_some());
                let mut out = RasterBuffer::zeros(*grid, has_mask);
                let mut params = vec![0.0_f32; input_bufs.len()];

                for idx in 0..grid.len() {
                    if !input_bufs.iter().all(|b| b.is_valid(idx)) {
                        if let Some(mask) = out.valid.as_mut() {
                            mask[idx] = 0;
                        }
                        continue;
                    }
                    for (p_idx, buf) in input_bufs.iter().enumerate() {
                        params[p_idx] = buf.values[idx];
                    }
                    out.values[idx] = self.eval_scalar(*body, Some(&params))?;
                }

                EvalResult::Raster(out)
            }
        };

        self.cache.insert(id, result.clone());
        Ok(result)
    }

    fn eval_scalar(&self, id: NodeId, params: Option<&[f32]>) -> Result<f32> {
        let node = self
            .graph
            .get(id)
            .ok_or_else(|| PaloverdeError::Execution(format!("missing scalar node {id}")))?;
        let GraphNode::Scalar(op) = node else {
            return Err(PaloverdeError::Execution(format!(
                "expected scalar node at {id}, found raster"
            )));
        };

        match op {
            ScalarOp::ConstF32(v) => Ok(*v),
            ScalarOp::RuntimeScalar { name, .. } => match self.inputs.get(name) {
                Some(RuntimeValue::ScalarF32(v)) => Ok(*v),
                _ => Err(PaloverdeError::Execution(format!(
                    "missing or mismatched scalar runtime input `{name}`"
                ))),
            },
            ScalarOp::MapCellInput(idx) => {
                let Some(p) = params else {
                    return Err(PaloverdeError::Execution(format!(
                        "unexpected MapCellInput({idx}) outside RasterOp::Map"
                    )));
                };
                p.get(*idx).copied().ok_or_else(|| {
                    PaloverdeError::Execution(format!("MapCellInput({idx}) out of bounds"))
                })
            }
            ScalarOp::Add(lhs, rhs) => {
                Ok(self.eval_scalar(*lhs, params)? + self.eval_scalar(*rhs, params)?)
            }
            ScalarOp::Mul(lhs, rhs) => {
                Ok(self.eval_scalar(*lhs, params)? * self.eval_scalar(*rhs, params)?)
            }
        }
    }
}
