//! Physical IR: scheduled execution segments, buffer roles, and SSA kernel ops.

use std::collections::HashSet;

use crate::error::{PaloverdeError, Result};
use crate::ir::BinOp;
use crate::ir::semantic::{GridSpec, MathMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(pub usize);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferRole {
    Input { name: String, grid: GridSpec },
    Intermediate { grid: GridSpec },
    Output { grid: GridSpec },
}

impl BufferRole {
    pub fn grid(&self) -> GridSpec {
        match self {
            BufferRole::Input { grid, .. }
            | BufferRole::Intermediate { grid }
            | BufferRole::Output { grid } => *grid,
        }
    }
}

/// Topologically ordered scalar SSA operation inside a fused `JitSegment`.
#[derive(Debug, Clone, PartialEq)]
pub enum KernelOp {
    ConstF32(f32),
    /// Index into `JitSegment::scalar_inputs` / runtime `scalars: *const f32`.
    ScalarInput(usize),
    /// Load current cell from `JitSegment::inputs[buf_idx]`.
    LoadCell(usize),
    Binary(BinOp, usize, usize),
}

/// A fused pointwise kernel segment compiled to native code.
#[derive(Debug, Clone, PartialEq)]
pub struct JitSegment {
    pub inputs: Vec<BufferId>,
    /// Pairs of `(target_buffer, ssa_op_index)` into `self.ops`.
    pub outputs: Vec<(BufferId, usize)>,
    pub scalar_inputs: Vec<String>,
    pub ops: Vec<KernelOp>,
}

/// Execution segment in a `PhysicalPlan`.
///
/// Additional variants (e.g. `Barrier(GlobalOp)`) can be added here without
/// changing the `JitSegment` ABI or `PhysicalPlan` orchestration.
#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    Jit(JitSegment),
}

/// Final output target of a `PhysicalPlan`.
#[derive(Debug, Clone, PartialEq)]
pub enum OutputTarget {
    Raster(BufferId),
    Scalar {
        scalar_inputs: Vec<String>,
        ops: Vec<KernelOp>,
        result_op: usize,
    },
}

/// Lowered execution plan ready for compilation and execution.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalPlan {
    pub buffers: Vec<BufferRole>,
    pub segments: Vec<Segment>,
    pub output: OutputTarget,
    pub math_mode: MathMode,
}

impl PhysicalPlan {
    /// Iterates over named raster input buffers and their template `GridSpec`s.
    pub fn input_buffers(&self) -> impl Iterator<Item = (&str, GridSpec)> {
        self.buffers.iter().filter_map(|role| match role {
            BufferRole::Input { name, grid } => Some((name.as_str(), *grid)),
            BufferRole::Intermediate { .. } | BufferRole::Output { .. } => None,
        })
    }

    /// Resolves the output raster `GridSpec`, applying `input_grid`'s runtime shape
    /// when provided (otherwise falling back to the plan's template shape).
    ///
    /// Returns an execution error if this plan produces a scalar rather than a raster.
    pub fn output_grid_for(&self, input_grid: Option<GridSpec>) -> Result<GridSpec> {
        let out_template = match &self.output {
            OutputTarget::Raster(buf_id) => self.buffers[buf_id.0].grid(),
            OutputTarget::Scalar { .. } => {
                return Err(PaloverdeError::Execution(
                    "compiled plan produces a scalar, not a raster".to_string(),
                ));
            }
        };
        Ok(match input_grid {
            Some(g) => GridSpec::new(out_template.layout(), out_template.data_type(), g.shape),
            None => out_template,
        })
    }

    /// Returns all scalar input names referenced by this plan, deduplicated in
    /// encounter order across all segments and the output target.
    pub fn scalar_input_names(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut names = Vec::new();
        for seg in &self.segments {
            match seg {
                Segment::Jit(jit_seg) => {
                    for name in &jit_seg.scalar_inputs {
                        if seen.insert(name.as_str()) {
                            names.push(name.clone());
                        }
                    }
                }
            }
        }
        if let OutputTarget::Scalar { scalar_inputs, .. } = &self.output {
            for name in scalar_inputs {
                if seen.insert(name.as_str()) {
                    names.push(name.clone());
                }
            }
        }
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::semantic::{DataType, Layout};

    #[test]
    fn physical_plan_introspection_helpers() {
        let template = GridSpec::new(Layout::RowMajor, DataType::F32, (1, 1));
        let runtime = GridSpec::new(Layout::RowMajor, DataType::F32, (4, 5));

        let plan = PhysicalPlan {
            buffers: vec![
                BufferRole::Input {
                    name: "dem".to_string(),
                    grid: template,
                },
                BufferRole::Intermediate { grid: template },
                BufferRole::Input {
                    name: "bias".to_string(),
                    grid: template,
                },
                BufferRole::Output { grid: template },
            ],
            segments: vec![
                Segment::Jit(JitSegment {
                    inputs: vec![BufferId(0)],
                    outputs: vec![(BufferId(1), 0)],
                    scalar_inputs: vec!["scale".to_string(), "offset".to_string()],
                    ops: vec![KernelOp::LoadCell(0)],
                }),
                Segment::Jit(JitSegment {
                    inputs: vec![BufferId(1), BufferId(2)],
                    outputs: vec![(BufferId(3), 0)],
                    scalar_inputs: vec!["offset".to_string(), "gain".to_string()],
                    ops: vec![KernelOp::LoadCell(0)],
                }),
            ],
            output: OutputTarget::Raster(BufferId(3)),
            math_mode: MathMode::Strict,
        };

        let inputs: Vec<(&str, GridSpec)> = plan.input_buffers().collect();
        assert_eq!(inputs, vec![("dem", template), ("bias", template)]);
        assert_eq!(plan.output_grid_for(None).unwrap(), template);
        assert_eq!(plan.output_grid_for(Some(runtime)).unwrap(), runtime);
        assert_eq!(
            plan.scalar_input_names(),
            vec![
                "scale".to_string(),
                "offset".to_string(),
                "gain".to_string()
            ]
        );

        let scalar_plan = PhysicalPlan {
            buffers: Vec::new(),
            segments: Vec::new(),
            output: OutputTarget::Scalar {
                scalar_inputs: vec!["a".to_string(), "b".to_string(), "a".to_string()],
                ops: vec![KernelOp::ScalarInput(0)],
                result_op: 0,
            },
            math_mode: MathMode::Strict,
        };
        assert_eq!(scalar_plan.input_buffers().count(), 0);
        assert!(scalar_plan.output_grid_for(None).is_err());
        assert_eq!(
            scalar_plan.scalar_input_names(),
            vec!["a".to_string(), "b".to_string()]
        );
    }
}
