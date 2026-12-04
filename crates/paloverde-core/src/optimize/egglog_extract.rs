//! Reconstruct an acyclic `semantic::Graph` from a serialized `egglog` e-graph.

use std::collections::{HashMap, HashSet};

use egglog::SerializeOutput;

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{DataType, Graph, GridSpec, NodeId, RasterOp, ScalarOp};

pub(super) fn reconstruct_dag(ser: &SerializeOutput, grids: &[GridSpec]) -> Result<Graph> {
    let mut class_nodes: HashMap<String, Vec<usize>> = HashMap::new();
    let mut expr_class_set: HashSet<String> = HashSet::new();

    for (idx, (_, node)) in ser.egraph.nodes.iter().enumerate() {
        if node.subsumed || node.op == "[...]" {
            continue;
        }
        let cid = node.eclass.to_string();
        if is_expr_op(&node.op) {
            expr_class_set.insert(cid.clone());
        }
        class_nodes.entry(cid).or_default().push(idx);
    }

    let mut expr_classes: Vec<String> = expr_class_set.into_iter().collect();
    expr_classes.sort();

    let choice = build_acyclic_seed(ser, &expr_classes, &class_nodes);

    let root_cid = ser
        .egraph
        .root_eclasses
        .first()
        .ok_or_else(|| PaloverdeError::Optimize("egglog serialized 0 roots".to_string()))?
        .to_string();

    let mut reconstructor = EGraphReconstructor {
        ser,
        grids,
        choice: &choice,
        class_nodes: &class_nodes,
        memo: HashMap::new(),
        visiting: HashSet::new(),
        out: Graph::new(),
    };
    let root_id = reconstructor.visit(&root_cid)?;
    reconstructor.out.root = Some(root_id);
    Ok(reconstructor.out)
}

fn is_expr_op(op: &str) -> bool {
    matches!(
        op,
        "SConstBits" | "SInput" | "SParam" | "SAdd" | "SMul" | "RInput" | "RMap1" | "RMap2"
    )
}

fn op_cost(op: &str) -> u32 {
    match op {
        "SConstBits" | "SInput" | "SParam" | "RInput" => 0,
        "SAdd" | "SMul" => 1,
        "RMap1" | "RMap2" => 2,
        _ => 10,
    }
}

fn expr_children(ser: &SerializeOutput, nid_idx: usize) -> Vec<String> {
    let (_, node) = ser.egraph.nodes.get_index(nid_idx).unwrap();
    let child_cls = |i: usize| ser.egraph.nodes[&node.children[i]].eclass.to_string();
    match node.op.as_str() {
        "SAdd" | "SMul" | "RMap1" => vec![child_cls(0), child_cls(1)],
        "RMap2" => vec![child_cls(0), child_cls(1), child_cls(2)],
        _ => vec![],
    }
}

/// Selects one acyclic representative node per e-class using bottom-up rank.
///
/// Rewrites can introduce cycles into the e-graph; ranking bottom-up ensures
/// we pick the lowest-cost operator whose child e-classes already have a finite rank.
fn build_acyclic_seed(
    ser: &SerializeOutput,
    classes: &[String],
    class_nodes: &HashMap<String, Vec<usize>>,
) -> HashMap<String, usize> {
    let mut rank: HashMap<String, usize> = HashMap::new();
    let mut best: HashMap<String, usize> = HashMap::new();
    let mut step = 1usize;

    loop {
        let mut changed = false;
        for cid in classes {
            let Some(nids) = class_nodes.get(cid) else {
                continue;
            };
            if best.contains_key(cid) {
                continue;
            }
            let candidate = nids
                .iter()
                .copied()
                .filter_map(|nid_idx| {
                    let (_, node) = ser.egraph.nodes.get_index(nid_idx)?;
                    if !is_expr_op(&node.op) {
                        return None;
                    }
                    let ready = expr_children(ser, nid_idx)
                        .iter()
                        .all(|c| rank.contains_key(c));
                    ready.then(|| (op_cost(&node.op), nid_idx))
                })
                .min_by_key(|&(cost, _)| cost);

            if let Some((_, nid_idx)) = candidate {
                best.insert(cid.clone(), nid_idx);
                rank.insert(cid.clone(), step);
                changed = true;
            }
        }
        if !changed {
            break;
        }
        step += 1;
    }

    best
}

struct EGraphReconstructor<'a> {
    ser: &'a SerializeOutput,
    grids: &'a [GridSpec],
    choice: &'a HashMap<String, usize>,
    /// All serialized node indices per e-class, used to read `i64`/`String` leaf e-classes.
    class_nodes: &'a HashMap<String, Vec<usize>>,
    memo: HashMap<String, NodeId>,
    visiting: HashSet<String>,
    out: Graph,
}

impl<'a> EGraphReconstructor<'a> {
    fn child_cls(&self, nid_idx: usize, i: usize) -> String {
        let (_, node) = self.ser.egraph.nodes.get_index(nid_idx).unwrap();
        self.ser.egraph.nodes[&node.children[i]].eclass.to_string()
    }

    fn child_op(&self, nid_idx: usize, i: usize) -> &str {
        let cls = self.child_cls(nid_idx, i);
        let idx = self.class_nodes[&cls][0];
        let (_, child_node) = self.ser.egraph.nodes.get_index(idx).unwrap();
        &child_node.op
    }

    fn child_i64(&self, nid_idx: usize, i: usize) -> Result<i64> {
        let op = self.child_op(nid_idx, i);
        op.parse::<i64>()
            .map_err(|e| PaloverdeError::Optimize(format!("invalid i64 `{op}`: {e}")))
    }

    fn child_str(&self, nid_idx: usize, i: usize) -> String {
        self.child_op(nid_idx, i).trim_matches('"').to_string()
    }

    fn lookup_grid(&self, nid_idx: usize, i: usize) -> Result<GridSpec> {
        let gid = usize::try_from(self.child_i64(nid_idx, i)?)
            .map_err(|e| PaloverdeError::Optimize(format!("invalid grid id: {e}")))?;
        self.grids
            .get(gid)
            .copied()
            .ok_or_else(|| PaloverdeError::Optimize(format!("unknown grid id {gid}")))
    }

    fn visit(&mut self, cid: &str) -> Result<NodeId> {
        if let Some(&id) = self.memo.get(cid) {
            return Ok(id);
        }
        if !self.visiting.insert(cid.to_string()) {
            return Err(PaloverdeError::Optimize(format!(
                "cycle detected in serialized e-graph at class {cid}"
            )));
        }

        let nid_idx = *self.choice.get(cid).ok_or_else(|| {
            PaloverdeError::Optimize(format!("no acyclic choice for class {cid}"))
        })?;
        let op = self
            .ser
            .egraph
            .nodes
            .get_index(nid_idx)
            .unwrap()
            .1
            .op
            .as_str();

        let out_id = match op {
            "SConstBits" => {
                let bits = self.child_i64(nid_idx, 0)? as u32;
                self.out
                    .push_scalar(ScalarOp::ConstF32(f32::from_bits(bits)))
            }
            "SInput" => self.out.push_scalar(ScalarOp::RuntimeScalar {
                name: self.child_str(nid_idx, 0),
                dtype: DataType::F32,
            }),
            "SParam" => {
                let idx = usize::try_from(self.child_i64(nid_idx, 0)?)
                    .map_err(|e| PaloverdeError::Optimize(format!("invalid SParam: {e}")))?;
                self.out.push_scalar(ScalarOp::MapCellInput(idx))
            }
            "SAdd" => {
                let l = self.visit(&self.child_cls(nid_idx, 0))?;
                let r = self.visit(&self.child_cls(nid_idx, 1))?;
                self.out.push_scalar(ScalarOp::Add(l, r))
            }
            "SMul" => {
                let l = self.visit(&self.child_cls(nid_idx, 0))?;
                let r = self.visit(&self.child_cls(nid_idx, 1))?;
                self.out.push_scalar(ScalarOp::Mul(l, r))
            }
            "RInput" => {
                let name = self.child_str(nid_idx, 0);
                let grid = self.lookup_grid(nid_idx, 1)?;
                self.out.push_raster(RasterOp::Input {
                    name,
                    dtype: grid.data_type,
                    grid,
                })
            }
            "RMap1" => {
                let inp = self.visit(&self.child_cls(nid_idx, 0))?;
                let body = self.visit(&self.child_cls(nid_idx, 1))?;
                let grid = self.lookup_grid(nid_idx, 2)?;
                self.out.push_raster(RasterOp::Map {
                    inputs: vec![inp],
                    out_dtype: grid.data_type,
                    body,
                    grid,
                })
            }
            "RMap2" => {
                let a = self.visit(&self.child_cls(nid_idx, 0))?;
                let b = self.visit(&self.child_cls(nid_idx, 1))?;
                let body = self.visit(&self.child_cls(nid_idx, 2))?;
                let grid = self.lookup_grid(nid_idx, 3)?;
                self.out.push_raster(RasterOp::Map {
                    inputs: vec![a, b],
                    out_dtype: grid.data_type,
                    body,
                    grid,
                })
            }
            other => {
                return Err(PaloverdeError::Optimize(format!(
                    "unexpected egglog op `{other}` during reconstruction"
                )));
            }
        };

        self.visiting.remove(cid);
        self.memo.insert(cid.to_string(), out_id);
        Ok(out_id)
    }
}
