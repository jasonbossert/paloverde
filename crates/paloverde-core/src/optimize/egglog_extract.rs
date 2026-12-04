//! Reconstruct an acyclic `semantic::Graph` from a serialized `egglog` e-graph.

use std::collections::{HashMap, HashSet};

use egglog::SerializeOutput;

use crate::error::{PaloverdeError, Result};
use crate::ir::semantic::{DataType, Graph, GridSpec, NodeId, RasterOp, ScalarOp};

pub(super) fn reconstruct_dag(ser: &SerializeOutput, grids: &[GridSpec]) -> Result<Graph> {
    let mut class_nodes: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut expr_class_set: HashSet<&str> = HashSet::new();

    for (idx, (_, node)) in ser.egraph.nodes.iter().enumerate() {
        if node.subsumed || node.op == "[...]" {
            continue;
        }
        let cid: &str = node.eclass.as_ref();
        if is_expr_op(&node.op) {
            expr_class_set.insert(cid);
        }
        class_nodes.entry(cid).or_default().push(idx);
    }

    let mut expr_classes: Vec<&str> = expr_class_set.into_iter().collect();
    expr_classes.sort_unstable();

    let choice = build_acyclic_seed(ser, &expr_classes, &class_nodes)?;

    let root_cid: &str = ser
        .egraph
        .root_eclasses
        .first()
        .ok_or_else(|| PaloverdeError::Optimize("egglog serialized 0 roots".to_string()))?
        .as_ref();

    let mut reconstructor = EGraphReconstructor {
        ser,
        grids,
        choice: &choice,
        class_nodes: &class_nodes,
        memo: HashMap::new(),
        visiting: HashSet::new(),
        out: Graph::new(),
    };
    let root_id = reconstructor.visit(root_cid)?;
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

fn child_class(ser: &SerializeOutput, nid_idx: usize, child_idx: usize) -> Result<&str> {
    let (_, node) = ser.egraph.nodes.get_index(nid_idx).ok_or_else(|| {
        PaloverdeError::Optimize(format!("invalid serialized node index {nid_idx}"))
    })?;
    let child_id = node.children.get(child_idx).ok_or_else(|| {
        PaloverdeError::Optimize(format!(
            "missing child {child_idx} on serialized op `{}`",
            node.op
        ))
    })?;
    let child = ser
        .egraph
        .nodes
        .get(child_id)
        .ok_or_else(|| PaloverdeError::Optimize(format!("dangling child node `{child_id}`")))?;
    Ok(child.eclass.as_ref())
}

fn expr_children(ser: &SerializeOutput, nid_idx: usize) -> Result<Vec<&str>> {
    let (_, node) = ser.egraph.nodes.get_index(nid_idx).ok_or_else(|| {
        PaloverdeError::Optimize(format!("invalid serialized node index {nid_idx}"))
    })?;
    let arity = match node.op.as_str() {
        "SAdd" | "SMul" | "RMap1" => 2,
        "RMap2" => 3,
        _ => 0,
    };
    (0..arity).map(|i| child_class(ser, nid_idx, i)).collect()
}

/// Selects one acyclic representative node per e-class via bottom-up fixed point.
///
/// Rewrites can introduce cycles into the e-graph; choosing a class only once all
/// of its expression children already have a choice guarantees an acyclic DAG.
fn build_acyclic_seed<'a>(
    ser: &'a SerializeOutput,
    classes: &[&'a str],
    class_nodes: &HashMap<&'a str, Vec<usize>>,
) -> Result<HashMap<&'a str, usize>> {
    let mut best: HashMap<&'a str, usize> = HashMap::new();

    loop {
        let mut changed = false;
        for &cid in classes {
            if best.contains_key(cid) {
                continue;
            }
            let Some(nids) = class_nodes.get(cid) else {
                continue;
            };

            let mut candidate: Option<(u32, usize)> = None;
            for &nid_idx in nids {
                let Some((_, node)) = ser.egraph.nodes.get_index(nid_idx) else {
                    continue;
                };
                if !is_expr_op(&node.op) {
                    continue;
                }
                let children = expr_children(ser, nid_idx)?;
                if children.iter().all(|c| best.contains_key(c)) {
                    let cost = op_cost(&node.op);
                    if candidate.is_none_or(|(best_cost, _)| cost < best_cost) {
                        candidate = Some((cost, nid_idx));
                    }
                }
            }

            if let Some((_, nid_idx)) = candidate {
                best.insert(cid, nid_idx);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    Ok(best)
}

struct EGraphReconstructor<'a> {
    ser: &'a SerializeOutput,
    grids: &'a [GridSpec],
    choice: &'a HashMap<&'a str, usize>,
    /// All serialized node indices per e-class, used to read `i64`/`String` leaf e-classes.
    class_nodes: &'a HashMap<&'a str, Vec<usize>>,
    memo: HashMap<&'a str, NodeId>,
    visiting: HashSet<&'a str>,
    out: Graph,
}

impl<'a> EGraphReconstructor<'a> {
    fn child_cls(&self, nid_idx: usize, i: usize) -> Result<&'a str> {
        child_class(self.ser, nid_idx, i)
    }

    fn child_op(&self, nid_idx: usize, i: usize) -> Result<&'a str> {
        let cls = self.child_cls(nid_idx, i)?;
        let &idx = self
            .class_nodes
            .get(cls)
            .and_then(|nodes| nodes.first())
            .ok_or_else(|| PaloverdeError::Optimize(format!("empty leaf e-class `{cls}`")))?;
        let (_, child_node) = self.ser.egraph.nodes.get_index(idx).ok_or_else(|| {
            PaloverdeError::Optimize(format!("invalid serialized node index {idx}"))
        })?;
        Ok(&child_node.op)
    }

    fn child_i64(&self, nid_idx: usize, i: usize) -> Result<i64> {
        let op = self.child_op(nid_idx, i)?;
        op.parse::<i64>()
            .map_err(|e| PaloverdeError::Optimize(format!("invalid i64 `{op}`: {e}")))
    }

    fn child_str(&self, nid_idx: usize, i: usize) -> Result<String> {
        // Egglog serializes string literals quoted; strip the surrounding quotes.
        Ok(self.child_op(nid_idx, i)?.trim_matches('"').to_string())
    }

    fn lookup_grid(&self, nid_idx: usize, i: usize) -> Result<GridSpec> {
        let gid = usize::try_from(self.child_i64(nid_idx, i)?)
            .map_err(|e| PaloverdeError::Optimize(format!("invalid grid id: {e}")))?;
        self.grids
            .get(gid)
            .copied()
            .ok_or_else(|| PaloverdeError::Optimize(format!("unknown grid id {gid}")))
    }

    fn visit(&mut self, cid: &'a str) -> Result<NodeId> {
        if let Some(&id) = self.memo.get(cid) {
            return Ok(id);
        }
        if !self.visiting.insert(cid) {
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
            .ok_or_else(|| {
                PaloverdeError::Optimize(format!("invalid serialized node index {nid_idx}"))
            })?
            .1
            .op
            .as_str();

        let out_id = match op {
            "SConstBits" => {
                let bits = self.child_i64(nid_idx, 0)? as u32;
                self.out
                    .push_scalar(ScalarOp::ConstF32(f32::from_bits(bits)))
            }
            "SInput" => self.out.push_scalar(ScalarOp::ScalarInput {
                name: self.child_str(nid_idx, 0)?,
                dtype: DataType::F32,
            }),
            "SParam" => {
                let idx = usize::try_from(self.child_i64(nid_idx, 0)?)
                    .map_err(|e| PaloverdeError::Optimize(format!("invalid SParam: {e}")))?;
                self.out.push_scalar(ScalarOp::CellParam(idx))
            }
            "SAdd" => {
                let l = self.visit(self.child_cls(nid_idx, 0)?)?;
                let r = self.visit(self.child_cls(nid_idx, 1)?)?;
                self.out.push_scalar(ScalarOp::Add(l, r))
            }
            "SMul" => {
                let l = self.visit(self.child_cls(nid_idx, 0)?)?;
                let r = self.visit(self.child_cls(nid_idx, 1)?)?;
                self.out.push_scalar(ScalarOp::Mul(l, r))
            }
            "RInput" => {
                let name = self.child_str(nid_idx, 0)?;
                let grid = self.lookup_grid(nid_idx, 1)?;
                self.out.push_raster(RasterOp::Input { name, grid })
            }
            "RMap1" => {
                let inp = self.visit(self.child_cls(nid_idx, 0)?)?;
                let body = self.visit(self.child_cls(nid_idx, 1)?)?;
                let grid = self.lookup_grid(nid_idx, 2)?;
                self.out.push_raster(RasterOp::Map {
                    inputs: vec![inp],
                    body,
                    grid,
                })
            }
            "RMap2" => {
                let a = self.visit(self.child_cls(nid_idx, 0)?)?;
                let b = self.visit(self.child_cls(nid_idx, 1)?)?;
                let body = self.visit(self.child_cls(nid_idx, 2)?)?;
                let grid = self.lookup_grid(nid_idx, 3)?;
                self.out.push_raster(RasterOp::Map {
                    inputs: vec![a, b],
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
        self.memo.insert(cid, out_id);
        Ok(out_id)
    }
}
