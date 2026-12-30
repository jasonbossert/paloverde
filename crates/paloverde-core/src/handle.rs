//! Typed handles for user API
//!

use std::{
    collections::HashMap,
    ops::{Add, Mul},
    sync::Arc,
};

use crate::{
    bind::{BoundSource, bind_with_sources},
    compile::{CompiledPlan, compile_plan},
    config::{BuildConfig, ExecConfig},
    error::{
        PaloverdeError, Result, SourceSpan, ValidationError, ValidationErrorKind, ValidationReport,
    },
    execute::{EvalResult, eval_reference, execute_compiled},
    ir::{
        BinOp,
        ast::{CompiledCall, Expr, ExprKind},
        physical::{BufferRole, OutputTarget},
        semantic::{DataType, GraphNode, GridSpec, Layout, MathMode},
    },
    lower::lower,
    optimize::{OptBudget, optimize},
    raster::{DataSource, RasterBacking, RasterBuffer, RasterView, RuntimeValue},
};

#[must_use = "lazy Raster handles do nothing unless computed or exported"]
#[derive(Debug, Clone)]
pub struct Raster {
    pub(crate) expr: Expr,
    pub(crate) grid: GridMeta,
    pub(crate) label: Option<Arc<str>>,
    pub(crate) error: Option<Arc<ValidationError>>,
    pub(crate) materialized: Option<Arc<RasterBuffer>>,
    pub(crate) math_mode: MathMode,
}

impl Raster {
    pub fn symbolic<S: Into<String>>(name: S, dtype: DataType, layout: Layout) -> Self {
        let name = name.into();
        let grid = GridSchema {
            layout,
            data_type: dtype,
        };

        Self {
            expr: Expr::new(ExprKind::Raster(name.clone())),
            grid: GridMeta::Symbolic(grid),
            label: Some(name.into()),
            error: None,
            materialized: None,
            math_mode: MathMode::Strict,
        }
    }

    pub fn from_buffer(buffer: RasterBuffer) -> Self {
        let grid = buffer.grid;
        let buf = Arc::new(buffer);

        Self {
            expr: Expr::new(ExprKind::BoundRaster(DataSource::Owned(buf.clone()))),
            grid: GridMeta::Concrete(grid),
            label: None,
            error: None,
            materialized: Some(buf),
            math_mode: MathMode::Strict,
        }
    }

    pub fn from_backing(backing: Arc<dyn RasterBacking>) -> Self {
        let grid = backing.grid();

        Self {
            expr: Expr::new(ExprKind::BoundRaster(DataSource::External(backing))),
            grid: GridMeta::Concrete(grid),
            label: None,
            error: None,
            materialized: None,
            math_mode: MathMode::Strict,
        }
    }

    // defaults to row-major
    pub fn from_slice(values: &[f32], shape: (usize, usize)) -> Result<Self> {
        Self::from_vec(values.to_vec(), shape)
    }

    // defaults to row-major
    pub fn from_vec(values: Vec<f32>, shape: (usize, usize)) -> Result<Self> {
        let (rows, cols) = shape;
        let buf = RasterBuffer::row_major_f32(rows, cols, values)?;
        Ok(Raster::from_buffer(buf))
    }

    /// Construct a lazy `Raster` backed by a pre-compiled `CompiledPlan` and bound inputs.
    ///
    /// Validates shape/grid compatibility eagerly across all raster inputs referenced by `plan`.
    pub fn from_compiled_plan(
        plan: Arc<CompiledPlan>,
        rasters: HashMap<String, Raster>,
        scalars: Vec<(String, f32)>,
        math_mode: MathMode,
    ) -> Result<Self> {
        let bound = bind_plan_inputs(&plan, &rasters)?;
        let out_grid = plan_output_grid(&plan, bound.input_grid)?;

        let call = Arc::new(CompiledCall {
            plan,
            rasters: bound.rasters,
            scalars,
            grid: out_grid,
        });

        Ok(Self {
            expr: Expr::new(ExprKind::CompiledCall(call)),
            grid: GridMeta::Concrete(out_grid),
            label: None,
            error: None,
            materialized: None,
            math_mode,
        })
    }

    // Destructure and rebuild the Raster to make sure the underlying RasterBuffer in
    // both `expr` and `materialized` is updated without mutation.
    pub fn with_valid_mask(self, valid: Vec<u8>) -> Result<Self> {
        let Some(old_buf) = self.materialized else {
            return Err(PaloverdeError::Execution(
                "with_valid_mask can only be called on a materialized Raster".to_string(),
            ));
        };
        let grid = old_buf.grid;
        drop(self.expr);

        let values = match Arc::try_unwrap(old_buf) {
            Ok(buf) => buf.values,
            Err(shared) => shared.values.clone(),
        };
        let new_buf = Arc::new(RasterBuffer::with_valid(grid, values, valid)?);

        Ok(Self {
            expr: Expr::new(ExprKind::BoundRaster(DataSource::Owned(Arc::clone(
                &new_buf,
            )))),
            grid: GridMeta::Concrete(grid),
            label: self.label,
            error: self.error,
            materialized: Some(new_buf),
            math_mode: self.math_mode,
        })
    }

    pub fn with_name<S: Into<Arc<str>>>(self, name: S) -> Self {
        Self {
            label: Some(name.into()),
            ..self
        }
    }

    pub fn with_math_mode(self, math_mode: MathMode) -> Self {
        Self { math_mode, ..self }
    }
}

impl Raster {
    pub fn grid(&self) -> GridMeta {
        self.grid
    }

    pub fn shape(&self) -> Option<(usize, usize)> {
        match self.grid {
            GridMeta::Concrete(grid) => Some(grid.shape),
            GridMeta::Symbolic(_) => None,
        }
    }

    pub fn rows(&self) -> Option<usize> {
        match self.grid {
            GridMeta::Concrete(grid) => Some(grid.shape.0),
            GridMeta::Symbolic(_) => None,
        }
    }

    pub fn cols(&self) -> Option<usize> {
        match self.grid {
            GridMeta::Concrete(grid) => Some(grid.shape.1),
            GridMeta::Symbolic(_) => None,
        }
    }

    pub fn dtype(&self) -> DataType {
        match self.grid {
            GridMeta::Concrete(grid) => grid.data_type,
            GridMeta::Symbolic(grid) => grid.data_type,
        }
    }

    pub fn layout(&self) -> Layout {
        match self.grid {
            GridMeta::Concrete(grid) => grid.layout,
            GridMeta::Symbolic(grid) => grid.layout,
        }
    }

    /// Whether this raster holds concrete in-memory data (either an owned
    /// internal buffer or a zero-copy external backing), vs. a lazy expression.
    pub fn is_materialized(&self) -> bool {
        self.as_view().is_some()
    }

    /// Whether this raster is backed by a zero-copy external buffer (e.g. a
    /// read-only NumPy array) rather than an owned internal buffer.
    pub fn is_zero_copy(&self) -> bool {
        matches!(
            self.expr.kind(),
            ExprKind::BoundRaster(DataSource::External(_))
        )
    }

    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    pub fn math_mode(&self) -> MathMode {
        self.math_mode
    }

    pub fn error(&self) -> Option<&ValidationError> {
        self.error.as_deref()
    }

    /// Returns `Err` if this handle carries a deferred validation error.
    fn check_error(&self) -> Result<()> {
        if let Some(err) = &self.error {
            return Err((**err).clone().into());
        }
        Ok(())
    }

    pub fn as_buffer(&self) -> Option<&RasterBuffer> {
        self.materialized.as_deref()
    }

    pub fn expr(&self) -> &Expr {
        &self.expr
    }

    pub fn as_view(&self) -> Option<RasterView<'_>> {
        if let Some(buf) = &self.materialized {
            return Some(buf.as_view());
        }
        if let ExprKind::BoundRaster(DataSource::External(backing)) = self.expr.kind() {
            return Some(backing.as_view());
        }
        None
    }

    /// Combine two rasters with a binary expression builder and an explicit
    /// caller `SourceSpan` (e.g. a Python frame captured by FFI bindings).
    #[doc(hidden)]
    pub fn combine_with_span(
        &self,
        rhs: &Raster,
        op: fn(Expr, Expr) -> Expr,
        span: Option<SourceSpan>,
    ) -> Raster {
        self.combine_with_span_and_mode(rhs, op, span, self.math_mode)
    }

    /// Combine two rasters with a binary expression builder, caller `SourceSpan`,
    /// and captured build-time `MathMode`.
    #[doc(hidden)]
    pub fn combine_with_span_and_mode(
        &self,
        rhs: &Raster,
        op: fn(Expr, Expr) -> Expr,
        span: Option<SourceSpan>,
        math_mode: MathMode,
    ) -> Raster {
        let error = if let Some(err) = &self.error {
            Some(Arc::clone(err))
        } else if let Some(err) = &rhs.error {
            Some(Arc::clone(err))
        } else {
            check_grid_compatible(self.grid, rhs.grid, self.label(), rhs.label(), span.clone())
                .map(Arc::new)
        };

        let raw_expr = op(self.expr.clone(), rhs.expr.clone());
        let expr = match span {
            Some(s) => raw_expr.with_span(s),
            None => raw_expr,
        };

        let grid = match (self.grid, rhs.grid) {
            (GridMeta::Symbolic(_), GridMeta::Concrete(c)) => GridMeta::Concrete(c),
            _ => self.grid,
        };

        Raster {
            expr,
            grid,
            label: None,
            error,
            materialized: None,
            math_mode,
        }
    }

    pub fn validate(&self) -> std::result::Result<(), ValidationReport> {
        if has_symbolic_leaf(&self.expr) {
            return match &self.error {
                Some(err) => Err(ValidationReport::single((**err).clone())),
                None => Ok(()),
            };
        }
        let (graph, _) = bind_with_sources(&self.expr, &HashMap::new());
        match graph.validate() {
            Ok(_) => Ok(()),
            Err(PaloverdeError::Validation(report)) => Err(report),
            Err(other) => unreachable!("graph.validate() only returns Validation: {other:?}"),
        }
    }

    pub fn compute(&self) -> Result<Raster> {
        self.compute_with(&ExecConfig::default())
    }

    pub fn compute_with(&self, exec_cfg: &ExecConfig) -> Result<Raster> {
        self.compute_with_config(
            &BuildConfig {
                math_mode: self.math_mode,
            },
            exec_cfg,
        )
    }

    pub fn compute_with_config(
        &self,
        build_cfg: &BuildConfig,
        exec_cfg: &ExecConfig,
    ) -> Result<Raster> {
        self.check_error()?;
        if self.as_view().is_some() {
            return Ok(self.clone());
        }
        if let ExprKind::CompiledCall(call) = self.expr.kind() {
            let buf = execute_compiled_call(call, exec_cfg)?;
            return Ok(Raster::from_buffer(buf));
        }

        match eval_expr(&self.expr, build_cfg, exec_cfg)? {
            EvalResult::Raster(buf) => Ok(Raster::from_buffer(buf)),
            EvalResult::ScalarF32(_) => Err(PaloverdeError::Execution(
                "expected raster output from Raster::compute()".to_string(),
            )),
        }
    }
}

impl Raster {
    #[track_caller]
    fn combine_raster(&self, rhs: &Raster, op: fn(Expr, Expr) -> Expr) -> Raster {
        self.combine_with_span(rhs, op, Some(SourceSpan::caller()))
    }

    #[track_caller]
    fn combine_scalar(&self, scalar: &Scalar, op: fn(Expr, Expr) -> Expr) -> Raster {
        let expr = op(self.expr.clone(), scalar.expr.clone());
        Raster {
            expr,
            grid: self.grid,
            label: None,
            error: self.error.clone(),
            materialized: None,
            math_mode: self.math_mode,
        }
    }
}

struct BoundPlanInputs {
    rasters: Vec<(String, Raster)>,
    input_grid: Option<GridSpec>,
}

fn bind_plan_inputs(
    plan: &CompiledPlan,
    rasters: &HashMap<String, Raster>,
) -> Result<BoundPlanInputs> {
    let mut used = Vec::new();
    let mut expected: Option<(GridSpec, String)> = None;

    for role in &plan.plan.buffers {
        let BufferRole::Input {
            name,
            grid: template,
        } = role
        else {
            continue;
        };
        let raster = rasters.get(name).ok_or_else(|| {
            PaloverdeError::Execution(format!(
                "missing raster argument `{name}` for compiled plan"
            ))
        })?;
        validate_plan_input(name, *template, raster, &mut expected)?;
        used.push((name.clone(), raster.clone()));
    }

    Ok(BoundPlanInputs {
        rasters: used,
        input_grid: expected.map(|(grid, _)| grid),
    })
}

fn validate_plan_input(
    name: &str,
    template: GridSpec,
    raster: &Raster,
    expected: &mut Option<(GridSpec, String)>,
) -> Result<()> {
    raster.check_error()?;
    let GridMeta::Concrete(grid) = raster.grid else {
        return Ok(());
    };
    let label = raster.label().unwrap_or(name).to_owned();

    if !grid.matches_schema(&template) {
        return Err(ValidationError::grid_mismatch(
            template,
            grid,
            Some(name.to_owned()),
            raster.label().map(str::to_owned),
            None,
        )
        .into());
    }

    match expected {
        Some((exp, exp_name)) if exp.shape != grid.shape => Err(ValidationError::grid_mismatch(
            *exp,
            grid,
            Some(exp_name.clone()),
            Some(label),
            None,
        )
        .into()),
        None => {
            *expected = Some((grid, label));
            Ok(())
        }
        _ => Ok(()),
    }
}

fn plan_output_grid(plan: &CompiledPlan, input_grid: Option<GridSpec>) -> Result<GridSpec> {
    let out_template = match &plan.plan.output {
        OutputTarget::Raster(buf_id) => plan.plan.buffers[buf_id.0].grid(),
        OutputTarget::Scalar { .. } => {
            return Err(PaloverdeError::Execution(
                "compiled plan produces a scalar, not a raster".to_string(),
            ));
        }
    };
    Ok(match input_grid {
        Some(g) => GridSpec::new(out_template.layout, out_template.data_type, g.shape),
        None => out_template,
    })
}

fn check_grid_compatible(
    left: GridMeta,
    right: GridMeta,
    left_name: Option<&str>,
    right_name: Option<&str>,
    span: Option<SourceSpan>,
) -> Option<ValidationError> {
    let err_kind = match (left, right) {
        (GridMeta::Concrete(l), GridMeta::Concrete(r)) => {
            if l != r {
                Some(ValidationErrorKind::GridMismatch {
                    left: l,
                    right: r,
                    left_name: left_name.map(str::to_owned),
                    right_name: right_name.map(str::to_owned),
                })
            } else {
                None
            }
        }

        // Symbolic rasters don't know their shape yet during tracing,
        // so compare both dtype and layout schema:
        (GridMeta::Symbolic(l), GridMeta::Symbolic(r)) => {
            if l.data_type != r.data_type {
                Some(ValidationErrorKind::DTypeMismatch {
                    left: l.data_type,
                    right: r.data_type,
                    left_name: left_name.map(str::to_owned),
                    right_name: right_name.map(str::to_owned),
                })
            } else if l.layout != r.layout {
                Some(ValidationErrorKind::LayoutMismatch {
                    left: l.layout,
                    right: r.layout,
                    left_name: left_name.map(str::to_owned),
                    right_name: right_name.map(str::to_owned),
                })
            } else {
                None
            }
        }

        // Mixed Concrete + Symbolic (e.g., inside @pv.compile): compare dtype and layout
        _ => {
            let ((ld, ll), (rd, rl)) = match (left, right) {
                (GridMeta::Concrete(g), GridMeta::Symbolic(s)) => {
                    ((g.data_type, g.layout), (s.data_type, s.layout))
                }
                (GridMeta::Symbolic(s), GridMeta::Concrete(g)) => {
                    ((s.data_type, s.layout), (g.data_type, g.layout))
                }
                _ => unreachable!(),
            };
            if ld != rd {
                Some(ValidationErrorKind::DTypeMismatch {
                    left: ld,
                    right: rd,
                    left_name: left_name.map(str::to_owned),
                    right_name: right_name.map(str::to_owned),
                })
            } else if ll != rl {
                Some(ValidationErrorKind::LayoutMismatch {
                    left: ll,
                    right: rl,
                    left_name: left_name.map(str::to_owned),
                    right_name: right_name.map(str::to_owned),
                })
            } else {
                None
            }
        }
    };

    let kind = err_kind?;
    Some(ValidationError { kind, span })
}

#[must_use = "lazy Scalar handles do nothing unless computed or read via item()"]
#[derive(Debug, Clone)]
pub struct Scalar {
    expr: Expr,
    data_type: DataType,
    math_mode: MathMode,
}

impl Scalar {
    pub fn constant(value: f32) -> Self {
        Self {
            expr: Expr::new(ExprKind::ConstF32(value)),
            data_type: DataType::F32,
            math_mode: MathMode::Strict,
        }
    }

    pub fn symbolic(name: impl Into<String>, data_type: DataType) -> Self {
        Self {
            expr: Expr::new(ExprKind::Var(name.into())),
            data_type,
            math_mode: MathMode::Strict,
        }
    }

    pub fn with_math_mode(self, math_mode: MathMode) -> Self {
        Self { math_mode, ..self }
    }

    pub fn math_mode(&self) -> MathMode {
        self.math_mode
    }

    pub fn dtype(&self) -> DataType {
        self.data_type
    }

    pub fn expr(&self) -> &Expr {
        &self.expr
    }

    /// Returns the immediate `f32` value if this scalar is already a materialized constant.
    pub fn const_value(&self) -> Option<f32> {
        match self.expr.kind() {
            ExprKind::ConstF32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn compute(&self) -> Result<Scalar> {
        self.compute_with_config(
            &BuildConfig {
                math_mode: self.math_mode,
            },
            &ExecConfig::default(),
        )
    }

    pub fn compute_with_config(
        &self,
        build_cfg: &BuildConfig,
        exec_cfg: &ExecConfig,
    ) -> Result<Scalar> {
        if self.const_value().is_some() {
            return Ok(self.clone());
        }
        match self.item_with_config(build_cfg, exec_cfg)? {
            Some(v) => Ok(Scalar::constant(v).with_math_mode(build_cfg.math_mode)),
            None => Err(PaloverdeError::Execution(
                "cannot materialize NoData scalar".to_string(),
            )),
        }
    }

    pub fn item(&self) -> Result<Option<f32>> {
        self.item_with_config(
            &BuildConfig {
                math_mode: self.math_mode,
            },
            &ExecConfig::default(),
        )
    }

    pub fn item_with_config(
        &self,
        build_cfg: &BuildConfig,
        exec_cfg: &ExecConfig,
    ) -> Result<Option<f32>> {
        if let ExprKind::ConstF32(v) = self.expr.kind() {
            return Ok(Some(*v));
        }

        match eval_expr(&self.expr, build_cfg, exec_cfg)? {
            EvalResult::ScalarF32(v) => Ok(Some(v)),
            EvalResult::Raster(_) => Err(PaloverdeError::Execution(
                "expected scalar output from Scalar::item()".to_string(),
            )),
        }
    }
}

impl Scalar {
    #[track_caller]
    fn combine_scalar(&self, scalar: &Scalar, op: fn(Expr, Expr) -> Expr) -> Scalar {
        let expr = op(self.expr.clone(), scalar.expr.clone());

        Scalar {
            expr,
            data_type: self.data_type,
            math_mode: self.math_mode,
        }
    }

    #[track_caller]
    fn combine_raster(&self, raster: &Raster, op: fn(Expr, Expr) -> Expr) -> Raster {
        // Keep operand order as (scalar, raster) so non-commutative ops (like `-` or `/`) work later.
        let expr = op(self.expr.clone(), raster.expr.clone());

        Raster {
            expr,
            grid: raster.grid,
            label: None,
            error: raster.error.clone(),
            materialized: None,
            math_mode: raster.math_mode,
        }
    }
}

impl From<f32> for Scalar {
    fn from(v: f32) -> Self {
        Self::constant(v)
    }
}

macro_rules! impl_binop_refs {
    ($trait:ident, $method:ident, $lhs:ty, $rhs:ty, $out:ty, $combine:ident, $expr_ctor:expr) => {
        impl $trait<$rhs> for $lhs {
            type Output = $out;
            #[track_caller]
            fn $method(self, rhs: $rhs) -> $out {
                self.$combine(&rhs, $expr_ctor)
            }
        }
        impl $trait<&$rhs> for $lhs {
            type Output = $out;
            #[track_caller]
            fn $method(self, rhs: &$rhs) -> $out {
                self.$combine(rhs, $expr_ctor)
            }
        }
        impl $trait<$rhs> for &$lhs {
            type Output = $out;
            #[track_caller]
            fn $method(self, rhs: $rhs) -> $out {
                self.$combine(&rhs, $expr_ctor)
            }
        }
        impl $trait<&$rhs> for &$lhs {
            type Output = $out;
            #[track_caller]
            fn $method(self, rhs: &$rhs) -> $out {
                self.$combine(rhs, $expr_ctor)
            }
        }
    };
}

macro_rules! impl_binop_prim {
    ($trait:ident, $method:ident, $ty:ty, $prim:ty, $expr_ctor:expr) => {
        impl $trait<$prim> for $ty {
            type Output = $ty;
            #[track_caller]
            fn $method(self, rhs: $prim) -> $ty {
                self.combine_scalar(&Scalar::from(rhs), $expr_ctor)
            }
        }
        impl $trait<$prim> for &$ty {
            type Output = $ty;
            #[track_caller]
            fn $method(self, rhs: $prim) -> $ty {
                self.combine_scalar(&Scalar::from(rhs), $expr_ctor)
            }
        }
        impl $trait<$ty> for $prim {
            type Output = $ty;
            #[track_caller]
            fn $method(self, rhs: $ty) -> $ty {
                rhs.combine_scalar(&Scalar::from(self), |r, s| ($expr_ctor)(s, r))
            }
        }
        impl $trait<&$ty> for $prim {
            type Output = $ty;
            #[track_caller]
            fn $method(self, rhs: &$ty) -> $ty {
                rhs.combine_scalar(&Scalar::from(self), |r, s| ($expr_ctor)(s, r))
            }
        }
    };
}

macro_rules! impl_all_binops {
    ($trait:ident, $method:ident, $expr_ctor:expr) => {
        impl_binop_refs!(
            $trait,
            $method,
            Raster,
            Raster,
            Raster,
            combine_raster,
            $expr_ctor
        );
        impl_binop_refs!(
            $trait,
            $method,
            Raster,
            Scalar,
            Raster,
            combine_scalar,
            $expr_ctor
        );
        impl_binop_refs!(
            $trait,
            $method,
            Scalar,
            Raster,
            Raster,
            combine_raster,
            $expr_ctor
        );
        impl_binop_refs!(
            $trait,
            $method,
            Scalar,
            Scalar,
            Scalar,
            combine_scalar,
            $expr_ctor
        );

        impl_binop_prim!($trait, $method, Raster, f32, $expr_ctor);
        impl_binop_prim!($trait, $method, Scalar, f32, $expr_ctor);
    };
}

impl_all_binops!(Add, add, |a, b| Expr::new(ExprKind::Binary(
    BinOp::Add,
    a,
    b
)));
impl_all_binops!(Mul, mul, |a, b| Expr::new(ExprKind::Binary(
    BinOp::Mul,
    a,
    b
)));

// Distinguishes between a concrete, bound Raster and a symbolic tracing raster, where the //
// size is unkown
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GridMeta {
    Concrete(GridSpec),
    Symbolic(GridSchema),
}

/// Metadata for a symbolic raster grid
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridSchema {
    pub layout: Layout,
    pub data_type: DataType,
}

fn execute_compiled_call(call: &CompiledCall, exec_cfg: &ExecConfig) -> Result<RasterBuffer> {
    let mut materialized = Vec::with_capacity(call.rasters.len());
    for (name, r) in &call.rasters {
        let ready = if r.as_view().is_some() {
            r.clone()
        } else {
            r.compute_with(exec_cfg)?
        };
        materialized.push((name.clone(), ready));
    }

    let mut rt_inputs: HashMap<String, RuntimeValue<'_>> =
        HashMap::with_capacity(materialized.len() + call.scalars.len());
    for (name, r) in &materialized {
        let view = r.as_view().ok_or_else(|| {
            PaloverdeError::Execution(format!(
                "raster `{name}` could not be materialized into a readable buffer"
            ))
        })?;
        rt_inputs.insert(name.clone(), RuntimeValue::Raster(view));
    }
    for (name, val) in &call.scalars {
        rt_inputs.insert(name.clone(), RuntimeValue::ScalarF32(*val));
    }

    execute_compiled(&call.plan, &rt_inputs)?.into_raster()
}

fn has_symbolic_leaf(expr: &Expr) -> bool {
    let mut visited = std::collections::HashSet::new();
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.ptr_id()) {
            continue;
        }
        match cur.kind() {
            ExprKind::Var(_) | ExprKind::Raster(_) => return true,
            ExprKind::ConstF32(_) | ExprKind::BoundRaster(_) | ExprKind::CompiledCall(_) => {}
            ExprKind::Binary(_, lhs, rhs) => {
                stack.push(lhs);
                stack.push(rhs);
            }
        }
    }
    false
}

fn eval_expr(expr: &Expr, build_cfg: &BuildConfig, exec_cfg: &ExecConfig) -> Result<EvalResult> {
    let (graph, bound_sources) = bind_with_sources(expr, &HashMap::new());
    graph.validate()?;

    let math_mode = build_cfg.math_mode;
    let opt = optimize(&graph, math_mode, OptBudget::default())?;

    // Pure-scalar graphs do not benefit from spinning up a Cranelift JITModule.
    if bound_sources.is_empty()
        && opt
            .graph
            .root
            .and_then(|r| opt.graph.get(r))
            .is_some_and(GraphNode::is_scalar)
    {
        return eval_reference(&opt.graph, &HashMap::new());
    }

    let plan = lower(&opt.graph, math_mode)?;
    let compiled = compile_plan(&plan)?;

    let mut owned_sources: Vec<DataSource> = Vec::with_capacity(bound_sources.len());
    for src in bound_sources {
        match src {
            BoundSource::Data(ds) => owned_sources.push(ds),
            BoundSource::Compiled(call) => {
                let buf = execute_compiled_call(&call, exec_cfg)?;
                owned_sources.push(DataSource::Owned(Arc::new(buf)));
            }
        }
    }

    let inputs: HashMap<String, RuntimeValue<'_>> = owned_sources
        .iter()
        .enumerate()
        .map(|(i, src)| (format!("__src_{i}"), RuntimeValue::Raster(src.as_view())))
        .collect();

    execute_compiled(&compiled, &inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ir::semantic::{GraphNode, RasterOp};

    #[test]
    fn shared_expression_computes_properly() -> Result<()> {
        let dem = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0], (2, 2)).unwrap();
        let bias = Raster::from_slice(&[1.0, 1.0, 2.0, 2.0], (2, 2)).unwrap();

        let s = &dem * 2.0 + &bias;
        let out = (&s * &s).compute()?;
        assert_eq!(
            out.as_buffer().unwrap().values,
            vec![9.0, 25.0, 64.0, 100.0]
        );
        Ok(())
    }

    #[test]
    fn shared_expression_emits_single_producer_node() {
        let dem = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0], (2, 2)).unwrap();
        let bias = Raster::from_slice(&[10.0, 20.0, 30.0, 40.0], (2, 2)).unwrap();

        let s = &dem * 2.0 + &bias;
        let out = &s * &s;

        let (graph, bound_sources) = bind_with_sources(&out.expr, &HashMap::new());
        graph.validate().unwrap();

        // Only 2 bound inputs (`dem` and `bias`), not 4.
        assert_eq!(bound_sources.len(), 2);

        // Root `s * s` references the exact same producer NodeId twice.
        let root = graph.root.expect("bound graph should have a root");
        match graph.get(root) {
            Some(GraphNode::Raster(RasterOp::Map { inputs, .. })) => {
                assert_eq!(inputs.len(), 2);
                assert_eq!(
                    inputs[0], inputs[1],
                    "expected shared producer node for `s`"
                );
            }
            other => panic!("expected root RasterOp::Map, got {other:?}"),
        }
    }

    #[test]
    fn grid_mismatch_captures_caller_location() {
        let a = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0], (2, 2)).unwrap();
        let b = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2)).unwrap();

        let expected_line = line!() + 1;
        let bad = &a + &b;

        let err = bad.compute().unwrap_err();
        match err {
            PaloverdeError::Validation(report) => {
                assert_eq!(report.errors.len(), 1);
                let span = report.errors[0]
                    .1
                    .span
                    .as_ref()
                    .expect("expected SourceSpan");
                assert_eq!(span.file, file!());
                assert_eq!(span.line, expected_line);
            }
            other => panic!("expected validation error, got {other:?}"),
        }
    }

    #[test]
    fn error_tainting_preserves_root_cause_through_subsequent_ops() {
        let a = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0], (2, 2)).unwrap();
        let b = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2)).unwrap();
        let c = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0], (1, 4)).unwrap();

        let root_line = line!() + 1;
        let bad = &a + &b;
        let downstream = &bad * 2.0 + &c;

        let err = downstream.compute().unwrap_err();
        match err {
            PaloverdeError::Validation(report) => {
                assert_eq!(report.errors.len(), 1);
                let span = report.errors[0]
                    .1
                    .span
                    .as_ref()
                    .expect("expected SourceSpan");
                assert_eq!(span.line, root_line);
            }
            other => panic!("expected validation error, got {other:?}"),
        }
    }

    #[test]
    fn validate_collects_multiple_independent_errors_and_skips_dead_branches() {
        let a = Raster::from_slice(&[0.0; 4], (2, 2)).unwrap();
        let b = Raster::from_slice(&[0.0; 6], (3, 2)).unwrap();
        let c = Raster::from_slice(&[0.0; 4], (2, 2)).unwrap();
        let d = Raster::from_slice(&[0.0; 6], (3, 2)).unwrap();

        let _dead = &a + &b;

        let line1 = line!() + 1;
        let left = &a + &b;
        let line2 = line!() + 1;
        let right = &c + &d;
        let combined = &left + &right;

        let report = combined.validate().unwrap_err();
        assert_eq!(report.errors.len(), 2);

        let lines: Vec<u32> = report
            .errors
            .iter()
            .map(|(_, err)| err.span.as_ref().expect("expected SourceSpan").line)
            .collect();
        assert!(
            lines.contains(&line1),
            "missing line1 ({line1}) in {lines:?}"
        );
        assert!(
            lines.contains(&line2),
            "missing line2 ({line2}) in {lines:?}"
        );
    }

    #[test]
    fn exec_config_default_and_build_config_math_mode() -> Result<()> {
        use crate::ir::semantic::MathMode;

        let exec_cfg = ExecConfig::default();
        assert_eq!(exec_cfg.tile_size, (64, 64));
        assert_eq!(exec_cfg.threads, None);
        assert_eq!(exec_cfg.memory_limit, None);

        let dem = Raster::from_slice(&[1.0, 2.0, 3.0, 4.0], (2, 2))?;
        let expr = &dem * 2.0;

        let strict_out = expr.compute_with_config(
            &BuildConfig {
                math_mode: MathMode::Strict,
            },
            &exec_cfg,
        )?;
        let fast_out = expr.compute_with_config(
            &BuildConfig {
                math_mode: MathMode::Fast,
            },
            &ExecConfig {
                tile_size: (32, 32),
                threads: Some(2),
                memory_limit: None,
            },
        )?;

        assert_eq!(
            strict_out.as_buffer().unwrap().values,
            vec![2.0, 4.0, 6.0, 8.0]
        );
        assert_eq!(
            fast_out.as_buffer().unwrap().values,
            vec![2.0, 4.0, 6.0, 8.0]
        );
        Ok(())
    }

    #[test]
    fn from_backing_and_scalar_dtype() -> Result<()> {
        use crate::raster::RasterView;

        #[derive(Debug)]
        struct TestBacking(RasterBuffer);

        impl RasterBacking for TestBacking {
            fn grid(&self) -> GridSpec {
                self.0.grid
            }

            fn as_view(&self) -> RasterView<'_> {
                self.0.as_view()
            }
        }

        let buf = RasterBuffer::row_major_f32(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
        let r = Raster::from_backing(Arc::new(TestBacking(buf)));
        assert_eq!(r.shape(), Some((2, 2)));
        assert!(r.is_materialized());
        assert!(r.is_zero_copy());
        assert_eq!(r.as_view().unwrap().values, &[1.0, 2.0, 3.0, 4.0]);

        let materialized = r.compute()?;
        assert!(materialized.is_materialized());
        assert!(materialized.is_zero_copy());
        assert_eq!(
            materialized.as_view().unwrap().values,
            &[1.0, 2.0, 3.0, 4.0]
        );

        let s = Scalar::constant(3.0);
        assert_eq!(s.dtype(), DataType::F32);

        let out = (r * s).compute()?;
        assert!(out.is_materialized());
        assert!(!out.is_zero_copy());
        assert_eq!(
            out.as_buffer().unwrap().as_f32_slice()?,
            &[3.0, 6.0, 9.0, 12.0]
        );
        Ok(())
    }

    #[test]
    fn custom_span_and_single_validation_prefix() {
        let a = Raster::from_slice(&[0.0; 4], (2, 2))
            .unwrap()
            .with_name("dem");
        let b = Raster::from_slice(&[0.0; 6], (3, 2))
            .unwrap()
            .with_name("bias");

        let bad = a.combine_with_span(
            &b,
            |x, y| x + y,
            Some(SourceSpan::new("pipeline.py".to_string(), 42, 0)),
        );
        let msg = bad.compute().unwrap_err().to_string();
        assert!(msg.starts_with("validation failed: grid mismatch between 'dem'"));
        assert!(msg.contains("'bias'"));
        assert!(!msg.contains("validation failed: validation failed"));
        assert!(msg.contains("at pipeline.py:42)"));
    }
}
