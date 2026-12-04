# Architecture

`paloverde` compiles high-level raster expressions into native machine code through a staged compiler pipeline implemented in `paloverde-core`:

```text
ir::ast::Expr
  ──▶ bind::bind()               ──▶ ir::semantic::Graph        (bound & deferred-validated)
  ──▶ optimize::optimize()       ──▶ ir::semantic::Graph        (bounded egglog rewrites)
  ──▶ lower::lower()             ──▶ ir::physical::PhysicalPlan (fused SSA segments)
  ──▶ compile::CraneliftBackend  ──▶ compile::CompiledPlan      (native JIT code)
  ──▶ execute::execute_compiled()                               (zero-copy execution)
```

## Pipeline Stages

1. **Bind (`bind`)**: Resolves raster and scalar references and validates grid shapes and types.
2. **Optimize (`optimize`)**: Applies bounded e-graph rewrites via `egglog` to simplify algebraic expressions.
3. **Lower (`lower`)**: Lowers the semantic graph into fused SSA segments (`PhysicalPlan`) to eliminate intermediate buffer allocations.
4. **Compile (`compile`)**: Generates native machine code via Cranelift (`CraneliftBackend`).
5. **Execute (`execute`)**: Runs the compiled plan directly over borrowed buffers (zero-copy for C-contiguous NumPy arrays in Python).
