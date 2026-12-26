- **Parameterless `FixedLinear` and parallel `ConcatLayer` layers.** `FixedLinear(W; b = nothing)`
  applies a fixed linear or affine map `W * x` (or `W * x + b`) with zero trainable parameters
  (`parameterlength == 0`, `initialparameters === NamedTuple()`, `update! === nothing`), copying
  `W` and `b` at construction and keeping their element types so integer weights preserve
  `Float32` inputs without promoting to `Float64`. `ConcatLayer(layers...)` evaluates one or more
  `AbstractLayer` or `Chain` branches on the same input vector and concatenates their outputs in
  order, returning `NamedTuple()` from `initialparameters` when every branch is keyless
  (`PolynomialLayer`, `ProductLayer`, `DictionaryLayer`, `FixedLinear`, or nested
  `Chain`/`ConcatLayer` of them) and per-branch parameters keyed `:L1, :L2, …` (matched by key in
  evaluation and `update!`) when any branch requires parameter keys. Both layers
  subtype `AbstractExplicitLayer{M, N}`, implement value equality and `hash`, evaluate on
  `Float32`, `Float64`, `ForwardDiff.Dual` and `Symbolics.Num`, and compose inside
  `NestedSymbolicChain` and `parameter_partition`. The package gains no dependency.
