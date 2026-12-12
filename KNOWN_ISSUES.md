# Known issues

### K1 · No test covers `parameterlength(::Dense)`.

- **location:** `src/layers/dense.jl:59`
- **evidence:** the line computes the parameter count of a `Dense` layer. A mutant of that line
  survives every test file.
- **kind:** missing test
- **found:** 2026-09-26

### K2 · The HDF5 extension test catches a broken `save` only by errors.

- **location:** `test/integration/hdf5_ext.jl`
- **evidence:** a mutant that makes `save(::HDF5.H5DataStore, ::NeuralNetwork)` write empty
  parameters is caught by 6 errors (`KeyError: key "L1" not found`) and 2 failures, not by an
  assertion that checks what `save` wrote.
- **kind:** missing test
- **found:** 2026-09-26

### K3 · A comment in `src/chain.jl` names the test file `test/chain_tests.jl`, which is `test/chain.jl`.

- **location:** `src/chain.jl:59`
- **evidence:** the comment above `applychain(layers::Tuple, x, ps::NamedTuple)` reads "Without
  this method, the test in `test/chain_tests.jl` that calls a `Chain` with a bare `NamedTuple`
  fails". `git ls-files test/chain_tests.jl` prints nothing; the test is in `test/chain.jl`.
- **kind:** docs
- **found:** 2026-09-26

### K4 · `initialparameters(…, ::Chain, …)` builds its layer keys at run time, so `NeuralNetwork(model, backend)` does not infer a concrete type.

- **location:** `src/chain.jl:69`
- **evidence:** `keys = Tuple(Symbol("L$(i)") for i in eachindex(model))`.
  `Base.return_types(NeuralNetwork, (Chain{…}, B))` gives
  `NeuralNetwork{…, PT, B} where PT<:NetworkParameters{…}` for `B` = `POCLBackend`, `CPUStatic`
  and a probe `KernelAbstractions.Backend`; the return type of `initialparameters` is not concrete.
- **kind:** defect
- **found:** #65

### K5 · The nested `ForwardDiff` second derivative of `SwishActivation` is `NaN` where `e^{-c|x|}` underflows.

- **location:** `src/activation.jl` `function (σ::SwishActivation)(x::Real)`
- **evidence:** the form `exp(c * m)^γ / (1 + exp(-c * a)^γ)` raises an underflowed `0` to the
  power `γ`, and the second derivative of `u^γ` at `u = 0` holds `0^(γ - 2) = Inf` times `0`.
  `ForwardDiff.derivative(t -> ForwardDiff.derivative(SwishActivation(), t), x)` gives `NaN` at
  `x = ±60f0`, where the `Float64` call gives `-1.81e-50`, and at `±400.0`, where the true value
  is below `floatmin(Float64)`; it gives `-1.0157552f-24` at `±30f0` and `-2.80e-102` at
  `±120.0`. `SiLUActivation` has no power and
  gives a finite value at every point tried. The first derivative is finite for `x ≥ -floatmax(T)/2` (K7).
- **kind:** defect
- **found:** 2026-12-12, a limit of the power-of-two split `β = c γ` that keeps `βx` unrounded

### K7 · The `ForwardDiff` first derivative of `SwishActivation` is `NaN` for `x < -floatmax(T)/2`.

- **location:** `src/activation.jl` `c = convert(typeof(y), c₀)`
- **evidence:** there `y - abs(y)` overflows to `-Inf`. On a `ForwardDiff.Dual`, `c` is a `Dual`
  with zero partials, so the partial of `c * m` holds `0 * (-Inf) = NaN`. With ForwardDiff 1.5.1,
  `ForwardDiff.derivative(SwishActivation(), x)` and `ForwardDiff.derivative(SwishActivation(1.5), x)`
  give `NaN` at `x = -floatmax(T)` and at `prevfloat(-floatmax(T)/2)`, and `0` at
  `-floatmax(T)/2` and `-floatmax(T)/4`, for `T` = `Float32` and `Float64`; the true value is
  about `0`. `SiLUActivation` gives `0` at all four points.
- **kind:** defect
- **found:** 2026-12-12, beside K5; outside the domain of every clause of the abs-exponent form

### K6 · Nested `ForwardDiff` derivatives of order three and higher at exactly `-0.0` are wrong for `SiLUActivation`, `SwishActivation` and `MishActivation`.

- **location:** `src/activation.jl` `function (::SiLUActivation)(x::Real)`
- **evidence:** each form puts `abs` inside an exponent, as `(x - |x|)/2` or `(x + |x|)/2`, so
  that the first and the second derivative at `±0` are exact. A third nested
  `ForwardDiff.derivative` at `-0.0` does not see the cancellation of the `abs` terms: it gives
  `0.5` for SiLU and `2.0` for `SwishActivation()` against `0`, and `-0.736` for Mish against
  `-0.096`; at `+0.0` all three are right.
- **kind:** defect
- **found:** 2026-12-12, a limit of the branch-free form with `abs` in an exponent, which the
  evaluation on `Symbolics.Num` requires
