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

### K6 · Nested `ForwardDiff` derivatives of order three and higher at exactly `-0.0` are wrong for `SiLUActivation`, `SwishActivation` and `MishActivation`.

- **location:** `src/activation.jl` `function (::SiLUActivation)(x::Real)`
- **evidence:** each form puts `abs` only into `e^{-|x|}` and into `(x - |x|)/2`, an exponent of
  SiLU and Swish, or `(x + |x|)/2`, the linear part of Mish's softplus, so that the first and the
  second derivative at `±0` are exact. A third nested
  `ForwardDiff.derivative` at `-0.0` does not see the cancellation of the `abs` terms: it gives
  `0.5` for SiLU and `2.0` for `SwishActivation()` against `0`, and `-0.736` for Mish against
  `-0.096`; at `+0.0` all three are right.
- **kind:** defect
- **found:** 2026-12-12, a limit of the branch-free form with `abs` in an exponent, which the
  evaluation on `Symbolics.Num` requires

### K7 · The nested `ForwardDiff` third derivative of `SwishActivation` is `NaN` where `e^{-c|x|}` underflows, for `β/c < 3`.

- **location:** `src/activation.jl` `function (σ::SwishActivation)(x::Real)`
- **evidence:** the form `exp(c * m)^γ / (1 + exp(-c * a)^γ)` takes `c` as the power of two at or
  below `β/2`, so `γ = β/c` lies in `[2, 4)` and the first and the second derivative of `u^γ` stay
  finite at an underflowed `u = 0`. The third holds `γ(γ - 1)(γ - 2) u^(γ - 3)`, which is `Inf`
  times `0` at `u = 0` for `γ < 3`. Three nested `ForwardDiff.derivative` calls give `NaN` for
  `SwishActivation()` (`γ = 2`) from `|x| = 88.8` in `Float32` and at `x = ±800.0`, and for
  `SwishActivation(2.5)` at `800.0`; they give `0.0` at `700.0`, and `SwishActivation(1.5)`
  (`γ = 3`) and `SiLUActivation` give no `NaN` on 4001 points of `[-200, 200]` in `Float32`.
- **kind:** defect
- **found:** #68, a limit of the power-of-two split `β = c γ` that keeps `βx` unrounded

### K8 · `SwishActivation`, `SnakeActivation` and `GaborActivation` with a user-supplied `Float64` parameter do not compile in a Metal kernel.

- **location:** `src/activation.jl` `function (σ::SwishActivation)(x::Real)`
- **evidence:** each call converts its parameters to the argument's floating type. In a Metal
  kernel the conversion of a stored `Float64` is itself a double operation. Broadcasting
  `SwishActivation(1.5)`, `SnakeActivation(0.5)` or `GaborActivation(3.0, 0.4)` over an
  `MtlArray{Float32}` throws `InvalidIRError` with `Reason: unsupported use of double value`
  (Metal.jl 1.13.0, Julia 1.13.5). A callable struct whose method is `x + Float32(f.p)` with
  `p::Float64` fails the same way. The `Float32` defaults, `SwishActivation(1.5f0)` and the five
  activations without a parameter run over an `MtlArray{Float32}` and agree with the CPU to
  `2.4e-7`; the eight defaults run over an `MtlArray{Float16}` and equal the CPU result.
- **kind:** defect
- **found:** #68

### K9 · `PolynomialLayer` overflows to `Inf` on a finite monomial whose partial product leaves the floating range.

- **location:** `src/layers/polynomial.jl` `function _monomial(`
- **evidence:** the monomial is the product of its factors from `x_1` on, in plain IEEE
  arithmetic. `PolynomialLayer(2, 3)([1e200, 1e-300], NamedTuple())[7]`, the monomial
  `x_1^2 x_2`, is `Inf`; its value is `1e100`. In `Float32`, `[1f20, 1f-30]` gives `Inf32`.
- **kind:** defect
- **found:** 2026-12-13, a limit of the form that the requirement "PolynomialLayer lists the
  monomials in graded lexicographic order" decides: each monomial is the IEEE product of its
  positive-exponent factors in input order. No fixed product order, which evaluates on
  `Symbolics.Num` without a branch, avoids it: each order of `x_1 x_2 x_3` overflows on its first
  pair when that pair holds `1e200` twice and the third factor is `1e-300`, where the monomial is
  `1e100`

### K10 · `DictionaryLayer` and `ProductLayer` accept a `Bool` as an index and read `true` as index 1.

- **location:** `src/layers/dictionary.jl` `function _check_channels(`
- **evidence:** `Bool <: Integer`, so `_check_channels` (`c isa Integer && c ≥ 1`) and
  `src/layers/product.jl` `_is_index(i, m) =` (`i isa Integer && 1 ≤ i ≤ m`) pass it.
  `DictionaryLayer(2, (sin, cos); channels = (true, 2))([0.3, -0.7], NamedTuple())` gives
  `[sin(0.3), cos(-0.7)]`, and `ProductLayer(2; pairs = [(true, 2)])([0.3, -0.7], NamedTuple())`
  gives `[0.3, -0.7, -0.21]`; neither throws `ArgumentError`.
- **kind:** found late
- **found:** 2026-12-13, a limit of the index check that the decision on the ANN2 fix round
  prescribes: an index is valid when `c isa Integer && c ≥ 1` (and `c ≤ m`)
