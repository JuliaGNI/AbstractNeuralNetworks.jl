@doc raw"""
    PolynomialLayer(m, degree; include_constant = false)

A layer without parameters that maps ``x \in \mathbb{R}^m`` to the vector of all its monomials
``x^e = \prod_j x_j^{e_j}`` of total degree ``1 \le |e| \le`` `degree`, and of degree ``0``, the
constant `one`, as the first output when `include_constant` is `true`.

The monomials are ordered by total degree and, within one degree, by the exponent vector ``e`` in
decreasing lexicographic order, so ``x_1`` comes before ``x_2``: for `m = 2` and `degree = 2` the
output is ``(x_1, x_2, x_1^2, x_1 x_2, x_2^2)``. The output dimension is
`binomial(m + degree, degree) - 1`, plus one with the constant.

Only the factors with a positive exponent enter a monomial, so a `NaN` or `Inf` in ``x_j``
reaches exactly the monomials that hold ``x_j``. The constructor throws an `ArgumentError` unless
`m ≥ 1` and `degree ≥ 1`; the layer throws a `DimensionMismatch` for an input whose length is
not `m`. The parameters are `NamedTuple()`.

# Examples

```jldoctest
julia> PolynomialLayer(2, 2)([2.0, 3.0], NamedTuple())
5-element Vector{Float64}:
 2.0
 3.0
 4.0
 6.0
 9.0
```
"""
struct PolynomialLayer{M, N} <: AbstractExplicitLayer{M, N}
    exponents::Vector{NTuple{M, Int}}
end

function PolynomialLayer(m::Integer, degree::Integer; include_constant::Bool = false)
    m ≥ 1 || throw(ArgumentError("PolynomialLayer needs m ≥ 1 inputs, got m = $m"))
    degree ≥ 1 ||
        throw(ArgumentError("PolynomialLayer needs a degree ≥ 1, got degree = $degree"))
    lowest = include_constant ? 0 : 1
    exponents = [e
                 for e in Iterators.product(ntuple(_ -> 0:degree, m)...)
                 if lowest ≤ sum(e) ≤ degree]
    # By total degree, then decreasing lexicographic order of `e`, so `x_1` precedes `x_2`.
    sort!(exponents; by = e -> (sum(e), map(-, e)))
    return PolynomialLayer{Int(m), length(exponents)}(exponents)
end

# The product of the factors with a positive exponent; the empty product of the constant is `one`.
function _monomial(x::AbstractVector, e::NTuple)
    return foldl((v, j) -> v * x[j]^e[j], (j for j in eachindex(e) if e[j] > 0);
        init = one(first(x)))
end

function (layer::PolynomialLayer{M})(x::AbstractVector, ps::NamedTuple) where {M}
    length(x) == M || throw(DimensionMismatch(
        "PolynomialLayer expects an input of length $M, got $(length(x))"))
    return [_monomial(x, e) for e in layer.exponents]
end

function initialparameters(::AbstractRNG, ::Initializer, ::PolynomialLayer,
        ::NeuralNetworkBackend, ::Type{T}; kwargs...) where {T}
    return NamedTuple()
end

parameterlength(::PolynomialLayer) = 0
