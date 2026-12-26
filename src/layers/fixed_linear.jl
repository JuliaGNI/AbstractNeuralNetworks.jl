@doc raw"""
    FixedLinear(W::AbstractMatrix; b = nothing)

A layer without trainable parameters that applies a fixed linear or affine map
``y = W x`` (or ``y = W x + b`` when `b !== nothing`) from ``\mathbb{R}^M`` to
``\mathbb{R}^N``, where `(N, M) = size(W)`.

The layer copies `W` (and `b` when given) at construction and preserves their element types so
that integer weights such as a finite-difference matrix `[-1 1]` keep `Float32` inputs in
`Vector{Float32}` without promoting to `Float64`. Evaluation computes `W * x` (plus `b`) using
the stored matrix type's multiplication rules: for dense matrices, `NaN` and `±Inf` entries in `x`
propagate across every row under IEEE arithmetic (including exact zero entries, where `0 * NaN`
and `0 * Inf` yield `NaN`), whereas structured or sparse matrices may skip implicit zero entries.

The constructor throws an `ArgumentError` for an empty `W` and a `DimensionMismatch` when `b`
does not have length `N`; the layer throws a `DimensionMismatch` for an input whose length is
not `M`. The parameters are `NamedTuple()`, `parameterlength` returns `0`, and `update!`
is a no-op returning `nothing`.

# Examples

```jldoctest
julia> FixedLinear([-1 1])([2.0, 5.0], NamedTuple())
1-element Vector{Float64}:
 3.0

julia> FixedLinear([1.0 2.0; 3.0 4.0]; b = [0.5, -0.5])([2.0, 3.0], NamedTuple())
2-element Vector{Float64}:
  8.5
 17.5
```
"""
struct FixedLinear{M, N, WT <: AbstractMatrix, BT <: Union{Nothing, AbstractVector}} <:
       AbstractExplicitLayer{M, N}
    W::WT
    b::BT

    function FixedLinear{M, N, WT, BT}(W::WT,
            b::BT) where {
            M, N, WT <: AbstractMatrix, BT <: Union{Nothing, AbstractVector}}
        _check_fixed_linear_args(M, N, W, b)
        W_copy = copy(W)
        b_copy = b === nothing ? nothing : copy(b)
        return new{M, N, WT, BT}(W_copy, b_copy)
    end

    function FixedLinear(W::AbstractMatrix; b::Union{Nothing, AbstractVector} = nothing)
        n, m = size(W)
        _check_fixed_linear_args(m, n, W, b)
        W_copy = copy(W)
        b_copy = b === nothing ? nothing : copy(b)
        return new{m, n, typeof(W_copy), typeof(b_copy)}(W_copy, b_copy)
    end
end

function _check_fixed_linear_args(
        M, N, W::AbstractMatrix, b::Union{Nothing, AbstractVector})
    isempty(W) && throw(ArgumentError(
        "FixedLinear needs a nonempty weight matrix, got size $(size(W))"))
    M isa Int && N isa Int && M ≥ 1 && N ≥ 1 ||
        throw(ArgumentError("FixedLinear needs positive integer dimensions, got ($M, $N)"))
    Base.require_one_based_indexing(W)
    size(W) == (N, M) || throw(DimensionMismatch(
        "FixedLinear weight matrix has size $(size(W)), expected $((N, M))"))
    if b !== nothing
        Base.require_one_based_indexing(b)
        length(b) == N || throw(DimensionMismatch(
            "FixedLinear expects a bias vector of length $N, got $(length(b))"))
    end
    return nothing
end

function (layer::FixedLinear{M})(x::AbstractVector, ps::NamedTuple) where {M}
    length(x) == M || throw(DimensionMismatch(
        "FixedLinear expects an input of length $M, got $(length(x))"))
    y = layer.W * x
    return layer.b === nothing ? y : y + layer.b
end

function initialparameters(::AbstractRNG, ::Initializer, ::FixedLinear,
        ::NeuralNetworkBackend, ::Type{T}; kwargs...) where {T}
    return NamedTuple()
end

parameterlength(::FixedLinear) = 0

update!(::FixedLinear, ::NamedTuple, ::NamedTuple, ::AbstractFloat) = nothing

Base.:(==)(a::FixedLinear, b::FixedLinear) = a.W == b.W && a.b == b.b

Base.isequal(a::FixedLinear, b::FixedLinear) = isequal(a.W, b.W) && isequal(a.b, b.b)

Base.hash(l::FixedLinear, h::UInt) = hash(l.b, hash(l.W, hash(:FixedLinear, h)))
