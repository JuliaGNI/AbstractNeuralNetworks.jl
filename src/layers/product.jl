@doc raw"""
    ProductLayer(m; pairs = nothing)

A layer without parameters that passes its input ``x \in \mathbb{R}^m`` through and appends the
products ``x_i x_j`` of the given `pairs`, in their order:
``(x_1, \ldots, x_m, x_{i_1} x_{j_1}, x_{i_2} x_{j_2}, \ldots)``. The output dimension is
`m + length(pairs)`.

`pairs` is a vector of index pairs `(i, j)`. With `pairs = nothing`, the pairs are every `(i, j)`
with `1 ≤ i < j ≤ m`, in lexicographic order, so the default holds no square; an explicit `(i, i)`
gives the square ``x_i^2``, and an empty vector gives the identity. The constructor throws an
`ArgumentError` unless `m ≥ 1`, `pairs` is a vector of 2-tuples and every index is a non-`Bool`
integer in `1:m`; the layer throws a `DimensionMismatch` for an input whose length is not `m`.
The parameters are `NamedTuple()`.

# Examples

```jldoctest
julia> ProductLayer(3)([2.0, 3.0, 5.0], NamedTuple())
6-element Vector{Float64}:
  2.0
  3.0
  5.0
  6.0
 10.0
 15.0
```
"""
struct ProductLayer{M, N} <: AbstractExplicitLayer{M, N}
    pairs::Vector{Tuple{Int, Int}}
end

function ProductLayer(m::Integer; pairs = nothing)
    m ≥ 1 || throw(ArgumentError("ProductLayer needs m ≥ 1 inputs, got m = $m"))
    _pairs = if pairs === nothing
        [(i, j) for i in 1:m for j in (i + 1):m]
    else
        # Check the shape and the indices as given, so a malformed pair or a non-integer index
        # fails here and not in the conversion.
        pairs isa AbstractVector && all(p -> p isa Tuple{Any, Any}, pairs) ||
            throw(ArgumentError("ProductLayer needs `pairs` as a vector of pairs (i, j)"))
        all(p -> _is_index(p[1], m) && _is_index(p[2], m), pairs) || throw(ArgumentError(
            "ProductLayer needs every index of `pairs` to be an integer in 1:$m (not Bool)"))
        Vector{Tuple{Int, Int}}(pairs)
    end
    return ProductLayer{Int(m), Int(m) + length(_pairs)}(_pairs)
end

_is_index(i, m) = i isa Integer && !(i isa Bool) && 1 ≤ i ≤ m

function (layer::ProductLayer{M})(x::AbstractVector, ps::NamedTuple) where {M}
    length(x) == M || throw(DimensionMismatch(
        "ProductLayer expects an input of length $M, got $(length(x))"))
    pairs = layer.pairs
    return [k ≤ M ? x[k] : x[pairs[k - M][1]] * x[pairs[k - M][2]]
            for k in 1:(M + length(pairs))]
end

function initialparameters(::AbstractRNG, ::Initializer, ::ProductLayer,
        ::NeuralNetworkBackend, ::Type{T}; kwargs...) where {T}
    return NamedTuple()
end

parameterlength(::ProductLayer) = 0

update!(::ProductLayer, ::NamedTuple, ::NamedTuple, ::AbstractFloat) = nothing

function Base.:(==)(a::ProductLayer, b::ProductLayer)
    return input_dimension(a) == input_dimension(b) && a.pairs == b.pairs
end

function Base.hash(l::ProductLayer, h::UInt)
    return hash(l.pairs, hash(input_dimension(l), hash(:ProductLayer, h)))
end
