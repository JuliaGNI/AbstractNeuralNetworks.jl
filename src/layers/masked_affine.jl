@doc raw"""
    MaskedAffine(mask::AbstractMatrix{Bool}; use_bias = true)

An affine layer from ``\mathbb{R}^m`` to ``\mathbb{R}^n``, with `(n, m) = size(mask)`, whose
weight has a free entry only where `mask` is true:
``y_i = b_i + \sum_{j : \mathrm{mask}_{ij}} w_{(i, j)} x_j``.

The parameters are `(w = w, b = b)`, or `(w = w,)` with `use_bias = false`. `w` is a vector of
length `count(mask)`, and `w[k]` is the weight of the `k`-th true entry of `mask` in column-major
order, the order of `findall(mask)`; `b` has length `n`. [`initialparameters`](@ref) fills both
through the initializer in the requested element type.

Only the true entries enter the sum, so an input whose column of `mask` holds no true entry does
not reach the output, also when it is `NaN` or `±Inf`. The constructor throws an `ArgumentError`
for an empty `mask`; the layer throws a `DimensionMismatch` for an input whose length is not `m`.

# Examples

```jldoctest
julia> l = MaskedAffine(Bool[1 0; 1 1]);

julia> l([2.0, 3.0], (w = [1.0, 10.0, 100.0], b = [0.5, 0.0]))
2-element Vector{Float64}:
   2.5
 320.0
```
"""
struct MaskedAffine{M, N, BIAS} <: AbstractExplicitLayer{M, N}
    # the input index of each free weight, in the order of `findall(mask)`
    columns::Vector{Int}
    # for each output, the indices of the free weights of its row
    rows::Vector{Vector{Int}}
end

function MaskedAffine(mask::AbstractMatrix{Bool}; use_bias::Bool = true)
    n, m = size(mask)
    isempty(mask) &&
        throw(ArgumentError("MaskedAffine needs a nonempty mask, got size $((n, m))"))
    entries = findall(mask)
    columns = [I[2] for I in entries]
    rows = [Int[] for _ in 1:n]
    for (k, I) in enumerate(entries)
        push!(rows[I[1]], k)
    end
    return MaskedAffine{m, n, use_bias}(columns, rows)
end

usebias(::MaskedAffine{M, N, BIAS}) where {M, N, BIAS} = BIAS

function (layer::MaskedAffine{M, N})(x::AbstractVector, ps::NamedTuple) where {M, N}
    length(x) == M || throw(DimensionMismatch(
        "MaskedAffine expects an input of length $M, got $(length(x))"))
    w = ps.w
    z = zero(eltype(w)) * zero(first(x))
    return [foldl((acc, k) -> acc + w[k] * x[layer.columns[k]], layer.rows[i];
                init = usebias(layer) ? ps.b[i] + z : z)
            for i in 1:N]
end

function initialparameters(rng::AbstractRNG, init::Initializer, layer::MaskedAffine{M, N},
        backend::NeuralNetworkBackend, ::Type{T}; kwargs...) where {M, N, T}
    w = KernelAbstractions.zeros(backend, T, length(layer.columns))
    init(rng, w)
    usebias(layer) || return (w = w,)
    b = KernelAbstractions.zeros(backend, T, N)
    init(rng, b)
    return (w = w, b = b)
end

function parameterlength(layer::MaskedAffine{M, N}) where {M, N}
    return length(layer.columns) + (usebias(layer) ? N : 0)
end

function update!(::MaskedAffine, θ::NamedTuple, dθ::NamedTuple, η::AbstractFloat)
    for obj in keys(θ)
        θ[obj] .+= η * dθ[obj]
    end
end

function Base.:(==)(a::MaskedAffine, b::MaskedAffine)
    return typeof(a) == typeof(b) && a.columns == b.columns && a.rows == b.rows
end

function Base.hash(l::MaskedAffine, h::UInt)
    return hash(l.rows, hash(l.columns, hash(typeof(l), h)))
end
