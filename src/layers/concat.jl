@doc raw"""
    ConcatLayer(layers...)

A layer that evaluates one or more parallel branches (`AbstractLayer` or [`Chain`](@ref)) on the
same input vector ``x \in \mathbb{R}^M`` and concatenates their outputs in order into a vector of
length ``N = \sum_k \mathrm{output\_dimension}(\mathrm{layers}_k)``, promoting element types across
branches.

Every branch must share the same input dimension `M` and no branch may be an empty [`Chain`](@ref).
The constructor throws an `ArgumentError` for zero branches or an empty `Chain` branch, and a
`DimensionMismatch` when two branches disagree on `input_dimension`; the layer throws a
`DimensionMismatch` for an input whose length is not `M`.

When every branch is parameterless, [`parameterlength`](@ref) returns `0`,
[`initialparameters`](@ref) returns `NamedTuple()`, and `update!` is a no-op returning `nothing`.
When at least one branch carries parameters, [`initialparameters`](@ref) returns a `NamedTuple`
keyed `:L1, :L2, …` holding each branch's parameters, and `update!` updates every branch in place.

# Examples

```jldoctest
julia> c = ConcatLayer(PolynomialLayer(2, 1), FixedLinear([-1 1]));

julia> c([2.0, 5.0], NamedTuple())
3-element Vector{Float64}:
 2.0
 5.0
 3.0
```
"""
struct ConcatLayer{M, N, LT <: Tuple} <: AbstractExplicitLayer{M, N}
    layers::LT

    function ConcatLayer{M, N, LT}(layers::LT) where {M, N, LT <: Tuple}
        m, n = _concat_dims(layers)
        M === m && N === n || throw(DimensionMismatch(
            "ConcatLayer type parameters ($M, $N) do not match branch dimensions ($m, $n)"))
        return new{M, N, LT}(layers)
    end
end

function _concat_dims(ls::Tuple)
    isempty(ls) && throw(ArgumentError("ConcatLayer needs at least one layer"))
    for (k, l) in enumerate(ls)
        l isa Union{AbstractLayer, Chain} || throw(ArgumentError(
            "ConcatLayer branch $k must be an AbstractLayer or Chain, got $(typeof(l))"))
        l isa Chain && isempty(layers(l)) &&
            throw(ArgumentError("ConcatLayer branch $k is an empty Chain"))
    end
    m = Int(input_dimension(ls[1]))
    for k in 2:length(ls)
        mk = Int(input_dimension(ls[k]))
        mk == m || throw(DimensionMismatch(
            "ConcatLayer: branch 1 has input dimension $m, branch $k has input dimension $mk"))
    end
    n = sum(l -> Int(output_dimension(l)), ls)
    return (m, n)
end

function ConcatLayer(layers::Union{AbstractLayer, Chain}...)
    m, n = _concat_dims(layers)
    return ConcatLayer{m, n, typeof(layers)}(layers)
end

@inline layers(c::ConcatLayer) = c.layers

@generated _branchkeys(::ConcatLayer{M, N, LT}) where {M, N, LT} = ntuple(
    i -> Symbol("L", i), fieldcount(LT))

_empty_params(::AbstractLayer) = NamedTuple()
_empty_params(c::Chain) = NamedTuple{_layerkeys(c)}(map(_empty_params, layers(c)))

_has_no_params(p::NamedTuple) = all(_has_no_params, values(p))
_has_no_params(p::NetworkParameters) = _has_no_params(params(p))
_has_no_params(::Any) = false

function (layer::ConcatLayer{M})(x::AbstractVector, ps::NamedTuple) where {M}
    length(x) == M || throw(DimensionMismatch(
        "ConcatLayer expects an input of length $M, got $(length(x))"))
    bps = if isempty(ps)
        nparams = parameterlength(layer)
        nparams == 0 || throw(ArgumentError(
            "ConcatLayer with $nparams parameters cannot be evaluated with empty parameters"))
        map(_empty_params, layer.layers)
    else
        length(ps) == length(layer.layers) || throw(ArgumentError(
            "ConcatLayer expects $(length(layer.layers)) branch parameter entries, got $(length(ps))"))
        values(ps)
    end
    ys = map((l, p) -> l(x, p), layer.layers, bps)
    return vcat(ys...)
end

function initialparameters(rng::AbstractRNG, init::Initializer, layer::ConcatLayer,
        backend::NeuralNetworkBackend, ::Type{T}; kwargs...) where {T}
    vals = map(l -> initialparameters(rng, init, l, backend, T; kwargs...), layer.layers)
    all(_has_no_params, vals) && return NamedTuple()
    return NamedTuple{_branchkeys(layer)}(vals)
end

parameterlength(layer::ConcatLayer) = sum(parameterlength, layer.layers)

_update_branch!(l::AbstractLayer, θ, dθ, η::AbstractFloat) = update!(l, θ, dθ, η)
function _update_branch!(
        c::Chain, θ::NetworkParameters, dθ::NetworkParameters, η::AbstractFloat)
    return update!(c, θ, dθ, η)
end
function _update_branch!(c::Chain, θ::NamedTuple, dθ::NamedTuple, η::AbstractFloat)
    return update!(c, values(θ), values(dθ), η)
end

function update!(layer::ConcatLayer, θ::NamedTuple, dθ::NamedTuple, η::AbstractFloat)
    if isempty(θ) && isempty(dθ) && parameterlength(layer) == 0
        return nothing
    end
    length(θ) == length(layer.layers) || throw(ArgumentError(
        "ConcatLayer update! expects $(length(layer.layers)) branch parameter entries, got $(length(θ))"))
    length(dθ) == length(layer.layers) || throw(ArgumentError(
        "ConcatLayer update! expects $(length(layer.layers)) branch gradient entries, got $(length(dθ))"))
    for (l, bθ, bdθ) in zip(layer.layers, values(θ), values(dθ))
        _update_branch!(l, bθ, bdθ, η)
    end
    return nothing
end

Base.:(==)(a::ConcatLayer, b::ConcatLayer) = a.layers == b.layers

Base.isequal(a::ConcatLayer, b::ConcatLayer) = isequal(a.layers, b.layers)

Base.hash(l::ConcatLayer, h::UInt) = hash(l.layers, hash(:ConcatLayer, h))
