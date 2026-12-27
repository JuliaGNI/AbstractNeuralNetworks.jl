@doc raw"""
    ConcatLayer(layers...)

A layer that evaluates one or more parallel branches (`AbstractLayer` or [`Chain`](@ref)) on the
same input vector ``x \in \mathbb{R}^M`` and concatenates their outputs in order into a vector of
length ``N = \sum_k \mathrm{output\_dimension}(\mathrm{layers}_k)``, promoting element types across
branches.

Every branch must share the same input dimension `M` and no branch may be or contain an empty
[`Chain`](@ref). The constructor throws an `ArgumentError` for zero branches or an empty `Chain`
(including a nested one), and a `DimensionMismatch` when two branches disagree on
`input_dimension`; the layer throws a `DimensionMismatch` for an input whose length is not `M`.

`parameterlength` returns the sum of branch parameter counts. When every branch has no parameter
keys (`PolynomialLayer`, `ProductLayer`, `DictionaryLayer`, `FixedLinear`, or a `Chain` or
`ConcatLayer` built only from them), [`initialparameters`](@ref) returns `NamedTuple()`, the layer
accepts `NamedTuple()` at evaluation, and `update!` with empty `NamedTuple()` arguments is a no-op
returning `nothing`. Otherwise — including branches with zero-length parameter arrays such as
`Linear(2, 0)` or `MaskedAffine(falses(2, 2); use_bias = false)` — [`initialparameters`](@ref)
returns a `NamedTuple` keyed `:L1, :L2, …` holding each branch's parameters, evaluation and
`update!` match branches by those keys and throw an `ArgumentError` on empty, missing, or unknown
keys, and `update!` updates every branch in place.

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

    function ConcatLayer(layers::Union{AbstractLayer, Chain}...)
        m, n = _concat_dims(layers)
        return new{m, n, typeof(layers)}(layers)
    end
end

function _validate_chain_branch(c::Chain, k::Int, nested::Bool)
    ls = layers(c)
    if isempty(ls)
        msg = nested ? "ConcatLayer branch $k contains an empty Chain" :
              "ConcatLayer branch $k is an empty Chain"
        throw(ArgumentError(msg))
    end
    for sub in ls
        if sub isa Chain
            _validate_chain_branch(sub, k, true)
        elseif !(sub isa AbstractLayer)
            throw(ArgumentError(
                "ConcatLayer branch $k contains an invalid layer of type $(typeof(sub))"))
        end
    end
    return nothing
end

function _concat_dims(ls::Tuple)
    isempty(ls) && throw(ArgumentError("ConcatLayer needs at least one layer"))
    for (k, l) in enumerate(ls)
        if l isa Chain
            _validate_chain_branch(l, k, false)
        elseif !(l isa AbstractLayer)
            throw(ArgumentError(
                "ConcatLayer branch $k must be an AbstractLayer or Chain, got $(typeof(l))"))
        end
    end
    m = Int(input_dimension(ls[1]))
    for k in 2:length(ls)
        mk = Int(input_dimension(ls[k]))
        mk == m || throw(DimensionMismatch(
            "ConcatLayer: branch 1 has input dimension $m, branch $k has input dimension $mk"))
    end
    n = 0
    for (k, l) in enumerate(ls)
        nk = Int(output_dimension(l))
        nk ≥ 0 || throw(ArgumentError(
            "ConcatLayer branch $k has negative output dimension $nk"))
        n = Base.Checked.checked_add(n, nk)
    end
    return (m, n)
end

@inline layers(c::ConcatLayer) = c.layers

@generated _branchkeys(::ConcatLayer{M, N, LT}) where {M, N, LT} = ntuple(
    i -> Symbol("L", i), fieldcount(LT))

_empty_params(::AbstractLayer) = NamedTuple()
_empty_params(c::Chain) = NamedTuple{_layerkeys(c)}(map(_empty_params, layers(c)))

function _has_empty_params(::Union{
        PolynomialLayer, ProductLayer, DictionaryLayer, FixedLinear})
    true
end
_has_empty_params(c::Chain) = all(_has_empty_params, layers(c))
_has_empty_params(c::ConcatLayer) = all(_has_empty_params, layers(c))
_has_empty_params(::AbstractLayer) = false

function _check_named_tuple_keys(::Val{KS}, ps::NamedTuple{PK},
        role::AbstractString) where {KS, PK}
    if length(PK) != length(KS) || !all(k -> k in PK, KS)
        throw(ArgumentError(
            "ConcatLayer expects $role keys $KS, got $PK"))
    end
    return nothing
end

function _extract_named_tuple(ks::Val{KS}, ps::NamedTuple,
        role::AbstractString) where {KS}
    _check_named_tuple_keys(ks, ps, role)
    return values(NamedTuple{KS}(ps))
end

function (layer::ConcatLayer{M})(x::AbstractVector, ps::NamedTuple) where {M}
    length(x) == M || throw(DimensionMismatch(
        "ConcatLayer expects an input of length $M, got $(length(x))"))
    bps = if isempty(ps)
        _has_empty_params(layer) || throw(ArgumentError(
            "ConcatLayer has branches that require parameter keys and cannot be evaluated with empty parameters"))
        map(_empty_params, layer.layers)
    else
        _extract_named_tuple(Val(_branchkeys(layer)), ps, "branch parameter")
    end
    ys = map((l, p) -> l(x, p), layer.layers, bps)
    return vcat(ys...)
end

function initialparameters(rng::AbstractRNG, init::Initializer, layer::ConcatLayer,
        backend::NeuralNetworkBackend, ::Type{T}; kwargs...) where {T}
    _has_empty_params(layer) && return NamedTuple()
    vals = map(l -> initialparameters(rng, init, l, backend, T; kwargs...), layer.layers)
    return NamedTuple{_branchkeys(layer)}(vals)
end

parameterlength(layer::ConcatLayer) = sum(parameterlength, layer.layers)

_unwrap_branch_params(p::NetworkParameters) = params(p)
_unwrap_branch_params(p::NamedTuple) = p

@generated function _prepare_branches(ls::Tuple, bθs::Tuple, bdθs::Tuple)
    K = fieldcount(ls)
    exprs = [:(_prepare_update(ls[$i], bθs[$i], bdθs[$i])) for i in 1:K]
    return :(tuple($(exprs...)))
end

_leaf_param_keys(::Dense{M, N, true}) where {M, N} = Val((:W, :b))
_leaf_param_keys(::Dense{M, N, false}) where {M, N} = Val((:W,))
_leaf_param_keys(::MaskedAffine{M, N, true}) where {M, N} = Val((:w, :b))
_leaf_param_keys(::MaskedAffine{M, N, false}) where {M, N} = Val((:w,))

function _prepare_update(::AbstractLayer, θ, dθ)
    throw(ArgumentError(
        "ConcatLayer expects NamedTuple parameters and gradients in update!"))
end

function _prepare_update(::Chain, θ, dθ)
    throw(ArgumentError(
        "ConcatLayer expects NamedTuple or NetworkParameters for Chain branches in update!"))
end

function _prepare_update(::AbstractLayer, θ::NamedTuple{TK},
        dθ::NamedTuple{DK}) where {TK, DK}
    all(k -> k in DK, TK) || throw(ArgumentError(
        "ConcatLayer expects update! leaf gradient keys $TK, got $DK"))
    return θ => dθ
end

function _prepare_update(
        layer::Union{Dense, MaskedAffine}, θ::NamedTuple, dθ::NamedTuple)
    ks = _leaf_param_keys(layer)
    _check_named_tuple_keys(ks, θ, "update! leaf parameter")
    _check_named_tuple_keys(ks, dθ, "update! leaf gradient")
    return θ => dθ
end

function _prepare_update(layer::ConcatLayer, θ::NamedTuple, dθ::NamedTuple)
    if isempty(θ) && isempty(dθ)
        _has_empty_params(layer) && return nothing
        throw(ArgumentError(
            "ConcatLayer has branches that require parameter keys and cannot run update! with empty parameters"))
    end
    ks = Val(_branchkeys(layer))
    bθs = _extract_named_tuple(ks, θ, "update! branch parameter")
    bdθs = _extract_named_tuple(ks, dθ, "update! branch gradient")
    return _prepare_branches(layer.layers, bθs, bdθs)
end

function _prepare_update(
        c::Chain, θ::Union{NetworkParameters, NamedTuple},
        dθ::Union{NetworkParameters, NamedTuple})
    ks = Val(_layerkeys(c))
    bθs = _extract_named_tuple(ks, _unwrap_branch_params(θ), "update! Chain parameter")
    bdθs = _extract_named_tuple(ks, _unwrap_branch_params(dθ), "update! Chain gradient")
    return _prepare_branches(layers(c), bθs, bdθs)
end

@generated function _apply_branches!(ls::Tuple, prepared::Tuple, η::AbstractFloat)
    K = fieldcount(ls)
    calls = [:(_apply_update!(ls[$i], prepared[$i], η)) for i in 1:K]
    push!(calls, :(return nothing))
    return Expr(:block, calls...)
end

function _apply_update!(l::AbstractLayer, p::Pair, η::AbstractFloat)
    update!(l, p.first, p.second, η)
end
_apply_update!(::ConcatLayer, ::Nothing, ::AbstractFloat) = nothing
function _apply_update!(layer::ConcatLayer, prepared::Tuple, η::AbstractFloat)
    _apply_branches!(layer.layers, prepared, η)
    return nothing
end
function _apply_update!(c::Chain, prepared::Tuple, η::AbstractFloat)
    _apply_branches!(layers(c), prepared, η)
    return nothing
end

function update!(layer::ConcatLayer, θ::NamedTuple, dθ::NamedTuple, η::AbstractFloat)
    prepared = _prepare_update(layer, θ, dθ)
    _apply_update!(layer, prepared, η)
    return nothing
end

Base.:(==)(a::ConcatLayer, b::ConcatLayer) = a.layers == b.layers

Base.isequal(a::ConcatLayer, b::ConcatLayer) = isequal(a.layers, b.layers)

Base.hash(l::ConcatLayer, h::UInt) = hash(l.layers, hash(:ConcatLayer, h))
