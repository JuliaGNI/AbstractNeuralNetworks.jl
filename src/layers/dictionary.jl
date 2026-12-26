@doc raw"""
    DictionaryLayer(m, ops::Tuple; channels = nothing)

A layer without parameters that applies one function of a dictionary to one input each: output
`k` is `ops[k](x[channels[k]])`. Each op is any callable of one argument, an `Activation`
included. The output dimension is `length(ops)`, and the element type of the
output is the promoted type of the op results, not `eltype(x)`: `exp` of an `Int` input gives a
`Float64`.

With `channels = nothing`, op `k` reads input `k` when `m == length(ops)`, and every op reads
``x_1`` when `m == 1`. An explicit `channels` has `length(ops)` entries, each a non-`Bool`
integer in `1:m`. The constructor throws an `ArgumentError` for an empty `ops`, for
`channels = nothing` with any other `m`, and for an explicit `channels` of another length or
with an entry that is a `Bool` or not an integer in `1:m`; the layer throws a
`DimensionMismatch` for an input whose length is not `m`. The parameters are `NamedTuple()`.

# Examples

```jldoctest
julia> DictionaryLayer(2, (exp, sin, cos); channels = (1, 2, 2))([0.0, 0.0], NamedTuple())
3-element Vector{Float64}:
 1.0
 0.0
 1.0
```
"""
struct DictionaryLayer{M, N, OPS <: Tuple} <: AbstractExplicitLayer{M, N}
    ops::OPS
    channels::NTuple{N, Int}
end

function DictionaryLayer(m::Integer, ops::Tuple; channels = nothing)
    n = length(ops)
    n ≥ 1 || throw(ArgumentError("DictionaryLayer needs at least one op"))
    _channels = if channels === nothing
        if m == n
            ntuple(identity, n)
        elseif m == 1
            ntuple(_ -> 1, n)
        else
            throw(ArgumentError("DictionaryLayer needs `channels` when the input dimension " *
                                "$m is neither 1 nor the number of ops $n"))
        end
    else
        _check_channels(channels, n)
        all(c -> c ≤ m, channels) ||
            throw(ArgumentError("DictionaryLayer needs every channel in 1:$m"))
        NTuple{n, Int}(channels)
    end
    return DictionaryLayer{Int(m), n, typeof(ops)}(ops, _channels)
end

# Check explicit `channels` as given, before a conversion or a `maximum` acts on them: one entry
# per op, each a non-`Bool` integer of at least 1. The bound by the input dimension is the
# caller's.
function _check_channels(channels, n::Integer)
    length(channels) == n || throw(ArgumentError(
        "DictionaryLayer needs one channel per op: $(length(channels)) channels, $n ops"))
    all(c -> c isa Integer && !(c isa Bool) && c ≥ 1, channels) || throw(ArgumentError(
        "DictionaryLayer needs every channel to be an integer ≥ 1 (not Bool), got $(channels)"))
    return channels
end

function (layer::DictionaryLayer{M})(x::AbstractVector, ps::NamedTuple) where {M}
    length(x) == M || throw(DimensionMismatch(
        "DictionaryLayer expects an input of length $M, got $(length(x))"))
    # `[a, b, …]` promotes the op results to one element type.
    return [map((op, c) -> op(x[c]), layer.ops, layer.channels)...]
end

function initialparameters(::AbstractRNG, ::Initializer, ::DictionaryLayer,
        ::NeuralNetworkBackend, ::Type{T}; kwargs...) where {T}
    return NamedTuple()
end

parameterlength(::DictionaryLayer) = 0

update!(::DictionaryLayer, ::NamedTuple, ::NamedTuple, ::AbstractFloat) = nothing
