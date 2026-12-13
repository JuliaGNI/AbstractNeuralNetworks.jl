"""
    NestedSymbolicChain(layers...)

A model that applies its layers in order, as a [`Chain`](@ref) does, to build a nested symbolic
expression, such as a polynomial, an affine map, a dictionary of elementary functions and a linear
readout. Its parameters and its call are those of `Chain(layers...)`:
[`initialparameters`](@ref) returns a `NetworkParameters` keyed `L1, …, Ln`, `chain(x, ps)` applies
the layers in order, and `parameterlength` is the sum over the layers. [`parameter_partition`](@ref)
splits its flat parameters into the block of a linear readout and the rest.

The constructor throws an `ArgumentError` for no layer, and a `DimensionMismatch` when the
`output_dimension` of a layer differs from the `input_dimension` of the next.

See [`nested_symbolic_pr`](@ref) and [`nested_symbolic_prp`](@ref) for two common forms.
"""
struct NestedSymbolicChain{LT <: Tuple} <: Model
    chain::Chain{LT}

    function NestedSymbolicChain(layers::AbstractLayer...)
        isempty(layers) &&
            throw(ArgumentError("NestedSymbolicChain needs at least one layer"))
        for k in 1:(length(layers) - 1)
            n, m = output_dimension(layers[k]), input_dimension(layers[k + 1])
            n == m ||
                throw(DimensionMismatch("NestedSymbolicChain: layer $k has $n outputs, " *
                                        "layer $(k + 1) has $m inputs"))
        end
        chain = Chain(layers...)
        return new{typeof(layers)}(chain)
    end
end

@inline layers(c::NestedSymbolicChain) = layers(c.chain)

(c::NestedSymbolicChain)(x, ps) = c.chain(x, ps)

function initialparameters(rng::AbstractRNG, init::Initializer, c::NestedSymbolicChain,
        backend::NeuralNetworkBackend, ::Type{T}; kwargs...) where {T}
    return initialparameters(rng, init, c.chain, backend, T; kwargs...)
end

parameterlength(c::NestedSymbolicChain) = parameterlength(c.chain)

function update!(c::NestedSymbolicChain, params::Tuple, grad::Tuple, η::AbstractFloat)
    for (layer, θ, dθ) in zip(layers(c), params, grad)
        update!(layer, θ, dθ, η)
    end
end

Base.:(==)(a::NestedSymbolicChain, b::NestedSymbolicChain) = layers(a) == layers(b)

function Base.hash(c::NestedSymbolicChain, h::UInt)
    return hash(layers(c), hash(:NestedSymbolicChain, h))
end

"""
    nested_symbolic_pr(in_dim, ops; degree = 1, use_bias = true, out_dim = 1,
        readout_bias = false, include_constant = false, channels = nothing, mask = nothing)

A [`NestedSymbolicChain`](@ref) of four layers:

1. `PolynomialLayer(in_dim, degree; include_constant)`, with `n_P` outputs;
2. an affine map from `n_P` to `m` inputs of the dictionary, where `m = length(ops)` without
   `channels` and `maximum(channels)` with it: `Affine(n_P, m)` with `use_bias`, `Linear(n_P, m)`
   without, and `MaskedAffine(mask; use_bias)` when a `mask` of size `m × n_P` is given;
3. `DictionaryLayer(m, ops; channels)`;
4. the readout `Affine(length(ops), out_dim)` with `readout_bias`, else
   `Linear(length(ops), out_dim)`.

It throws a `DimensionMismatch` for a `mask` of another size, and the errors of the layers for
their arguments.
"""
function nested_symbolic_pr(in_dim::Integer, ops::Tuple; degree::Integer = 1,
        use_bias::Bool = true, out_dim::Integer = 1, readout_bias::Bool = false,
        include_constant::Bool = false, channels = nothing, mask = nothing)
    P, A, D = _polynomial_affine_dictionary(
        in_dim, ops, degree, use_bias, include_constant,
        channels, mask)
    return NestedSymbolicChain(P, A, D, _readout(output_dimension(D), out_dim, readout_bias))
end

"""
    nested_symbolic_prp(in_dim, ops; deg1 = 1, deg2 = 2, use_product_only = true,
        use_bias = true, out_dim = 1, readout_bias = false, include_constant = false,
        channels = nothing, mask = nothing, product_pairs = nothing)

A [`NestedSymbolicChain`](@ref) of five layers: the first three layers of
[`nested_symbolic_pr`](@ref) with `degree = deg1`, then

4. `ProductLayer(length(ops); pairs = product_pairs)` when `use_product_only`, the default pairs
   `i < j` when `product_pairs` is `nothing`; else `PolynomialLayer(length(ops), deg2;
   include_constant)`;
5. the readout from the output dimension of that layer to `out_dim`: `Affine` with
   `readout_bias`, else `Linear`.

`product_pairs` acts only with `use_product_only`, and `deg2` only without it. It throws a
`DimensionMismatch` for a `mask` of another size than `m × n_P`, and the errors of the layers for
their arguments.
"""
function nested_symbolic_prp(in_dim::Integer, ops::Tuple; deg1::Integer = 1,
        deg2::Integer = 2, use_product_only::Bool = true, use_bias::Bool = true,
        out_dim::Integer = 1, readout_bias::Bool = false, include_constant::Bool = false,
        channels = nothing, mask = nothing, product_pairs = nothing)
    P, A, D = _polynomial_affine_dictionary(in_dim, ops, deg1, use_bias, include_constant,
        channels, mask)
    Q = use_product_only ? ProductLayer(output_dimension(D); pairs = product_pairs) :
        PolynomialLayer(output_dimension(D), deg2; include_constant)
    return NestedSymbolicChain(
        P, A, D, Q, _readout(output_dimension(Q), out_dim, readout_bias))
end

function _polynomial_affine_dictionary(in_dim, ops, degree, use_bias, include_constant,
        channels, mask)
    P = PolynomialLayer(in_dim, degree; include_constant)
    n_P = output_dimension(P)
    m = channels === nothing ? length(ops) : maximum(_check_channels(channels, length(ops)))
    A = if mask === nothing
        use_bias ? Affine(n_P, m) : Linear(n_P, m)
    else
        size(mask) == (m, n_P) || throw(DimensionMismatch(
            "the mask has size $(size(mask)), the inner affine map needs $((m, n_P))"))
        MaskedAffine(mask; use_bias)
    end
    return P, A, DictionaryLayer(m, ops; channels)
end

_readout(n, out_dim, bias::Bool) = bias ? Affine(n, out_dim) : Linear(n, out_dim)

_is_linear_readout(::AbstractLayer) = false
_is_linear_readout(::Union{Linear, Affine, MaskedAffine}) = true

"""
    parameter_partition(chain::NestedSymbolicChain, ps::NetworkParameters)

Split the flat parameters of `chain` into the block that the output depends on linearly and the
rest. It returns `(; nonlinear, linear)`, two `UnitRange{Int}` of indices into `flatten(ps)` and
`FlatParameters(ps)` of `NeuralNetworkParameters`.

When the last layer is a `Linear`, an `Affine` or a `MaskedAffine`, `linear` is the range of its
parameters, the bias included; for any other last layer, a `Dense` with another activation
included, `linear` is the empty range after the last index. `nonlinear` is every index before
`linear`. It throws an `ArgumentError` when the flat length of `ps` differs from
`parameterlength(chain)`.

# Examples

```jldoctest
julia> c = NestedSymbolicChain(PolynomialLayer(1, 1), Linear(1, 2),
           DictionaryLayer(2, (exp, sin)), Linear(2, 1));

julia> ps = params(NeuralNetwork(c, Float64));

julia> parameter_partition(c, ps)
(nonlinear = 1:2, linear = 3:4)
```
"""
function parameter_partition(chain::NestedSymbolicChain, ps::NetworkParameters)
    layout = parameterlayout(ps)
    n = length(layout)
    n == parameterlength(chain) || throw(ArgumentError(
        "parameter_partition: the parameters have $n entries, the chain has " *
        "$(parameterlength(chain))"))
    nl = length(layers(chain))
    linear = if _is_linear_readout(last(layers(chain)))
        parameterrange(layout.inner.children[Symbol(:L, nl)])
    else
        (n + 1):n
    end
    return (; nonlinear = 1:(first(linear) - 1), linear)
end
