using AbstractNeuralNetworks
using ForwardDiff
using NeuralNetworkParameters: parameterlayout, flatten, unflatten
using Random
using Symbolics
using Test

include("../helpers/allocations.jl")

# The bound of a value that a few roundings separate from its closed form.
close_to(y, z; k = 4) = all(abs.(y .- z) .<= k * eps(Float64) .* max.(abs.(z), 1))

const NP = NamedTuple()

@testset "PolynomialLayer: monomials and their order" begin
    x1, x2 = 0.3, -0.7
    l = PolynomialLayer(2, 2)
    y = l([x1, x2], NP)
    @test length(y) == 5
    @test close_to(y, [x1, x2, x1 * x1, x1 * x2, x2 * x2])
    @test output_dimension(l) == 5
    @test input_dimension(l) == 2

    lc = PolynomialLayer(2, 2; include_constant = true)
    yc = lc([x1, x2], NP)
    @test close_to(yc, [1, x1, x2, x1 * x1, x1 * x2, x2 * x2])
    @test output_dimension(lc) == 6

    l1 = PolynomialLayer(1, 3)
    y1 = l1([x1], NP)
    @test length(y1) == 3
    @test close_to(y1, [x1, x1 * x1, x1 * x1 * x1])
    @test output_dimension(l1) == 3

    x3 = 1.1
    l3 = PolynomialLayer(3, 2)
    y3 = l3([x1, x2, x3], NP)
    @test close_to(y3,
        [x1, x2, x3, x1 * x1, x1 * x2, x1 * x3, x2 * x2, x2 * x3, x3 * x3])
    @test output_dimension(l3) == 9

    l32 = PolynomialLayer(Int32(2), Int32(2))
    @test l32 isa PolynomialLayer{2, 5}
    @test l32([x1, x2], NP) == y

    for layer in (l, lc, l1, l3)
        @test initialparameters(Xoshiro(0), GlorotUniform(), layer, CPU(), Float64) ===
              NamedTuple()
        @test parameterlength(layer) == 0
    end
end

@testset "PolynomialLayer: refused sizes and non-finite inputs" begin
    @test_throws r"^ArgumentError: PolynomialLayer needs m ≥ 1" PolynomialLayer(0, 1)
    @test_throws r"^ArgumentError: PolynomialLayer needs a degree ≥ 1" PolynomialLayer(2, 0)
    l = PolynomialLayer(2, 2)
    @test_throws r"^DimensionMismatch: PolynomialLayer expects an input of length 2" l(
        [0.3], NP)
    @test_throws r"^DimensionMismatch: PolynomialLayer expects" l([0.3, 0.4, 0.5], NP)

    y = l([0.3, NaN], NP)
    @test y[1] == 0.3
    @test close_to(y[3], 0.3 * 0.3)
    @test all(isnan, y[[2, 4, 5]])

    @test l([Inf, 0.5], NP) == [Inf, 0.5, Inf, Inf, 0.25]
end

# The exponent vectors of `PolynomialLayer`, by brute force: every vector of `0:degree` entries
# with the right total degree, sorted by total degree and then by decreasing lexicographic order.
function reference_exponents(m, degree, include_constant)
    lowest = include_constant ? 0 : 1
    es = [e
          for e in Iterators.product(ntuple(_ -> 0:degree, m)...)
          if lowest ≤ sum(e) ≤ degree]
    return sort!(es; by = e -> (sum(e), map(-, e)))
end

construction_bytes(m, degree) = min_allocated(PolynomialLayer, m, degree)

@testset "PolynomialLayer: exponents built degree by degree" begin
    for m in 1:4, degree in 1:3, include_constant in (false, true)
        l = PolynomialLayer(m, degree; include_constant)
        @test l.exponents == reference_exponents(m, degree, include_constant)
    end
    @test output_dimension(PolynomialLayer(30, 2)) == 495
    @test min_allocated(collect, 1:16) > 0
    @test construction_bytes(12, 2) < 10^6
end

@testset "ProductLayer: default and explicit pairs" begin
    x = [0.3, -0.7, 1.1, 0.4]
    l3 = ProductLayer(3)
    @test output_dimension(l3) == 6
    @test l3(x[1:3], NP) == [x[1], x[2], x[3], x[1] * x[2], x[1] * x[3], x[2] * x[3]]

    l4 = ProductLayer(4; pairs = [(1, 3), (1, 4), (2, 3), (2, 4)])
    @test output_dimension(l4) == 8
    @test l4(x, NP) ==
          [x[1], x[2], x[3], x[4], x[1] * x[3], x[1] * x[4], x[2] * x[3], x[2] * x[4]]

    lsq = ProductLayer(2; pairs = [(2, 2)])
    @test lsq(x[1:2], NP) == [x[1], x[2], x[2] * x[2]]

    l1 = ProductLayer(1)
    @test output_dimension(l1) == 1
    @test l1(x[1:1], NP) == [x[1]]

    l0 = ProductLayer(2; pairs = Tuple{Int, Int}[])
    @test output_dimension(l0) == 2
    @test l0(x[1:2], NP) == x[1:2]

    @test_throws r"^ArgumentError: ProductLayer needs every index" ProductLayer(2;
        pairs = [(1, 3)])
    @test_throws r"^ArgumentError: ProductLayer needs every index" ProductLayer(2;
        pairs = [(0, 1)])
    for pairs in ([(1, 2.5)], [(1.5, 2)], [(1, 0)])
        @test_throws r"^ArgumentError: ProductLayer needs every index" ProductLayer(3; pairs)
    end
    for pairs in ([(true, 2)], [(1, true)], [(false, 2)])
        @test_throws r"^ArgumentError: ProductLayer needs every index of `pairs` to be an integer in 1:2 \(not Bool\)" ProductLayer(
            2; pairs)
    end
    for pairs in ([(1,)], [(1, 2, 3)], [[1, 2]], ((1, 2),))
        @test_throws r"^ArgumentError: ProductLayer needs `pairs` as a vector of pairs" ProductLayer(
            3; pairs)
    end
    @test ProductLayer(Int32(3)) isa ProductLayer{3, 6}
    @test ProductLayer(Int32(3)) isa AbstractNeuralNetworks.AbstractExplicitLayer{3, 6}
    @test_throws r"^ArgumentError: ProductLayer needs m ≥ 1" ProductLayer(0)
    @test_throws r"^DimensionMismatch: ProductLayer expects an input of length 3" l3(x, NP)

    for layer in (l3, l4, lsq, l1, l0)
        @test initialparameters(Xoshiro(0), GlorotUniform(), layer, CPU(), Float64) ===
              NamedTuple()
        @test parameterlength(layer) == 0
    end
end

@testset "DictionaryLayer: routing, element type and refused routings" begin
    l = DictionaryLayer(2, (exp, sin, cos); channels = (1, 2, 2))
    @test output_dimension(l) == 3
    @test input_dimension(l) == 2
    @test l([0.3, -0.7], NP) == [exp(0.3), sin(-0.7), cos(-0.7)]

    σ = SiLUActivation()
    l1 = DictionaryLayer(1, (sin, σ, x -> x^2))
    y1 = l1(Float32[0.4], NP)
    @test y1 isa Vector{Float32}
    @test y1 == [sin(0.4f0), σ(0.4f0), 0.4f0^2]

    l2 = DictionaryLayer(2, (exp, exp))
    y2 = l2([1, 2], NP)
    @test y2 isa Vector{Float64}
    @test y2 == [exp(1), exp(2)]

    @test_throws r"^ArgumentError: DictionaryLayer needs `channels`" DictionaryLayer(3,
        (sin, cos))
    @test_throws r"^ArgumentError: DictionaryLayer needs every channel in 1:2" DictionaryLayer(
        2, (sin,); channels = (3,))
    @test_throws r"^ArgumentError: DictionaryLayer needs every channel to be an integer ≥ 1" DictionaryLayer(
        2, (sin,); channels = (0,))
    for (ops, channels) in (((sin,), (1.5,)), ((sin, cos), (1.5, 2)), ((sin,), (2.0,)))
        @test_throws r"^ArgumentError: DictionaryLayer needs every channel to be an integer ≥ 1" DictionaryLayer(
            2, ops; channels)
    end
    for channels in ((true, 2), (1, true), (false, 2))
        @test_throws r"^ArgumentError: DictionaryLayer needs every channel to be an integer ≥ 1 \(not Bool\)" DictionaryLayer(
            2, (sin, cos); channels)
    end
    @test DictionaryLayer(Int32(2), (sin, cos)) isa DictionaryLayer{2, 2}
    @test_throws r"^ArgumentError: DictionaryLayer needs one channel per op" DictionaryLayer(
        2, (sin, cos); channels = (1,))
    @test_throws r"^ArgumentError: DictionaryLayer needs at least one op" DictionaryLayer(
        1,
        ())
    @test_throws r"^DimensionMismatch: DictionaryLayer expects an input of length 2" l(
        [0.3], NP)

    for layer in (l, l1, l2)
        @test initialparameters(Xoshiro(0), GlorotUniform(), layer, CPU(), Float64) ===
              NamedTuple()
        @test parameterlength(layer) == 0
    end
end

@testset "MaskedAffine: agreement with Affine, weight order and a masked-out NaN" begin
    mask = Bool[1 0 1; 0 1 1]
    l = MaskedAffine(mask)
    @test input_dimension(l) == 3
    @test output_dimension(l) == 2
    x = [0.3, -0.7, 1.1]
    ps = (w = [1.0, 2.0, 3.0, 4.0], b = [0.5, -0.5])
    y = l(x, ps)
    @test close_to(y, Affine(3, 2)(x, (W = [1.0 0 3; 0 2 4], b = ps.b)))
    @test close_to(y, [0.5 + 0.3 + 3.3, -0.5 - 1.4 + 4.4])
    @test parameterlength(l) == 6

    lt = MaskedAffine(trues(2, 3))
    @test close_to(lt(x, (w = collect(1.0:6.0), b = zeros(2))), reshape(1.0:6.0, 2, 3) * x)
    @test parameterlength(lt) == 8

    ln = MaskedAffine(Bool[1 0; 1 0])
    yn = ln([0.3, NaN], (w = [1.0, 2.0], b = zeros(2)))
    @test close_to(yn, [0.3, 0.6])

    lnb = MaskedAffine(mask; use_bias = false)
    @test parameterlength(lnb) == 4
    @test close_to(lnb(x, (w = ps.w,)), [0.3 + 3.3, -1.4 + 4.4])
    @test keys(initialparameters(Xoshiro(0), GlorotUniform(), lnb, CPU(), Float64)) == (:w,)

    p32 = initialparameters(Xoshiro(0), GlorotUniform(), l, CPU(), Float32)
    @test keys(p32) == (:w, :b)
    @test p32.w isa Vector{Float32} && length(p32.w) == 4
    @test p32.b isa Vector{Float32} && length(p32.b) == 2
    @test !all(iszero, p32.w)
    @test !all(iszero, p32.b)

    @test_throws r"^ArgumentError: MaskedAffine needs a nonempty mask" MaskedAffine(falses(
        0, 0))
    @test_throws r"^ArgumentError: MaskedAffine needs a nonempty mask" MaskedAffine(falses(
        2, 0))
    @test_throws r"^DimensionMismatch: MaskedAffine expects an input of length 3" l(
        [0.3, 0.4], ps)
    @test_throws r"^DimensionMismatch: MaskedAffine expects an input of length 3" l(
        [0.3, 0.4, 0.5, 0.6], ps)
end

@testset "update! of the new layers" begin
    for use_bias in (true, false)
        l = MaskedAffine(Bool[1 0 1; 0 1 1]; use_bias)
        ps = initialparameters(Xoshiro(0), GlorotUniform(), l, CPU(), Float64)
        θ = map(copy, ps)
        dθ = map(v -> fill(2.0, length(v)), ps)
        AbstractNeuralNetworks.update!(l, θ, dθ, 0.5)
        @test keys(θ) == keys(ps)
        for k in keys(ps)
            @test θ[k] == ps[k] .+ 1.0
        end
    end
    for l in (PolynomialLayer(2, 2), ProductLayer(3), DictionaryLayer(2, (sin, cos)))
        @test AbstractNeuralNetworks.update!(l, NP, NP, 0.5) === nothing
    end
end

@testset "Equality and hash of the new layers" begin
    mask = Bool[1 0 1; 0 1 1]
    cases = [
        (PolynomialLayer(2, 2), PolynomialLayer(Int32(2), 2),
            [PolynomialLayer(2, 3), PolynomialLayer(2, 2; include_constant = true),
                PolynomialLayer(3, 2)]),
        (ProductLayer(3), ProductLayer(3; pairs = [(1, 2), (1, 3), (2, 3)]),
            [ProductLayer(4; pairs = [(1, 2), (1, 3), (2, 3)]),
                ProductLayer(3; pairs = [(1, 2)])]),
        (MaskedAffine(mask), MaskedAffine(copy(mask)),
            [MaskedAffine(mask; use_bias = false), MaskedAffine(Bool[1 0 1 0; 0 1 1 0]),
                MaskedAffine(Bool[1 1 0; 0 1 1])]),
        # Same type and same input column per weight; only the output rows differ.
        (MaskedAffine(Bool[1 0; 0 1]), MaskedAffine(Bool[1 0; 0 1]),
            [MaskedAffine(Bool[0 1; 1 0])])
    ]
    for (a, b, others) in cases
        @test a == b
        @test isequal(a, b)
        @test hash(a) == hash(b)
        for c in others
            @test a != c
        end
    end
end

# Each layer with the parameters it takes, and an input of its length.
function layer_cases()
    mask = Bool[1 0 1; 0 1 1]
    return [
        (PolynomialLayer(2, 2; include_constant = true), [0.2, 0.6]),
        (ProductLayer(3), [0.2, 0.6, -0.4]),
        (DictionaryLayer(2, (exp, sin, cos); channels = (1, 2, 2)), [0.2, 0.6]),
        (MaskedAffine(mask), [0.2, 0.6, -0.4])
    ]
end

@testset "Symbolic evaluation of $(nameof(typeof(layer)))" for (layer, x) in layer_cases()
    ps = initialparameters(Xoshiro(0), GlorotUniform(), layer, CPU(), Float64)
    layout = parameterlayout(ps)
    θ, _ = flatten(ps)
    n = length(θ)
    m = length(x)
    @variables z[1:m] w[1:max(n, 1)]
    zv = collect(z)
    wv = collect(w)[1:n]
    psym = unflatten(layout, wv)
    ysym = layer(zv, psym)
    @test ysym isa Vector{Num}
    f = build_function(ysym, zv..., wv...; expression = Val(false))[1]
    @test close_to(f(x..., θ...), layer(x, ps); k = 16)
end

@testset "Float32 evaluation of $(nameof(typeof(layer)))" for (layer, x) in layer_cases()
    ps = initialparameters(Xoshiro(0), GlorotUniform(), layer, CPU(), Float32)
    y = layer(Float32.(x), ps)
    @test y isa Vector{Float32}
    p64 = initialparameters(Xoshiro(0), GlorotUniform(), layer, CPU(), Float64)
    @test eltype(layer(x, p64)) == Float64
    θ, layout = flatten(ps)
    if !isempty(θ)
        J = ForwardDiff.jacobian(t -> layer(Float32.(x), unflatten(layout, t)), θ)
        @test J isa Matrix{Float32}
    end
end

@testset "min_allocated" begin
    mutable struct _AllocProbe{N}
        calls::Int
        spike_calls::NTuple{N, Int}
    end
    function (p::_AllocProbe)(sink; extra::Bool = false)
        p.calls += 1
        if p.calls in p.spike_calls || extra
            sink[] = Vector{Float64}(undef, 16)
        end
        return nothing
    end

    sink = Ref(Float64[])
    @test min_allocated(collect, 1:16) > 0
    @test min_allocated(3, collect, 1:16) > 0

    rejected = _AllocProbe(0, (1,))
    @test_throws r"^ArgumentError: min_allocated requires n >= 1" min_allocated(
        0, rejected, sink)
    @test_throws r"^ArgumentError: min_allocated requires n >= 1" min_allocated(
        -1, rejected, sink)
    @test rejected.calls == 0

    warmup = _AllocProbe(0, (1,))
    @test min_allocated(1, warmup, sink) == 0
    @test warmup.calls == 2

    spiked = _AllocProbe(0, (1, 2, 6))
    @test min_allocated(spiked, sink) == 0
    @test spiked.calls == 6

    kwprobe = _AllocProbe(0, ())
    @test min_allocated(3, kwprobe, sink; extra = true) > 0
    @test kwprobe.calls == 4
end
