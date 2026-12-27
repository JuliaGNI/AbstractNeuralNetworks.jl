using AbstractNeuralNetworks
using ForwardDiff
using LinearAlgebra: norm, svdvals
using NeuralNetworkParameters: NetworkParameters, FlatParameters, parameterlayout, flatten,
                               unflatten
using Random
using Symbolics
using Test

close_to(y, z; k = 4) = all(abs.(y .- z) .<= k * eps(Float64) .* max.(abs.(z), 1))

function canonical_layers()
    (PolynomialLayer(1, 1), Linear(1, 2),
        DictionaryLayer(2, (exp, sin, cos); channels = (1, 2, 2)), Linear(3, 1))
end

canonical_chain() = NestedSymbolicChain(canonical_layers()...)

function wide_chain()
    nested_symbolic_prp(2, (sin, cos, exp); out_dim = 2,
        product_pairs = [(1, 2), (2, 3)])
end

pr_raw_chain() = nested_symbolic_pr(1, (exp, sin); include_constant = true)

function prp_raw_chain()
    nested_symbolic_prp(1, (sin, cos); use_product_only = false,
        use_bias = false, include_constant = true, channels = (1, 1))
end

@testset "Docstrings of the new exports" begin
    for name in (:PolynomialLayer, :DictionaryLayer, :ProductLayer, :MaskedAffine,
        :FixedLinear, :ConcatLayer,
        :NestedSymbolicChain, :nested_symbolic_pr, :nested_symbolic_prp,
        :parameter_partition)
        @test name in names(AbstractNeuralNetworks)
        @test Base.Docs.hasdoc(AbstractNeuralNetworks, name)
    end
end

@testset "NestedSymbolicChain: construction, parameters and evaluation" begin
    c = canonical_chain()
    @test c isa Chain
    @test c == Chain(canonical_layers()...)
    ps = initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), Float64)
    pc = initialparameters(Xoshiro(0), GlorotUniform(), Chain(canonical_layers()...),
        CPU(), Float64)
    @test ps isa NetworkParameters
    @test keys(ps) == (:L1, :L2, :L3, :L4)
    @test ps == pc
    @test c([0.4], ps) == Chain(canonical_layers()...)([0.4], pc)
    @test parameterlength(c) == 5
    @test NeuralNetwork(c, CPU(), Float64) isa NeuralNetwork

    # The loss reaches the chain through its `Chain` method.
    x, y = [0.4], [1.3]
    loss = norm(c(x, ps) - y) / norm(y)
    @test FeedForwardLoss()(c, ps, x, y) ≈ loss rtol=8 * eps(Float64)
    for f in (pr_raw_chain(), wide_chain())
        @test f isa Chain
    end

    @test_throws r"^ArgumentError: NestedSymbolicChain needs at least one layer" NestedSymbolicChain()
    @test_throws r"^DimensionMismatch: NestedSymbolicChain: layer 1 has 2 outputs" NestedSymbolicChain(
        PolynomialLayer(1, 2), Linear(1, 3))
end

layer_types(c) = map(typeof, AbstractNeuralNetworks.layers(c))

@testset "nested_symbolic_pr and nested_symbolic_prp: layer types and counts" begin
    c1 = pr_raw_chain()
    @test parameterlength(c1) == 8
    t1 = layer_types(c1)
    @test length(t1) == 4
    @test t1[1] <: PolynomialLayer && t1[2] <: Affine && t1[3] <: DictionaryLayer &&
          t1[4] <: Linear
    @test output_dimension(AbstractNeuralNetworks.layers(c1)[1]) == 2

    c2 = nested_symbolic_pr(1, (exp, sin); readout_bias = true)
    @test parameterlength(c2) == 7
    @test layer_types(c2)[end] <: Affine

    c3 = prp_raw_chain()
    @test parameterlength(c3) == 8
    l3 = AbstractNeuralNetworks.layers(c3)
    @test length(l3) == 5
    @test l3[2] isa Linear
    @test l3[4] isa PolynomialLayer && output_dimension(l3[4]) == 6
    @test input_dimension(l3[3]) == 1

    c4 = wide_chain()
    @test parameterlength(c4) == 19
    l4 = AbstractNeuralNetworks.layers(c4)
    @test l4[4] isa ProductLayer && output_dimension(l4[4]) == 5
    @test l4[5] isa Linear && input_dimension(l4[5]) == 5 && output_dimension(l4[5]) == 2

    c5 = nested_symbolic_pr(2, (sin, cos); mask = Bool[1 0; 1 1])
    @test parameterlength(c5) == 7
    @test AbstractNeuralNetworks.layers(c5)[2] isa MaskedAffine

    c6 = nested_symbolic_prp(1, (sin, cos))
    @test AbstractNeuralNetworks.layers(c6)[4] isa ProductLayer
    @test output_dimension(AbstractNeuralNetworks.layers(c6)[4]) == 3
    @test parameterlength(c6) == 4 + 3

    c7 = nested_symbolic_pr(1, (exp, sin, cos); degree = 2, out_dim = 2, use_bias = false)
    l7 = AbstractNeuralNetworks.layers(c7)
    @test output_dimension(l7[1]) == 2
    @test l7[2] isa Linear && output_dimension(l7[2]) == 3
    @test output_dimension(l7[end]) == 2

    c8 = nested_symbolic_prp(1, (sin, cos); use_product_only = false, deg1 = 2, deg2 = 3)
    l8 = AbstractNeuralNetworks.layers(c8)
    @test output_dimension(l8[1]) == 2
    @test output_dimension(l8[4]) == 9

    c9 = nested_symbolic_prp(1, (sin, cos); readout_bias = true)
    @test layer_types(c9)[end] <: Affine
    @test parameterlength(c9) == 4 + 4

    @test_throws r"^DimensionMismatch: the mask has size \(3, 2\)" nested_symbolic_pr(2,
        (sin, cos); mask = trues(3, 2))
    @test_throws r"^DimensionMismatch: the mask has size \(2, 3\)" nested_symbolic_prp(2,
        (sin, cos); mask = trues(2, 3))
end

@testset "nested_symbolic_pr and nested_symbolic_prp: refused channels" begin
    for channels in ((1.5, 2), (0, 1), (2.0, 1.0))
        @test_throws r"^ArgumentError: DictionaryLayer needs every channel to be an integer ≥ 1" nested_symbolic_pr(
            1, (sin, cos); channels)
        @test_throws r"^ArgumentError: DictionaryLayer needs every channel to be an integer ≥ 1" nested_symbolic_prp(
            1, (sin, cos); channels)
    end
    @test_throws r"^ArgumentError: DictionaryLayer needs one channel per op" nested_symbolic_pr(
        1, (sin, cos); channels = (1,))
end

@testset "A nested symbolic chain: update! and equality" begin
    c = NestedSymbolicChain(PolynomialLayer(1, 2), MaskedAffine(Bool[1 0; 1 1]),
        DictionaryLayer(2, (exp, sin)), Affine(2, 1))
    ps = initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), Float64)
    θ = deepcopy(ps)
    dθ = deepcopy(ps)
    AbstractNeuralNetworks.update!(c, θ, dθ, 0.5)
    θ0, _ = flatten(ps)
    θ1, _ = flatten(θ)
    @test θ1 == θ0 .+ 0.5 .* θ0
    @test θ.L2.w == ps.L2.w .+ 0.5 .* ps.L2.w
    @test θ.L4.b == ps.L4.b .+ 0.5 .* ps.L4.b

    @test canonical_chain() == canonical_chain()
    @test pr_raw_chain() == pr_raw_chain()
    @test wide_chain() == wide_chain()
    @test pr_raw_chain() != nested_symbolic_pr(1, (exp, sin))
    @test pr_raw_chain() != nested_symbolic_pr(1, (exp, sin); include_constant = true,
        degree = 2)
    @test canonical_chain() != NestedSymbolicChain(canonical_layers()[1:3]...)
end

function linear_block(c, ps)
    last_ps = ps[Symbol(:L, length(AbstractNeuralNetworks.layers(c)))]
    return reduce(vcat, (vec(last_ps[k]) for k in keys(last_ps)); init = Float64[])
end

@testset "parameter_partition" begin
    c1 = canonical_chain()
    p1 = initialparameters(Xoshiro(0), GlorotUniform(), c1, CPU(), Float64)
    r1 = parameter_partition(c1, p1)
    @test r1.nonlinear == 1:2
    @test r1.linear == 3:5
    @test r1.nonlinear isa UnitRange{Int} && r1.linear isa UnitRange{Int}
    @test FlatParameters(p1)[r1.linear] == linear_block(c1, p1)
    @test first(flatten(p1))[r1.linear] == linear_block(c1, p1)

    c2 = wide_chain()
    p2 = initialparameters(Xoshiro(0), GlorotUniform(), c2, CPU(), Float64)
    r2 = parameter_partition(c2, p2)
    @test r2.nonlinear == 1:9
    @test r2.linear == 10:19
    @test FlatParameters(p2)[r2.linear] == linear_block(c2, p2)

    c3 = NestedSymbolicChain(PolynomialLayer(1, 1), Affine(1, 2), Dense(2, 1, tanh))
    p3 = initialparameters(Xoshiro(0), GlorotUniform(), c3, CPU(), Float64)
    r3 = parameter_partition(c3, p3)
    @test r3.nonlinear == 1:7
    @test r3.linear == 8:7
    @test isempty(FlatParameters(p3)[r3.linear])

    c4 = nested_symbolic_pr(1, (exp, sin); readout_bias = true)
    p4 = initialparameters(Xoshiro(0), GlorotUniform(), c4, CPU(), Float64)
    r4 = parameter_partition(c4, p4)
    @test r4.nonlinear == 1:4
    @test r4.linear == 5:7
    @test FlatParameters(p4)[r4.linear] == linear_block(c4, p4)

    c5 = NestedSymbolicChain(PolynomialLayer(1, 1), Linear(1, 2),
        DictionaryLayer(2, (exp, sin)), MaskedAffine(Bool[1 1; 0 1]))
    p5 = initialparameters(Xoshiro(0), GlorotUniform(), c5, CPU(), Float64)
    r5 = parameter_partition(c5, p5)
    @test r5.nonlinear == 1:2
    @test r5.linear == 3:7
    @test FlatParameters(p5)[r5.linear] == linear_block(c5, p5)

    @test_throws r"^ArgumentError: parameter_partition: the parameters have 19 entries" parameter_partition(
        c1, p2)
end

# The nullity of the Jacobian of the stacked outputs on 12 points with respect to the flat
# parameters: the number of singular values at most 1e-11 times the largest.
function gauge_nullity(c, θ)
    ps = initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), Float64)
    _, layout = flatten(ps)
    @assert length(θ) == length(first(flatten(ps)))
    pts = range(0.05, 0.95; length = 12)
    J = ForwardDiff.jacobian(t -> reduce(vcat, [c([x], unflatten(layout, t)) for x in pts]), θ)
    s = svdvals(J)
    return length(θ) - count(>(1e-11 * s[1]), s)
end

@testset "Gauge nullity of raw and canonical chains" begin
    @test gauge_nullity(pr_raw_chain(), [0.3, 0.2, 0.8, 1.3, 0.4, 0.5, 0.7, 0.9]) >= 2
    @test gauge_nullity(prp_raw_chain(), [0.1, 1.4, 0.5, 0.3, -0.2, 0.8, 0.4, 0.6]) >= 1
    @test gauge_nullity(canonical_chain(), [0.8, 1.3, 0.7, 0.9, -0.4]) == 0
end

# The chains of the partition scenario and of the gauge audit, with an input of their length.
function chain_cases()
    [
        ("canonical", canonical_chain(), [[0.2], [0.6]]),
        ("PR", pr_raw_chain(), [[0.2], [0.6]]),
        ("PRP", prp_raw_chain(), [[0.2], [0.6]]),
        ("wide PRP", wide_chain(), [[0.2, -0.3], [0.6, 0.4]])
    ]
end

@testset "Symbolic evaluation of the $name chain" for (name, c, xs) in chain_cases()
    ps = initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), Float64)
    θ, layout = flatten(ps)
    n = length(θ)
    m = length(first(xs))
    @variables z[1:m] w[1:n]
    zv = collect(z)
    wv = collect(w)
    ysym = c(zv, unflatten(layout, wv))
    @test ysym isa Vector{Num}
    f = build_function(ysym, zv..., wv...; expression = Val(false))[1]
    for x in xs
        @test close_to(f(x..., θ...), c(x, ps); k = 16)
    end
end

@testset "Float32 evaluation of the $name chain" for (name, c, xs) in chain_cases()
    ps = initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), Float32)
    x = Float32.(first(xs))
    @test c(x, ps) isa Vector{Float32}
    θ, layout = flatten(ps)
    @test θ isa Vector{Float32}
    J = ForwardDiff.jacobian(t -> c(x, unflatten(layout, t)), θ)
    @test J isa Matrix{Float32}
    @test size(J) == (output_dimension(AbstractNeuralNetworks.layers(c)[end]), length(θ))
end

@testset "A Vector{Real} input" begin
    c = pr_raw_chain()
    ps = initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), Float64)
    @test close_to(c(Real[0.3], ps), c([0.3], ps))
end

@testset "NestedSymbolicChain with ConcatLayer and FixedLinear" begin
    D = [-1 1]
    diff_exp = NestedSymbolicChain(FixedLinear(D), DictionaryLayer(1, (exp,)))
    feat = ConcatLayer(PolynomialLayer(2, 2), diff_exp)
    @test input_dimension(feat) == 2
    @test output_dimension(feat) == 6
    @test parameterlength(feat) == 0
    @test initialparameters(Xoshiro(0), GlorotUniform(), feat, CPU(), Float64) ===
          NamedTuple()

    chain = NestedSymbolicChain(feat, Linear(6, 1))
    @test input_dimension(chain) == 2
    @test output_dimension(chain) == 1
    @test parameterlength(chain) == 6
    @test NeuralNetwork(chain, CPU(), Float64) isa NeuralNetwork

    # Precision, evaluation, ForwardDiff and parameter_partition in Float32 and Float64
    for T in (Float32, Float64)
        ps = initialparameters(Xoshiro(0), GlorotUniform(), chain, CPU(), T)
        @test ps.L1 === NamedTuple()
        @test ps.L2.W isa Matrix{T}
        r = parameter_partition(chain, ps)
        @test r.nonlinear == 1:0
        @test isempty(r.nonlinear)
        @test r.linear == 1:6
        @test FlatParameters(ps)[r.linear] == vec(ps.L2.W)

        x = T[0.3, -0.7]
        y = chain(x, ps)
        @test y isa Vector{T}
        feat_val = vcat(PolynomialLayer(2, 2)(x, NamedTuple()), [exp(x[2] - x[1])])
        @test isapprox(y, ps.L2.W * feat_val; rtol = 8 * eps(T))

        θ, layout = flatten(ps)
        @test θ isa Vector{T}
        Jθ = ForwardDiff.jacobian(t -> chain(x, unflatten(layout, t)), θ)
        @test Jθ isa Matrix{T}
        @test isapprox(vec(Jθ), feat_val; rtol = 8 * eps(T))

        Jx = ForwardDiff.jacobian(v -> chain(v, ps), x)
        @test Jx isa Matrix{T}
        Jx_ref = ps.L2.W * vcat(
            ForwardDiff.jacobian(v -> PolynomialLayer(2, 2)(v, NamedTuple()), x),
            [-exp(x[2] - x[1]) exp(x[2] - x[1])])
        @test isapprox(Jx, Jx_ref; rtol = 8 * eps(T))
    end

    # Symbolic evaluation of the composed chain
    ps64 = initialparameters(Xoshiro(0), GlorotUniform(), chain, CPU(), Float64)
    θ64, layout64 = flatten(ps64)
    @variables z[1:2] w[1:6]
    zv = collect(z)
    wv = collect(w)
    ysym = chain(zv, unflatten(layout64, wv))
    @test ysym isa Vector{Num}
    f = build_function(ysym, zv..., wv...; expression = Val(false))[1]
    @test close_to(f(0.3, -0.7, θ64...), chain([0.3, -0.7], ps64); k = 16)

    # Stateful ConcatLayer inside NestedSymbolicChain: nonlinear + linear partition in Float32 and Float64
    chain_stateful = NestedSymbolicChain(
        ConcatLayer(PolynomialLayer(2, 1), Linear(2, 2)), Linear(4, 1))
    for T in (Float32, Float64)
        ps_sf = initialparameters(Xoshiro(0), GlorotUniform(), chain_stateful, CPU(), T)
        @test eltype(FlatParameters(ps_sf)) === T
        r_sf = parameter_partition(chain_stateful, ps_sf)
        @test r_sf.nonlinear == 1:4
        @test r_sf.linear == 5:8
        @test FlatParameters(ps_sf)[r_sf.linear] == vec(ps_sf.L2.W)
        @test chain_stateful(T[0.3, -0.7], ps_sf) isa Vector{T}
    end

    # FixedLinear last: NOT a linear readout (_is_linear_readout == false, linear range empty)
    fl_last = FixedLinear([1.5 -0.5 2.0])
    @test !AbstractNeuralNetworks._is_linear_readout(fl_last)
    @test !AbstractNeuralNetworks._is_linear_readout(feat)
    chain_fl_last = NestedSymbolicChain(PolynomialLayer(2, 1), Linear(2, 3), fl_last)
    @test parameterlength(chain_fl_last) == 6
    for T in (Float32, Float64)
        ps_fl = initialparameters(Xoshiro(0), GlorotUniform(), chain_fl_last, CPU(), T)
        @test eltype(FlatParameters(ps_fl)) === T
        r_fl = parameter_partition(chain_fl_last, ps_fl)
        @test r_fl.nonlinear == 1:6
        @test r_fl.linear == 7:6
        @test isempty(r_fl.linear)
    end
    # Float32 weights on FixedLinear last preserve Float32 evaluation output
    chain_fl_last32 = NestedSymbolicChain(
        PolynomialLayer(2, 1), Linear(2, 3), FixedLinear(Float32[1.5 -0.5 2.0]))
    ps_fl32 = initialparameters(
        Xoshiro(0), GlorotUniform(), chain_fl_last32, CPU(), Float32)
    @test chain_fl_last32(Float32[0.3, -0.7], ps_fl32) isa Vector{Float32}

    # Dimension validation on NestedSymbolicChain with ConcatLayer
    @test_throws r"^DimensionMismatch: NestedSymbolicChain: layer 1 has 6 outputs, layer 2 has 5 inputs" NestedSymbolicChain(
        feat, Linear(5, 1))

    # Equality and hash of composed NestedSymbolicChain
    chain2 = NestedSymbolicChain(
        ConcatLayer(PolynomialLayer(2, 2),
            NestedSymbolicChain(FixedLinear(copy(D)), DictionaryLayer(1, (exp,)))),
        Linear(6, 1))
    @test chain == chain2
    @test isequal(chain, chain2)
    @test hash(chain) == hash(chain2)
end
