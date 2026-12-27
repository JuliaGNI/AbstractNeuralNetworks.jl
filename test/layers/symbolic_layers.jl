using AbstractNeuralNetworks
using ForwardDiff
using LinearAlgebra: Diagonal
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
    for l in (PolynomialLayer(2, 2), ProductLayer(3), DictionaryLayer(2, (sin, cos)),
        FixedLinear([1.5 -0.5; 0.25 2.0]; b = [0.3, -0.4]),
        ConcatLayer(PolynomialLayer(2, 2), DictionaryLayer(2, (sin, cos))))
        @test AbstractNeuralNetworks.update!(l, NP, NP, 0.5) === nothing
    end
end

@testset "FixedLinear: construction, evaluation and parameterless protocol" begin
    W_int = [-1 2 0; 3 -4 5]
    b_int = [7, -3]
    l_int = FixedLinear(W_int)
    lb_int = FixedLinear(W_int; b = b_int)
    @test l_int isa AbstractNeuralNetworks.AbstractExplicitLayer{3, 2}
    @test lb_int isa AbstractNeuralNetworks.AbstractExplicitLayer{3, 2}
    @test input_dimension(l_int) == 3
    @test output_dimension(l_int) == 2
    @test input_dimension(lb_int) == 3
    @test output_dimension(lb_int) == 2

    # Precision preservation: Int weights with Float32/Float64/BigFloat inputs
    for T in (Float32, Float64, BigFloat)
        x = T[0.3, -0.7, 1.1]
        y = l_int(x, NP)
        yb = lb_int(x, NP)
        @test y isa Vector{T}
        @test yb isa Vector{T}
        @test isapprox(y, W_int * x; rtol = 8 * eps(T))
        @test isapprox(yb, W_int * x + b_int; rtol = 8 * eps(T))
        @test yb != y

        WT = T[1.25 -0.75 0.5; -2.5 0.4 1.6]
        bT = T[0.35, -0.85]
        lT = FixedLinear(WT)
        lbT = FixedLinear(WT; b = bT)
        yT = lT(x, NP)
        ybT = lbT(x, NP)
        @test yT isa Vector{T}
        @test ybT isa Vector{T}
        @test isapprox(yT, WT * x; rtol = 8 * eps(T))
        @test isapprox(ybT, WT * x + bT; rtol = 8 * eps(T))

        @test parameterlength(lT) == 0
        @test parameterlength(lbT) == 0
        @test initialparameters(Xoshiro(0), GlorotUniform(), lT, CPU(), T) === NamedTuple()
        @test initialparameters(Xoshiro(0), GlorotUniform(), lbT, CPU(), T) === NamedTuple()
    end

    # Mixed precision promotion: Float64 weights with Float32 input promotes to Float64
    l64 = FixedLinear([1.5 -0.5 0.25; -2.0 0.4 1.6]; b = [0.3, -0.4])
    y_mixed = l64(Float32[0.3, -0.7, 1.1], NP)
    @test y_mixed isa Vector{Float64}
    @test isapprox(y_mixed,
        [1.5 -0.5 0.25; -2.0 0.4 1.6] * Float32[0.3, -0.7, 1.1] + [0.3, -0.4];
        rtol = 8 * eps(Float64))

    # ForwardDiff Jacobian matches W in both Float32 and Float64
    for T in (Float32, Float64)
        WT = T[1.25 -0.75 0.5; -2.5 0.4 1.6]
        bT = T[0.35, -0.85]
        lbT = FixedLinear(WT; b = bT)
        x = T[0.3, -0.7, 1.1]
        J = ForwardDiff.jacobian(v -> lbT(v, NP), x)
        @test J isa Matrix{T}
        @test isapprox(J, WT; rtol = 8 * eps(T))

        J_int = ForwardDiff.jacobian(v -> lb_int(v, NP), x)
        @test J_int isa Matrix{T}
        @test isapprox(J_int, T.(W_int); rtol = 8 * eps(T))
    end

    # Symbolic evaluation with Int weights + bias and Float64 weights + bias
    @variables z[1:3]
    zv = collect(z)
    x64 = [0.3, -0.7, 1.1]
    ys_int = lb_int(zv, NP)
    @test ys_int isa Vector{Num}
    f_int = build_function(ys_int, zv...; expression = Val(false))[1]
    @test close_to(f_int(x64...), lb_int(x64, NP); k = 16)

    ys_64 = l64(zv, NP)
    @test ys_64 isa Vector{Num}
    f_64 = build_function(ys_64, zv...; expression = Val(false))[1]
    @test close_to(f_64(x64...), l64(x64, NP); k = 16)

    # Defensive copy: mutating caller arrays after construction leaves layer unchanged
    W_mut = [1.5 -2.5; 0.75 3.25]
    b_mut = [0.5, -1.5]
    l_copy = FixedLinear(W_mut; b = b_mut)
    l_copy_explicit = FixedLinear{2, 2, Matrix{Float64}, Vector{Float64}}(W_mut, b_mut)
    expected = W_mut * [0.4, -0.6] + b_mut
    h_explicit = hash(l_copy_explicit)
    W_mut .= 99.0
    b_mut .= -99.0
    @test close_to(l_copy([0.4, -0.6], NP), expected)
    @test close_to(l_copy_explicit([0.4, -0.6], NP), expected)
    @test hash(l_copy_explicit) == h_explicit

    # Works with views and transposed matrices
    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    lv = FixedLinear(view(A, :, 1:2); b = view([0.2, -0.3, 0.4], 1:2))
    @test close_to(lv([0.5, -0.25], NP), A[:, 1:2] * [0.5, -0.25] + [0.2, -0.3])
    lt = FixedLinear(transpose(A))
    @test input_dimension(lt) == 2 && output_dimension(lt) == 3
    @test close_to(lt([0.5, -0.25], NP), transpose(A) * [0.5, -0.25])

    # Type stability of evaluation and initialparameters
    @test (@inferred l_int(Float32[0.3, -0.7, 1.1], NP)) isa Vector{Float32}
    @test (@inferred lb_int(Float32[0.3, -0.7, 1.1], NP)) isa Vector{Float32}
    @test (@inferred initialparameters(
        Xoshiro(0), GlorotUniform(), l_int, CPU(), Float32)) ===
          NamedTuple()
end

@testset "FixedLinear: validation, hostile inputs, NaN/Inf and equality" begin
    @test_throws r"^ArgumentError: FixedLinear needs a nonempty weight matrix" FixedLinear(
        zeros(0, 2))
    @test_throws r"^ArgumentError: FixedLinear needs a nonempty weight matrix" FixedLinear(
        zeros(2, 0))
    @test_throws r"^ArgumentError: FixedLinear needs a nonempty weight matrix" FixedLinear(
        zeros(0, 0))
    @test_throws r"^DimensionMismatch: FixedLinear expects a bias vector of length 2, got 3" FixedLinear(
        [1.0 2.0; 3.0 4.0]; b = [1.0, 2.0, 3.0])
    @test_throws r"^DimensionMismatch: FixedLinear expects a bias vector of length 2, got 1" FixedLinear(
        [1.0 2.0; 3.0 4.0]; b = [1.0])
    @test_throws r"^ArgumentError: FixedLinear needs positive integer dimensions" FixedLinear{
        0, 2, Matrix{Float64}, Nothing}(ones(2, 2), nothing)
    @test_throws r"^DimensionMismatch: FixedLinear weight matrix has size \(2, 3\), expected \(2, 2\)" FixedLinear{
        2, 2, Matrix{Float64}, Nothing}(zeros(2, 3), nothing)

    # Non-1-based indexing rejected on both W and b, and validation runs before copy
    struct _ZeroBasedMatrix{T} <: AbstractMatrix{T}
        data::Matrix{T}
    end
    Base.size(A::_ZeroBasedMatrix) = size(A.data)
    Base.axes(A::_ZeroBasedMatrix) = (0:(size(A.data, 1) - 1), 0:(size(A.data, 2) - 1))
    Base.getindex(A::_ZeroBasedMatrix, i::Int, j::Int) = A.data[i + 1, j + 1]

    struct _ZeroBasedVector{T} <: AbstractVector{T}
        data::Vector{T}
    end
    Base.size(v::_ZeroBasedVector) = size(v.data)
    Base.axes(v::_ZeroBasedVector) = (0:(length(v.data) - 1),)
    Base.getindex(v::_ZeroBasedVector, i::Int) = v.data[i + 1]

    @test_throws r"^ArgumentError: offset arrays are not supported" FixedLinear(
        _ZeroBasedMatrix([1.0 2.0; 3.0 4.0]))
    @test_throws r"^ArgumentError: offset arrays are not supported" FixedLinear(
        [1.0 2.0; 3.0 4.0]; b = _ZeroBasedVector([0.5, -0.5]))

    struct _NoCopyMatrix{T} <: AbstractMatrix{T}
        data::Matrix{T}
    end
    Base.size(A::_NoCopyMatrix) = size(A.data)
    Base.getindex(A::_NoCopyMatrix, i::Int, j::Int) = A.data[i, j]
    Base.copy(::_NoCopyMatrix) = error("copy must not run before validation")

    @test_throws r"^ArgumentError: FixedLinear needs a nonempty weight matrix" FixedLinear(
        _NoCopyMatrix(zeros(0, 2)))
    @test_throws r"^DimensionMismatch: FixedLinear expects a bias vector of length 2, got 3" FixedLinear(
        _NoCopyMatrix([1.0 2.0; 3.0 4.0]); b = [1.0, 2.0, 3.0])
    @test_throws r"^ArgumentError: offset arrays are not supported" FixedLinear(
        _NoCopyMatrix([1.0 2.0; 3.0 4.0]); b = _ZeroBasedVector([0.5, -0.5]))

    l = FixedLinear([1.5 -0.5; 0.25 2.0]; b = [0.3, -0.4])
    @test_throws r"^DimensionMismatch: FixedLinear expects an input of length 2, got 1" l(
        [0.3], NP)
    @test_throws r"^DimensionMismatch: FixedLinear expects an input of length 2, got 3" l(
        [0.3, 0.4, 0.5], NP)

    # Hostile inputs across precisions and scales
    for T in (Float32, Float64)
        W = T[1.5 -0.5; 0.25 2.0]
        b = T[0.3, -0.4]
        lb = FixedLinear(W; b = b)
        for v in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T), one(T),
            floatmax(T) / 2, floatmax(T))
            x = T[v, one(T)]
            y = lb(x, NP)
            @test y isa Vector{T}
            @test isequal(y, W * x + b)
        end
        for k in -8:4:8
            s = T(10.0)^k
            x = s .* T[0.3, -0.7]
            y = lb(x, NP)
            @test y isa Vector{T}
            @test isapprox(y, W * x + b; rtol = 8 * eps(T))
        end
    end

    # Dense NaN / Inf propagation including a zero column of W (standard dense W * x IEEE rules)
    W_zero_col = [1.5 0.0; -2.0 0.0]
    l_zc = FixedLinear(W_zero_col)
    y_nan = l_zc([0.5, NaN], NP)
    @test all(isnan, y_nan)
    y_inf = l_zc([0.5, Inf], NP)
    @test all(isnan, y_inf)
    y_neg_inf = l_zc([-Inf, 0.5], NP)
    @test y_neg_inf == [-Inf, Inf]
    y_pos_inf = l_zc([Inf, 0.5], NP)
    @test y_pos_inf == [Inf, -Inf]

    # Structured matrix follows its own multiplication rules (skips implicit zeros)
    D_struct = Diagonal([1.0, 1.0])
    l_diag = FixedLinear(D_struct)
    @test isequal(l_diag([1.0, NaN], NP), D_struct * [1.0, NaN])
    @test isequal(l_diag([1.0, NaN], NP), [1.0, NaN])

    # Equality, isequal and hash
    W1 = [1.0 -2.0; 3.0 4.0]
    b1 = [0.5, -0.5]
    @test FixedLinear(W1) == FixedLinear(copy(W1))
    @test isequal(FixedLinear(W1), FixedLinear(copy(W1)))
    @test hash(FixedLinear(W1)) == hash(FixedLinear(copy(W1)))
    @test FixedLinear([1 -2; 3 4]) == FixedLinear(W1)
    @test hash(FixedLinear([1 -2; 3 4])) == hash(FixedLinear(W1))
    @test FixedLinear(W1; b = b1) == FixedLinear(copy(W1); b = copy(b1))
    @test hash(FixedLinear(W1; b = b1)) == hash(FixedLinear(copy(W1); b = copy(b1)))
    @test FixedLinear(W1) != FixedLinear(W1; b = zeros(2))
    @test FixedLinear(W1; b = b1) != FixedLinear(W1; b = [0.5, 0.5])
    @test FixedLinear(W1) != FixedLinear([1.0 -2.0; 3.0 5.0])

    # NaN and -0.0 semantics for ==, isequal and hash
    fl_nan1 = FixedLinear([NaN 1.0; 2.0 3.0]; b = [NaN, 0.5])
    fl_nan2 = FixedLinear([NaN 1.0; 2.0 3.0]; b = [NaN, 0.5])
    @test fl_nan1 != fl_nan2
    @test isequal(fl_nan1, fl_nan2)
    @test hash(fl_nan1) == hash(fl_nan2)
    fl_pz = FixedLinear([0.0 1.0; 2.0 3.0]; b = [0.0, 1.0])
    fl_nz_W = FixedLinear([-0.0 1.0; 2.0 3.0]; b = [0.0, 1.0])
    fl_nz_b = FixedLinear([0.0 1.0; 2.0 3.0]; b = [-0.0, 1.0])
    @test fl_pz == fl_nz_W
    @test !isequal(fl_pz, fl_nz_W)
    @test fl_pz == fl_nz_b
    @test !isequal(fl_pz, fl_nz_b)
end

@testset "ConcatLayer: parameterless and stateful evaluation, update! and Jacobians" begin
    # All-parameterless ConcatLayer
    p_layer = PolynomialLayer(2, 2)
    d_layer = DictionaryLayer(2, (sin, cos))
    c = ConcatLayer(p_layer, d_layer)
    @test c isa AbstractNeuralNetworks.AbstractExplicitLayer{2, 7}
    @test input_dimension(c) == 2
    @test output_dimension(c) == 7
    @test parameterlength(c) == 0

    for T in (Float32, Float64)
        @test initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), T) === NamedTuple()
        x = T[0.3, -0.7]
        y = c(x, NP)
        @test y isa Vector{T}
        expected = vcat(p_layer(x, NP), d_layer(x, NP))
        @test isapprox(y, expected; rtol = 8 * eps(T))
        # Verify branch ordering explicitly (not reversed)
        @test isapprox(y[1:5], p_layer(x, NP); rtol = 8 * eps(T))
        @test isapprox(y[6:7], d_layer(x, NP); rtol = 8 * eps(T))
        @test !isapprox(y, vcat(d_layer(x, NP), p_layer(x, NP)); rtol = 8 * eps(T))

        J = ForwardDiff.jacobian(v -> c(v, NP), x)
        J_ref = vcat(ForwardDiff.jacobian(v -> p_layer(v, NP), x),
            ForwardDiff.jacobian(v -> d_layer(v, NP), x))
        @test J isa Matrix{T}
        @test isapprox(J, J_ref; rtol = 8 * eps(T))
    end

    # Single-branch ConcatLayer
    c_single = ConcatLayer(p_layer)
    @test input_dimension(c_single) == 2
    @test output_dimension(c_single) == 5
    @test parameterlength(c_single) == 0
    @test c_single([0.3, -0.7], NP) == p_layer([0.3, -0.7], NP)

    # Mixed element-type promotion across branches (Int + Float32 -> Float32)
    c_promo = ConcatLayer(FixedLinear([-1 2]), DictionaryLayer(2, (sin, cos)))
    y_promo = c_promo(Float32[0.3, -0.7], NP)
    @test y_promo isa Vector{Float32}
    @test isapprox(y_promo,
        vcat([-1 2] * Float32[0.3, -0.7], Float32[sin(0.3f0), cos(-0.7f0)]);
        rtol = 8 * eps(Float32))

    # Stateful ConcatLayer (mixed parameterless + stateful)
    cs = ConcatLayer(PolynomialLayer(2, 1), Linear(2, 2))
    @test cs isa AbstractNeuralNetworks.AbstractExplicitLayer{2, 4}
    @test input_dimension(cs) == 2
    @test output_dimension(cs) == 4
    @test parameterlength(cs) == 4

    for T in (Float32, Float64)
        ps = initialparameters(Xoshiro(0), GlorotUniform(), cs, CPU(), T)
        @test ps isa NamedTuple
        @test keys(ps) == (:L1, :L2)
        @test ps.L1 === NamedTuple()
        @test ps.L2.W isa Matrix{T}
        @test size(ps.L2.W) == (2, 2)

        x = T[0.3, -0.7]
        y = cs(x, ps)
        @test y isa Vector{T}
        expected = vcat(PolynomialLayer(2, 1)(x, NP), Linear(2, 2)(x, ps.L2))
        @test isapprox(y, expected; rtol = 8 * eps(T))

        # Jacobian w.r.t. input x
        Jx = ForwardDiff.jacobian(v -> cs(v, ps), x)
        Jx_ref = vcat(ForwardDiff.jacobian(v -> PolynomialLayer(2, 1)(v, NP), x),
            ForwardDiff.jacobian(v -> Linear(2, 2)(v, ps.L2), x))
        @test Jx isa Matrix{T}
        @test isapprox(Jx, Jx_ref; rtol = 8 * eps(T))

        # Jacobian w.r.t. parameters θ
        θ, layout = flatten(ps)
        @test θ isa Vector{T}
        Jθ = ForwardDiff.jacobian(t -> cs(x, unflatten(layout, t)), θ)
        @test Jθ isa Matrix{T}
        @test isapprox(Jθ[1:2, :], zeros(T, 2, 4); atol = 8 * eps(T))
        @test isapprox(Jθ[3:4, :],
            ForwardDiff.jacobian(t -> Linear(2, 2)(x, (W = reshape(t, 2, 2),)), θ);
            rtol = 8 * eps(T))

        # update! updates stateful branch and leaves parameterless branch untouched
        θ_upd = deepcopy(ps)
        dθ = (L1 = NamedTuple(), L2 = (W = fill(T(2.0), 2, 2),))
        AbstractNeuralNetworks.update!(cs, θ_upd, dθ, T(0.5))
        @test θ_upd.L1 === NamedTuple()
        @test isapprox(θ_upd.L2.W, ps.L2.W .+ T(1.0); rtol = 8 * eps(T))
        @test θ_upd.L2.W != ps.L2.W
    end

    # Stateful Chain branch inside ConcatLayer (Float32 and Float64, nested Chain, mixed types)
    D = [-1 1]
    branch_chain = NestedSymbolicChain(FixedLinear(D), Linear(1, 2))
    cs_chain = ConcatLayer(PolynomialLayer(2, 1), branch_chain)
    @test input_dimension(cs_chain) == 2
    @test output_dimension(cs_chain) == 4
    @test parameterlength(cs_chain) == 2
    for T in (Float32, Float64)
        ps_ch = initialparameters(Xoshiro(0), GlorotUniform(), cs_chain, CPU(), T)
        @test ps_ch.L2.L2.W isa Matrix{T}
        xT = T[0.4, -0.9]
        y_ch = cs_chain(xT, ps_ch)
        @test y_ch isa Vector{T}
        @test isapprox(y_ch,
            vcat(PolynomialLayer(2, 1)(xT, NP), branch_chain(xT, ps_ch.L2));
            rtol = 8 * eps(T))
        θ_ch = deepcopy(ps_ch)
        dθ_ch = deepcopy(ps_ch)
        AbstractNeuralNetworks.update!(cs_chain, θ_ch, dθ_ch, T(0.5))
        @test isapprox(θ_ch.L2.L2.W, ps_ch.L2.L2.W .* T(1.5); rtol = 8 * eps(T))
        # Bare NamedTuple for the Chain branch in update!
        θ_nt = (
            L1 = NamedTuple(), L2 = (L1 = NamedTuple(), L2 = (W = copy(ps_ch.L2.L2.W),)))
        dθ_nt = (
            L1 = NamedTuple(), L2 = (L1 = NamedTuple(), L2 = (W = copy(ps_ch.L2.L2.W),)))
        AbstractNeuralNetworks.update!(cs_chain, θ_nt, dθ_nt, T(0.5))
        @test isapprox(θ_nt.L2.L2.W, ps_ch.L2.L2.W .* T(1.5); rtol = 8 * eps(T))
        # Mixed NetworkParameters and NamedTuple for Chain branch in update!
        θ_mix1 = deepcopy(ps_ch)
        AbstractNeuralNetworks.update!(cs_chain, θ_mix1, dθ_nt, T(0.5))
        @test isapprox(θ_mix1.L2.L2.W, ps_ch.L2.L2.W .* T(1.5); rtol = 8 * eps(T))
        θ_mix2 = (
            L1 = NamedTuple(), L2 = (L1 = NamedTuple(), L2 = (W = copy(ps_ch.L2.L2.W),)))
        AbstractNeuralNetworks.update!(cs_chain, θ_mix2, deepcopy(ps_ch), T(0.5))
        @test isapprox(θ_mix2.L2.L2.W, ps_ch.L2.L2.W .* T(1.5); rtol = 8 * eps(T))
        # Reordered keys inside Chain branch in update!
        θ_reord = deepcopy(ps_ch)
        dθ_reord = (
            L2 = (L2 = (W = copy(ps_ch.L2.L2.W),), L1 = NamedTuple()), L1 = NamedTuple())
        AbstractNeuralNetworks.update!(cs_chain, θ_reord, dθ_reord, T(0.5))
        @test isapprox(θ_reord.L2.L2.W, ps_ch.L2.L2.W .* T(1.5); rtol = 8 * eps(T))
    end

    # Nested Chain inside ConcatLayer update! (with bare NamedTuple and NetworkParameters)
    cs_nested_chain = ConcatLayer(PolynomialLayer(2, 1), Chain(Chain(Linear(2, 2))))
    for T in (Float32, Float64)
        ps_nc = initialparameters(Xoshiro(0), GlorotUniform(), cs_nested_chain, CPU(), T)
        @test ps_nc.L2.L1.L1.W isa Matrix{T}
        θ_nc_nt = (L1 = NamedTuple(), L2 = (L1 = (L1 = (W = copy(ps_nc.L2.L1.L1.W),),),))
        dθ_nc_nt = (L1 = NamedTuple(), L2 = (L1 = (L1 = (W = fill(T(2.0), 2, 2),),),))
        AbstractNeuralNetworks.update!(cs_nested_chain, θ_nc_nt, dθ_nc_nt, T(0.5))
        @test isapprox(θ_nc_nt.L2.L1.L1.W, ps_nc.L2.L1.L1.W .+ T(1.0); rtol = 8 * eps(T))
        θ_nc_np = deepcopy(ps_nc)
        AbstractNeuralNetworks.update!(cs_nested_chain, θ_nc_np, dθ_nc_nt, T(0.5))
        @test isapprox(θ_nc_np.L2.L1.L1.W, ps_nc.L2.L1.L1.W .+ T(1.0); rtol = 8 * eps(T))
    end

    # Reordered NamedTuple keys match by key name in both evaluation and update!
    cs_two = ConcatLayer(Linear(2, 2), Linear(2, 2))
    for T in (Float32, Float64)
        W1 = T[1.0 0.0; 0.0 2.0]
        W2 = T[3.0 0.0; 0.0 4.0]
        xT = T[1.0, 1.0]
        ps_ord = (L1 = (W = copy(W1),), L2 = (W = copy(W2),))
        ps_swap = (L2 = (W = copy(W2),), L1 = (W = copy(W1),))
        @test cs_two(xT, ps_swap) == cs_two(xT, ps_ord)
        @test cs_two(xT, ps_swap) == T[1.0, 2.0, 3.0, 4.0]

        θ_ord = (L1 = (W = copy(W1),), L2 = (W = copy(W2),))
        dθ_swap = (L2 = (W = fill(T(10.0), 2, 2),), L1 = (W = fill(T(1.0), 2, 2),))
        AbstractNeuralNetworks.update!(cs_two, θ_ord, dθ_swap, one(T))
        @test θ_ord.L1.W == W1 .+ one(T)
        @test θ_ord.L2.W == W2 .+ T(10.0)

        θ_swap = (L2 = (W = copy(W2),), L1 = (W = copy(W1),))
        dθ_ord = (L1 = (W = fill(T(1.0), 2, 2),), L2 = (W = fill(T(10.0), 2, 2),))
        AbstractNeuralNetworks.update!(cs_two, θ_swap, dθ_ord, one(T))
        @test θ_swap.L1.W == W1 .+ one(T)
        @test θ_swap.L2.W == W2 .+ T(10.0)
    end
    # Mixed parameterless + stateful with reordered keys
    ps_cs64 = initialparameters(Xoshiro(0), GlorotUniform(), cs, CPU(), Float64)
    @test cs([0.3, -0.7], (L2 = ps_cs64.L2, L1 = ps_cs64.L1)) == cs([0.3, -0.7], ps_cs64)

    # Nested ConcatLayer and zero-parameter keyed branches (MaskedAffine all-false, Linear(2, 0))
    c_nested = ConcatLayer(ConcatLayer(PolynomialLayer(2, 1), FixedLinear([-1 1])),
        DictionaryLayer(2, (sin, cos)))
    @test input_dimension(c_nested) == 2 && output_dimension(c_nested) == 5
    @test parameterlength(c_nested) == 0
    @test initialparameters(Xoshiro(0), GlorotUniform(), c_nested, CPU(), Float32) ===
          NamedTuple()
    @test (@inferred c_nested(Float32[0.3, -0.7], NP)) isa Vector{Float32}
    @test AbstractNeuralNetworks.update!(c_nested, NP, NP, 0.5) === nothing

    # Nested stateful ConcatLayer update! (Float32 and Float64) and nested keyless ConcatLayer
    cs_nested_cat = ConcatLayer(Linear(2, 2), ConcatLayer(Linear(2, 2)))
    for T in (Float32, Float64)
        ps_nc = initialparameters(Xoshiro(0), GlorotUniform(), cs_nested_cat, CPU(), T)
        θ_nc = deepcopy(ps_nc)
        dθ_nc = (L1 = (W = fill(T(2.0), 2, 2),), L2 = (L1 = (W = fill(T(4.0), 2, 2),),))
        @test (@inferred AbstractNeuralNetworks.update!(cs_nested_cat, θ_nc, dθ_nc, T(0.5))) ===
              nothing
        @test isapprox(θ_nc.L1.W, ps_nc.L1.W .+ T(1.0); rtol = 8 * eps(T))
        @test isapprox(θ_nc.L2.L1.W, ps_nc.L2.L1.W .+ T(2.0); rtol = 8 * eps(T))
    end

    cs_keyless_cat = ConcatLayer(
        Linear(2, 2), ConcatLayer(PolynomialLayer(2, 1), FixedLinear([-1 1])))
    for T in (Float32, Float64)
        W1 = T[1.0 -2.0; 3.0 4.0]
        θ_kl = (L1 = (W = copy(W1),), L2 = NP)
        dθ_kl = (L1 = (W = fill(T(2.0), 2, 2),), L2 = NP)
        @test (@inferred AbstractNeuralNetworks.update!(cs_keyless_cat, θ_kl, dθ_kl, T(0.5))) ===
              nothing
        @test θ_kl.L1.W == W1 .+ one(T)
    end

    # Valid nested Chain inside ConcatLayer
    c_nested_ch = ConcatLayer(Chain(Chain(PolynomialLayer(2, 1))))
    @test input_dimension(c_nested_ch) == 2 && output_dimension(c_nested_ch) == 2
    @test parameterlength(c_nested_ch) == 0
    @test initialparameters(Xoshiro(0), GlorotUniform(), c_nested_ch, CPU(), Float32) ===
          NamedTuple()
    @test c_nested_ch(Float32[0.3, -0.7], NP) == Float32[0.3, -0.7]

    c_zero_mask = ConcatLayer(PolynomialLayer(2, 1),
        MaskedAffine(falses(2, 2); use_bias = false))
    c_lin0 = ConcatLayer(PolynomialLayer(2, 1), Linear(2, 0))
    c_ch_zm = ConcatLayer(
        PolynomialLayer(2, 1), Chain(MaskedAffine(falses(2, 2); use_bias = false)))
    for T in (Float32, Float64)
        xT = T[0.3, -0.7]
        ps_zm = initialparameters(Xoshiro(0), GlorotUniform(), c_zero_mask, CPU(), T)
        @test keys(ps_zm) == (:L1, :L2)
        @test ps_zm.L2.w isa Vector{T}
        y_zm = c_zero_mask(xT, ps_zm)
        @test y_zm isa Vector{T}
        @test isapprox(y_zm, T[0.3, -0.7, 0.0, 0.0]; rtol = 8 * eps(T))
        @test AbstractNeuralNetworks.update!(c_zero_mask, deepcopy(ps_zm), ps_zm, T(0.5)) ===
              nothing

        ps_l0 = initialparameters(Xoshiro(0), GlorotUniform(), c_lin0, CPU(), T)
        @test keys(ps_l0) == (:L1, :L2)
        @test ps_l0.L2.W isa Matrix{T}
        y_l0 = c_lin0(xT, ps_l0)
        @test y_l0 isa Vector{T}
        @test isapprox(y_l0, T[0.3, -0.7]; rtol = 8 * eps(T))
        @test AbstractNeuralNetworks.update!(c_lin0, deepcopy(ps_l0), ps_l0, T(0.5)) ===
              nothing

        ps_cz = initialparameters(Xoshiro(0), GlorotUniform(), c_ch_zm, CPU(), T)
        @test keys(ps_cz) == (:L1, :L2)
        y_cz = c_ch_zm(xT, ps_cz)
        @test y_cz isa Vector{T}
        @test isapprox(y_cz, T[0.3, -0.7, 0.0, 0.0]; rtol = 8 * eps(T))
    end

    # Type stability of ConcatLayer evaluation and initialparameters
    @test (@inferred c(Float32[0.3, -0.7], NP)) isa Vector{Float32}
    @test (@inferred initialparameters(Xoshiro(0), GlorotUniform(), c, CPU(), Float32)) ===
          NamedTuple()
    @test (@inferred initialparameters(Xoshiro(0), GlorotUniform(), cs, CPU(), Float32)) isa
          NamedTuple

    # Symbolic evaluation of both parameterless and stateful ConcatLayer
    @variables z[1:2] w[1:4]
    zv = collect(z)
    wv = collect(w)
    yc_sym = c(zv, NP)
    @test yc_sym isa Vector{Num}
    fc = build_function(yc_sym, zv...; expression = Val(false))[1]
    @test close_to(fc(0.3, -0.7), c([0.3, -0.7], NP); k = 16)

    ps64 = initialparameters(Xoshiro(0), GlorotUniform(), cs, CPU(), Float64)
    θ64, lay64 = flatten(ps64)
    ycs_sym = cs(zv, unflatten(lay64, wv))
    @test ycs_sym isa Vector{Num}
    fcs = build_function(ycs_sym, zv..., wv...; expression = Val(false))[1]
    @test close_to(fcs(0.3, -0.7, θ64...), cs([0.3, -0.7], ps64); k = 16)
end

@testset "ConcatLayer: validation and equality/hash (including Chain branches)" begin
    @test_throws r"^ArgumentError: ConcatLayer needs at least one layer" ConcatLayer()
    @test_throws r"^ArgumentError: ConcatLayer branch 1 is an empty Chain" ConcatLayer(Chain())
    @test_throws r"^ArgumentError: ConcatLayer branch 2 is an empty Chain" ConcatLayer(
        PolynomialLayer(2, 1), Chain())
    @test_throws r"^ArgumentError: ConcatLayer branch 1 contains an empty Chain" ConcatLayer(
        Chain(Chain()))
    @test_throws r"^ArgumentError: ConcatLayer branch 2 contains an empty Chain" ConcatLayer(
        PolynomialLayer(2, 1), Chain(Chain()))
    @test_throws r"^ArgumentError: ConcatLayer branch 1 contains an empty Chain" ConcatLayer(
        Chain(PolynomialLayer(2, 1), Chain()))
    @test_throws r"^ArgumentError: ConcatLayer branch 1 contains an empty Chain" ConcatLayer(
        Chain(Chain(Chain())))
    @test_throws r"^ArgumentError: ConcatLayer branch 1 contains an invalid layer of type Int(?:32|64)" ConcatLayer(
        Chain(42))
    @test_throws r"^DimensionMismatch: ConcatLayer: branch 1 has input dimension 2, branch 2 has input dimension 3" ConcatLayer(
        PolynomialLayer(2, 1), PolynomialLayer(3, 1))

    # Negative output_dimension and checked Int addition on summed output dimensions
    struct _NegOutLayer <: AbstractNeuralNetworks.AbstractExplicitLayer{2, -1} end
    @test_throws r"^ArgumentError: ConcatLayer branch 2 has negative output dimension -1" ConcatLayer(
        PolynomialLayer(2, 1), _NegOutLayer())
    struct _HugeOutLayer <: AbstractNeuralNetworks.AbstractExplicitLayer{2, typemax(Int)} end
    @test_throws r"^OverflowError: .* overflowed for type Int" ConcatLayer(
        _HugeOutLayer(), PolynomialLayer(2, 1))

    c = ConcatLayer(PolynomialLayer(2, 2), DictionaryLayer(2, (sin, cos)))
    @test_throws r"^DimensionMismatch: ConcatLayer expects an input of length 2, got 1" c(
        [0.3], NP)
    @test_throws r"^DimensionMismatch: ConcatLayer expects an input of length 2, got 3" c(
        [0.3, 0.4, 0.5], NP)

    cs = ConcatLayer(PolynomialLayer(2, 1), Linear(2, 2))
    ps_cs = initialparameters(Xoshiro(0), GlorotUniform(), cs, CPU(), Float64)
    @test_throws r"^ArgumentError: ConcatLayer has branches that require parameter keys and cannot be evaluated with empty parameters" cs(
        [0.3, -0.7], NP)
    @test_throws r"^ArgumentError: ConcatLayer expects branch parameter keys \(:L1, :L2\), got \(:L1,\)" cs(
        [0.3, -0.7], (L1 = NP,))
    @test_throws r"^ArgumentError: ConcatLayer expects branch parameter keys \(:L1, :L2\), got \(:L1, :L2, :L3\)" cs(
        [0.3, -0.7], (L1 = NP, L2 = ps_cs.L2, L3 = NP))
    @test_throws r"^ArgumentError: ConcatLayer expects branch parameter keys \(:L1, :L2\), got \(:foo, :bar\)" cs(
        [0.3, -0.7], (foo = NP, bar = ps_cs.L2))
    @test_throws r"^ArgumentError: ConcatLayer has branches that require parameter keys and cannot run update! with empty parameters" AbstractNeuralNetworks.update!(
        cs, NP, NP, 0.5)
    @test_throws r"^ArgumentError: ConcatLayer expects update! branch parameter keys \(:L1, :L2\), got \(\)" AbstractNeuralNetworks.update!(
        cs, NP, ps_cs, 0.5)
    @test_throws r"^ArgumentError: ConcatLayer expects update! branch gradient keys \(:L1, :L2\), got \(:L1,\)" AbstractNeuralNetworks.update!(
        cs, ps_cs, (L1 = NP,), 0.5)
    θ_guard = deepcopy(ps_cs)
    @test_throws r"^ArgumentError: ConcatLayer expects update! branch gradient keys \(:L1, :L2\), got \(:foo, :bar\)" AbstractNeuralNetworks.update!(
        cs, θ_guard, (foo = NP, bar = ps_cs.L2), 0.5)
    @test θ_guard == ps_cs
    @test_throws r"^ArgumentError: ConcatLayer expects update! branch parameter keys \(:L1, :L2\), got \(:foo, :bar\)" AbstractNeuralNetworks.update!(
        cs, (foo = NP, bar = deepcopy(ps_cs.L2)), (baz = NP, qux = ps_cs.L2), 0.5)

    # Zero-parameter branches that still require parameter keys reject empty NamedTuple()
    for layer_keyed0 in (
        ConcatLayer(PolynomialLayer(2, 1), MaskedAffine(falses(2, 2); use_bias = false)),
        ConcatLayer(PolynomialLayer(2, 1), Linear(2, 0)),
        ConcatLayer(Linear(2, 0)),
        ConcatLayer(
        PolynomialLayer(2, 1), Chain(MaskedAffine(falses(2, 2); use_bias = false))),
        ConcatLayer(ConcatLayer(PolynomialLayer(2, 1), Linear(2, 0)))
    )
        @test parameterlength(layer_keyed0) == 0
        @test_throws r"^ArgumentError: ConcatLayer has branches that require parameter keys and cannot be evaluated with empty parameters" layer_keyed0(
            [0.3, -0.7], NP)
        @test_throws r"^ArgumentError: ConcatLayer has branches that require parameter keys and cannot run update! with empty parameters" AbstractNeuralNetworks.update!(
            layer_keyed0, NP, NP, 0.5)
    end

    # Wrong keys inside a Chain branch in update! throw ArgumentError
    cs_ch = ConcatLayer(PolynomialLayer(2, 1), Chain(Linear(2, 2)))
    ps_csch = initialparameters(Xoshiro(0), GlorotUniform(), cs_ch, CPU(), Float64)
    @test_throws r"^ArgumentError: ConcatLayer expects update! Chain gradient keys \(:L1,\), got \(:bad,\)" AbstractNeuralNetworks.update!(
        cs_ch, deepcopy(ps_csch), (L1 = NP, L2 = (bad = ps_csch.L2.L1,)), 0.5)

    # Atomic validation before mutation in ConcatLayer update! (stateful earlier branch untouched)
    struct _CustomLeafLayer <: AbstractNeuralNetworks.AbstractExplicitLayer{2, 2} end
    for T in (Float32, Float64)
        cs_s_ch = ConcatLayer(Linear(2, 2), Chain(Linear(2, 2)))
        ps_s_ch = initialparameters(Xoshiro(0), GlorotUniform(), cs_s_ch, CPU(), T)
        θ_s_ch = deepcopy(ps_s_ch)
        dθ_bad_ch = (L1 = (W = fill(T(100), 2, 2),), L2 = (bad = (W = fill(T(1), 2, 2),),))
        @test_throws r"^ArgumentError: ConcatLayer expects update! Chain gradient keys \(:L1,\), got \(:bad,\)" AbstractNeuralNetworks.update!(
            cs_s_ch, θ_s_ch, dθ_bad_ch, one(T))
        @test θ_s_ch.L1.W == ps_s_ch.L1.W

        θ_bad_ch = (L1 = deepcopy(ps_s_ch.L1), L2 = (bad = deepcopy(ps_s_ch.L2.L1),))
        @test_throws r"^ArgumentError: ConcatLayer expects update! Chain parameter keys \(:L1,\), got \(:bad,\)" AbstractNeuralNetworks.update!(
            cs_s_ch, θ_bad_ch, ps_s_ch, one(T))
        @test θ_bad_ch.L1.W == ps_s_ch.L1.W

        cs_s_cat = ConcatLayer(Linear(2, 2), ConcatLayer(Linear(2, 2)))
        ps_s_cat = initialparameters(Xoshiro(0), GlorotUniform(), cs_s_cat, CPU(), T)
        θ_s_cat = deepcopy(ps_s_cat)
        dθ_bad_cat = (
            L1 = (W = fill(T(100), 2, 2),), L2 = (bad = (W = fill(T(1), 2, 2),),))
        @test_throws r"^ArgumentError: ConcatLayer expects update! branch gradient keys \(:L1,\), got \(:bad,\)" AbstractNeuralNetworks.update!(
            cs_s_cat, θ_s_cat, dθ_bad_cat, one(T))
        @test θ_s_cat.L1.W == ps_s_cat.L1.W

        θ_bad_cat = (L1 = deepcopy(ps_s_cat.L1), L2 = (bad = deepcopy(ps_s_cat.L2.L1),))
        @test_throws r"^ArgumentError: ConcatLayer expects update! branch parameter keys \(:L1,\), got \(:bad,\)" AbstractNeuralNetworks.update!(
            cs_s_cat, θ_bad_cat, ps_s_cat, one(T))
        @test θ_bad_cat.L1.W == ps_s_cat.L1.W

        θ_non_nt_cat = (L1 = deepcopy(ps_s_cat.L1), L2 = (deepcopy(ps_s_cat.L2.L1),))
        dθ_non_nt_cat = (L1 = (W = fill(T(100), 2, 2),), L2 = (ps_s_cat.L2.L1,))
        @test_throws r"^ArgumentError: ConcatLayer expects NamedTuple parameters and gradients in update!" AbstractNeuralNetworks.update!(
            cs_s_cat, θ_non_nt_cat, dθ_non_nt_cat, one(T))
        @test θ_non_nt_cat.L1.W == ps_s_cat.L1.W

        # Single-sided non-NamedTuple mismatches on a nested ConcatLayer branch
        θ_non_nt_only = (L1 = deepcopy(ps_s_cat.L1), L2 = (deepcopy(ps_s_cat.L2.L1),))
        dθ_nt_valid = (L1 = (W = fill(T(100), 2, 2),), L2 = deepcopy(ps_s_cat.L2))
        @test_throws r"^ArgumentError: ConcatLayer expects NamedTuple parameters and gradients in update!" AbstractNeuralNetworks.update!(
            cs_s_cat, θ_non_nt_only, dθ_nt_valid, one(T))
        @test θ_non_nt_only.L1.W == ps_s_cat.L1.W

        θ_nt_valid = deepcopy(ps_s_cat)
        dθ_non_nt_only = (L1 = (W = fill(T(100), 2, 2),), L2 = (ps_s_cat.L2.L1,))
        @test_throws r"^ArgumentError: ConcatLayer expects NamedTuple parameters and gradients in update!" AbstractNeuralNetworks.update!(
            cs_s_cat, θ_nt_valid, dθ_non_nt_only, one(T))
        @test θ_nt_valid.L1.W == ps_s_cat.L1.W

        cs_deep = ConcatLayer(Chain(Linear(2, 2), Chain(Linear(2, 2))))
        ps_deep = initialparameters(Xoshiro(0), GlorotUniform(), cs_deep, CPU(), T)
        θ_deep = deepcopy(ps_deep)
        dθ_bad_deep = (
            L1 = (L1 = (W = fill(T(5), 2, 2),), L2 = (bad = (W = fill(T(1), 2, 2),),)),)
        @test_throws r"^ArgumentError: ConcatLayer expects update! Chain gradient keys \(:L1,\), got \(:bad,\)" AbstractNeuralNetworks.update!(
            cs_deep, θ_deep, dθ_bad_deep, one(T))
        @test θ_deep.L1.L1.W == ps_deep.L1.L1.W

        W1_atom = T[1 -2; 3 4]
        cs_s_keyed0 = ConcatLayer(
            Linear(2, 2), ConcatLayer(PolynomialLayer(2, 1), Linear(2, 0)))
        θ_s_k0 = (L1 = (W = copy(W1_atom),), L2 = NP)
        dθ_s_k0 = (L1 = (W = fill(T(100), 2, 2),), L2 = NP)
        @test_throws r"^ArgumentError: ConcatLayer has branches that require parameter keys and cannot run update! with empty parameters" AbstractNeuralNetworks.update!(
            cs_s_keyed0, θ_s_k0, dθ_s_k0, one(T))
        @test θ_s_k0.L1.W == W1_atom

        cs_s_kl = ConcatLayer(
            Linear(2, 2), ConcatLayer(PolynomialLayer(2, 1), FixedLinear([-1 1])))
        θ_s_kl_half = (L1 = (W = copy(W1_atom),), L2 = NP)
        dθ_s_kl_half = (L1 = (W = fill(T(100), 2, 2),), L2 = (L1 = NP, L2 = NP))
        @test_throws r"^ArgumentError: ConcatLayer expects update! branch parameter keys \(:L1, :L2\), got \(\)" AbstractNeuralNetworks.update!(
            cs_s_kl, θ_s_kl_half, dθ_s_kl_half, one(T))
        @test θ_s_kl_half.L1.W == W1_atom

        # Symmetric reverse half-empty case: nonempty θ.L2 with empty dθ.L2 = NamedTuple()
        θ_s_kl_rev = (L1 = (W = copy(W1_atom),), L2 = (L1 = NP, L2 = NP))
        dθ_s_kl_rev = (L1 = (W = fill(T(100), 2, 2),), L2 = NP)
        @test_throws r"^ArgumentError: ConcatLayer expects update! branch gradient keys \(:L1, :L2\), got \(\)" AbstractNeuralNetworks.update!(
            cs_s_kl, θ_s_kl_rev, dθ_s_kl_rev, one(T))
        @test θ_s_kl_rev.L1.W == W1_atom

        # Leaf key validation runs before mutating any earlier branch
        cs_two_lin = ConcatLayer(Linear(2, 2), Linear(2, 2))
        θ_leaf_grad = (L1 = (W = copy(W1_atom),), L2 = (W = copy(W1_atom),))
        dθ_leaf_missing = (L1 = (W = fill(T(100), 2, 2),), L2 = NP)
        @test_throws r"^ArgumentError: ConcatLayer expects update! leaf gradient keys \(:W,\), got \(\)" AbstractNeuralNetworks.update!(
            cs_two_lin, θ_leaf_grad, dθ_leaf_missing, one(T))
        @test θ_leaf_grad.L1.W == W1_atom

        θ_leaf_missing = (L1 = (W = copy(W1_atom),), L2 = NP)
        dθ_leaf_valid = (L1 = (W = fill(T(100), 2, 2),), L2 = (W = fill(T(1), 2, 2),))
        @test_throws r"^ArgumentError: ConcatLayer expects update! leaf parameter keys \(:W,\), got \(\)" AbstractNeuralNetworks.update!(
            cs_two_lin, θ_leaf_missing, dθ_leaf_valid, one(T))
        @test θ_leaf_missing.L1.W == W1_atom

        θ_leaf_non_nt = (L1 = (W = copy(W1_atom),), L2 = copy(W1_atom))
        @test_throws r"^ArgumentError: ConcatLayer expects NamedTuple parameters and gradients in update!" AbstractNeuralNetworks.update!(
            cs_two_lin, θ_leaf_non_nt, dθ_leaf_valid, one(T))
        @test θ_leaf_non_nt.L1.W == W1_atom

        θ_leaf_valid = (L1 = (W = copy(W1_atom),), L2 = (W = copy(W1_atom),))
        dθ_leaf_non_nt = (L1 = (W = fill(T(100), 2, 2),), L2 = fill(T(1), 2, 2))
        @test_throws r"^ArgumentError: ConcatLayer expects NamedTuple parameters and gradients in update!" AbstractNeuralNetworks.update!(
            cs_two_lin, θ_leaf_valid, dθ_leaf_non_nt, one(T))
        @test θ_leaf_valid.L1.W == W1_atom

        # Affine and MaskedAffine leaf gradient validation (missing :b) and reordered leaf keys
        cs_aff = ConcatLayer(Linear(2, 2), Affine(2, 2))
        ps_aff = initialparameters(Xoshiro(0), GlorotUniform(), cs_aff, CPU(), T)
        θ_aff = deepcopy(ps_aff)
        dθ_aff_bad = (L1 = (W = fill(T(100), 2, 2),), L2 = (W = fill(T(1), 2, 2),))
        @test_throws r"^ArgumentError: ConcatLayer expects update! leaf gradient keys \(:W, :b\), got \(:W,\)" AbstractNeuralNetworks.update!(
            cs_aff, θ_aff, dθ_aff_bad, one(T))
        @test θ_aff.L1.W == ps_aff.L1.W
        dθ_aff_reord = (
            L1 = (W = fill(T(2), 2, 2),),
            L2 = (b = fill(T(3), 2), W = fill(T(4), 2, 2)))
        AbstractNeuralNetworks.update!(cs_aff, θ_aff, dθ_aff_reord, T(0.5))
        @test isapprox(θ_aff.L1.W, ps_aff.L1.W .+ one(T); rtol = 8 * eps(T))
        @test isapprox(θ_aff.L2.W, ps_aff.L2.W .+ T(2); rtol = 8 * eps(T))
        @test isapprox(θ_aff.L2.b, ps_aff.L2.b .+ T(1.5); rtol = 8 * eps(T))

        cs_ma = ConcatLayer(Linear(2, 2), MaskedAffine(trues(2, 2)))
        ps_ma = initialparameters(Xoshiro(0), GlorotUniform(), cs_ma, CPU(), T)
        θ_ma = deepcopy(ps_ma)
        dθ_ma_bad = (L1 = (W = fill(T(100), 2, 2),), L2 = (w = fill(T(1), 4),))
        @test_throws r"^ArgumentError: ConcatLayer expects update! leaf gradient keys \(:w, :b\), got \(:w,\)" AbstractNeuralNetworks.update!(
            cs_ma, θ_ma, dθ_ma_bad, one(T))
        @test θ_ma.L1.W == ps_ma.L1.W

        # Leaf mismatch inside a Chain branch and non-NamedTuple Chain branch
        θ_s_ch_leaf = deepcopy(ps_s_ch)
        dθ_s_ch_leaf = (L1 = (W = fill(T(100), 2, 2),), L2 = (L1 = NP,))
        @test_throws r"^ArgumentError: ConcatLayer expects update! leaf gradient keys \(:W,\), got \(\)" AbstractNeuralNetworks.update!(
            cs_s_ch, θ_s_ch_leaf, dθ_s_ch_leaf, one(T))
        @test θ_s_ch_leaf.L1.W == ps_s_ch.L1.W

        θ_s_ch_badtype = (L1 = deepcopy(ps_s_ch.L1), L2 = 42)
        @test_throws r"^ArgumentError: ConcatLayer expects NamedTuple or NetworkParameters for Chain branches in update!" AbstractNeuralNetworks.update!(
            cs_s_ch, θ_s_ch_badtype, ps_s_ch, one(T))
        @test θ_s_ch_badtype.L1.W == ps_s_ch.L1.W

        # Parameterless FixedLinear leaf no-op preserved alongside stateful branch
        cs_lin_fl = ConcatLayer(Linear(2, 2), FixedLinear([-1 1]))
        θ_lin_fl = (L1 = (W = copy(W1_atom),), L2 = NP)
        dθ_lin_fl = (L1 = (W = fill(T(2), 2, 2),), L2 = NP)
        @test AbstractNeuralNetworks.update!(cs_lin_fl, θ_lin_fl, dθ_lin_fl, T(0.5)) ===
              nothing
        @test θ_lin_fl.L1.W == W1_atom .+ one(T)

        # Generic custom AbstractLayer leaf validates that gradient holds every key of θ
        cs_custom = ConcatLayer(Linear(2, 2), _CustomLeafLayer())
        θ_custom = (L1 = (W = copy(W1_atom),), L2 = (a = T[1.0],))
        dθ_custom_bad = (L1 = (W = fill(T(100), 2, 2),), L2 = NP)
        @test_throws r"^ArgumentError: ConcatLayer expects update! leaf gradient keys \(:a,\), got \(\)" AbstractNeuralNetworks.update!(
            cs_custom, θ_custom, dθ_custom_bad, one(T))
        @test θ_custom.L1.W == W1_atom
    end

    @test_throws r"^DimensionMismatch: ConcatLayer type parameters \(2, 99\) do not match branch dimensions \(2, 7\)" ConcatLayer{
        2, 99,
        Tuple{
            PolynomialLayer{2, 5}, DictionaryLayer{2, 2, Tuple{typeof(sin), typeof(cos)}}}}(
        (PolynomialLayer(2, 2), DictionaryLayer(2, (sin, cos))))

    # Equality and hash with Chain branches holding FixedLinear + DictionaryLayer
    D = [-1 1]
    c1 = ConcatLayer(PolynomialLayer(2, 2),
        NestedSymbolicChain(FixedLinear(D), DictionaryLayer(1, (exp,))))
    c2 = ConcatLayer(PolynomialLayer(2, 2),
        NestedSymbolicChain(FixedLinear(copy(D)), DictionaryLayer(1, (exp,))))
    @test c1 == c2
    @test isequal(c1, c2)
    @test hash(c1) == hash(c2)
    @test c1 != ConcatLayer(
        NestedSymbolicChain(FixedLinear(D), DictionaryLayer(1, (exp,))),
        PolynomialLayer(2, 2))
    @test c1 != ConcatLayer(PolynomialLayer(2, 2))
    @test c1 != ConcatLayer(PolynomialLayer(2, 2),
        NestedSymbolicChain(FixedLinear([-1 2]), DictionaryLayer(1, (exp,))))

    # Chain hash directly
    ch1 = NestedSymbolicChain(FixedLinear(D), DictionaryLayer(1, (exp,)))
    ch2 = NestedSymbolicChain(FixedLinear(copy(D)), DictionaryLayer(1, (exp,)))
    @test ch1 == ch2
    @test isequal(ch1, ch2)
    @test hash(ch1) == hash(ch2)

    # NaN and -0.0 semantics for ConcatLayer ==, isequal and hash
    cnan1 = ConcatLayer(FixedLinear([NaN 1.0]), PolynomialLayer(2, 1))
    cnan2 = ConcatLayer(FixedLinear([NaN 1.0]), PolynomialLayer(2, 1))
    @test cnan1 != cnan2
    @test isequal(cnan1, cnan2)
    @test hash(cnan1) == hash(cnan2)
    cpz = ConcatLayer(FixedLinear([0.0 1.0]), PolynomialLayer(2, 1))
    cnz = ConcatLayer(FixedLinear([-0.0 1.0]), PolynomialLayer(2, 1))
    @test cpz == cnz
    @test !isequal(cpz, cnz)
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
            [MaskedAffine(Bool[0 1; 1 0])]),
        (FixedLinear([1.0 -2.0; 3.0 4.0]; b = [0.5, -0.5]),
            FixedLinear([1.0 -2.0; 3.0 4.0]; b = [0.5, -0.5]),
            [FixedLinear([1.0 -2.0; 3.0 4.0]),
                FixedLinear([1.0 -2.0; 3.0 5.0]; b = [0.5, -0.5]),
                FixedLinear([1.0 -2.0; 3.0 4.0]; b = [0.5, 0.5])]),
        (ConcatLayer(PolynomialLayer(2, 2), DictionaryLayer(2, (sin, cos))),
            ConcatLayer(PolynomialLayer(2, 2), DictionaryLayer(2, (sin, cos))),
            [ConcatLayer(DictionaryLayer(2, (sin, cos)), PolynomialLayer(2, 2)),
                ConcatLayer(PolynomialLayer(2, 2)),
                ConcatLayer(PolynomialLayer(2, 3), DictionaryLayer(2, (sin, cos)))])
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
        (MaskedAffine(mask), [0.2, 0.6, -0.4]),
        (FixedLinear([1 -2; 3 4]; b = [5, -1]), [0.2, 0.6]),
        (ConcatLayer(PolynomialLayer(2, 2), DictionaryLayer(2, (sin, cos))), [0.2, 0.6])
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
