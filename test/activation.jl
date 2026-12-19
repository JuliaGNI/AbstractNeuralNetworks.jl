using AbstractNeuralNetworks
using AbstractNeuralNetworks: ScalarActivation
using ForwardDiff
using LinearAlgebra: svdvals
using Random
using Symbolics
using Test

const NEW_ACTIVATIONS = (:SiLUActivation, :SwishActivation, :MishActivation,
    :SnakeActivation, :RationalActivation, :SinActivation, :GaussianActivation,
    :GaborActivation)

const DEFAULTS = (SiLUActivation(), SwishActivation(), MishActivation(), SnakeActivation(),
    RationalActivation(), SinActivation(), GaussianActivation(), GaborActivation())

# The relative bound holds where the function is well conditioned; Gaussian and Gabor take the
# mixed bound only.
relative_bound(σ) = !(σ isa GaussianActivation || σ isa GaborActivation)

_logistic(x) = inv(1 + exp(-x))

# The formula of each activation in `BigFloat`, with each shape parameter first rounded to the
# precision `T` of the argument, as the activation converts it.
reference(::SiLUActivation, x, T) = x * _logistic(x)
reference(σ::SwishActivation, x, T) = x * _logistic(big(T(σ.β)) * x)
reference(::MishActivation, x, T) = x * tanh(log1p(exp(x)))
reference(σ::SnakeActivation, x, T) = x + big(T(σ.α)) * sin(x)^2
reference(::RationalActivation, x, T) = (x + x^2 / 2 + x^3 / 4) / (1 + x^2 / 2)
reference(::SinActivation, x, T) = sin(x)
reference(::GaussianActivation, x, T) = exp(-x^2)
function reference(σ::GaborActivation, x, T)
    cos(big(T(σ.ω₀)) * x) * exp(-(big(T(σ.s₀)) * x)^2)
end

# The closed-form derivative of each activation in `BigFloat`, with each shape parameter first
# rounded to the precision `T` of the argument.
function derivative_reference(::SiLUActivation, x, T)
    s = _logistic(x)
    s * (1 + x * (1 - s))
end
function derivative_reference(σ::SwishActivation, x, T)
    β = big(T(σ.β))
    s = _logistic(β * x)
    s + β * x * s * (1 - s)
end
function derivative_reference(::MishActivation, x, T)
    t = tanh(log1p(exp(x)))
    t + x * (1 - t^2) * _logistic(x)
end
derivative_reference(σ::SnakeActivation, x, T) = 1 + big(T(σ.α)) * sin(2x)
function derivative_reference(::RationalActivation, x, T)
    P = x + x^2 / 2 + x^3 / 4
    dP = 1 + x + 3x^2 / 4
    Q = 1 + x^2 / 2
    (dP * Q - P * x) / Q^2
end
derivative_reference(::SinActivation, x, T) = cos(x)
derivative_reference(::GaussianActivation, x, T) = -2x * exp(-x^2)
function derivative_reference(σ::GaborActivation, x, T)
    ω = big(T(σ.ω₀))
    s = big(T(σ.s₀))
    (-ω * sin(ω * x) - 2s^2 * x * cos(ω * x)) * exp(-(s * x)^2)
end

function value_points(::Type{T}) where {T}
    vcat(T.(range(-10, 10; length = 2001)),
        T[1e-30, -1e-30, nextfloat(zero(T)), floatmin(T), 1e13, -1e13,
            floatmax(T) / 4, -floatmax(T) / 4, 0])
end

@testset "Exported ScalarActivation subtypes with docstrings" begin
    for name in NEW_ACTIVATIONS
        @test name in names(AbstractNeuralNetworks)
        type = getfield(AbstractNeuralNetworks, name)
        @test type <: ScalarActivation
        @test isstructtype(type)
        @test Base.Docs.hasdoc(AbstractNeuralNetworks, name)
    end
end

@testset "TanhActivation is exported" begin
    @test Base.isexported(AbstractNeuralNetworks, :TanhActivation)
    @test Activation(tanh) === TanhActivation()
end

@testset "Values against the BigFloat reference" begin
    instances = (DEFAULTS..., SwishActivation(1.5), SnakeActivation(0.5f0),
        GaborActivation(3.0, 0.4))
    for T in (Float32, Float64), σ in instances

        failures = []
        for x in value_points(T)
            y = σ(x)
            r = setprecision(() -> T(reference(σ, big(x), T)), BigFloat, 512)
            ok = typeof(y) === T && isfinite(y) &&
                 abs(y - r) <= 4eps(T) * max(abs(r), 1)
            if relative_bound(σ) && abs(r) >= floatmin(T)
                ok = ok && abs(y - r) <= 4eps(T) * abs(r)
            end
            ok || push!(failures, (x, y, r))
        end
        @test isempty(failures)
        isempty(failures) || @info "value failures" σ T first(failures, 5)
    end
end

@testset "Integer, Bool and non-concrete arguments" begin
    for σ in DEFAULTS
        @test σ(1) === σ(1.0)
        @test σ(true) === σ(1.0)
        v = Real[0.25]
        @test σ(v[1]) === σ(0.25)
    end
    # `Main` of a test run need not load the package, so the type may print qualified.
    no_method = r"^MethodError: no method matching \(::(AbstractNeuralNetworks\.)?SiLUActivation\)\(::Complex\{Int64\}\)"
    @test_throws no_method SiLUActivation()(1 + 2im)
end

@testset "NaN and ±Inf give the IEEE result of the formula" begin
    for T in (Float32, Float64)
        for σ in DEFAULTS
            @test isnan(σ(T(NaN)))
            @test typeof(σ(T(NaN))) === T
        end
        # SiLU and Swish: Inf - Inf in the exponent (x - |x|)/2 at Inf, -Inf ⋅ 0 at -Inf.
        for σ in (SiLUActivation(), SwishActivation())
            @test isnan(σ(T(Inf)))
            @test isnan(σ(-T(Inf)))
            @test typeof(σ(T(Inf))) === T
        end
        @test MishActivation()(T(Inf)) === T(Inf)
        @test isnan(MishActivation()(-T(Inf)))
        @test isnan(RationalActivation()(T(Inf)))
        @test isnan(RationalActivation()(-T(Inf)))
        @test GaussianActivation()(T(Inf)) === zero(T)
        @test GaussianActivation()(-T(Inf)) === zero(T)
        for (σ, f) in ((SnakeActivation(), "sin"), (SinActivation(), "sin"),
            (GaborActivation(), "cos"))
            # Julia 1.14 sets the function and the variable of the message in backticks.
            phrase = Regex("^DomainError with -?Inf:\\n`?$f\\(x\\)`? " *
                           "is only defined for finite `?x`?")
            @test_throws phrase σ(T(Inf))
            @test_throws phrase σ(-T(Inf))
        end
        # A finite argument for which ω₀ x overflows throws as ±Inf does; below that it gives 0.
        overflow = r"^DomainError with -?Inf:\n`?cos\(x\)`? is only defined for finite `?x`?"
        @test_throws overflow GaborActivation()(floatmax(T))
        @test_throws overflow GaborActivation()(-floatmax(T))
        @test GaborActivation()(floatmax(T) / 2) == 0
    end
end

# The `ArgumentError` of a call, or `nothing` where the call returns.
function argument_error(f)
    try
        f()
        nothing
    catch err
        err isa ArgumentError ? err : rethrow()
    end
end

@testset "Shape parameters are validated at construction" begin
    @test SwishActivation() isa SwishActivation{Float32}
    @test SwishActivation().β === 2.0f0
    @test SwishActivation(2) isa SwishActivation{Float64}
    @test SwishActivation(2).β === 2.0
    @test SnakeActivation() isa SnakeActivation{Float32}
    @test SnakeActivation().α === 0.8f0
    @test SnakeActivation(0.5) isa SnakeActivation{Float64}
    @test SnakeActivation(0.5).α === 0.5
    @test SnakeActivation(0.5f0) isa SnakeActivation{Float32}
    @test SnakeActivation(0.5f0).α === 0.5f0
    @test GaborActivation() isa GaborActivation{Float32}
    @test (GaborActivation().ω₀, GaborActivation().s₀) === (2.0f0, 0.7f0)
    # The default s₀ = 0.7 is taken in the floating type of ω₀.
    @test GaborActivation(3.0).s₀ === 0.7
    @test GaborActivation(3.0f0).s₀ === 0.7f0
    @test GaborActivation(3) isa GaborActivation{Float64}
    @test (GaborActivation(3).ω₀, GaborActivation(3).s₀) === (3.0, 0.7)
    @test GaborActivation(Float16(3)).s₀ === Float16(0.7)
    @test GaborActivation(big(3.0)).s₀ == big(7) / 10
    @test GaborActivation(3.0, 0.4) isa GaborActivation{Float64}
    @test (GaborActivation(3.0, 0.4).ω₀, GaborActivation(3.0, 0.4).s₀) === (3.0, 0.4)
    @test GaborActivation(2, 0.7f0) isa GaborActivation{Float32}
    @test (GaborActivation(2, 0.7f0).ω₀, GaborActivation(2, 0.7f0).s₀) === (2.0f0, 0.7f0)

    refused = [
        [(() -> SwishActivation(β), r"^SwishActivation needs a finite β > 0, got β = ")
         for β in (0, -1, NaN, Inf)]...,
        [(() -> SnakeActivation(α), r"^SnakeActivation needs 0 < α < 1, got α = ")
         for α in (0, 1, 1.0, -0.2, 1.5, NaN)]...,
        [(() -> GaborActivation(ω₀, 0.7),
             r"^GaborActivation needs a finite ω₀ > 0, got ω₀ = ")
         for ω₀ in (0, -2, Inf, NaN)]...,
        [(() -> GaborActivation(2.0, s₀),
             r"^GaborActivation needs a finite s₀ > 0, got s₀ = ")
         for s₀ in (0, -0.7, NaN, Inf)]...
    ]
    for (call, phrase) in refused
        err = argument_error(call)
        @test err isa ArgumentError
        @test err !== nothing && occursin(phrase, err.msg)
    end
end

@testset "Snake is strictly monotone" begin
    for σ in (SnakeActivation(), SnakeActivation(0.5))
        α = Float64(σ.α)
        xs = range(-10, 10; length = 2001)
        d = [ForwardDiff.derivative(σ, x) for x in xs]
        @test eltype(d) === Float64
        @test all(>=(1 - α - 8eps(Float64)), d)
        # σ' = 1 + α sin 2x ≤ 1 - α + 2α (x - x₀)² near a minimum x₀, which lies within h/2 of
        # a grid point of step h.
        @test abs(minimum(d) - (1 - α)) <= 2α * (step(xs) / 2)^2 + 8eps(Float64)
    end
end

@testset "Derivatives through ForwardDiff" begin
    # SiLU, Swish(2), Mish, Snake, Rational, Sin, Gaussian, Gabor; Mish's is tanh(log 2).
    at_zero = (1 / 2, 1 / 2, 3 / 5, 1, 1, 1, 0, 0)
    for T in (Float32, Float64), (σ, d0) in zip(DEFAULTS, at_zero)

        for x in T.((-1.3, 0, 0.25, 1.7))
            d = ForwardDiff.derivative(σ, x)
            r = setprecision(() -> T(derivative_reference(σ, big(x), T)), BigFloat, 512)
            @test typeof(d) === T
            @test abs(d - r) <= 16eps(T) * max(abs(r), 1)
        end
        @test abs(ForwardDiff.derivative(σ, zero(T)) - d0) <= 16eps(T)
    end
    # e^{-βx} overflows at x = -120, -1000 and -1e13 in Float32, and at -1000 and -1e13 in Float64;
    # the derivative of SiLU and Swish stays finite and tiny there.
    for T in (Float32, Float64), σ in (SiLUActivation(), SwishActivation())

        for x in T.((-120, -1000, -1e13))
            d = ForwardDiff.derivative(σ, x)
            r = setprecision(() -> T(derivative_reference(σ, big(x), T)), BigFloat, 512)
            @test typeof(d) === T
            @test isfinite(d)
            @test abs(d - r) <= 16eps(T) * max(abs(r), 1)
        end
    end
    # Below -floatmax(T)/2, y - |y| would overflow; the derivative of Swish, about 0 there, stays
    # finite.
    for T in (Float32, Float64), σ in (SwishActivation(), SwishActivation(1.5))

        for x in (-floatmax(T), prevfloat(-floatmax(T) / 2))
            d = ForwardDiff.derivative(σ, x)
            @test typeof(d) === T
            @test isfinite(d)
            @test abs(d) <= floatmin(T)
        end
    end
    # A `Float32` dual number stays a `Float32` dual number.
    dual = ForwardDiff.Dual(0.3f0, 1.0f0)
    for σ in DEFAULTS
        @test ForwardDiff.valtype(typeof(σ(dual))) === Float32
    end
end

# A pre-activation of exactly 0, of either sign, is what a network produces at x = 0 or b = 0.
# There σ'(0) = 1/2 and σ''(0) = β/2 for Swish, β = 1 for SiLU, through Symbolics and through
# nested ForwardDiff alike.
@testset "First and second derivatives of SiLU and Swish at ±0" begin
    Symbolics.@variables z
    cases = ((SiLUActivation(), 1), (SwishActivation(), 2), (SwishActivation(1.5), 1.5))
    for (σ, β) in cases
        d1_sym = build_function(Symbolics.derivative(σ(z), z), z; expression = Val(false))
        d2_sym = build_function(Symbolics.derivative(Symbolics.derivative(σ(z), z), z), z;
            expression = Val(false))
        for T in (Float32, Float64), x in (zero(T), -zero(T))

            d1 = ForwardDiff.derivative(σ, x)
            d2 = ForwardDiff.derivative(t -> ForwardDiff.derivative(σ, t), x)
            @test typeof(d1) === T
            @test typeof(d2) === T
            @test abs(d1 - T(1 / 2)) <= 4eps(T)
            @test abs(d2 - T(β) / 2) <= 4eps(T)
            @test abs(d1_sym(x) - 1 / 2) <= 4eps(T)
            @test abs(d2_sym(x) - T(β) / 2) <= 4eps(T)
        end
        # The Hessian of p ↦ σ(w x + b) in p = (w, x, b) at x = 0: w x is -0.0 for w < 0.
        for T in (Float32, Float64), (w, b) in ((-2, 0), (-2, -0.0), (0.5, 0))

            H = ForwardDiff.hessian(p -> σ(p[1] * p[2] + p[3]), T[w, 0, b])
            h = T(β) / 2
            H_ref = T[0 1/2 0; 1/2 w^2*h w*h; 0 w*h h]
            @test eltype(H) === T
            @test all(abs.(H - H_ref) .<= 4eps(T))
        end
    end
end

# Where e^{-β|x|} underflows, the nested ForwardDiff second derivative of Swish stays finite and
# agrees with σ'' = β s (1 - s) (2 + β x (1 - 2s)), s = s(βx), from 30 to ±floatmax(T). The
# reference takes s (1 - s) = e^{-β|x|}/(1 + e^{-β|x|})² and 1 - 2s = -tanh(βx/2), since 1 - s
# cancels to 0 in `BigFloat` at large βx.
@testset "Second derivative of Swish where the exponential underflows" begin
    for T in (Float32, Float64), σ in (SwishActivation(), SwishActivation(1.5))

        β = big(T(σ.β))
        for x₀ in T[30, 60, 120, 400, 1e13, floatmax(T)], x in (x₀, -x₀)

            d2 = ForwardDiff.derivative(t -> ForwardDiff.derivative(σ, t), x)
            r = setprecision(BigFloat, 512) do
                e = exp(-β * abs(big(x)))
                T(β * e / (1 + e)^2 * (2 - β * big(x) * tanh(β * big(x) / 2)))
            end
            @test typeof(d2) === T
            @test isfinite(d2)
            @test abs(d2 - r) <= 16eps(T) * max(abs(r), floatmin(T))
        end
    end
end

# The argument's floating type, not the type of the stored shape parameters, sets the type of the
# value and of its ForwardDiff derivatives: the defaults store `Float32` parameters and the other
# instances `Float64` ones, and each argument keeps its type. The second derivative is checked
# where it is claimed, for SiLU and Swish.
@testset "The argument's type sets the result type" begin
    instances = (DEFAULTS..., SwishActivation(1.5), SnakeActivation(0.5),
        GaborActivation(3.0, 0.4))
    for σ in instances, T in (Float16, Float32, Float64, BigFloat)

        x = T(0.3)
        @test @inferred(σ(x)) isa T
        @test @inferred(ForwardDiff.derivative(σ, x)) isa T
    end
    for σ in (SiLUActivation(), SwishActivation(), SwishActivation(1.5)),
        T in (Float16, Float32, Float64, BigFloat)

        x = T(0.3)
        @test @inferred(ForwardDiff.derivative(t -> ForwardDiff.derivative(σ, t), x)) isa T
    end
end

@testset "Evaluation on Symbolics.Num" begin
    Symbolics.@variables z
    for σ in DEFAULTS
        y = σ(z)
        @test y isa Num
        f = build_function(y, z; expression = Val(false))
        for x in (-3.1, -0.4, 0.0, 0.25, 2.7)
            @test abs(f(x) - σ(x)) <= 4eps(Float64) * max(abs(σ(x)), 1)
        end
    end
end

@testset "Dense with each new activation" begin
    for T in (Float32, Float64), σ in DEFAULTS

        layer = Dense(2, 3, σ)
        ps = initialparameters(Random.Xoshiro(0), GlorotUniform(), layer, CPU(), T)
        x = T[0.3, -0.7]
        y = layer(x, ps)
        @test y isa Vector{T}
        @test length(y) == 3
        @test y == σ.(ps.W * x .+ ps.b)
    end
end

# The negative control of a trainable shape: a scale `λ` of the pre-activation, `a σ(λ (w x + b))`,
# makes `(w, b, λ) → (c w, c b, λ / c)` a gauge, so the Jacobian with respect to the parameters has
# a null direction; with a fixed activation it has full column rank.
@testset "Gauge negative control for a trainable scale" begin
    σ = SiLUActivation()
    for (T, gauge_bound) in ((Float64, 1e-14), (Float32, 1e-6))
        xs = T.(range(-1, 1; length = 12))
        trainable(p) = [p[1] * σ(p[4] * (p[2] * x + p[3])) for x in xs]
        fixed(p) = [p[1] * σ(p[2] * x + p[3]) for x in xs]
        J_trainable = ForwardDiff.jacobian(trainable, T[0.8, 1.3, -0.4, 1.7])
        J_fixed = ForwardDiff.jacobian(fixed, T[0.8, 1.3, -0.4])
        @test eltype(J_trainable) === T
        @test eltype(J_fixed) === T
        s_trainable = svdvals(J_trainable)
        s_fixed = svdvals(J_fixed)
        @test eltype(s_trainable) === T
        @test s_trainable[end] / s_trainable[1] < gauge_bound
        @test s_fixed[end] / s_fixed[1] > 1e-2
    end
end
