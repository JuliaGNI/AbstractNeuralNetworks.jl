abstract type Activation end
abstract type ScalarActivation <: Activation end
abstract type VectorActivation <: Activation end

struct IdentityActivation <: ScalarActivation end

(::IdentityActivation)(x) = x

struct SigmoidActivation <: ScalarActivation end

(::SigmoidActivation)(x, λ = 1) = 1/(1+exp(-λ*x))

struct TanhActivation <: ScalarActivation end

(::TanhActivation)(x) = tanh(x)

# The fixed-shape smooth activations below take one `Real`, work on `float(x)`, and convert each
# shape parameter to the type of `float(x)`, so a `Float32` argument, a `ForwardDiff.Dual` and a
# `Symbolics.Num` keep their type. Their formulas hold no branch on the value, so they evaluate on
# a `Symbolics.Num`. A non-finite argument gives the IEEE result of the formula, or the
# `DomainError` of `sin` or `cos`; no guard intercepts it.

# The logistic function 1/(1 + e^{-x}).
_logistic(x) = inv(one(x) + exp(-x))

# log(1 + e^x), as (x + |x|)/2 + log1p(e^{-|x|}): no overflow, no branch.
_softplus(x) = (x + abs(x)) / 2 + log1p(exp(-abs(x)))

"""
    SiLUActivation()

The sigmoid-weighted linear unit ``σ(x) = x s(x)`` with the logistic function
``s(x) = 1/(1 + e^{-x})``. It has no parameter.

`NaN` gives `NaN`, `Inf` gives `Inf`, and `-Inf` gives `NaN` (the IEEE value of ``-∞ ⋅ 0``).
"""
struct SiLUActivation <: ScalarActivation end

function (::SiLUActivation)(x::Real)
    y = float(x)
    y * _logistic(y)
end

"""
    SwishActivation(β = 2.0)

The Swish activation ``σ(x) = x s(βx)`` with the logistic function ``s(x) = 1/(1 + e^{-x})``.
The shape parameter `β` is fixed, finite and positive; it is stored as `float(β)`, and any other
value throws an `ArgumentError`.

`NaN` gives `NaN`, `Inf` gives `Inf`, and `-Inf` gives `NaN` (the IEEE value of ``-∞ ⋅ 0``).
"""
struct SwishActivation{T <: AbstractFloat} <: ScalarActivation
    β::T

    function SwishActivation(β::Real = 2.0)
        b = float(β)
        msg = "SwishActivation needs a finite β > 0, got β = $β"
        isfinite(b) && b > 0 || throw(ArgumentError(msg))
        new{typeof(b)}(b)
    end
end

function (σ::SwishActivation)(x::Real)
    y = float(x)
    # β = c γ with c the power of two at or below β, so c y is exact and e^{-βy} = (e^{-cy})^γ
    # carries no rounding of the product βy, which the logistic function amplifies by up to |βy|.
    c = ldexp(one(σ.β), exponent(σ.β))
    γ = σ.β / c
    y * inv(one(y) + exp(-convert(typeof(y), c) * y)^convert(typeof(y), γ))
end

"""
    MishActivation()

The Mish activation ``σ(x) = x \\tanh(\\operatorname{softplus}(x))`` with
``\\operatorname{softplus}(x) = \\log(1 + e^{x})``. It has no parameter.

`NaN` gives `NaN`, `Inf` gives `Inf`, and `-Inf` gives `NaN` (the IEEE value of ``-∞ + ∞`` in the
softplus).
"""
struct MishActivation <: ScalarActivation end

function (::MishActivation)(x::Real)
    y = float(x)
    y * tanh(_softplus(y))
end

"""
    SnakeActivation(α = 0.8)

The Snake activation ``σ(x) = x + α \\sin^2 x``. The shape parameter `α` is fixed with
``0 < α < 1``, which makes ``σ`` strictly monotone, ``σ'(x) = 1 + α \\sin 2x ≥ 1 - α > 0``; it is
stored as `float(α)`, and any other value throws an `ArgumentError`.

`NaN` gives `NaN`, and `±Inf` throws the `DomainError` of `sin`.
"""
struct SnakeActivation{T <: AbstractFloat} <: ScalarActivation
    α::T

    function SnakeActivation(α::Real = 0.8)
        a = float(α)
        msg = "SnakeActivation needs 0 < α < 1, got α = $α"
        0 < a < 1 || throw(ArgumentError(msg))
        new{typeof(a)}(a)
    end
end

function (σ::SnakeActivation)(x::Real)
    y = float(x)
    y + convert(typeof(y), σ.α) * sin(y)^2
end

"""
    RationalActivation()

The pole-free rational activation of degree ``(3, 2)``,
``σ(x) = (x + x^2/2 + x^3/4)/(1 + x^2/2)``. It has no parameter.

It is evaluated with ``s = 1/(1 + |x|)`` and ``t = x s`` as
``σ(x) = x (s^2 + t s/2 + t^2/4)/(s^2 + t^2/2)``: the numerator is a positive definite quadratic
form in ``(s, t)`` and the denominator a sum of positive terms, so the quotient neither overflows
at large ``|x|`` nor cancels at small ``|x|``.

`NaN` gives `NaN`, and `±Inf` gives `NaN` (the IEEE value of ``∞ ⋅ 0`` in ``t``).
"""
struct RationalActivation <: ScalarActivation end

function (::RationalActivation)(x::Real)
    y = float(x)
    s = inv(one(y) + abs(y))
    t = y * s
    y * (s^2 + t * s / 2 + t^2 / 4) / (s^2 + t^2 / 2)
end

"""
    SinActivation()

The activation ``σ(x) = \\sin x``. It has no parameter.

`NaN` gives `NaN`, and `±Inf` throws the `DomainError` of `sin`.
"""
struct SinActivation <: ScalarActivation end

(::SinActivation)(x::Real) = sin(float(x))

"""
    GaussianActivation()

The activation ``σ(x) = e^{-x^2}``. It has no parameter.

`NaN` gives `NaN`, and `±Inf` gives `0`.
"""
struct GaussianActivation <: ScalarActivation end

(::GaussianActivation)(x::Real) = exp(-float(x)^2)

"""
    GaborActivation(ω₀ = 2.0, s₀ = 0.7)

The real Gabor wavelet ``σ(x) = \\cos(ω_0 x) e^{-(s_0 x)^2}``. The frequency `ω₀` and the
width parameter `s₀` are fixed, finite and positive; they are stored promoted to one floating
type, and any other value throws an `ArgumentError`.

`NaN` gives `NaN`, and `±Inf` throws the `DomainError` of `cos`. So does a finite argument for
which ``ω_0 x`` overflows, such as `floatmax(Float64)` with the default ``ω_0 = 2``.
"""
struct GaborActivation{T <: AbstractFloat} <: ScalarActivation
    ω₀::T
    s₀::T

    function GaborActivation(ω₀::Real = 2.0, s₀::Real = 0.7)
        ω, s = float.(promote(ω₀, s₀))
        msg_ω = "GaborActivation needs a finite ω₀ > 0, got ω₀ = $ω₀"
        msg_s = "GaborActivation needs a finite s₀ > 0, got s₀ = $s₀"
        isfinite(ω) && ω > 0 || throw(ArgumentError(msg_ω))
        isfinite(s) && s > 0 || throw(ArgumentError(msg_s))
        new{typeof(ω)}(ω, s)
    end
end

function (σ::GaborActivation)(x::Real)
    y = float(x)
    ω₀ = convert(typeof(y), σ.ω₀)
    s₀ = convert(typeof(y), σ.s₀)
    cos(ω₀ * y) * exp(-(s₀ * y)^2)
end

struct GenericActivation{ST <: Base.Callable} <: ScalarActivation
    σ::ST
    function GenericActivation(σ)
        # TODO: Check if sigma takes scalar arguments and return scalar
        new{typeof(σ)}(σ)
    end
end

(act::GenericActivation)(args...) = act.σ(args...)

Activation(σ::Base.Callable) = GenericActivation(σ)
Activation(σ::Activation) = σ
Activation(::typeof(tanh)) = TanhActivation()
