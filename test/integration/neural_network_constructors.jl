using AbstractNeuralNetworks
using Test
import Random

using AbstractNeuralNetworks: params, CPUStatic
using JLArrays: JLBackend

function test_different_cpu_constructors(::Type{T}) where {T <: Number}
    model = Chain(Dense(4, 5, tanh), Linear(5, 4))
    Random.seed!(123)
    nn1 = NeuralNetwork(model, CPU(), T)
    Random.seed!(123)
    nn2 = NeuralNetwork(model, T)
    Random.seed!(123)
    nn3 = T == Float64 ? NeuralNetwork(model, CPU()) : nn2
    Random.seed!(123)
    nn4 = T == Float64 ? NeuralNetwork(model) : nn3

    @test params(nn1) == params(nn2) == params(nn3) == params(nn4)
end

test_different_cpu_constructors(Float16)
test_different_cpu_constructors(Float32)
test_different_cpu_constructors(Float64)

# Without an element type, `CPU()` and `CPUStatic()` default to `Float64` and every other
# KernelAbstractions backend to `Float32`; `JLBackend` stands in for a device backend.

@test eltype(params(NeuralNetwork(Chain(Dense(4, 5, tanh)), CPU())).L1.W) == Float64
@test eltype(params(NeuralNetwork(Chain(Dense(4, 5, tanh)), CPUStatic())).L1.W) == Float64
@test eltype(params(NeuralNetwork(Chain(Dense(4, 5, tanh)), JLBackend())).L1.W) == Float32

# The layer keys `:L1, :L2, …` follow from the type of the chain, so a network built from a
# concrete chain has a concrete type, on every backend and with or without an element type.

using AbstractNeuralNetworks: initialparameters, DefaultInitializer, NetworkParameters

@testset "concrete chains infer concrete networks" begin
    chains = (Chain(Dense(4, 5, tanh), Linear(5, 4)) => (:L1, :L2),
        Chain(Dense(4, 5, tanh), Dense(5, 5, tanh), Linear(5, 4)) => (:L1, :L2, :L3),
        nested_symbolic_pr(2, (sin, cos)) => (:L1, :L2, :L3, :L4))
    for (chain, layerkeys) in chains
        for T in (Float32, Float64)
            @test @inferred(NeuralNetwork(chain, T)) isa NeuralNetwork
        end
        for backend in (CPU(), CPUStatic(), JLBackend())
            @test @inferred(NeuralNetwork(chain, backend)) isa NeuralNetwork
            @test keys(params(NeuralNetwork(chain, backend))) == layerkeys
            for T in (Float32, Float64)
                @test @inferred(NeuralNetwork(chain, backend, T)) isa NeuralNetwork
                @test @inferred(initialparameters(
                    Random.default_rng(), DefaultInitializer(),
                    chain, backend, T)) isa NetworkParameters
            end
        end
    end
end

# `NeuralNetwork` stores `PT <: NetworkParameters`. A bare layer's `initialparameters` returns the
# plain `NamedTuple` its functor takes, so it cannot be stored -- every entry point should say that
# rather than raising a `MethodError` against the inner four-argument constructor.

layer = Dense(4, 5, tanh)

@test_throws ArgumentError NeuralNetwork(layer, Float64)
@test_throws ArgumentError NeuralNetwork(layer, CPU(), Float64)
@test_throws ArgumentError NeuralNetwork(layer, CPU())
@test_throws ArgumentError NeuralNetwork(layer)

# `Chain` forwards keyword arguments to each layer's `initialparameters`, as its docstring promises,
# so a layer has to tolerate them.

@test_nowarn NeuralNetwork(Chain(layer), Float64; unused_by_dense = 1)
