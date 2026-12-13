using AbstractNeuralNetworks
using AbstractNeuralNetworks: IdentityActivation
using Random
using Test

i = ones(2)
o = zero(i)

c = Chain(Dense(2, 2, x -> x),
    Dense(2, 2, x -> x),
    Dense(2, 2, x -> x))

@test parameterlength(c) == 18

@test eachindex(c) == 1:3

# A chain maps from the input dimension of its first layer to the output dimension of its last.
@test input_dimension(Chain(Dense(3, 4, tanh), Affine(4, 5), Linear(5, 2))) == 3
@test output_dimension(Chain(Dense(3, 4, tanh), Affine(4, 5), Linear(5, 2))) == 2

p2 = initialparameters(Random.default_rng(), OneInitializer(), c, CPU(), Float64)

@test Chain(Dense(2, 2, IdentityActivation()), Dense(2, 2, IdentityActivation())) ==
      Chain(Chain(Dense(2, 2, IdentityActivation())), Dense(2, 2, IdentityActivation()))

c = Chain(Dense(2, 2, x -> x))

@test parameterlength(c) == 6

p = initialparameters(Random.default_rng(), OneInitializer(), c, CPU(), Float64)

@test c(i, p) == 3 .* i

AbstractNeuralNetworks.update!(c, p, p, 1.0)

@test c(i, p) == 6 .* i

c = Chain(Dense(2, 2, x -> x),
    Dense(2, 2, x -> x))

p = initialparameters(Random.default_rng(), OneInitializer(), c, CPU(), Float64)

@test c(i, p) == 7 .* i

AbstractNeuralNetworks.update!(c, p, p, 1.0)

@test c(i, p) == 26 .* i

c = Chain(Affine(2, 2),
    Affine(2, 2),
    Affine(2, 2))

p = initialparameters(Random.default_rng(), OneInitializer(), c, CPU(), Float64)

@test c(i, p) == 15 .* i

AbstractNeuralNetworks.update!(c, p, p, 1.0)

@test c(i, p) == 106 .* i

# A whole set as a bare `NamedTuple`, the shape `SymbolicNeuralNetworks` passes for a symbolic network.
@test c(i, NamedTuple(p)) == 106 .* i
