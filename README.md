# AbstractNeuralNetworks.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaGNI.github.io/AbstractNeuralNetworks.jl/stable/)
[![Latest](https://img.shields.io/badge/docs-latest-blue.svg)](https://JuliaGNI.github.io/AbstractNeuralNetworks.jl/latest/)
[![Build Status](https://github.com/JuliaGNI/AbstractNeuralNetworks.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaGNI/AbstractNeuralNetworks.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaGNI/AbstractNeuralNetworks.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaGNI/AbstractNeuralNetworks.jl)
[![PkgEval](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/A/AbstractNeuralNetworks.svg)](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/A/AbstractNeuralNetworks.html)

AbstractNeuralNetworks.jl provides abstract interfaces and concrete building blocks for neural
networks, backed by [NeuralNetworkParameters.jl](https://github.com/JuliaGNI/NeuralNetworkParameters.jl).
It serves as a shared base package for downstream JuliaGNI packages such as
[GeometricMachineLearning.jl](https://github.com/JuliaGNI/GeometricMachineLearning.jl) and
[SymbolicNetworks.jl](https://github.com/JuliaGNI/SymbolicNetworks.jl).

## Features

- **Network, architecture, and model abstractions**: `AbstractNeuralNetwork`, `NeuralNetwork`,
  `AbstractNeuralNetworks.Architecture`, `AbstractNeuralNetworks.Model`, `initialparameters`,
  `parameterlength`, and `params`.
- **Explicit layers and compositions**: `Dense`, `Linear`, `Affine`, `PolynomialLayer`,
  `ProductLayer`, `DictionaryLayer`, `MaskedAffine`, `FixedLinear`, `ConcatLayer`, `Chain`, and
  `NestedSymbolicChain` (with `nested_symbolic_pr`, `nested_symbolic_prp`, and
  `parameter_partition`).
- **Activations and initializers**: the `Activation` hierarchy (`GenericActivation`,
  `IdentityActivation`, `SigmoidActivation`, `TanhActivation`, `SiLUActivation`, `SwishActivation`,
  `MishActivation`, `SnakeActivation`, `RationalActivation`, `SinActivation`, `GaussianActivation`,
  `GaborActivation`) together with `GlorotUniform`, `OneInitializer`, and `ZeroInitializer`.
- **Backend-aware allocation and transfer**: `NeuralNetworkBackend`, which unifies
  `KernelAbstractions.Backend` with `AbstractNeuralNetworks.CPUStatic` (for `StaticArrays.MArray`
  CPU parameters), along with `CPU`, `networkbackend`, and `changebackend`.
- **Losses and pullback interfaces**: `NetworkLoss`, `FeedForwardLoss`, and `AbstractPullback`,
  plus custom `ZygoteRules` pullback support for `Chain` evaluation.
- **Parameter container and HDF5 persistence**: `NeuralNetwork` stores parameters in a
  `NeuralNetworkParameters.NetworkParameters` container, and the weak-dependency extension
  `HDF5Ext` extends `save` and `load` for `NeuralNetwork` when `HDF5` is loaded.

## Installation

AbstractNeuralNetworks.jl requires Julia 1.12 or newer. Install it from the Julia REPL:

```julia
using Pkg
Pkg.add("AbstractNeuralNetworks")
```

## Quick Start

Construct a `Chain` and wrap it in a `NeuralNetwork`, evaluate it on an input vector, compute a
relative $L_2$ loss with `FeedForwardLoss`, and inspect its parameters:

```julia
using AbstractNeuralNetworks
using NeuralNetworkParameters: NetworkParameters

chain = Chain(Dense(4, 3, tanh), Dense(3, 2, tanh))
nn = NeuralNetwork(chain)

x = rand(4)
y = nn(x)

loss = FeedForwardLoss()
l = loss(nn, x, rand(2))

ps = params(nn)
ps isa NetworkParameters    # true
parameterlength(nn)         # 23
```

## Backends and Persistence

### Backends

`NeuralNetwork` allocates parameters on `CPU()` with element type `Float64` by default (other
`KernelAbstractions.Backend` backends default to `Float32`). Pass
`AbstractNeuralNetworks.CPUStatic()` to allocate dense CPU parameters as `StaticArrays.MArray`,
and use `changebackend` to move a network or parameter container between backends:

```julia
using AbstractNeuralNetworks

chain = Chain(Dense(4, 3, tanh), Dense(3, 2, tanh))
nn_static = NeuralNetwork(chain, AbstractNeuralNetworks.CPUStatic())
networkbackend(nn_static)               # AbstractNeuralNetworks.CPUStatic()

nn_cpu = changebackend(CPU(), nn_static)
networkbackend(nn_cpu)                  # CPU()
```

### HDF5 Persistence

Loading `HDF5` activates the `HDF5Ext` package extension, which provides
`AbstractNeuralNetworks.save` and `AbstractNeuralNetworks.load` for `NeuralNetwork` instances
(accepting either a file path or an open `HDF5.H5DataStore`). Reloading reconstructs the model
through `Chain(arch)` for a concrete subtype of `AbstractNeuralNetworks.Architecture`:

```julia
using AbstractNeuralNetworks
using HDF5

struct MyArchitecture <: AbstractNeuralNetworks.Architecture end
AbstractNeuralNetworks.Chain(::MyArchitecture) = Chain(Dense(4, 3, tanh), Linear(3, 2))

arch = MyArchitecture()
nn = NeuralNetwork(arch, CPU(), Float64)

AbstractNeuralNetworks.save("network.h5", nn)
nn_loaded = AbstractNeuralNetworks.load(NeuralNetwork, "network.h5", arch)
```

## Documentation

Full API reference and guides are available in the
[stable documentation](https://JuliaGNI.github.io/AbstractNeuralNetworks.jl/stable/) and the
[latest documentation](https://JuliaGNI.github.io/AbstractNeuralNetworks.jl/latest/).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and git
hooks.
