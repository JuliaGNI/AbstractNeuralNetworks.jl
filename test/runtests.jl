using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "Utilities" include("utils/utils.jl")
    @safetestset "Activations" include("activation.jl")
    @safetestset "Named tuples of arrays" include("utils/named_tuple_of_arrays.jl")
    @safetestset "Abstract Layer" include("layers/abstract.jl")
    @safetestset "Dense Layer" include("layers/dense.jl")
    @safetestset "Linear Layer" include("layers/linear.jl")
    @safetestset "Affine Layer" include("layers/affine.jl")
    @safetestset "Symbolic layers" include("layers/symbolic_layers.jl")
    @safetestset "Chain" include("chain.jl")
    @safetestset "Nested symbolic chain" include("nested_symbolic_chain.jl")
    @safetestset "Neural Network" include("neural_network.jl")
    @safetestset "Neural Network constructors" include("integration/neural_network_constructors.jl")
    @safetestset "Parameters seam" include("integration/parameters_seam.jl")
    @safetestset "Static CPU Backend" include("static_cpu_backend.jl")
    @safetestset "Losses" include("losses.jl")
    @safetestset "Zygote pullback" include("pullback_for_applychain.jl")
    @safetestset "HDF5 save/load" include("integration/hdf5_ext.jl")
end
if "doctests" in GROUPS
    @safetestset "Doctests" include("quality/doctests.jl")
end
