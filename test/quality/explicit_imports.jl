using ExplicitImports
using AbstractNeuralNetworks
using Test

# Deliberate compatibility re-imports so downstream callers can reach them as
# `AbstractNeuralNetworks.<name>`.
const DELIBERATE_REIMPORTS = (
    :h5load,  # NeuralNetworkParameters
    :h5save,  # NeuralNetworkParameters
    :load,    # NeuralNetworkParameters
    :save    # NeuralNetworkParameters
)

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :h5load,  # NeuralNetworkParameters
    :h5save,  # NeuralNetworkParameters
    :load,    # NeuralNetworkParameters
    :save    # NeuralNetworkParameters
)
const KERNEL_INTERFACE_QUALIFIED = (
    :copyto!, # KernelInterface (re-exported by KernelAbstractions, not a direct dependency)
    :ones,    # KernelInterface (re-exported by KernelAbstractions, not a direct dependency)
    :zeros   # KernelInterface (re-exported by KernelAbstractions, not a direct dependency)
)
const NON_PUBLIC_QUALIFIED = (
    :Callable,  # Base
    :copyto!,   # KernelInterface (via KernelAbstractions)
    :ones,      # KernelInterface (via KernelAbstractions)
    :pullback,  # ZygoteRules
    :zeros     # KernelInterface (via KernelAbstractions)
)

const HDF5EXT_NON_PUBLIC_IMPORTS = (
    :Architecture, # AbstractNeuralNetworks
    :load,         # NeuralNetworkParameters
    :save         # NeuralNetworkParameters
)
const HDF5EXT_NON_PUBLIC_QUALIFIED = (
    :H5DataStore,  # HDF5
)

# `test_explicit_imports(AbstractNeuralNetworks; ...)` also walks extensions already loaded
# in the same worker process, so merge `HDF5Ext`'s ignore tuples into the root call.
test_explicit_imports(
    AbstractNeuralNetworks;
    no_implicit_imports = false, # package uses implicit `using` for stdlibs and core dependencies
    no_stale_explicit_imports = (; ignore = DELIBERATE_REIMPORTS),
    all_explicit_imports_are_public = (;
        ignore = (NON_PUBLIC_IMPORTS..., HDF5EXT_NON_PUBLIC_IMPORTS...)),
    all_qualified_accesses_are_public = (;
        ignore = (NON_PUBLIC_QUALIFIED..., HDF5EXT_NON_PUBLIC_QUALIFIED...)),
    all_qualified_accesses_via_owners = (; ignore = KERNEL_INTERFACE_QUALIFIED)
)

using HDF5
const HDF5_EXT = Base.get_extension(AbstractNeuralNetworks, :HDF5Ext)
@test HDF5_EXT isa Module
test_explicit_imports(
    HDF5_EXT;
    all_explicit_imports_are_public = (; ignore = HDF5EXT_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = HDF5EXT_NON_PUBLIC_QUALIFIED)
)
