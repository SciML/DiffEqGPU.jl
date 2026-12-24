# [Developer Interfaces](@id developer_interfaces)

The APIs on this page are developer-facing. They are documented and versioned so that
DiffEqGPU, SciML, and solver-extension code can share the same contracts, but ordinary
users should prefer the documented algorithm constructors and `solve` interface.

## Ensemble Algorithms

```@docs
DiffEqGPU.EnsembleArrayAlgorithm
DiffEqGPU.EnsembleKernelAlgorithm
DiffEqGPU.maxthreads
DiffEqGPU.maybe_prefer_blocks
DiffEqGPU.lufact!
DiffEqGPU.LinSolveGPUSplitFactorize
```

`lufact!(backend, W, ipiv)` provides a KernelAbstractions fallback for batched LU with
partial pivoting, including AMDGPU and JLArrays. CPU and CUDA have specialized
implementations. The factors are stored in `W` and the row interchanges in `ipiv`, for a
`LinSolveGPUSplitFactorize(len, nfacts, ipiv)`. Without `ipiv`, `lufact!` doesn't pivot and
each matrix must admit factorization without zero pivots.

`EnsembleGPUArray` calls the three-argument method, so a backend extension with its own
batched LU should implement that one. A singular matrix must not throw, so that it affects
only its own trajectory.

## Problem Conversion

`make_prob_compatible` is the generic conversion hook used before passing a batch of
problems to the lower-level kernel interface. Backend extensions may add methods to the
developer interfaces above, but should preserve the documented return and mutation rules.

`make_static_storage` is the per-value hook it uses to turn `u0` and parameters into
storage a kernel can hold. Packages owning a type that is not isbits add a method for it
so their type survives the trip to the device; see
[Parameters that are not plain numbers](@ref modelingtoolkit_gpu_initialization).

```@docs
DiffEqGPU.make_prob_compatible
DiffEqGPU.make_static_storage
```

## Kernel ODE and SDE Algorithms

```@docs
DiffEqGPU.GPUODEAlgorithm
DiffEqGPU.GPUSDEAlgorithm
DiffEqGPU.GPUODEImplicitAlgorithm
```

## Kernel Nonlinear Solvers

```@docs
DiffEqGPU.AbstractNLSolver
DiffEqGPU.AbstractNLSolverCache
DiffEqGPU.NLSolver
```

## Kernel DAE Initialization

```@docs
DiffEqGPU.ImmutableSCCNonlinearProblem
```

## Lower-Level Solve Interfaces

These entry points drive the kernel and array solver paths directly, without constructing
an `EnsembleSolution`. See [Using the Lower Level API](@ref lowerlevel) for a worked
example.

```@docs
DiffEqGPU.vectorized_solve
DiffEqGPU.vectorized_asolve
DiffEqGPU.vectorized_map_solve
```
