"""
    EnsembleCPUArray()

An `EnsembleArrayAlgorithm` which utilizes the CPU kernels to parallelize each ODE solve
with their separate ODE integrator on each kernel. This method is meant to be a debugging
counterpart to `EnsembleGPUArray`, having the same behavior and using the same
KernelAbstractions.jl process to build the combined ODE, but without the restrictions of
`f` being a GPU-compatible kernel function.

It is unlikely that this method is useful beyond library development and debugging, as
almost any case should be faster with `EnsembleThreads` or `EnsembleDistributed`.

# Returns

An `EnsembleCPUArray` algorithm selector for the CPU-backed array ensemble path.

# Examples

```julia
ensemblealg = EnsembleCPUArray()
solve(ensemble_prob, Tsit5(), ensemblealg; trajectories = 100)
```
"""
struct EnsembleCPUArray <: EnsembleArrayAlgorithm end

"""
    EnsembleGPUArray(backend, cpu_offload = 0.2)

An `EnsembleArrayAlgorithm` that uses one kernel per trajectory while storing the
trajectories in a batched array. This is the appropriate choice when the ODE solver or
right-hand side cannot be compiled into one fused `EnsembleGPUKernel` solve.

# Fields

  - `backend`: the `KernelAbstractions` backend used for the batched computation.
  - `cpu_offload`: the fraction of trajectories solved on the CPU. The default is `0.2`.

# Arguments

  - `backend`: a `KernelAbstractions` backend, such as `CUDA.CUDABackend()` or
    `KernelAbstractions.CPU()`.
  - `cpu_offload`: the fraction of trajectories to offload to CPU execution. The
    two-argument constructor stores this value as a `Float64`; the one-argument constructor
    defaults to `0.2`.

# Independent adaptive ODE solves

Pass `independent_adaptivity = true` to `solve` to run a separate OrdinaryDiffEq integrator for
each trajectory. Each integrator controls its own timestep, accepts or rejects its
own trials, and performs its own linear solves on the host. A device batch evaluates
the outstanding right-hand sides, analytic Jacobians, or analytic time gradients at
each trajectory's own state and time. Solver-generated derivatives also use batched
evaluations when the RHS supports the solver's scalar types.

```julia
sol = solve(
    ensemble_prob, Rodas5P(), EnsembleGPUArray(backend);
    trajectories = 1000, independent_adaptivity = true, batch_size = 128, saveat = 0.1
)
```

Use plain ODE problems with a common state vector length and common GPU-compatible RHS
and derivative functions that accept column views. Set read-only parameters with a
common layout on each trajectory problem. The parameters can be scalars, numeric
vectors, or GPU-compatible structs. Request `saveat` or saved timesteps with
`callback = nothing` and `dense = false`. All batches use the selected backend for
function evaluations.
The returned states are host arrays.
Choose a `batch_size` that balances device throughput and the memory used by the
active host integrators.

# Returns

An `EnsembleGPUArray` algorithm selector.

# Throws

The constructor itself does not validate backend support. Unsupported right-hand sides,
callbacks, or solver combinations throw when the ensemble is solved.

# Per-trajectory timesteps

For ODEs, set `dt` on the problem returned by `prob_func` to choose a physical timestep
for each trajectory when `solve` omits `dt`. Batches with at least one problem-level
timestep group trajectories with equal `dt` and `tspan` into one solve. A `dt` passed
directly to `solve` overrides the problem settings and uses normalized time on
`[0, 1]` for batches with different spans.
Use `adaptive = false` for fixed steps. With adaptivity enabled, `dt` sets the initial
step and each group adapts together.
Use a small set of step sizes to retain large groups on the GPU.
For independent adaptive stepping with a compatible solver, use [`EnsembleGPUKernel`](@ref).

```julia
prob_func = (prob, ctx) -> remake(prob; dt = timesteps[ctx.sim_id])
ensemble_prob = EnsembleProblem(prob; prob_func)
sol = solve(
    ensemble_prob, Tsit5(), EnsembleGPUArray(backend);
    trajectories = length(timesteps), adaptive = false
)
```

# Limitations

The shared-timestep mode requires being able to generate a kernel for `f` using
KernelAbstractions.jl and solving the resulting ODE defined over `CuArray` input types.
This introduces the following limitations on its usage:

  - Not all standard Julia `f` functions are allowed. Only Julia `f` functions which are
    capable of being compiled into a GPU kernel are allowed. This notably means that
    certain features of Julia can cause issues inside of kernel, like:

      + Allocating memory (building arrays)
      + Linear algebra (anything that calls BLAS)
      + Broadcast

  - Not all ODE solvers are allowed, only those from OrdinaryDiffEq.jl. The tested feature
    set from OrdinaryDiffEq.jl includes:

      + Explicit Runge-Kutta methods
      + Implicit Runge-Kutta methods
      + Rosenbrock methods
      + DiscreteCallbacks and ContinuousCallbacks
  - Stiff ODEs require the analytical solution of every derivative function it requires.
    For example, Rosenbrock methods require the Jacobian and the gradient with respect to
    time, and so these two functions are required to be given. Note that they can be
    generated by the
    [ModelingToolkit.jl](https://docs.sciml.ai/ModelingToolkit/stable/)
    approach.
  - To use multiple GPUs over clusters, one must manually set up one process per GPU. See
    the multi-GPU tutorial for more details.

!!! warn

    A callback that calls `terminate!` stops all trajectories sharing that solve.

# Examples

```julia
using DiffEqGPU, CUDA, OrdinaryDiffEq
function lorenz(du, u, p, t)
    du[1] = p[1] * (u[2] - u[1])
    du[2] = u[1] * (p[2] - u[3]) - u[2]
    du[3] = u[1] * u[2] - p[3] * u[3]
    return
end

u0 = Float32[1.0; 0.0; 0.0]
tspan = (0.0f0, 100.0f0)
p = [10.0f0, 28.0f0, 8 / 3.0f0]
prob = ODEProblem(lorenz, u0, tspan, p)
prob_func = (prob, ctx) -> remake(prob, p = rand(Float32, 3) .* p)
monteprob = EnsembleProblem(prob; prob_func, safetycopy = false)
@time sol = solve(
    monteprob, Tsit5(), EnsembleGPUArray(CUDADevice()),
    trajectories = 10_000, saveat = 1.0f0
)
```
"""
struct EnsembleGPUArray{Backend} <: EnsembleArrayAlgorithm
    backend::Backend
    cpu_offload::Float64
end

"""
    EnsembleGPUKernel(backend, cpu_offload = 0.0)

A massively parallel ensemble algorithm that generates one GPU kernel for the complete
fixed-step ODE or SDE solve. It minimizes kernel-launch overhead, at the cost of stricter
requirements on the problem and solver.

# Fields

  - `dev`: the `KernelAbstractions` backend used to launch the fused kernel.
  - `cpu_offload`: the fraction of trajectories solved on the CPU. The default is `0.0`.

# Arguments

  - `backend`: a `KernelAbstractions` backend, such as `CUDA.CUDABackend()` or
    `KernelAbstractions.CPU()`.
  - `cpu_offload`: the fraction of trajectories to offload to CPU execution. The
    two-argument constructor stores this value as a `Float64`; the one-argument constructor
    defaults to `0.0`.

# Returns

An `EnsembleGPUKernel` algorithm selector.

# Throws

The constructor itself does not validate kernel compatibility. Unsupported state containers,
right-hand sides, callbacks, or solver combinations throw when the ensemble is solved.

# Limitations

  - Not all standard Julia `f` functions are allowed. Only Julia `f` functions which are
    capable of being compiled into a GPU kernel are allowed. This notably means that
    certain features of Julia can cause issues inside a kernel, like:

    + Allocating memory (building arrays)
    + Linear algebra (anything that calls BLAS)
    + Broadcast

  - Only out-of-place `f` definitions are allowed. Coupled with the requirement of not
    allowing for memory allocations, this means that the ODE must be defined with
    `StaticArray` initial conditions.
  - Only specific ODE solvers are allowed. This includes:

    + GPUTsit5
    + GPUVern7
    + GPUVern9
  - To use multiple GPUs over clusters, one must manually set up one process per GPU. See
    the multi-GPU tutorial for more details.

# Examples

```julia
using DiffEqGPU, CUDA, OrdinaryDiffEq, StaticArrays

function lorenz(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du1 = σ * (u[2] - u[1])
    du2 = u[1] * (ρ - u[3]) - u[2]
    du3 = u[1] * u[2] - β * u[3]
    return SVector{3}(du1, du2, du3)
end

u0 = @SVector [1.0f0; 0.0f0; 0.0f0]
tspan = (0.0f0, 10.0f0)
p = @SVector [10.0f0, 28.0f0, 8 / 3.0f0]
prob = ODEProblem{false}(lorenz, u0, tspan, p)
prob_func = (prob, ctx) -> remake(prob, p = (@SVector rand(Float32, 3)) .* p)
monteprob = EnsembleProblem(prob; prob_func, safetycopy = false)

@time sol = solve(
    monteprob, GPUTsit5(), EnsembleGPUKernel(CUDA.CUDABackend()), trajectories = 10_000,
    adaptive = false, dt = 0.1f0
)
```
"""
struct EnsembleGPUKernel{Dev} <: EnsembleKernelAlgorithm
    dev::Dev
    cpu_offload::Float64
end

cpu_alg = Dict(
    GPUTsit5 => (GPUSimpleTsit5(), GPUSimpleATsit5()),
    GPUVern7 => (GPUSimpleVern7(), GPUSimpleAVern7()),
    GPUVern9 => (GPUSimpleVern9(), GPUSimpleAVern9())
)

# Work around the fact that Zygote cannot handle the task system
# Work around the fact that Zygote isderiving fails with constants?
function EnsembleGPUArray(dev)
    return EnsembleGPUArray(dev, 0.2)
end

function EnsembleGPUKernel(dev)
    return EnsembleGPUKernel(dev, 0.0)
end

function ChainRulesCore.rrule(::Type{<:EnsembleGPUArray})
    return EnsembleGPUArray(0.0), _ -> NoTangent()
end

ZygoteRules.@adjoint function EnsembleGPUArray(dev)
    EnsembleGPUArray(dev, 0.0), _ -> nothing
end
