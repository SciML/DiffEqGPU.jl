"""
    GPUTsit5()

Fifth-order Tsitouras Runge-Kutta method specialized for `EnsembleGPUKernel` ODE
solves.

Use `GPUTsit5` as the ODE algorithm when solving an `EnsembleProblem` with
`EnsembleGPUKernel`:

```julia
solve(
    ensemble_prob, GPUTsit5(), EnsembleGPUKernel(backend);
    trajectories = 10_000, adaptive = false, dt = 0.1f0
)
```

`GPUTsit5` supports the `EnsembleGPUKernel` restrictions, including out-of-place ODE
functions over GPU-compatible static state containers. For a similar CPU implementation,
see `SimpleATsit5` from SimpleDiffEq.jl.

# Returns

A `GPUTsit5` algorithm selector.

# Throws

The constructor has no runtime checks. `solve` throws when the problem is not compatible
with the `EnsembleGPUKernel` restrictions.
"""
struct GPUTsit5 <: GPUODEAlgorithm end

"""
    GPUTsit5IController()

Fifth-order Tsitouras method with a current-error-only integral (I) step-size
controller for `EnsembleGPUKernel`. The Runge-Kutta tableau, error estimate, and
interpolation are the same as [`GPUTsit5`](@ref); fixed-step solves are identical.

For adaptive solves, the next step is multiplied by
`clamp(0.9 * E^(-1/5), 0.2, 5)`, where `E` is the scaled error norm. Zero error
uses the maximum growth factor. The same rule applies after rejected steps.
Use `EnsembleGPUKernel(backend, 0.0)`; CPU offloading is not supported.

Generally prefer the PI-controlled [`GPUTsit5`](@ref), which has more stable
step-size control. On simple nonstiff benchmarks such as Lorenz, an I controller
can appear faster at identical tolerances partly because it achieves lower
accuracy. Compare performance at matched achieved error.
"""
struct GPUTsit5IController <: GPUODEAlgorithm end

"""
    GPUVern7()

Seventh-order Verner Runge-Kutta method specialized for `EnsembleGPUKernel` ODE
solves.

Use `GPUVern7` for non-stiff ODE ensemble solves that satisfy the `EnsembleGPUKernel`
kernel-generation restrictions:

```julia
solve(
    ensemble_prob, GPUVern7(), EnsembleGPUKernel(backend);
    trajectories = 10_000, adaptive = false, dt = 0.1f0
)
```

# Returns

A `GPUVern7` algorithm selector.

# Throws

`solve` throws when the problem is not compatible with the `EnsembleGPUKernel`
restrictions.
"""
struct GPUVern7 <: GPUODEAlgorithm end

"""
    GPUVern9()

Ninth-order Verner Runge-Kutta method specialized for `EnsembleGPUKernel` ODE solves.

Use `GPUVern9` for high-accuracy non-stiff ODE ensemble solves that satisfy the
`EnsembleGPUKernel` kernel-generation restrictions:

```julia
solve(
    ensemble_prob, GPUVern9(), EnsembleGPUKernel(backend);
    trajectories = 10_000, adaptive = false, dt = 0.1f0
)
```

# Returns

A `GPUVern9` algorithm selector.

# Throws

`solve` throws when the problem is not compatible with the `EnsembleGPUKernel`
restrictions.
"""
struct GPUVern9 <: GPUODEAlgorithm end

"""
    GPURosenbrock23(; autodiff = Val{true}())

Second/third-order Rosenbrock-W method specialized for stiff `EnsembleGPUKernel` ODE
solves.

# Keyword Arguments

  - `autodiff`: whether automatic differentiation is used for derivative generation.
    This accepts either a `Bool` or `Val{Bool}`; pass `false` or `Val{false}()` when
    providing the required derivatives manually.

```julia
solve(
    ensemble_prob, GPURosenbrock23(), EnsembleGPUKernel(backend);
    trajectories = 10_000
)
```

# Returns

A `GPURosenbrock23` algorithm selector.

# Throws

`solve` throws when the problem does not provide GPU-compatible derivative information.
"""
struct GPURosenbrock23{AD} <: GPUODEImplicitAlgorithm{AD} end

"""
    GPURodas3(; autodiff = Val{true}())

Third-order Rosenbrock method specialized for stiff `EnsembleGPUKernel` ODE solves.

# Keyword Arguments

  - `autodiff`: whether automatic differentiation is used for derivative generation.
    This accepts either a `Bool` or `Val{Bool}`; pass `false` or `Val{false}()` when
    providing the required derivatives manually.

```julia
solve(ensemble_prob, GPURodas3(), EnsembleGPUKernel(backend); trajectories = 10_000)
```

# Returns

A `GPURodas3` algorithm selector.

# Throws

`solve` throws when the problem does not provide GPU-compatible derivative information.
It also throws when a singular mass matrix (algebraic equations) is combined with
`saveat`, `tstops` or continuous callbacks, because `GPURodas3` has no dense output for
them. Use `GPURodas4`, `GPURodas42` or `GPURodas5P` for those problems. A fixed last step
that would cross the end of `tspan` is shortened to end there.
"""
struct GPURodas3{AD} <: GPUODEImplicitAlgorithm{AD} end

"""
    GPURodas4(; autodiff = Val{true}())

Fourth-order Rosenbrock method specialized for stiff `EnsembleGPUKernel` ODE solves.

# Keyword Arguments

  - `autodiff`: whether automatic differentiation is used for derivative generation.
    This accepts either a `Bool` or `Val{Bool}`; pass `false` or `Val{false}()` when
    providing the required derivatives manually.

```julia
solve(ensemble_prob, GPURodas4(), EnsembleGPUKernel(backend); trajectories = 10_000)
```

# Returns

A `GPURodas4` algorithm selector.

# Throws

`solve` throws when the problem does not provide GPU-compatible derivative information.
"""
struct GPURodas4{AD} <: GPUODEImplicitAlgorithm{AD} end

"""
    GPURodas42(; autodiff = Val{true}())

Fourth-order Rosenbrock method specialized for stiff `EnsembleGPUKernel` ODE solves.

# Keyword Arguments

  - `autodiff`: whether automatic differentiation is used for derivative generation.
    This accepts either a `Bool` or `Val{Bool}`; pass `false` or `Val{false}()` when
    providing the required derivatives manually.

```julia
solve(ensemble_prob, GPURodas42(), EnsembleGPUKernel(backend); trajectories = 10_000)
```

# Returns

A `GPURodas42` algorithm selector.

# Throws

`solve` throws when the problem does not provide GPU-compatible derivative information.
"""
struct GPURodas42{AD} <: GPUODEImplicitAlgorithm{AD} end

"""
    GPURodas5P(; autodiff = Val{true}())

Fifth-order Rosenbrock method specialized for stiff `EnsembleGPUKernel` ODE solves.

# Keyword Arguments

  - `autodiff`: whether automatic differentiation is used for derivative generation.
    This accepts either a `Bool` or `Val{Bool}`; pass `false` or `Val{false}()` when
    providing the required derivatives manually.

```julia
solve(ensemble_prob, GPURodas5P(), EnsembleGPUKernel(backend); trajectories = 10_000)
```

# Returns

A `GPURodas5P` algorithm selector.

# Throws

`solve` throws when the problem does not provide GPU-compatible derivative information.
"""
struct GPURodas5P{AD} <: GPUODEImplicitAlgorithm{AD} end

"""
    GPUKvaerno3(; autodiff = Val{true}())

Third-order ESDIRK method specialized for stiff `EnsembleGPUKernel` ODE solves.

# Keyword Arguments

  - `autodiff`: whether automatic differentiation is used for derivative generation.
    This accepts either a `Bool` or `Val{Bool}`; pass `false` or `Val{false}()` when
    providing the required derivatives manually.

```julia
solve(ensemble_prob, GPUKvaerno3(), EnsembleGPUKernel(backend); trajectories = 10_000)
```

# Returns

A `GPUKvaerno3` algorithm selector.

# Throws

`solve` throws when the problem does not provide GPU-compatible derivative information.
"""
struct GPUKvaerno3{AD} <: GPUODEImplicitAlgorithm{AD} end

"""
    GPUKvaerno5(; autodiff = Val{true}())

Fifth-order ESDIRK method specialized for stiff `EnsembleGPUKernel` ODE solves.

# Keyword Arguments

  - `autodiff`: whether automatic differentiation is used for derivative generation.
    This accepts either a `Bool` or `Val{Bool}`; pass `false` or `Val{false}()` when
    providing the required derivatives manually.

```julia
solve(ensemble_prob, GPUKvaerno5(), EnsembleGPUKernel(backend); trajectories = 10_000)
```

# Returns

A `GPUKvaerno5` algorithm selector.

# Throws

`solve` throws when the problem does not provide GPU-compatible derivative information.
"""
struct GPUKvaerno5{AD} <: GPUODEImplicitAlgorithm{AD} end

for Alg in [:GPURosenbrock23, :GPURodas3, :GPURodas4, :GPURodas42, :GPURodas5P, :GPUKvaerno3, :GPUKvaerno5]
    @eval begin
        function $Alg(; autodiff = Val{true}())
            return $Alg{_unwrap_val(autodiff)}()
        end
    end
end

"""
    GPUEM()

Euler-Maruyama method with weak order 1.0 specialized for `EnsembleGPUKernel` SDE
solves.

```julia
solve(
    ensemble_prob, GPUEM(), EnsembleGPUKernel(backend);
    trajectories = 10_000, adaptive = false, dt = 0.1f0
)
```

# Returns

A `GPUEM` algorithm selector.

# Throws

`solve` throws when the SDE noise structure is not supported by the kernel implementation.
"""
struct GPUEM <: GPUSDEAlgorithm end

"""
    GPUSIEA()

Weak order 2.0 SIEA method for Ito SDEs specialized for `EnsembleGPUKernel` SDE
solves.

```julia
solve(
    ensemble_prob, GPUSIEA(), EnsembleGPUKernel(backend);
    trajectories = 10_000, adaptive = false, dt = 0.1f0
)
```

# Returns

A `GPUSIEA` algorithm selector.

# Throws

`solve` throws when the SDE noise structure is not diagonal or otherwise unsupported.
"""
struct GPUSIEA <: GPUSDEAlgorithm end
