struct ParamWrapper{P, T}
    params::P
    data::T
end

function Adapt.adapt_structure(to, ps::ParamWrapper{P, T}) where {P, T}
    return ParamWrapper(
        adapt(to, ps.params),
        adapt(to, ps.data)
    )
end

struct ODETimeGradient{F}
    f::F
end

function Adapt.adapt_structure(to, gradient::ODETimeGradient)
    return ODETimeGradient(Adapt.adapt(to, gradient.f))
end

@inline (g::ODETimeGradient)(du, u, p, t) = g.f(du, u, p, t)
@inline (g::ODETimeGradient)(u, p, t) = g.f(u, p, t)

@inline scale_affine_rate(f, value, duration) = value * duration
# The time gradient of duration * f(u, p, t₀ + duration * τ) carries two factors of duration.
@inline scale_affine_rate(::ODETimeGradient, value, duration) = (value * duration) * duration

# Per-trajectory parameter argument for `EnsembleGPUArray` kernels.
#
# `pack_ordinary_parameters` distinguishes layouts: a 1-D `AbstractVector{<:Number}` is a
# batch of scalars and yields `p[i]::Number`; an `nparam × ntraj` matrix (including
# `ntraj = 1`) yields the column view `p[:, i]`. A bare `Number` covers a singleton
# scalar left as a scalar. Non-numeric containers use `p[i]`.
@inline ensemble_param(p::Number, ::Integer) = p
@inline function ensemble_param(p::AbstractArray{<:Number}, i::Integer)
    if ndims(p) == 1
        return @inbounds p[i]
    else
        return @view p[:, i]
    end
end
@inline ensemble_param(p::AbstractArray, i::Integer) = @inbounds p[i]

# The reparameterization is adapted from:https://github.com/rtqichen/torchdiffeq/issues/122#issuecomment-738978844
# Map normalized time t∈[0,1] to each trajectory's physical tspan via a separate
# local `t_phys`. Reassigning the kernel argument `t` leaks across CPU workgroup lanes.
@muladd @kernel function gpu_kernel(
        f, du, @Const(u),
        @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(t)
    ) where {P, T}
    i = @index(Global, Linear)
    @inbounds p = params[i].params
    @inbounds tspan = params[i].data
    duration = tspan[2] - tspan[1]
    t_phys = duration * t + tspan[1]
    @views @inbounds f(du[:, i], u[:, i], p, t_phys)
    @inbounds for j in 1:size(du, 1)
        du[j, i] = scale_affine_rate(f, du[j, i], duration)
    end
end

@muladd @kernel function gpu_kernel_oop(
        f, du, @Const(u),
        @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(t)
    ) where {P, T}
    i = @index(Global, Linear)
    @inbounds p = params[i].params
    @inbounds tspan = params[i].data
    duration = tspan[2] - tspan[1]
    t_phys = duration * t + tspan[1]
    @views @inbounds x = f(u[:, i], p, t_phys)
    @inbounds for j in 1:size(du, 1)
        du[j, i] = scale_affine_rate(f, x[j], duration)
    end
end

@muladd @kernel function gpu_kernel(f, du, @Const(u), @Const(p), @Const(t))
    i = @index(Global, Linear)
    @views @inbounds f(du[:, i], u[:, i], ensemble_param(p, i), t)
end

# `du` holds `[dv; dx]` in physical time, so both halves are scaled like in `gpu_kernel`.
@muladd @kernel function dynamical_kernel(
        f, du, u,
        @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(t)
    ) where {P, T}
    i = @index(Global, Linear)
    @inbounds p = params[i].params
    @inbounds tspan = params[i].data
    t_phys = (tspan[2] - tspan[1]) * t + tspan[1]
    @views @inbounds f(du[:, i], u[:, i], p, t_phys)
    @inbounds for j in 1:size(du, 1)
        du[j, i] = du[j, i] * (tspan[2] - tspan[1])
    end
end

@muladd @kernel function dynamical_kernel(f, du, u, @Const(p), @Const(t))
    i = @index(Global, Linear)
    @views @inbounds f(du[:, i], u[:, i], ensemble_param(p, i), t)
end

@muladd @kernel function gpu_kernel_oop(f, du, @Const(u), @Const(p), @Const(t))
    i = @index(Global, Linear)
    @views @inbounds x = f(u[:, i], ensemble_param(p, i), t)
    @inbounds for j in 1:size(du, 1)
        du[j, i] = x[j]
    end
end

@muladd @kernel function jac_kernel(
        f, J, @Const(u),
        @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(t)
    ) where {P, T}
    i = @index(Global, Linear) - 1
    section = (1 + (i * size(u, 1))):((i + 1) * size(u, 1))
    @inbounds p = params[i + 1].params
    @inbounds tspan = params[i + 1].data

    # reparameterization
    t_phys = (tspan[2] - tspan[1]) * t + tspan[1]

    @views @inbounds f(J[section, section], u[:, i + 1], p, t_phys)
    @inbounds for j in section, k in section

        J[k, j] = J[k, j] * (tspan[2] - tspan[1])
    end
end

@muladd @kernel function jac_kernel_oop(
        f, J, @Const(u),
        @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(t)
    ) where {P, T}
    i = @index(Global, Linear) - 1
    section = (1 + (i * size(u, 1))):((i + 1) * size(u, 1))

    @inbounds p = params[i + 1].params
    @inbounds tspan = params[i + 1].data

    # reparameterization
    t_phys = (tspan[2] - tspan[1]) * t + tspan[1]

    @views @inbounds x = f(u[:, i + 1], p, t_phys)

    @inbounds for j in section, k in section

        J[k, j] = x[k, j] * (tspan[2] - tspan[1])
    end
end

@muladd @kernel function jac_kernel(f, J, @Const(u), @Const(p), @Const(t))
    i = @index(Global, Linear) - 1
    section = (1 + (i * size(u, 1))):((i + 1) * size(u, 1))
    @views @inbounds f(J[section, section], u[:, i + 1], ensemble_param(p, i + 1), t)
end

@muladd @kernel function jac_kernel_oop(f, J, @Const(u), @Const(p), @Const(t))
    i = @index(Global, Linear) - 1
    section = (1 + (i * size(u, 1))):((i + 1) * size(u, 1))
    @views @inbounds x = f(u[:, i + 1], ensemble_param(p, i + 1), t)
    @inbounds for j in section, k in section

        J[k, j] = x[k, j]
    end
end

# The integrator that a callback sees for trajectory `i`. With different time spans, `t` is the
# normalized time and `p` holds `ParamWrapper`s, like in `gpu_kernel`.
@inline function column_integrator(u, t, p, i)
    return @views @inbounds FakeIntegrator(u[:, i], t, ensemble_param(p, i))
end
@inline function column_integrator(u, t, params::AbstractArray{<:ParamWrapper}, i)
    @inbounds (; params, data) = params[i]
    t0, tf = data
    t_phys = @muladd (tf - t0) * t + t0
    # Rounding can miss `tf`, and a condition like `t >= tf` must hold at the end.
    t_phys = ifelse(isone(t), oftype(t_phys, tf), t_phys)
    return @views @inbounds FakeIntegrator(u[:, i], t_phys, params)
end

@inline trajectory_condition(condition, integrator) =
    condition(integrator.u, integrator.t, integrator)

@muladd @kernel function discrete_condition_kernel(condition, cur, @Const(u), @Const(t), @Const(p))
    i = @index(Global, Linear)
    @inbounds cur[i] = trajectory_condition(condition, column_integrator(u, t, p, i))
end

@muladd @kernel function discrete_affect!_kernel(affect!, cur, u, t, p)
    i = @index(Global, Linear)
    @inbounds cur[i] && affect!(column_integrator(u, t, p, i))
end

@muladd @kernel function continuous_condition_kernel(
        condition, out, @Const(u), @Const(t),
        @Const(p)
    )
    i = @index(Global, Linear)
    @inbounds out[i] = trajectory_condition(condition, column_integrator(u, t, p, i))
end

# `affect!` or `affect_neg!` is `nothing` when crossings in that direction have no effect.
@inline apply_affect!(affect!, integrator) = affect!(integrator)
@inline apply_affect!(::Nothing, integrator) = nothing

@muladd @kernel function continuous_affect!_kernel(
        affect!, affect_neg!, simultaneous_events, u, t, p
    )
    i = @index(Global, Linear)
    @inbounds event_direction = simultaneous_events[i]
    if event_direction == Int8(1)
        @inbounds apply_affect!(affect!, column_integrator(u, t, p, i))
    elseif event_direction == Int8(-1)
        @inbounds apply_affect!(affect_neg!, column_integrator(u, t, p, i))
    end
end

"""
    maxthreads(backend)

Return the maximum work-group size used by DiffEqGPU kernels on `backend`.

This is a developer interface for backend extensions. A backend method must return a
positive integer that is valid for the backend's kernel launch configuration.

# Arguments

  - `backend`: a KernelAbstractions backend supported by DiffEqGPU.

# Returns

The backend-specific maximum number of threads in a work group.

# Examples

```julia
maxthreads(CPU())
```
"""
maxthreads(::CPU) = 1024

"""
    maybe_prefer_blocks(backend)

Return the backend configuration used for DiffEqGPU kernel launches.

This is a developer interface for backend extensions. A backend method may return a
configuration with block-oriented execution enabled when that is required for efficient
or correct kernel execution.

# Arguments

  - `backend`: a KernelAbstractions backend supported by DiffEqGPU.

# Returns

The backend instance to pass to subsequent kernel allocation and launch operations.

# Examples

```julia
maybe_prefer_blocks(CPU()) isa CPU
```
"""
maybe_prefer_blocks(::CPU) = CPU()

function workgroupsize(backend, n)
    return min(maxthreads(backend), n)
end

@muladd @kernel function W_kernel(
        jac, W, @Const(u),
        @Const(params::AbstractArray{ParamWrapper{P, T}}), @Const(gamma),
        @Const(t)
    ) where {P, T}
    i = @index(Global, Linear)
    len = size(u, 1)
    _W = @inbounds @view(W[:, :, i])

    @inbounds p = params[i].params
    @inbounds tspan = params[i].data

    # reparameterization
    t_phys = (tspan[2] - tspan[1]) * t + tspan[1]

    @views @inbounds jac(_W, u[:, i], p, t_phys)

    @inbounds for i in eachindex(_W)
        _W[i] = gamma * _W[i] * (tspan[2] - tspan[1])
    end
    _one = one(eltype(_W))
    @inbounds for i in 1:len
        _W[i, i] = _W[i, i] - _one
    end
end

@muladd @kernel function W_kernel(jac, W, @Const(u), @Const(p), @Const(gamma), @Const(t))
    i = @index(Global, Linear)
    len = size(u, 1)
    _W = @inbounds @view(W[:, :, i])
    @views @inbounds jac(_W, u[:, i], ensemble_param(p, i), t)
    @inbounds for i in eachindex(_W)
        _W[i] = gamma * _W[i]
    end
    _one = one(eltype(_W))
    @inbounds for i in 1:len
        _W[i, i] = _W[i, i] - _one
    end
end

@muladd @kernel function W_kernel_oop(
        jac, W, @Const(u),
        @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(gamma),
        @Const(t)
    ) where {P, T}
    i = @index(Global, Linear)
    len = size(u, 1)

    @inbounds p = params[i].params
    @inbounds tspan = params[i].data

    _W = @inbounds @view(W[:, :, i])

    # reparameterization
    t_phys = (tspan[2] - tspan[1]) * t + tspan[1]

    @views @inbounds x = jac(u[:, i], p, t_phys)
    @inbounds for j in 1:length(_W)
        _W[j] = x[j] * (tspan[2] - tspan[1])
    end
    @inbounds for i in eachindex(_W)
        _W[i] = gamma * _W[i]
    end
    _one = one(eltype(_W))
    @inbounds for i in 1:len
        _W[i, i] = _W[i, i] - _one
    end
end

@muladd @kernel function W_kernel_oop(jac, W, @Const(u), @Const(p), @Const(gamma), @Const(t))
    i = @index(Global, Linear)
    len = size(u, 1)
    _W = @inbounds @view(W[:, :, i])
    @views @inbounds x = jac(u[:, i], ensemble_param(p, i), t)
    @inbounds for j in 1:length(_W)
        _W[j] = x[j]
    end
    @inbounds for i in eachindex(_W)
        _W[i] = gamma * _W[i]
    end
    _one = one(eltype(_W))
    @inbounds for i in 1:len
        _W[i, i] = _W[i, i] - _one
    end
end

@muladd @kernel function Wt_kernel(
        jac, W, @Const(u), @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(gamma), @Const(t)
    ) where {P, T}
    i = @index(Global, Linear)
    len = size(u, 1)
    @inbounds p = params[i].params
    @inbounds tspan = params[i].data

    # reparameterization
    t_phys = (tspan[2] - tspan[1]) * t + tspan[1]

    _W = @inbounds @view(W[:, :, i])
    @views @inbounds jac(_W, u[:, i], p, t_phys)
    @inbounds for i in 1:len
        _W[i, i] = -inv(gamma) + _W[i, i] * (tspan[2] - tspan[1])
    end
end

@muladd @kernel function Wt_kernel_oop(
        jac, W, @Const(u), @Const(params::AbstractArray{ParamWrapper{P, T}}),
        @Const(gamma), @Const(t)
    ) where {P, T}
    i = @index(Global, Linear)
    len = size(u, 1)

    @inbounds p = params[i].params
    @inbounds tspan = params[i].data

    # reparameterization
    t_phys = (tspan[2] - tspan[1]) * t + tspan[1]

    _W = @inbounds @view(W[:, :, i])
    @views @inbounds x = jac(u[:, i], p, t_phys)
    @inbounds for j in 1:length(_W)
        _W[j] = x[j] * (tspan[2] - tspan[1])
    end
    @inbounds for i in 1:len
        _W[i, i] = -inv(gamma) + _W[i, i]
    end
end

@muladd @kernel function Wt_kernel(jac, W, @Const(u), @Const(p), @Const(gamma), @Const(t))
    i = @index(Global, Linear)
    len = size(u, 1)
    _W = @inbounds @view(W[:, :, i])
    @views @inbounds jac(_W, u[:, i], ensemble_param(p, i), t)
    @inbounds for i in 1:len
        _W[i, i] = -inv(gamma) + _W[i, i]
    end
end

@muladd @kernel function Wt_kernel_oop(jac, W, @Const(u), @Const(p), @Const(gamma), @Const(t))
    i = @index(Global, Linear)
    len = size(u, 1)
    _W = @inbounds @view(W[:, :, i])
    @views @inbounds x = jac(u[:, i], ensemble_param(p, i), t)
    @inbounds for j in 1:length(_W)
        _W[j] = x[j]
    end
    @inbounds for i in 1:len
        _W[i, i] = -inv(gamma) + _W[i, i]
    end
end

@muladd @kernel function gpu_kernel_tgrad(
        f::AbstractArray{T}, du, @Const(u), @Const(p),
        @Const(t)
    ) where {T}
    i = @index(Global, Linear)
    @inbounds f = f[i].tgrad
    @views @inbounds f(du[:, i], u[:, i], ensemble_param(p, i), t)
end
@muladd @kernel function gpu_kernel_oop_tgrad(
        f::AbstractArray{T}, du, @Const(u), @Const(p),
        @Const(t)
    ) where {T}
    i = @index(Global, Linear)
    @inbounds f = f[i].tgrad
    @views @inbounds x = f(u[:, i], ensemble_param(p, i), t)
    @inbounds for j in 1:size(du, 1)
        du[j, i] = x[j]
    end
end

"""
    lufact!(backend, W)

Factorize each square matrix in a batched matrix array in place without pivoting.

The generic KernelAbstractions implementation factorizes one matrix per work item.
Backend extensions may provide specialized implementations. The factorization is consumed
by `LinSolveGPUSplitFactorize`; each slice `W[:, :, i]` must be square and admit LU
factorization without zero pivots.

# Arguments

  - `backend`: the execution backend.
  - `W`: a three-dimensional array whose first two dimensions contain one matrix per batch
    index.

# Returns

`nothing`; `W` is mutated in place.

# Examples

```julia
W = reshape([2.0f0, 0.0f0, 0.0f0, 3.0f0], 2, 2, 1)
lufact!(CPU(), W)
```
"""
function lufact!(backend::KernelAbstractions.Backend, W)
    nfacts = size(W, 3)
    iszero(nfacts) && return nothing
    lufact!_kernel(backend)(
        W, size(W, 1); ndrange = nfacts,
        workgroupsize = workgroupsize(backend, nfacts)
    )
    return nothing
end

@kernel function lufact!_kernel(W, @Const(len))
    i = @index(Global, Linear)
    _W = @inbounds @view(W[:, :, i])
    generic_lufact!(_W, len)
end

function lufact!(::CPU, W)
    len = size(W, 1)
    for i in 1:size(W, 3)
        _W = @inbounds @view(W[:, :, i])
        generic_lufact!(_W, len)
    end
    return nothing
end

struct FakeIntegrator{uType, tType, P}
    u::uType
    t::tType
    p::P
end

### GPU Factorization
"""
    LinSolveGPUSplitFactorize()
    LinSolveGPUSplitFactorize(len, nfacts)

A parameter-parallel `SciMLLinearSolveAlgorithm` for applying pre-factorized
per-trajectory linear systems on a KernelAbstractions backend.

# Fields

  - `len::Int`: the size of each factored linear system.
  - `nfacts::Int`: the number of factorizations stored in the batched factorization array.

# Arguments

  - `len::Int`: the size of each factored linear system.
  - `nfacts::Int`: the number of factorizations stored in the batched factorization array.

Most users do not need to construct this directly; `EnsembleGPUArray` installs it for
compatible stiff ensemble solves.

# Returns

A `LinSolveGPUSplitFactorize` selector configured for the supplied factorization layout.

# Examples

```julia
linsolve = LinSolveGPUSplitFactorize(3, 256)
```
"""
struct LinSolveGPUSplitFactorize <: LinearSolve.SciMLLinearSolveAlgorithm
    len::Int
    nfacts::Int
end
LinSolveGPUSplitFactorize() = LinSolveGPUSplitFactorize(0, 0)

LinearSolve.needs_concrete_A(::LinSolveGPUSplitFactorize) = true

function LinearSolve.init_cacheval(
        linsol::LinSolveGPUSplitFactorize, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{Bool, LinearSolve.LinearVerbosity},
        assumptions::LinearSolve.OperatorAssumptions
    )
    return LinSolveGPUSplitFactorize(linsol.len, length(u) ÷ linsol.len)
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::LinSolveGPUSplitFactorize,
        args...; kwargs...
    )
    p = cache.cacheval
    A = cache.A
    b = cache.b
    x = cache.u
    version = get_backend(b)
    copyto!(x, b)
    wgs = workgroupsize(version, p.nfacts)
    # Note that the matrix is already factorized, only ldiv is needed.
    ldiv!_kernel(version)(
        A, x, p.len, p.nfacts;
        ndrange = p.nfacts,
        workgroupsize = wgs
    )
    return SciMLBase.build_linear_solution(alg, x, nothing, cache)
end

# Old stuff
function (p::LinSolveGPUSplitFactorize)(x, A, b, update_matrix = false; kwargs...)
    version = get_backend(b)
    copyto!(x, b)
    wgs = workgroupsize(version, p.nfacts)
    ldiv!_kernel(version)(
        A, x, p.len, p.nfacts;
        ndrange = p.nfacts,
        workgroupsize = wgs
    )
    return nothing
end

function (p::LinSolveGPUSplitFactorize)(::Type{Val{:init}}, f, u0_prototype)
    return LinSolveGPUSplitFactorize(size(u0_prototype)...)
end

@muladd @kernel function ldiv!_kernel(W, u, @Const(len), @Const(nfacts))
    i = @index(Global, Linear)
    section = (1 + ((i - 1) * len)):(i * len)
    _W = @inbounds @view(W[:, :, i])
    _u = @inbounds @view u[section]
    naivesolve!(_W, _u, len)
end

function generic_lufact!(A::AbstractMatrix{T}, minmn) where {T}
    m = n = minmn
    #@cuprintf "\n\nbefore lufact!\n"
    #__printjac(A, ii)
    #@cuprintf "\n"
    @inbounds for k in 1:minmn
        #@cuprintf "inner factorization loop\n"
        # Scale first column
        Akkinv = inv(A[k, k])
        for i in (k + 1):m
            #@cuprintf "L\n"
            A[i, k] *= Akkinv
        end
        # Update the rest
        for j in (k + 1):n, i in (k + 1):m
            #@cuprintf "U\n"
            A[i, j] -= A[i, k] * A[k, j]
        end
    end
    #@cuprintf "after lufact!"
    #__printjac(A, ii)
    #@cuprintf "\n\n\n"
    return nothing
end

struct MyL{T} # UnitLowerTriangular
    data::T
end
struct MyU{T} # UpperTriangular
    data::T
end

function naivesub!(A::MyU, b::AbstractVector, n)
    x = b
    @inbounds for j in n:-1:1
        xj = x[j] = A.data[j, j] \ b[j]
        for i in (j - 1):-1:1 # counterintuitively 1:j-1 performs slightly better
            b[i] -= A.data[i, j] * xj
        end
    end
    return nothing
end
function naivesub!(A::MyL, b::AbstractVector, n)
    x = b
    @inbounds for j in 1:n
        xj = x[j]
        for i in (j + 1):n
            b[i] -= A.data[i, j] * xj
        end
    end
    return nothing
end

function naivesolve!(A::AbstractMatrix, x::AbstractVector, n)
    naivesub!(MyL(A), x, n)
    naivesub!(MyU(A), x, n)
    return nothing
end
