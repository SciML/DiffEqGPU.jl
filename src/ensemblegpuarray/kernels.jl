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

@muladd @kernel function discrete_condition_kernel(condition, cur, @Const(u), @Const(t), @Const(p))
    i = @index(Global, Linear)
    @views @inbounds cur[i] = condition(
        u[:, i], t, FakeIntegrator(u[:, i], t, ensemble_param(p, i))
    )
end

@muladd @kernel function discrete_affect!_kernel(affect!, cur, u, t, p)
    i = @index(Global, Linear)
    @views @inbounds cur[i] &&
        affect!(FakeIntegrator(u[:, i], t, ensemble_param(p, i)))
end

@muladd @kernel function continuous_condition_kernel(
        condition, out, @Const(u), @Const(t),
        @Const(p)
    )
    i = @index(Global, Linear)
    @views @inbounds out[i] = condition(
        u[:, i], t, FakeIntegrator(u[:, i], t, ensemble_param(p, i))
    )
end

@muladd @kernel function continuous_affect!_kernel(
        affect!, affect_neg!, simultaneous_events, u, t, p
    )
    i = @index(Global, Linear)
    @inbounds event_direction = simultaneous_events[i]
    if event_direction == Int8(1)
        @views @inbounds affect!(FakeIntegrator(u[:, i], t, ensemble_param(p, i)))
    elseif event_direction == Int8(-1)
        @views @inbounds affect_neg!(FakeIntegrator(u[:, i], t, ensemble_param(p, i)))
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
    lufact!(backend, W, ipiv)
    lufact!(backend, W)

Factorize each square matrix in a batched matrix array in place.

With `ipiv`, the factorization uses partial pivoting and records the row interchanges the
way LAPACK's `getrf` does: in step `k`, row `k` of `W[:, :, i]` was swapped with row
`ipiv[k, i]`. A singular matrix isn't an error, but solving with its factors gives
non-finite values. Without `ipiv` there is no pivoting, and each `W[:, :, i]` must admit an LU
factorization without zero pivots.

The generic KernelAbstractions implementation factorizes one matrix per work item.
Backend extensions may provide specialized implementations; `EnsembleGPUArray` calls the
three-argument method. The factorization is consumed by a `LinSolveGPUSplitFactorize` that
holds the same `ipiv`.

# Arguments

  - `backend`: the execution backend.
  - `W`: a three-dimensional array whose first two dimensions contain one matrix per batch
    index.
  - `ipiv`: an `Int32` matrix of size `(size(W, 1), size(W, 3))` on the same backend.

# Returns

`nothing`; `W` and `ipiv` are mutated in place.

# Examples

```julia
W = reshape([0.0f0, 2.0f0, 1.0f0, 3.0f0], 2, 2, 1)
ipiv = zeros(Int32, 2, 1)
lufact!(CPU(), W, ipiv)
```
"""
function lufact!(backend::KernelAbstractions.Backend, W, ipiv = nothing)
    nfacts = size(W, 3)
    iszero(nfacts) && return nothing
    lufact!_kernel(backend)(
        W, ipiv, size(W, 1); ndrange = nfacts,
        workgroupsize = workgroupsize(backend, nfacts)
    )
    return nothing
end

@kernel function lufact!_kernel(W, ipiv, @Const(len))
    i = @index(Global, Linear)
    _W = @inbounds @view(W[:, :, i])
    generic_lufact!(_W, pivot_column(ipiv, i), len)
end

function lufact!(::CPU, W, ipiv = nothing)
    len = size(W, 1)
    for i in 1:size(W, 3)
        _W = @inbounds @view(W[:, :, i])
        generic_lufact!(_W, pivot_column(ipiv, i), len)
    end
    return nothing
end

# `ipiv === nothing` stands for factors computed without pivoting.
@inline pivot_column(::Nothing, i) = nothing
@inline pivot_column(ipiv, i) = @inbounds @view(ipiv[:, i])

# The pivots of every batched `W` of one solve, by the identity of `W`. An integrator can
# hold several, like `PDIRK44`, which factorizes and solves with two of them in parallel.
struct LUPivots{P}
    ipivs::IdDict{Any, P}
    lock::ReentrantLock
end

LUPivots(::Nothing) = nothing
function LUPivots(W)
    P = typeof(similar(W, Int32, (0, 0)))
    return LUPivots(IdDict{Any, P}(), ReentrantLock())
end

function pivoted_lufact!(backend, W, pivots::LUPivots)
    ipiv = @lock pivots.lock get!(pivots.ipivs, W) do
        similar(W, Int32, (size(W, 1), size(W, 3)))
    end
    return lufact!(backend, W, ipiv)
end

# The pivots that belong to the factors `W`.
pivots_of(ipiv, W) = ipiv
function pivots_of(pivots::LUPivots, W)
    ipiv = @lock pivots.lock get(pivots.ipivs, W, nothing)
    ipiv === nothing && error("the batched matrix was not factorized by `lufact!` in this solve")
    return ipiv
end

struct FakeIntegrator{uType, tType, P}
    u::uType
    t::tType
    p::P
end

### GPU Factorization
"""
    LinSolveGPUSplitFactorize()
    LinSolveGPUSplitFactorize(len, nfacts, ipiv = nothing)

A parameter-parallel `SciMLLinearSolveAlgorithm` for applying pre-factorized
per-trajectory linear systems on a KernelAbstractions backend.

# Fields

  - `len::Int`: the size of each factored linear system.
  - `nfacts::Int`: the number of factorizations stored in the batched factorization array.
  - `ipiv`: the pivots written by `lufact!(backend, W, ipiv)`, or `nothing` for factors
    computed without pivoting.

# Arguments

  - `len::Int`: the size of each factored linear system.
  - `nfacts::Int`: the number of factorizations stored in the batched factorization array.
  - `ipiv`: the pivots written by `lufact!(backend, W, ipiv)`, or `nothing` for factors
    computed without pivoting.

Most users do not need to construct this directly; `EnsembleGPUArray` installs it for
compatible stiff ensemble solves.

# Returns

A `LinSolveGPUSplitFactorize` selector configured for the supplied factorization layout.

# Examples

```julia
linsolve = LinSolveGPUSplitFactorize(3, 256)
```
"""
struct LinSolveGPUSplitFactorize{P} <: LinearSolve.SciMLLinearSolveAlgorithm
    len::Int
    nfacts::Int
    ipiv::P
end
LinSolveGPUSplitFactorize(len, nfacts) = LinSolveGPUSplitFactorize(len, nfacts, nothing)
LinSolveGPUSplitFactorize() = LinSolveGPUSplitFactorize(0, 0)

LinearSolve.needs_concrete_A(::LinSolveGPUSplitFactorize) = true

function LinearSolve.init_cacheval(
        linsol::LinSolveGPUSplitFactorize, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{Bool, LinearSolve.LinearVerbosity},
        assumptions::LinearSolve.OperatorAssumptions
    )
    return LinSolveGPUSplitFactorize(linsol.len, length(u) ÷ linsol.len, linsol.ipiv)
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
        A, x, pivots_of(p.ipiv, A), p.len, p.nfacts;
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
        A, x, pivots_of(p.ipiv, A), p.len, p.nfacts;
        ndrange = p.nfacts,
        workgroupsize = wgs
    )
    return nothing
end

function (p::LinSolveGPUSplitFactorize)(::Type{Val{:init}}, f, u0_prototype)
    return LinSolveGPUSplitFactorize(size(u0_prototype)..., p.ipiv)
end

@muladd @kernel function ldiv!_kernel(W, u, @Const(ipiv), @Const(len), @Const(nfacts))
    i = @index(Global, Linear)
    section = (1 + ((i - 1) * len)):(i * len)
    _W = @inbounds @view(W[:, :, i])
    _u = @inbounds @view u[section]
    apply_pivots!(_u, pivot_column(ipiv, i), len)
    naivesolve!(_W, _u, len)
end

# Swap the entries of `u` the way the factorization swapped the rows of its matrix.
@inline apply_pivots!(u, ::Nothing, n) = nothing
@inline function apply_pivots!(u, ipiv, n)
    @inbounds for k in 1:n
        p = ipiv[k]
        u[k], u[p] = u[p], u[k]
    end
    return nothing
end

# Move the row with the largest entry of column `k` on or below the diagonal to row `k`.
@inline pivot_row!(A, ::Nothing, k, n) = nothing
@inline function pivot_row!(A, ipiv, k, n)
    @inbounds begin
        p = k
        for i in (k + 1):n
            abs(A[i, k]) > abs(A[p, k]) && (p = i)
        end
        ipiv[k] = p
        if p != k
            for j in 1:n
                A[k, j], A[p, j] = A[p, j], A[k, j]
            end
        end
    end
    return nothing
end

function generic_lufact!(A::AbstractMatrix{T}, ipiv, minmn) where {T}
    m = n = minmn
    #@cuprintf "\n\nbefore lufact!\n"
    #__printjac(A, ii)
    #@cuprintf "\n"
    @inbounds for k in 1:minmn
        #@cuprintf "inner factorization loop\n"
        pivot_row!(A, ipiv, k, minmn)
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
