"""
    vectorized_solve(
        probs, prob::Union{ODEProblem, SDEProblem}, alg; dt,
        saveat = nothing, save_everystep = true, save_start = true, debug = false,
        callback = CallbackSet(nothing), tstops = nothing
    )

Run a fixed-step `EnsembleGPUKernel` solve on a batch of compatible problems. This is a
developer-facing entry point for packages that need the batched time and state arrays
instead of a collection of `EnsembleSolution`s.

# Arguments

  - `probs`: a batch of problems adapted to the backend returned by `get_backend(probs)`.
    For ODE problems, each element must be compatible with the static, GPU-compilable
    kernel representation.
  - `prob`: a representative `ODEProblem` or `SDEProblem` whose time span and state type
    determine the output layout. For an ensemble batch this is normally the original
    problem or `probs[1]`.
  - `alg`: a supported `GPUODEAlgorithm` or `GPUSDEAlgorithm`, such as `GPUTsit5()` or
    `GPUEM()`.

# Keyword Arguments

  - `dt`: required fixed time step.
  - `saveat`: optional scalar, vector, or range of output times. `nothing` uses the regular
    time grid implied by `dt`.
  - `save_everystep`: whether to retain every fixed-step state when `saveat === nothing`.
  - `save_start`: whether to retain the initial state when `saveat === nothing` and
    `save_everystep == false`. Defaults to `true`; setting `false` allocates a single
    endpoint row `(1, length(probs))`.
  - `debug`: reserved debugging option; it is accepted for compatibility with the solver
    interface.
  - `callback`: a GPU-compatible callback set. The default is `CallbackSet(nothing)`.
  - `tstops`: optional additional stopping times.

# Returns

A pair `(ts, us)`. `ts` contains the saved times and `us` contains the corresponding
states, with one batch trajectory per column. The arrays remain on the selected backend.

# Throws

An `ArgumentError` or `MethodError` can be raised when the batch, problem, algorithm, or
callback is not compatible with GPU kernel execution. SDE algorithms also throw when the
noise structure is unsupported.

# Examples

```julia
ts, us = DiffEqGPU.vectorized_solve(
    gpu_probs, prob, GPUTsit5(); dt = 0.1f0, save_everystep = false
)
```
"""
function vectorized_solve end


# `saveat = ()` is the SciML default for "no save points".
@inline _normalize_saveat(::Tuple{}) = nothing
@inline _normalize_saveat(saveat) = saveat
@inline _problem_saveat(prob) = _normalize_saveat(get(prob.kwargs, :saveat, nothing))
# The kernels save at the problem's own points when it has any, so the outputs must be
# sized for those and not for the keyword.
@inline function _resolve_saveat(prob, saveat)
    stored = _problem_saveat(prob)
    return stored === nothing ? _normalize_saveat(saveat) : stored
end
# `prob` only represents the batch: a `prob_func` may have given `probs` other save points,
# which the ensemble solve passes as `saveat`.
@inline _batch_saveat(prob, ::Tuple{}) = _problem_saveat(prob)
@inline _batch_saveat(prob, saveat) = saveat

function _kernel_transfer(backend, x::AbstractArray)
    dest = allocate(backend, eltype(x), size(x))
    copyto!(dest, x)
    return dest
end

# GPU reverse kernels require duplicated storage for active scalar arguments.
function _pack_kernel_scalar(backend, x::AbstractFloat)
    return within_autodiff() ? _kernel_transfer(backend, fill(x)) : x
end
_pack_kernel_scalar(backend, x) = x
_pack_kernel_scalar(::CPU, x::AbstractFloat) = x

@kernel function _fill_time_kernel!(ts, t0)
    i = @index(Global, Linear)
    @inbounds ts[i] = _load_kernel_arg(t0)
end

function _init_time_matrix!(ts, t0)
    backend = get_backend(ts)
    _fill_time_kernel!(backend)(ts, _pack_kernel_scalar(backend, t0); ndrange = length(ts))
    return ts
end
_init_time_matrix!(ts::Array, t0) = fill!(ts, t0)

function vectorized_solve(
        probs, prob::ODEProblem, alg;
        dt, saveat = nothing,
        save_everystep = true, save_start = true,
        debug = false, callback = CallbackSet(nothing), tstops = nothing,
        kwargs...
    )
    backend = get_backend(probs)
    backend = maybe_prefer_blocks(backend)
    saveat = _batch_saveat(prob, saveat)

    prob = convert(ImmutableODEProblem, prob)
    dt = convert(eltype(prob.tspan), dt)
    saveat_converted = nothing

    if saveat === nothing
        if save_everystep
            timeseries = prob.tspan[1]:dt:prob.tspan[2]
            len = length(timeseries)
            if tstops !== nothing
                len += length(tstops) - count(x -> x in tstops, timeseries)
            end
        else
            len = save_start ? 2 : 1
        end
        ts = allocate(backend, typeof(dt), (len, length(probs)))
        if save_everystep || haskey(prob.kwargs, :saveat)
            _init_time_matrix!(ts, prob.tspan[1])
        end
        us = allocate(backend, typeof(prob.u0), (len, length(probs)))
    else
        Tt = eltype(prob.tspan)
        saveat_converted = if saveat isa AbstractRange
            Tt.(collect(range(Tt(first(saveat)), Tt(last(saveat)), length = length(saveat))))
        elseif saveat isa AbstractVector
            Tt.(collect(saveat))
        else
            t0, tf = Tt.(prob.tspan)
            if Tt(saveat) == Tt(0.0)
                Tt.([t0, tf])
            else
                num_points = Int(ceil(abs(tf - t0) / abs(Tt(saveat)))) + 1
                Tt.(collect(range(t0, tf, length = num_points)))
            end
        end
        saveat_converted = adapt(backend, saveat_converted)
        ts = allocate(backend, typeof(dt), (length(saveat_converted), length(probs)))
        _init_time_matrix!(ts, prob.tspan[1])
        us = allocate(backend, typeof(prob.u0), (length(saveat_converted), length(probs)))
    end

    tstops = adapt(backend, tstops)

    if backend isa CPU
        @warn "Running the kernel on CPU"
    end

    ode_solve_kernel(backend)(
        probs, alg, us, ts, _pack_kernel_scalar(backend, dt), callback, tstops,
        saveat_converted, Val(save_everystep), Val(save_start);
        ndrange = length(probs)
    )

    return ts, us
end

# SDEProblems over GPU cannot support u0 as a Number type, because GPU kernels compiled only through u0 being StaticArrays
function vectorized_solve(
        probs, prob::SDEProblem, alg;
        dt, saveat = nothing,
        save_everystep = true,
        debug = false,
        kwargs...
    )
    backend = get_backend(probs)
    backend = maybe_prefer_blocks(backend)
    saveat = _batch_saveat(prob, saveat)

    dt = convert(eltype(prob.tspan), dt)
    saveat_converted = nothing
    if saveat === nothing
        if save_everystep
            len = length(prob.tspan[1]:dt:prob.tspan[2])
        else
            len = 2
        end
        ts = allocate(backend, typeof(dt), (len, length(probs)))
        _init_time_matrix!(ts, prob.tspan[1])
        us = allocate(backend, typeof(prob.u0), (len, length(probs)))
    else
        # Get the time type from the problem
        Tt = eltype(prob.tspan)

        # FIX for Issue #379: Convert saveat to proper type
        saveat_converted = if saveat isa AbstractRange
            Tt.(collect(range(Tt(first(saveat)), Tt(last(saveat)), length = length(saveat))))
        elseif saveat isa AbstractVector
            Tt.(collect(saveat))
        else
            # saveat is a Number (step size)
            t0, tf = Tt.(prob.tspan)
            if Tt(saveat) == Tt(0.0)
                Tt.([t0, tf])
            else
                num_points = Int(ceil(abs(tf - t0) / abs(Tt(saveat)))) + 1
                Tt.(collect(range(t0, tf, length = num_points)))
            end
        end

        ts = allocate(backend, typeof(dt), (length(saveat_converted), length(probs)))
        _init_time_matrix!(ts, prob.tspan[1])
        us = allocate(backend, typeof(prob.u0), (length(saveat_converted), length(probs)))
    end
    if saveat_converted !== nothing
        saveat_converted = adapt(backend, saveat_converted)
    end
    kernel = if alg isa GPUEM
        em_kernel(backend)
    elseif alg isa Union{GPUSIEA}
        SciMLBase.is_diagonal_noise(prob) ? nothing :
            error("The algorithm is not compatible with the chosen noise type. Please see the documentation on the solver methods")
        siea_kernel(backend)
    else
        throw(ArgumentError("Unsupported SDE algorithm for kernel-based solving: $(typeof(alg))"))
    end

    if backend isa CPU
        @warn "Running the kernel on CPU"
    end

    kernel(
        probs, us, ts, dt, saveat_converted, Val(save_everystep);
        ndrange = length(probs)
    )
    return ts, us
end

"""
    vectorized_asolve(
        probs, prob::ODEProblem, alg; dt = 0.1f0,
        saveat = nothing, save_everystep = false, save_start = true, abstol = 1.0f-6,
        reltol = 1.0f-3, debug = false, callback = CallbackSet(nothing),
        tstops = nothing
    )

Run an adaptive `EnsembleGPUKernel` ODE solve on a batch of compatible problems. This is a
developer-facing entry point for packages that need the batched time and state arrays
instead of a collection of `EnsembleSolution`s.

# Arguments

  - `probs`: a batch of ODE problems adapted to the backend returned by
    `get_backend(probs)`. Each element must be compatible with the static,
    GPU-compilable kernel representation.
  - `prob`: a representative `ODEProblem` whose time span and state type determine the
    output layout. For an ensemble batch this is normally the original problem or
    `probs[1]`.
  - `alg`: a supported `GPUODEAlgorithm`, such as `GPUTsit5()` or `GPURodas4()`.

# Keyword Arguments

  - `dt`: initial time step; defaults to `0.1f0`.
  - `saveat`: optional scalar, vector, or range of output times. `nothing` uses adaptive
    internal steps and the value of `save_everystep`.
  - `save_everystep`: whether to retain the adaptive internal steps. Defaults to `false`.
  - `save_start`: whether to retain the initial state when `saveat === nothing` and
    `save_everystep == false`. Defaults to `true`; setting `false` allocates a single
    endpoint row `(1, length(probs))`.
  - `abstol`: absolute error tolerance. Defaults to `1.0f-6`.
  - `reltol`: relative error tolerance. Defaults to `1.0f-3`.
  - `debug`: accepted for compatibility with the vectorized solver interface.
  - `callback`: a GPU-compatible callback set. The default is `CallbackSet(nothing)`.
  - `tstops`: optional additional stopping times.

# Returns

A pair `(ts, us)` containing the saved times and states, with one batch trajectory per
column. The arrays remain on the selected backend.

# Throws

An `ArgumentError` or `MethodError` can be raised when the batch, problem, algorithm, or
callback is not compatible with adaptive GPU kernel execution.

# Examples

```julia
ts, us = DiffEqGPU.vectorized_asolve(
    gpu_probs, prob, GPUTsit5(); dt = 0.1f0, abstol = 1.0f-6, reltol = 1.0f-3
)
```
"""
function vectorized_asolve end

function vectorized_asolve(
        probs, prob::ODEProblem, alg;
        dt = 0.1f0, saveat = nothing,
        save_everystep = false, save_start = true,
        abstol = 1.0f-6, reltol = 1.0f-3,
        debug = false, callback = CallbackSet(nothing), tstops = nothing,
        kwargs...
    )

    backend = get_backend(probs)
    backend = maybe_prefer_blocks(backend)
    saveat = _batch_saveat(prob, saveat)

    # Get the time type from the problem
    Tt = eltype(prob.tspan)

    # FIX for Issue #379: Convert saveat to eliminate
    # StepRangeLen's internal Float64 fields which crash Metal

    if saveat !== nothing
        if saveat isa Number
            # Handle edge case: saveat = 0.0 means only save endpoints
            if Tt(saveat) == Tt(0.0)
                saveat_converted = Tt.([prob.tspan[1], prob.tspan[2]])
            else
                # Create proper range with correct type
                t0, tf = Tt.(prob.tspan)

                # Handle both forward and reverse time integration
                num_points = Int(ceil(abs(tf - t0) / abs(Tt(saveat)))) + 1

                # Safety check: prevent massive arrays
                max_saveat_length = 100_000
                if num_points > max_saveat_length
                    error(
                        "saveat would create too many save points ($num_points). " *
                            "Consider using a larger saveat value."
                    )
                end

                # Create range and convert to pure Vector{Tt}
                saveat_range = range(t0, tf, length = num_points)
                saveat_converted = Tt.(collect(saveat_range))
            end
        elseif saveat isa AbstractRange || saveat isa AbstractArray
            # Range or array - convert all elements to Tt
            # This eliminates StepRangeLen's Float64 internals
            saveat_converted = Tt.(collect(saveat))
        else
            # Already in correct form
            saveat_converted = saveat
        end
    else
        saveat_converted = nothing
    end

    prob = convert(ImmutableODEProblem, prob)
    dt = convert(eltype(prob.tspan), dt)

    if saveat_converted === nothing
        if save_everystep
            len = ceil(Int, (prob.tspan[2] - prob.tspan[1]) / dt) + 1
        else
            len = save_start ? 2 : 1
        end
        ts = allocate(backend, typeof(dt), (len, length(probs)))
        if save_everystep || haskey(prob.kwargs, :saveat)
            _init_time_matrix!(ts, prob.tspan[1])
        end
        us = allocate(backend, typeof(prob.u0), (len, length(probs)))
    else
        ts = allocate(backend, typeof(dt), (length(saveat_converted), length(probs)))
        _init_time_matrix!(ts, prob.tspan[1])
        us = allocate(backend, typeof(prob.u0), (length(saveat_converted), length(probs)))
    end

    us = adapt(backend, us)
    ts = adapt(backend, ts)
    tstops = adapt(backend, tstops)

    if saveat_converted !== nothing
        saveat_converted = adapt(backend, saveat_converted)
    end
    if backend isa CPU
        @warn "Running the kernel on CPU"
    end

    ode_asolve_kernel(backend)(
        probs, alg, us, ts, _pack_kernel_scalar(backend, dt), callback, tstops,
        _pack_kernel_scalar(backend, abstol), _pack_kernel_scalar(backend, reltol),
        saveat_converted, Val(save_everystep), Val(save_start);
        ndrange = length(probs)
    )

    return ts, us
end

function vectorized_asolve(
        probs, prob::SDEProblem, alg;
        dt, saveat = nothing,
        save_everystep = true,
        debug = false,
        kwargs...
    )
    error("Adaptive time-stepping is not supported yet with GPUEM.")
end


function _validate_soa_inputs(prob, u0s, ps)
    if !(prob.u0 isa SArray)
        throw(ArgumentError("SoA `vectorized_solve`/`vectorized_asolve` requires `prob.u0` to be an `SArray`."))
    end
    if u0s === nothing && ps === nothing
        throw(ArgumentError("At least one of `u0s` or `ps` must be provided."))
    end
    if u0s !== nothing && ps !== nothing
        n_u0 = size(u0s, 1)
        n_p = size(ps, 1)
        if n_u0 != n_p
            throw(
                ArgumentError(
                    "`u0s` and `ps` must have the same number of trajectories (got $n_u0 and $n_p)."
                )
            )
        end
        bu = get_backend(u0s)
        bp = get_backend(ps)
        if typeof(bu) !== typeof(bp)
            throw(
                ArgumentError(
                    "`u0s` and `ps` must reside on the same backend (got $(typeof(bu)) and $(typeof(bp)))."
                )
            )
        end
    end
    if u0s isa AbstractMatrix
        if !(prob.u0 isa SArray)
            throw(ArgumentError("Matrix `u0s` requires `prob.u0` to be an `SArray`."))
        end
        if size(u0s, 2) != length(prob.u0)
            throw(
                ArgumentError(
                    "Expected `size(u0s, 2) == $(length(prob.u0))`, got $(size(u0s, 2))."
                )
            )
        end
    end
    if ps isa AbstractMatrix
        if !(prob.p isa SArray)
            throw(ArgumentError("Matrix `ps` requires `prob.p` to be an `SArray`."))
        end
        if size(ps, 2) != length(prob.p)
            throw(
                ArgumentError(
                    "Expected `size(ps, 2) == $(length(prob.p))`, got $(size(ps, 2))."
                )
            )
        end
    end
    ref = u0s !== nothing ? u0s : ps
    return get_backend(ref), size(ref, 1)
end

function _soa_state_eltype(prob, u0s)
    if u0s isa AbstractMatrix
        return eltype(u0s)
    elseif u0s isa AbstractVector
        u_el = eltype(u0s)
        return u_el <: SArray ? eltype(u_el) : u_el
    end
    return eltype(prob.u0)
end

function _allocate_soa_outputs(backend, prob, u0s, n, ::Type{Tt}, len, endpoint_only::Bool) where {Tt}
    Tu = _soa_state_eltype(prob, u0s)
    if endpoint_only
        ts = allocate(backend, Tt, (n,))
        us = if prob.u0 isa SArray
            allocate(backend, Tu, (n, length(prob.u0)))
        else
            allocate(backend, Tu, (n,))
        end
    else
        ts = allocate(backend, Tt, (n, len))
        us = if prob.u0 isa SArray
            allocate(backend, Tu, (n, length(prob.u0), len))
        else
            allocate(backend, Tu, (n, len))
        end
    end
    return ts, us
end

"""
    vectorized_solve(
        prob::ODEProblem, alg; u0s = nothing, ps = nothing, dt,
        saveat = nothing, save_everystep = true, save_start = true, debug = false,
        callback = CallbackSet(nothing), tstops = nothing
    )

Structure-of-arrays (SoA) overload of `vectorized_solve`. Takes a single template
`ODEProblem` and device-resident initial-state and/or parameter arrays (`u0s`, `ps`)
with trajectory index along dimension 1 for coalesced memory access, avoiding host
`Vector{ODEProblem}` construction and AoS uploads.

# Output Layout

  - When `saveat === nothing && !save_everystep && !save_start` (endpoint-only):
    `ts` has shape `(N,)` and `us` has shape `(N, D)` for `SArray` states (or `(N,)` for
    scalar states).
  - Otherwise, `ts` has shape `(N, len)` and `us` has shape `(N, D, len)` for `SArray`
    states (or `(N, len)` for scalar states).
"""
function vectorized_solve(
        prob::ODEProblem, alg;
        u0s = nothing, ps = nothing,
        dt, saveat = nothing,
        save_everystep = true, save_start = true,
        debug = false, callback = CallbackSet(nothing), tstops = nothing,
        kwargs...
    )
    backend, n = _validate_soa_inputs(prob, u0s, ps)
    backend = maybe_prefer_blocks(backend)
    saveat = _resolve_saveat(prob, saveat)

    prob = convert(ImmutableODEProblem, prob)
    dt = convert(eltype(prob.tspan), dt)
    saveat_converted = nothing
    endpoint_only = saveat === nothing && !save_everystep && !save_start

    if saveat === nothing
        if save_everystep
            timeseries = prob.tspan[1]:dt:prob.tspan[2]
            len = length(timeseries)
            if tstops !== nothing
                len += length(tstops) - count(x -> x in tstops, timeseries)
            end
        else
            len = save_start ? 2 : 1
        end
        ts, us = _allocate_soa_outputs(backend, prob, u0s, n, typeof(dt), len, endpoint_only)
        if save_everystep || haskey(prob.kwargs, :saveat)
            _init_time_matrix!(ts, prob.tspan[1])
        end
    else
        Tt = eltype(prob.tspan)
        saveat_converted = if saveat isa AbstractRange
            Tt.(collect(range(Tt(first(saveat)), Tt(last(saveat)), length = length(saveat))))
        elseif saveat isa AbstractVector
            Tt.(collect(saveat))
        else
            t0, tf = Tt.(prob.tspan)
            if Tt(saveat) == Tt(0.0)
                Tt.([t0, tf])
            else
                num_points = Int(ceil(abs(tf - t0) / abs(Tt(saveat)))) + 1
                Tt.(collect(range(t0, tf, length = num_points)))
            end
        end
        saveat_converted = adapt(backend, saveat_converted)
        ts, us = _allocate_soa_outputs(
            backend, prob, u0s, n, typeof(dt), length(saveat_converted), false
        )
        _init_time_matrix!(ts, prob.tspan[1])
    end

    tstops = adapt(backend, tstops)
    prob_dev = adapt(backend, prob)

    if backend isa CPU
        @warn "Running the kernel on CPU"
    end

    ode_solve_soa_kernel(backend)(
        prob_dev, u0s, ps, alg, us, ts, _pack_kernel_scalar(backend, dt), callback, tstops,
        saveat_converted, Val(save_everystep), Val(save_start);
        ndrange = n
    )

    return ts, us
end

"""
    vectorized_asolve(
        prob::ODEProblem, alg; u0s = nothing, ps = nothing, dt = 0.1f0,
        saveat = nothing, save_everystep = false, save_start = true, abstol = 1.0f-6,
        reltol = 1.0f-3, debug = false, callback = CallbackSet(nothing),
        tstops = nothing
    )

Structure-of-arrays (SoA) overload of `vectorized_asolve`. Takes a single template
`ODEProblem` and device-resident initial-state and/or parameter arrays (`u0s`, `ps`)
with trajectory index along dimension 1 for coalesced memory access, avoiding host
`Vector{ODEProblem}` construction and AoS uploads.

# Output Layout

  - When `saveat === nothing && !save_everystep && !save_start` (endpoint-only):
    `ts` has shape `(N,)` and `us` has shape `(N, D)` for `SArray` states (or `(N,)` for
    scalar states).
  - Otherwise, `ts` has shape `(N, len)` and `us` has shape `(N, D, len)` for `SArray`
    states (or `(N, len)` for scalar states).
"""
function vectorized_asolve(
        prob::ODEProblem, alg;
        u0s = nothing, ps = nothing,
        dt = 0.1f0, saveat = nothing,
        save_everystep = false, save_start = true,
        abstol = 1.0f-6, reltol = 1.0f-3,
        debug = false, callback = CallbackSet(nothing), tstops = nothing,
        kwargs...
    )
    backend, n = _validate_soa_inputs(prob, u0s, ps)
    backend = maybe_prefer_blocks(backend)
    saveat = _resolve_saveat(prob, saveat)

    Tt = eltype(prob.tspan)
    if saveat !== nothing
        if saveat isa Number
            if Tt(saveat) == Tt(0.0)
                saveat_converted = Tt.([prob.tspan[1], prob.tspan[2]])
            else
                t0, tf = Tt.(prob.tspan)
                num_points = Int(ceil(abs(tf - t0) / abs(Tt(saveat)))) + 1
                max_saveat_length = 100_000
                if num_points > max_saveat_length
                    error(
                        "saveat would create too many save points ($num_points). " *
                            "Consider using a larger saveat value."
                    )
                end
                saveat_range = range(t0, tf, length = num_points)
                saveat_converted = Tt.(collect(saveat_range))
            end
        elseif saveat isa AbstractRange || saveat isa AbstractArray
            saveat_converted = Tt.(collect(saveat))
        else
            saveat_converted = saveat
        end
    else
        saveat_converted = nothing
    end

    prob = convert(ImmutableODEProblem, prob)
    dt = convert(eltype(prob.tspan), dt)
    endpoint_only = saveat_converted === nothing && !save_everystep && !save_start

    if saveat_converted === nothing
        if save_everystep
            len = ceil(Int, (prob.tspan[2] - prob.tspan[1]) / dt) + 1
        else
            len = save_start ? 2 : 1
        end
        ts, us = _allocate_soa_outputs(backend, prob, u0s, n, typeof(dt), len, endpoint_only)
        if save_everystep || haskey(prob.kwargs, :saveat)
            _init_time_matrix!(ts, prob.tspan[1])
        end
    else
        ts, us = _allocate_soa_outputs(
            backend, prob, u0s, n, typeof(dt), length(saveat_converted), false
        )
        _init_time_matrix!(ts, prob.tspan[1])
    end

    us = adapt(backend, us)
    ts = adapt(backend, ts)
    tstops = adapt(backend, tstops)
    prob_dev = adapt(backend, prob)

    if saveat_converted !== nothing
        saveat_converted = adapt(backend, saveat_converted)
    end
    if backend isa CPU
        @warn "Running the kernel on CPU"
    end

    ode_asolve_soa_kernel(backend)(
        prob_dev, u0s, ps, alg, us, ts, _pack_kernel_scalar(backend, dt), callback, tstops,
        _pack_kernel_scalar(backend, abstol), _pack_kernel_scalar(backend, reltol),
        saveat_converted, Val(save_everystep), Val(save_start);
        ndrange = n
    )

    return ts, us
end
