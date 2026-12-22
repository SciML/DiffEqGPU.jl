# Shared EnsembleGPUKernel ODE launchers. Non-@Const probs + scalar unpacking so
# Enzyme reverse works; Duals / plain floats both go through _load_kernel_arg.

@inline _load_kernel_arg(x::Number) = x
@inline _load_kernel_arg(x::AbstractArray{<:Any, 0}) = @inbounds x[]
@inline _load_kernel_arg(x::AbstractArray) = x

# Coalesced SoA input loaders for `ode_solve_soa_kernel` / `ode_asolve_soa_kernel`.
@inline _load_soa_sarray(arr::AbstractMatrix{T}, ::SVector{D}, i) where {T, D} =
    SVector{D, T}(ntuple(d -> @inbounds(arr[i, d]), Val(D)))
@inline _load_soa_sarray(arr::AbstractMatrix{T}, ::SArray{S, <:Any, <:Any, N}, i) where {T, S, N} =
    SArray{S, T}(ntuple(d -> @inbounds(arr[i, d]), Val(N)))

@inline _load_soa_u0(::Nothing, prob, i) = prob.u0
@inline _load_soa_u0(u0s::AbstractVector, prob, i) = @inbounds u0s[i]
@inline _load_soa_u0(u0s::AbstractMatrix, prob, i) = _load_soa_sarray(u0s, prob.u0, i)

@inline _load_soa_p(::Nothing, prob, i) = prob.p
@inline function _load_soa_p(ps::AbstractVector{T}, prob, i) where {T}
    if prob.p isa SVector{1} && T <: Number
        return SVector{1, T}(@inbounds ps[i])
    end
    return @inbounds ps[i]
end
@inline _load_soa_p(ps::AbstractMatrix, prob, i) = _load_soa_sarray(ps, prob.p, i)

@inline _soa_promote_u0(u0, p) = u0
@inline function _soa_promote_u0(
        u0::SArray{S, Tu}, p::Union{Tp, SArray{<:Any, Tp}}
    ) where {S, Tu <: Real, Tp <: Real}
    T = promote_type(Tu, Tp)
    return T === Tu ? u0 : convert(SArray{S, T}, u0)
end

# Coalesced SoA trajectory output views (thread index `i` is always dimension 1).
struct _SoAStateEndpointView{A, D}
    data::A
    i::Int
end
@inline Base.length(::_SoAStateEndpointView) = 1
@inline Base.lastindex(::_SoAStateEndpointView) = 1
@inline function Base.setindex!(v::_SoAStateEndpointView{A, D}, u, ::Int) where {A, D}
    ntuple(Val(D)) do d
        @inbounds v.data[v.i, d] = u[d]
        nothing
    end
    return u
end

struct _SoAStateSeriesView{A, D}
    data::A
    i::Int
end
@inline Base.length(v::_SoAStateSeriesView) = size(v.data, 3)
@inline Base.lastindex(v::_SoAStateSeriesView) = size(v.data, 3)
@inline function Base.setindex!(v::_SoAStateSeriesView{A, D}, u, k::Int) where {A, D}
    ntuple(Val(D)) do d
        @inbounds v.data[v.i, d, k] = u[d]
        nothing
    end
    return u
end

struct _SoAVecEndpointView{A}
    data::A
    i::Int
end
@inline Base.length(::_SoAVecEndpointView) = 1
@inline Base.lastindex(::_SoAVecEndpointView) = 1
@inline function Base.setindex!(v::_SoAVecEndpointView, x, ::Int)
    @inbounds v.data[v.i] = x
    return x
end

struct _SoARowView{A}
    data::A
    i::Int
end
@inline Base.length(v::_SoARowView) = size(v.data, 2)
@inline Base.lastindex(v::_SoARowView) = size(v.data, 2)
@inline function Base.setindex!(v::_SoARowView, x, k::Int)
    @inbounds v.data[v.i, k] = x
    return x
end

@inline _soa_tview(_ts::AbstractVector, i) = _SoAVecEndpointView(_ts, i)
@inline _soa_tview(_ts::AbstractMatrix, i) = _SoARowView(_ts, i)

@inline _soa_uview(_us::AbstractVector, i, u0) = _SoAVecEndpointView(_us, i)
@inline _soa_uview(_us::AbstractMatrix, i, ::SArray{S, <:Any, <:Any, D}) where {S, D} =
    _SoAStateEndpointView{typeof(_us), D}(_us, i)
@inline _soa_uview(_us::AbstractMatrix, i, u0) = _SoARowView(_us, i)
@inline _soa_uview(_us::AbstractArray{<:Any, 3}, i, ::SArray{S, <:Any, <:Any, D}) where {S, D} =
    _SoAStateSeriesView{typeof(_us), D}(_us, i)

@muladd @inline function _run_ode_solve!(
        prob, u0_raw, p_raw, alg, us, ts, dt, callback, tstops, saveat,
        ::Val{save_everystep}, ::Val{save_start}
    ) where {save_everystep, save_start}
    _saveat = get(prob.kwargs, :saveat, nothing)
    saveat = _saveat === nothing ? saveat : _saveat

    u0, p_init,
        init_success = if SciMLBase.has_initialization_data(prob.f)
        init_prob = ImmutableODEProblem{false}(
            prob.f, u0_raw, prob.tspan, p_raw, prob.problem_type; prob.kwargs...
        )
        gpu_initialization_solve(
            init_prob, SimpleTrustRegion(), eltype(u0_raw)(1.0e-6), eltype(u0_raw)(1.0e-6)
        )
    else
        u0_raw, p_raw, true
    end

    if init_success
        integ = init(
            alg, prob.f, false, u0, prob.tspan[1], dt, p_init, tstops,
            callback, save_everystep, saveat
        )
        tspan = prob.tspan

        integ.cur_t = 0
        if saveat !== nothing
            integ.cur_t = 1
            if prob.tspan[1] == saveat[1]
                integ.cur_t += 1
                @inbounds us[1] = u0
            end
        elseif save_start || save_everystep
            @inbounds ts[integ.step_idx] = prob.tspan[1]
            @inbounds us[integ.step_idx] = u0
        end

        integ.step_idx += 1
        while integ.t < tspan[2] && integ.retcode == DiffEqBase.ReturnCode.Default
            saved_in_cb = step!(integ, ts, us)
            !saved_in_cb && savevalues!(integ, ts, us)
        end
        if saveat === nothing && !save_everystep
            @inbounds us[end] = integ.u
            @inbounds ts[end] = integ.t
        end
        if integ.t > tspan[2] && saveat === nothing
            @inbounds us[end] = integ(tspan[2])
            @inbounds ts[end] = tspan[2]
        end
    else
        @inbounds us[1] = u0_raw
        @inbounds ts[1] = prob.tspan[1]
        if saveat === nothing && !save_everystep && save_start
            @inbounds us[2] = u0_raw
            @inbounds ts[2] = prob.tspan[1]
        end
    end
    return nothing
end

@muladd @inline function _run_ode_asolve!(
        prob, u0_raw, p_raw, alg, us, ts, dt, callback, tstops, abstol, reltol, saveat,
        ::Val{save_everystep}, ::Val{save_start}
    ) where {save_everystep, save_start}
    _saveat = get(prob.kwargs, :saveat, nothing)
    saveat = _saveat === nothing ? saveat : _saveat

    u0, p_init,
        init_success = if SciMLBase.has_initialization_data(prob.f)
        init_prob = ImmutableODEProblem{false}(
            prob.f, u0_raw, prob.tspan, p_raw, prob.problem_type; prob.kwargs...
        )
        gpu_initialization_solve(init_prob, SimpleTrustRegion(), abstol, reltol)
    else
        u0_raw, p_raw, true
    end

    if init_success
        tspan = prob.tspan
        integ = init(
            alg, prob.f, false, u0, prob.tspan[1], prob.tspan[2], dt,
            p_init,
            abstol, reltol, DiffEqBase.ODE_DEFAULT_NORM, tstops, callback,
            saveat
        )

        # Seed FSAL derivative before the loop so LLVM can eliminate the
        # `if integ.u_modified` RHS copy inside `step!` when no callbacks exist.
        if alg isa Union{GPUTsit5, GPUTsit5IController}
            integ.k7 = prob.f(u0, p_init, tspan[1])
            integ.u_modified = false
        end

        integ.cur_t = 0
        if saveat !== nothing
            integ.cur_t = 1
            if tspan[1] == saveat[1]
                integ.cur_t += 1
                @inbounds us[1] = u0
            end
        elseif save_start || save_everystep
            @inbounds ts[1] = tspan[1]
            @inbounds us[1] = u0
        end

        if alg isa Union{GPUTsit5, GPUTsit5IController}
            # Keep accept and reject in a single loop so LLVM LICM does not hoist
            # stage-1 tableau products and `abs(uprev)` across a nested reject loop.
            if u0 isa StaticArrays.SArray && eltype(u0) <: Union{Float32, Float64}
                log2_qold2 = Float32(log2(Float32(integ.qold) * Float32(integ.qold)))
                while integ.t < tspan[2] && integ.retcode == DiffEqBase.ReturnCode.Default
                    accepted, saved_in_cb, log2_qold2 = _trial_step!(integ, ts, us, log2_qold2)
                    accepted && !saved_in_cb && savevalues!(integ, ts, us)
                end
            else
                while integ.t < tspan[2] && integ.retcode == DiffEqBase.ReturnCode.Default
                    accepted, saved_in_cb = _trial_step!(integ, ts, us)
                    accepted && !saved_in_cb && savevalues!(integ, ts, us)
                end
            end
        else
            while integ.t < tspan[2] && integ.retcode == DiffEqBase.ReturnCode.Default
                saved_in_cb = step!(integ, ts, us)
                !saved_in_cb && savevalues!(integ, ts, us)
            end
        end

        # Endpoint-only output has `us[end]` at the final row (`2` with `save_start`,
        # `1` without). Skipping the interpolation there keeps `k1`-`k6` out of the
        # loop-carried state.
        if saveat === nothing && !save_everystep
            @inbounds us[end] = integ.u
            @inbounds ts[end] = integ.t
        elseif integ.t > tspan[2] && saveat === nothing
            @inbounds us[end] = integ(tspan[2])
            @inbounds ts[end] = tspan[2]
        end
    else
        @inbounds us[1] = u0_raw
        @inbounds ts[1] = prob.tspan[1]
        if saveat === nothing && !save_everystep && save_start
            @inbounds us[2] = u0_raw
            @inbounds ts[2] = prob.tspan[1]
        end
    end
    return nothing
end

@muladd @kernel function ode_solve_kernel(
        probs, alg, _us, _ts, _dt, callback,
        tstops,
        saveat, ::Val{save_everystep}, ::Val{save_start} = Val(true)
    ) where {save_everystep, save_start}
    i = @index(Global, Linear)
    dt = _load_kernel_arg(_dt)
    prob = @inbounds probs[i]
    ts = @inbounds view(_ts, :, i)
    us = @inbounds view(_us, :, i)
    _run_ode_solve!(
        prob, prob.u0, prob.p, alg, us, ts, dt, callback, tstops, saveat,
        Val(save_everystep), Val(save_start)
    )
end

@muladd @kernel function ode_asolve_kernel(
        probs, alg, _us, _ts, _dt, callback, tstops,
        _abstol, _reltol,
        saveat,
        ::Val{save_everystep}, ::Val{save_start} = Val(true)
    ) where {save_everystep, save_start}
    i = @index(Global, Linear)
    dt = _load_kernel_arg(_dt)
    abstol = _load_kernel_arg(_abstol)
    reltol = _load_kernel_arg(_reltol)
    prob = @inbounds probs[i]
    ts = @inbounds view(_ts, :, i)
    us = @inbounds view(_us, :, i)
    _run_ode_asolve!(
        prob, prob.u0, prob.p, alg, us, ts, dt, callback, tstops, abstol, reltol, saveat,
        Val(save_everystep), Val(save_start)
    )
end

@muladd @kernel function ode_solve_soa_kernel(
        prob, u0s, ps, alg, _us, _ts, _dt, callback,
        tstops,
        saveat, ::Val{save_everystep}, ::Val{save_start} = Val(true)
    ) where {save_everystep, save_start}
    i = @index(Global, Linear)
    dt = _load_kernel_arg(_dt)
    p_raw = _load_soa_p(ps, prob, i)
    u0_raw = _soa_promote_u0(_load_soa_u0(u0s, prob, i), p_raw)
    ts = _soa_tview(_ts, i)
    us = _soa_uview(_us, i, u0_raw)
    _run_ode_solve!(
        prob, u0_raw, p_raw, alg, us, ts, dt, callback, tstops, saveat,
        Val(save_everystep), Val(save_start)
    )
end

@muladd @kernel function ode_asolve_soa_kernel(
        prob, u0s, ps, alg, _us, _ts, _dt, callback, tstops,
        _abstol, _reltol,
        saveat,
        ::Val{save_everystep}, ::Val{save_start} = Val(true)
    ) where {save_everystep, save_start}
    i = @index(Global, Linear)
    dt = _load_kernel_arg(_dt)
    abstol = _load_kernel_arg(_abstol)
    reltol = _load_kernel_arg(_reltol)
    p_raw = _load_soa_p(ps, prob, i)
    u0_raw = _soa_promote_u0(_load_soa_u0(u0s, prob, i), p_raw)
    ts = _soa_tview(_ts, i)
    us = _soa_uview(_us, i, u0_raw)
    _run_ode_asolve!(
        prob, u0_raw, p_raw, alg, us, ts, dt, callback, tstops, abstol, reltol, saveat,
        Val(save_everystep), Val(save_start)
    )
end
