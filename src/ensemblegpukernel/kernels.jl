# Shared EnsembleGPUKernel ODE launchers. Non-@Const probs + scalar unpacking so
# Enzyme reverse works; Duals / plain floats both go through _load_kernel_arg.

@inline _load_kernel_arg(x::Number) = x
@inline _load_kernel_arg(x::AbstractArray{<:Any, 0}) = @inbounds x[]
@inline _load_kernel_arg(x::AbstractArray) = x

@inline _fixed_ode_step!(integ, ts, us, tf) = step!(integ, ts, us)
@inline _fixed_ode_step!(integ::Union{GPURodas3I, GPURodas4I}, ts, us, tf) = step!(integ, ts, us, tf)

@inline _record_ode_status!(::Nothing, i, code, count) = nothing
@inline function _record_ode_status!(status, i, code, count)
    @inbounds status[i] = (code, count)
    return nothing
end

@muladd @kernel function ode_solve_kernel(
        probs, alg, _us, _ts, _dt, callback,
        tstops,
        saveat, ::Val{save_everystep}, status
    ) where {save_everystep}
    i = @index(Global, Linear)
    dt = _load_kernel_arg(_dt)

    prob = @inbounds probs[i]
    ts = @inbounds view(_ts, :, i)
    us = @inbounds view(_us, :, i)

    _saveat = get(prob.kwargs, :saveat, nothing)
    saveat = _saveat === nothing ? saveat : _saveat

    u0, p_init,
        init_success = if SciMLBase.has_initialization_data(prob.f)
        gpu_initialization_solve(
            prob, SimpleTrustRegion(), eltype(prob.u0)(1.0e-6), eltype(prob.u0)(1.0e-6)
        )
    else
        prob.u0, prob.p, true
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
        else
            @inbounds ts[integ.step_idx] = prob.tspan[1]
            @inbounds us[integ.step_idx] = u0
        end

        integ.step_idx += 1
        while integ.t < tspan[2] && integ.retcode == ReturnCode.Default
            saved_in_cb = _fixed_ode_step!(integ, ts, us, tspan[2])
            !saved_in_cb && integ.retcode != ReturnCode.MaxIters &&
                integ.retcode != ReturnCode.DtLessThanMin && savevalues!(integ, ts, us)
        end
        if saveat === nothing && !save_everystep
            @inbounds us[2] = integ.u
            @inbounds ts[2] = integ.t
        end
        if integ.t > tspan[2] && saveat === nothing
            @inbounds us[end] = integ(tspan[2])
            @inbounds ts[end] = tspan[2]
        end
        if status !== nothing
            count = if saveat !== nothing
                integ.cur_t - 1
            elseif save_everystep
                integ.step_idx - 1
            else
                2
            end
            code = integ.retcode == ReturnCode.Default ? ReturnCode.Success : integ.retcode
            _record_ode_status!(status, i, code, count)
        end
    else
        @inbounds us[1] = prob.u0
        @inbounds ts[1] = prob.tspan[1]
        if saveat === nothing && !save_everystep
            @inbounds us[2] = prob.u0
            @inbounds ts[2] = prob.tspan[1]
        end
        _record_ode_status!(status, i, ReturnCode.Failure, iszero(length(ts)) ? 0 : 1)
    end
end

@muladd @kernel function ode_asolve_kernel(
        probs, alg, _us, _ts, _dt, callback, tstops,
        _abstol, _reltol,
        saveat,
        ::Val{save_everystep}, status
    ) where {save_everystep}
    i = @index(Global, Linear)
    dt = _load_kernel_arg(_dt)
    abstol = _load_kernel_arg(_abstol)
    reltol = _load_kernel_arg(_reltol)

    prob = @inbounds probs[i]
    ts = @inbounds view(_ts, :, i)
    us = @inbounds view(_us, :, i)

    _saveat = get(prob.kwargs, :saveat, nothing)
    saveat = _saveat === nothing ? saveat : _saveat

    u0, p_init,
        init_success = if SciMLBase.has_initialization_data(prob.f)
        gpu_initialization_solve(prob, SimpleTrustRegion(), abstol, reltol)
    else
        prob.u0, prob.p, true
    end

    if init_success
        tspan = prob.tspan
        integ = init(
            alg, prob.f, false, u0, prob.tspan[1], prob.tspan[2], dt,
            p_init,
            abstol, reltol, DiffEqBase.ODE_DEFAULT_NORM, tstops, callback,
            saveat
        )

        integ.cur_t = 0
        if saveat !== nothing
            integ.cur_t = 1
            if tspan[1] == saveat[1]
                integ.cur_t += 1
                @inbounds us[1] = u0
            end
        else
            @inbounds ts[1] = tspan[1]
            @inbounds us[1] = u0
        end

        while integ.t < tspan[2] && integ.retcode == ReturnCode.Default
            saved_in_cb = step!(integ, ts, us)
            !saved_in_cb && integ.retcode != ReturnCode.DtLessThanMin && savevalues!(integ, ts, us)
        end

        # Endpoint-only output has two rows, so `us[end]` is `us[2]`. Skipping the
        # interpolation there keeps `k1`-`k6` out of the loop-carried state.
        if saveat === nothing && !save_everystep
            @inbounds us[2] = integ.u
            @inbounds ts[2] = integ.t
        elseif integ.t > tspan[2] && saveat === nothing
            @inbounds us[end] = integ(tspan[2])
            @inbounds ts[end] = tspan[2]
        end
        if integ.retcode == ReturnCode.DtLessThanMin
            count = if saveat !== nothing
                integ.cur_t - 1
            else
                integ.t == tspan[1] || save_everystep ? 1 : 2
            end
            _record_ode_status!(status, i, integ.retcode, count)
        else
            _record_ode_status!(status, i, ReturnCode.Default, 0)
        end
    else
        @inbounds us[1] = prob.u0
        @inbounds ts[1] = prob.tspan[1]
        if saveat === nothing && !save_everystep
            @inbounds us[2] = prob.u0
            @inbounds ts[2] = prob.tspan[1]
        end
        _record_ode_status!(status, i, ReturnCode.Default, 0)
    end
end
