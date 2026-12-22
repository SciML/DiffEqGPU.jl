# Shared EnsembleGPUKernel ODE launchers. Non-@Const probs + scalar unpacking so
# Enzyme reverse works; Duals / plain floats both go through _load_kernel_arg.

@inline _load_kernel_arg(x::Number) = x
@inline _load_kernel_arg(x::AbstractArray{<:Any, 0}) = @inbounds x[]
@inline _load_kernel_arg(x::AbstractArray) = x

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
        @inbounds us[1] = prob.u0
        @inbounds ts[1] = prob.tspan[1]
        if saveat === nothing && !save_everystep && save_start
            @inbounds us[2] = prob.u0
            @inbounds ts[2] = prob.tspan[1]
        end
    end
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

        while integ.t < tspan[2] && integ.retcode == DiffEqBase.ReturnCode.Default
            saved_in_cb = step!(integ, ts, us)
            !saved_in_cb && savevalues!(integ, ts, us)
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
        @inbounds us[1] = prob.u0
        @inbounds ts[1] = prob.tspan[1]
        if saveat === nothing && !save_everystep && save_start
            @inbounds us[2] = prob.u0
            @inbounds ts[2] = prob.tspan[1]
        end
    end
end
