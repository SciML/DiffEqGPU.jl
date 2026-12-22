@muladd @inline function step!(integ::GPUT5I{false, S, T}, ts, us) where {T, S}
    c1, c2, c3, c4, c5, c6 = integ.cs
    dt = integ.dt
    t = integ.t
    p = integ.p
    a21, a31, a32, a41, a42, a43, a51, a52, a53, a54,
        a61, a62, a63, a64, a65, a71, a72, a73, a74, a75, a76 = integ.as

    tmp = integ.tmp
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u

    integ.tprev = t
    saved_in_cb = false
    adv_integ = true
    ## Check if tstops are within the range of time-series
    if integ.tstops !== nothing && integ.tstops_idx <= length(integ.tstops) &&
            (integ.tstops[integ.tstops_idx] - integ.t - integ.dt - T(100) * eps(T) < T(0))
        integ.t = integ.tstops[integ.tstops_idx]
        ## Set correct dt
        dt = integ.t - integ.tprev
        integ.tstops_idx += 1
    else
        ##Advance the integrator
        integ.t += dt
    end
    integ.dtstep = dt

    if integ.u_modified
        k1 = f(uprev, p, t)
        integ.u_modified = false
    else
        @inbounds k1 = integ.k7
    end

    tmp = uprev + dt * a21 * k1
    k2 = f(tmp, p, t + c1 * dt)
    tmp = uprev + dt * (a31 * k1 + a32 * k2)
    k3 = f(tmp, p, t + c2 * dt)
    tmp = uprev + dt * (a41 * k1 + a42 * k2 + a43 * k3)
    k4 = f(tmp, p, t + c3 * dt)
    tmp = uprev + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)
    k5 = f(tmp, p, t + c4 * dt)
    tmp = uprev + dt * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)
    k6 = f(tmp, p, t + dt)

    integ.u = uprev +
        dt * ((a71 * k1 + a72 * k2 + a73 * k3 + a74 * k4) + a75 * k5 + a76 * k6)
    k7 = f(integ.u, p, t + dt)

    @inbounds begin # Necessary for interpolation
        integ.k1 = k1
        integ.k2 = k2
        integ.k3 = k3
        integ.k4 = k4
        integ.k5 = k5
        integ.k6 = k6
        integ.k7 = k7
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)

    return saved_in_cb
end

#############################Adaptive Version#####################################

# Fast Float32/Float64 adaptive trial step using squared WRMS error (avoids `sqrt`
# and `/D`) and fused Float32 log2/exp2 controller updates carrying `log2(qold^2)` in
# a single Float32 register.
@muladd @inline function _trial_step!(
        integ::GPUAT5I{false, S, T}, ts, us, log2_qold2::Float32
    ) where {T <: Union{Float32, Float64}, S <: StaticArrays.SArray{<:Any, T}}
    beta1, beta2, qmax, qmin, gamma, qoldinit, _ = build_adaptive_controller_cache(integ.alg, T)
    c1, c2, c3, c4, c5, c6 = integ.cs
    dt = integ.dtnew
    t = integ.t
    p = integ.p
    tf = integ.tf
    a21, a31, a32, a41, a42, a43, a51, a52, a53, a54,
        a61, a62, a63, a64, a65, a71, a72, a73, a74, a75, a76 = integ.as
    btilde1, btilde2, btilde3, btilde4, btilde5, btilde6, btilde7 = integ.btildes

    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u

    abstol = integ.abstol
    reltol = integ.reltol

    if integ.u_modified
        k1 = f(uprev, p, t)
        integ.u_modified = false
    else
        @inbounds k1 = integ.k7
    end

    if dt < T(1.0e-14)
        integ.retcode = DiffEqBase.ReturnCode.DtLessThanMin
        return false, false, log2_qold2
    end

    tmp = uprev + dt * a21 * k1
    k2 = f(tmp, p, t + c1 * dt)
    tmp = uprev + dt * (a31 * k1 + a32 * k2)
    k3 = f(tmp, p, t + c2 * dt)
    tmp = uprev + dt * (a41 * k1 + a42 * k2 + a43 * k3)
    k4 = f(tmp, p, t + c3 * dt)
    tmp = uprev + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)
    k5 = f(tmp, p, t + c4 * dt)
    tmp = uprev + dt * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)
    k6 = f(tmp, p, t + dt)
    u = uprev + dt * (a71 * k1 + a72 * k2 + a73 * k3 + a74 * k4 + a75 * k5 + a76 * k6)

    # Accumulate stages 1-6 before evaluating k7 so dead stage registers can be
    # reused when interpolation is not needed.
    err_pre = btilde1 * k1 + btilde2 * k2 + btilde3 * k3 + btilde4 * k4 +
        btilde5 * k5 + btilde6 * k6
    k7 = f(u, p, t + dt)

    tmp = dt * (err_pre + btilde7 * k7)
    tmp = tmp ./ (abstol .+ _gpu_max.(abs.(uprev), abs.(u)) .* reltol)
    err2 = _gpu_err2(tmp)

    if err2 > one(T)
        if isinf(err2)
            integ.dtnew = dt * qmin
        else
            log2_e2 = _gpu_log2_f32(err2)
            integ.dtnew = dt * _gpu_max(qmin, gamma * _gpu_exp2(T, Float32(-beta1 * 0.5) * log2_e2))
        end
        return false, false, log2_qold2
    end

    log2_qoldinit2 = Float32(log2(Float32(qoldinit) * Float32(qoldinit)))
    if isnan(err2)
        fac = err2
        next_log2_qold2 = log2_qoldinit2
    elseif iszero(err2)
        fac = integ.alg isa GPUTsit5IController ? qmax : min(qmax, gamma * qmax)
        next_log2_qold2 = log2_qoldinit2
    else
        log2_e2 = _gpu_log2_f32(err2)
        expo = if integ.alg isa GPUTsit5IController
            Float32(-beta1 * 0.5) * log2_e2
        else
            muladd(Float32(-beta1 * 0.5), log2_e2, Float32(beta2 * 0.5) * log2_qold2)
        end
        fac = _gpu_max(qmin, _gpu_min(qmax, gamma * _gpu_exp2(T, expo)))
        next_log2_qold2 = _gpu_max(log2_e2, log2_qoldinit2)
    end
    dtnew = dt * fac

    @inbounds begin # Necessary for interpolation
        integ.k1 = k1
        integ.k2 = k2
        integ.k3 = k3
        integ.k4 = k4
        integ.k5 = k5
        integ.k6 = k6
        integ.k7 = k7
    end

    integ.dt = dt
    integ.tprev = t
    integ.u = u

    if _tstop_in_step(integ, tf, T)
        integ.t = integ.tstops[integ.tstops_idx]
        if abs(integ.t - (t + dt)) > eps(integ.t)
            integ.u = integ(integ.t)
        end
        dt = integ.t - integ.tprev
        integ.tstops_idx += 1
    elseif (tf - t - dt) < T(1.0e-14)
        integ.t = tf
    else
        integ.t += dt
    end
    integ.dtnew = min(abs(dtnew), abs(_next_stop(integ, tf) - integ.t))
    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return true, saved_in_cb, next_log2_qold2
end

@muladd @inline function _trial_step!(integ::GPUAT5I{false, S, T}, ts, us) where {S, T}
    beta1, beta2, qmax, qmin, gamma, qoldinit,
        _ = build_adaptive_controller_cache(
        integ.alg,
        T
    )
    c1, c2, c3, c4, c5, c6 = integ.cs
    dt = integ.dtnew
    t = integ.t
    p = integ.p
    tf = integ.tf
    a21, a31, a32, a41, a42, a43, a51, a52, a53, a54,
        a61, a62, a63, a64, a65, a71, a72, a73, a74, a75, a76 = integ.as
    btilde1, btilde2, btilde3, btilde4, btilde5, btilde6, btilde7 = integ.btildes

    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u

    qold = integ.qold
    abstol = integ.abstol
    reltol = integ.reltol

    if integ.u_modified
        k1 = f(uprev, p, t)
        integ.u_modified = false
    else
        @inbounds k1 = integ.k7
    end

    if dt < T(1.0e-14)
        integ.retcode = DiffEqBase.ReturnCode.DtLessThanMin
        return false, false
    end

    tmp = uprev + dt * a21 * k1
    k2 = f(tmp, p, t + c1 * dt)
    tmp = uprev + dt * (a31 * k1 + a32 * k2)
    k3 = f(tmp, p, t + c2 * dt)
    tmp = uprev + dt * (a41 * k1 + a42 * k2 + a43 * k3)
    k4 = f(tmp, p, t + c3 * dt)
    tmp = uprev + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)
    k5 = f(tmp, p, t + c4 * dt)
    tmp = uprev + dt * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)
    k6 = f(tmp, p, t + dt)
    u = uprev + dt * (a71 * k1 + a72 * k2 + a73 * k3 + a74 * k4 + a75 * k5 + a76 * k6)

    err_pre = btilde1 * k1 + btilde2 * k2 + btilde3 * k3 + btilde4 * k4 +
        btilde5 * k5 + btilde6 * k6
    k7 = f(u, p, t + dt)

    tmp = dt * (err_pre + btilde7 * k7)
    tmp = tmp ./ (abstol .+ max.(abs.(uprev), abs.(u)) * reltol)
    EEst = DiffEqBase.ODE_DEFAULT_NORM(tmp, t)

    inv_q11 = _step_controller_pow(EEst, -beta1)

    if EEst > 1
        integ.dtnew = dt * max(qmin, gamma * inv_q11)
        return false, false
    end

    if iszero(EEst)
        fac = integ.alg isa GPUTsit5IController ? qmax : min(qmax, gamma * qmax)
    else
        fac = max(
            qmin, min(qmax, gamma * inv_q11 * _step_qold_factor(integ.alg, qold, beta2))
        )
    end
    qold = max(EEst, qoldinit)
    dtnew = dt * fac

    @inbounds begin # Necessary for interpolation
        integ.k1 = k1
        integ.k2 = k2
        integ.k3 = k3
        integ.k4 = k4
        integ.k5 = k5
        integ.k6 = k6
        integ.k7 = k7
    end

    integ.dt = dt
    integ.qold = qold
    integ.tprev = t
    integ.u = u

    if _tstop_in_step(integ, tf, T)
        integ.t = integ.tstops[integ.tstops_idx]
        if abs(integ.t - (t + dt)) > eps(integ.t)
            integ.u = integ(integ.t)
        end
        dt = integ.t - integ.tprev
        integ.tstops_idx += 1
    elseif (tf - t - dt) < T(1.0e-14)
        integ.t = tf
    else
        integ.t += dt
    end
    integ.dtnew = min(abs(dtnew), abs(_next_stop(integ, tf) - integ.t))
    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return true, saved_in_cb
end

@muladd @inline function step!(
        integ::GPUAT5I{false, S, T}, ts, us
    ) where {T <: Union{Float32, Float64}, S <: StaticArrays.SArray{<:Any, T}}
    log2_qold2 = 2.0f0 * _gpu_log2_f32(integ.qold)
    while true
        accepted, saved_in_cb, log2_qold2 = _trial_step!(integ, ts, us, log2_qold2)
        if accepted
            integ.qold = _gpu_exp2(T, 0.5f0 * log2_qold2)
            return saved_in_cb
        elseif integ.retcode != DiffEqBase.ReturnCode.Default
            return saved_in_cb
        end
    end
end

@muladd @inline function step!(integ::GPUAT5I{false, S, T}, ts, us) where {S, T}
    while true
        accepted, saved_in_cb = _trial_step!(integ, ts, us)
        if accepted || integ.retcode != DiffEqBase.ReturnCode.Default
            return saved_in_cb
        end
    end
end
