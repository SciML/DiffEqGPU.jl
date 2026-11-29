@muladd @inline function step!(integ::GPURodas3I{false, S, T}, ts, us, tf = T(Inf)) where {T, S}
    t = integ.t
    p = integ.p
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    @unpack a21, a31, a32, a41, a42, a43, C21, C31, C32, C41, C42, C43,
        γ, c2, d1, d2, d3, d4 = integ.tab

    dt, tnext, stop = _fixed_rodas_trial(integ, tf)
    if tnext <= t
        integ.retcode = ReturnCode.DtLessThanMin
        return false
    end
    integ.tprev = t
    integ.t = tnext
    integ.dtstep = dt

    Jf, _ = build_J_W(integ.alg, f, γ, dt)
    J = Jf(uprev, p, t)

    Tgrad = build_tgrad(integ.alg, f)
    dT = Tgrad(uprev, p, t)

    dtC21 = C21 / dt
    dtC31 = C31 / dt
    dtC32 = C32 / dt
    dtC41 = C41 / dt
    dtC42 = C42 / dt
    dtC43 = C43 / dt

    dtd1 = dt * d1
    dtd2 = dt * d2
    dtd3 = dt * d3
    dtd4 = dt * d4
    dtgamma = dt * γ

    mass_matrix = f.mass_matrix
    W = J - mass_matrix * inv(dtgamma)
    du0 = f(uprev, p, t)

    linsolve_tmp = du0 + dtd1 * dT
    k1 = linear_solve(W, -linsolve_tmp)
    u = uprev + a21 * k1
    du = f(u, p, t + c2 * dt)

    linsolve_tmp = du + dtd2 * dT + mass_matrix * (dtC21 * k1)
    k2 = linear_solve(W, -linsolve_tmp)
    u = uprev + a31 * k1 + a32 * k2
    du = f(u, p, tnext) # c3 = 1

    linsolve_tmp = du + dtd3 * dT + mass_matrix * (dtC31 * k1 + dtC32 * k2)
    k3 = linear_solve(W, -linsolve_tmp)
    u = uprev + a41 * k1 + a42 * k2 + a43 * k3
    du = f(u, p, tnext)

    linsolve_tmp = du + dtd4 * dT + mass_matrix * (dtC41 * k1 + dtC42 * k2 + dtC43 * k3)
    k4 = linear_solve(W, -linsolve_tmp)
    integ.u = u + k4

    @inbounds begin
        integ.k1 = du0
        integ.k2 = f(integ.u, p, tnext)
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    _finish_fixed_rodas_step!(integ, tnext, stop)

    return saved_in_cb
end

@muladd @inline function step!(integ::GPUARodas3I{false, S, T}, ts, us) where {T, S}
    beta1, beta2, qmax, qmin, gamma, qoldinit,
        _ = build_adaptive_controller_cache(
        integ.alg,
        T
    )

    t = integ.t
    p = integ.p
    tf = integ.tf
    _advance_tstops!(integ)
    stop = oftype(t, _next_stop(integ, tf))
    dt = integ.dtnew

    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u

    qold = integ.qold
    abstol = integ.abstol
    reltol = integ.reltol

    @unpack a21, a31, a32, a41, a42, a43, C21, C31, C32, C41, C42, C43,
        γ, c2, d1, d2, d3, d4 = integ.tab

    Jf, _ = build_J_W(integ.alg, f, γ, dt)
    J = Jf(uprev, p, t)

    Tgrad = build_tgrad(integ.alg, f)
    dT = Tgrad(uprev, p, t)

    while true
        dt, tnext = _clip_rodas_trial(t, dt, stop)
        if !_usable_rodas_trial(t, dt, tnext, stop)
            integ.retcode = ReturnCode.DtLessThanMin
            return false
        end

        dtC21 = C21 / dt
        dtC31 = C31 / dt
        dtC32 = C32 / dt
        dtC41 = C41 / dt
        dtC42 = C42 / dt
        dtC43 = C43 / dt

        dtd1 = dt * d1
        dtd2 = dt * d2
        dtd3 = dt * d3
        dtd4 = dt * d4
        dtgamma = dt * γ

        mass_matrix = f.mass_matrix
        W = J - mass_matrix * inv(dtgamma)
        if !all(isfinite, W)
            dt *= qmin
            continue
        end
        factor, valid = _rodas_trial_factor(W)
        if !valid
            dt *= qmin
            continue
        end
        du0 = f(uprev, p, t)

        linsolve_tmp = du0 + dtd1 * dT
        k1 = _rodas_trial_solve(factor, -linsolve_tmp)
        u = uprev + a21 * k1
        du = _rodas_trial_rhs(f, u, p, t + c2 * dt)

        linsolve_tmp = du + dtd2 * dT + mass_matrix * (dtC21 * k1)
        k2 = _rodas_trial_solve(factor, -linsolve_tmp)
        u = uprev + a31 * k1 + a32 * k2
        du = _rodas_trial_rhs(f, u, p, tnext) # c3 = 1

        linsolve_tmp = du + dtd3 * dT + mass_matrix * (dtC31 * k1 + dtC32 * k2)
        k3 = _rodas_trial_solve(factor, -linsolve_tmp)
        u = uprev + a41 * k1 + a42 * k2 + a43 * k3
        du = _rodas_trial_rhs(f, u, p, tnext)

        linsolve_tmp = du + dtd4 * dT + mass_matrix * (dtC41 * k1 + dtC42 * k2 + dtC43 * k3)
        k4 = _rodas_trial_solve(factor, -linsolve_tmp)
        u = u + k4

        tmp = k4 ./ (abstol .+ max.(abs.(uprev), abs.(u)) * reltol)
        EEst = DiffEqBase.ODE_DEFAULT_NORM(tmp, t)
        if !isfinite(EEst) || !all(isfinite, u)
            dt *= qmin
            continue
        end

        if iszero(EEst)
            q = inv(qmax)
        else
            q11 = EEst^beta1
            q = q11 / (qold^beta2)
        end

        if EEst > 1
            dt = dt / min(inv(qmin), q11 / gamma)
        else
            q = max(inv(qmax), min(inv(qmin), q / gamma))
            qold = max(EEst, qoldinit)

            du1 = f(u, p, tnext)
            if !all(isfinite, du1)
                dt *= qmin
                continue
            end
            integ.k1 = du0
            integ.k2 = du1

            integ.dt = dt
            integ.dtnew = dt / q
            integ.qold = qold
            integ.tprev = t
            integ.t = tnext
            integ.u = u
            break
        end
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    _advance_tstops!(integ)
    integ.dtnew = min(integ.dtnew, oftype(t, _next_stop(integ, tf)) - integ.t)

    return saved_in_cb
end
