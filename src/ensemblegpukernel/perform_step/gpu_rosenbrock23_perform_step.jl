@inline _mul_mm(mm::LinearAlgebra.UniformScaling, v) = mm.λ == true ? v : mm.λ * v
@inline _mul_mm(mm, v) = mm * v

@muladd @inline function step!(integ::GPURB23I{false, S, T}, ts, us) where {T, S}
    dt = integ.dt
    t = integ.t
    p = integ.p
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    d = integ.d

    integ.tprev = t
    if integ.tstops !== nothing && integ.tstops_idx <= length(integ.tstops) &&
            (integ.tstops[integ.tstops_idx] - integ.t - integ.dt - 100 * eps(T) < 0)
        integ.t = integ.tstops[integ.tstops_idx]
        dt = integ.t - integ.tprev
        integ.tstops_idx += 1
    else
        integ.t += dt
    end
    integ.dtstep = dt
    integ.u_modified = false

    γ = dt * d
    dto2 = dt * T(0.5)

    F₀, J = _value_and_jacobian(integ.alg, f, uprev, p, t)
    dT = _eval_tgrad(integ.alg, f, uprev, p, t, F₀)

    mass_matrix = f.mass_matrix
    W_fact = factorize_W(mass_matrix - γ * J)

    k1 = solve_factored(W_fact, F₀ + γ * dT)
    F₁ = f(uprev + dto2 * k1, p, t + dto2)
    k2 = solve_factored(W_fact, F₁ - _mul_mm(mass_matrix, k1)) + k1

    integ.u = uprev + dt * k2

    @inbounds begin # Necessary for interpolation
        integ.k1 = k1
        integ.k2 = k2
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return saved_in_cb
end

#############################Adaptive Version#####################################

@muladd @inline function _rb23_adaptive_step!(
        integ::GPUARB23I{false, S, T}, ts, us
    ) where {S, T}
    beta1, beta2, qmax, qmin, gamma, qoldinit,
        _ = build_adaptive_controller_cache(integ.alg, T)
    t = integ.t
    p = integ.p
    tf = integ.tf
    dt, stop_gap = _adaptive_trial_dt(integ, tf, t)
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    d = integ.d
    abstol = integ.abstol
    reltol = integ.reltol
    mass_matrix = f.mass_matrix
    integ.u_modified = false

    # `uprev`, `p`, and `t` are invariant across rejected steps.
    F₀, J = _value_and_jacobian(integ.alg, f, uprev, p, t)
    dT = _eval_tgrad(integ.alg, f, uprev, p, t, F₀)

    e32 = T(6 + sqrt(2.0))
    inv6 = inv(T(6))
    half = T(0.5)
    dtmin = T(1.0e-14)
    use_fast_pi = _use_fast_stiff_pi(S, T)
    log2_qold2 = use_fast_pi ? 2.0f0 * _gpu_log2_f32(integ.qold) : 0.0f0
    qold = integ.qold
    at_stop_gap = true

    while true
        if _reject_adaptive_dt(dt, stop_gap, dtmin, at_stop_gap)
            integ.retcode = DiffEqBase.ReturnCode.DtLessThanMin
            return false
        end

        γ = dt * d
        dto2 = dt * half
        dto6 = dt * inv6

        W_fact = factorize_W(mass_matrix - γ * J)

        k1 = solve_factored(W_fact, F₀ + γ * dT)
        F₁ = f(uprev + dto2 * k1, p, t + dto2)

        Mk1 = _mul_mm(mass_matrix, k1)
        k2 = solve_factored(W_fact, F₁ - Mk1) + k1
        u = uprev + dt * k2

        F₂ = f(u, p, t + dt)
        rhs3 = if mass_matrix === I
            F₂ - e32 * (k2 - F₁) - 2 * (k1 - F₀) + dt * dT
        else
            F₂ - (e32 * _mul_mm(mass_matrix, k2) + 2 * Mk1) +
                e32 * F₁ + 2 * F₀ + dt * dT
        end
        k3 = solve_factored(W_fact, rhs3)

        err = dto6 * (k1 - 2 * k2 + k3)
        if use_fast_pi
            err2 = _gpu_stiff_err2(err, uprev, u, abstol, reltol)
            accepted, dtnew, next_log2_qold2 = _gpu_stiff_pi_control(
                err2, dt, log2_qold2, beta1, beta2, qmax, qmin, gamma, qoldinit
            )
            if !accepted
                dt = dtnew
                at_stop_gap = false
                continue
            end
            integ.qold = _gpu_exp2(T, 0.5f0 * next_log2_qold2)
        else
            tmp = err ./ (abstol .+ max.(abs.(uprev), abs.(u)) * reltol)
            EEst = DiffEqBase.ODE_DEFAULT_NORM(tmp, t)
            accepted, dtnew, next_qold = _stiff_pi_control_generic(
                EEst, dt, qold, beta1, beta2, qmax, qmin, gamma, qoldinit
            )
            if !accepted
                dt = dtnew
                at_stop_gap = false
                continue
            end
            integ.qold = next_qold
        end

        @inbounds begin # Necessary for interpolation
            integ.k1 = k1
            integ.k2 = k2
        end

        integ.dt = dt
        integ.tprev = t
        integ.u = u

        if _tstop_in_step(integ, tf, T)
            integ.t = integ.tstops[integ.tstops_idx]
            if abs(integ.t - (t + dt)) > eps(integ.t)
                integ.u = integ(integ.t)
            end
            integ.tstops_idx += 1
        elseif integ.tdir * (tf - t - dt) < dtmin
            integ.t = tf
        else
            integ.t += dt
        end
        integ.dtnew = _adaptive_next_dtnew(
            dtnew, integ.dt, dtmin, abs(_next_stop(integ, tf) - integ.t)
        )
        break
    end
    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return saved_in_cb
end

@inline step!(integ::GPUARB23I{false, S, T}, ts, us) where {S, T} =
    _rb23_adaptive_step!(integ, ts, us)
