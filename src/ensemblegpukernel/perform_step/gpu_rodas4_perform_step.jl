@muladd @inline function step!(integ::GPURodas4I{false, S, T}, ts, us) where {T, S}
    dt = integ.dt
    t = integ.t
    p = integ.p
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    @unpack a21, a31, a32, a41, a42, a43, a51, a52, a53, a54, C21, C31, C32, C41, C42, C43,
        C51, C52, C53, C54, C61, C62, C63, C64, C65, γ, c2, c3, c4, d1, d2, d3, d4 = integ.tab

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

    du0, J = _value_and_jacobian(integ.alg, f, uprev, p, t)
    dT = _eval_tgrad(integ.alg, f, uprev, p, t, du0)

    inv_dt = inv(dt)
    mass_matrix = f.mass_matrix
    W_fact = factorize_W(J - mass_matrix * (inv_dt * inv(γ)))

    # Step 1
    k1 = solve_factored(W_fact, -(du0 + (dt * d1) * dT))
    u = uprev + a21 * k1
    du = f(u, p, t + c2 * dt)

    # Step 2
    k2 = solve_factored(W_fact, -(du + (dt * d2) * dT + inv_dt * _mul_mm(mass_matrix, C21 * k1)))
    u = uprev + a31 * k1 + a32 * k2
    du = f(u, p, t + c3 * dt)

    # Step 3
    k3 = solve_factored(
        W_fact, -(du + (dt * d3) * dT + inv_dt * _mul_mm(mass_matrix, C31 * k1 + C32 * k2))
    )
    u = uprev + a41 * k1 + a42 * k2 + a43 * k3
    du = f(u, p, t + c4 * dt)

    # Step 4
    k4 = solve_factored(
        W_fact,
        -(du + (dt * d4) * dT + inv_dt * _mul_mm(mass_matrix, C41 * k1 + C42 * k2 + C43 * k3)),
    )
    u = uprev + a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4
    du = f(u, p, t + dt)

    # Step 5
    k5 = solve_factored(
        W_fact,
        -(du + inv_dt * _mul_mm(mass_matrix, C51 * k1 + C52 * k2 + C53 * k3 + C54 * k4)),
    )
    u = u + k5
    du = f(u, p, t + dt)

    # Step 6
    k6 = solve_factored(
        W_fact,
        -(du + inv_dt * _mul_mm(mass_matrix, C61 * k1 + C62 * k2 + C63 * k3 + C64 * k4 + C65 * k5)),
    )
    integ.u = u + k6

    @inbounds begin # Necessary for interpolation
        @unpack h21, h22, h23, h24, h25, h31, h32, h33, h34, h35 = integ.tab
        integ.k1 = h21 * k1 + h22 * k2 + h23 * k3 + h24 * k4 + h25 * k5
        integ.k2 = h31 * k1 + h32 * k2 + h33 * k3 + h34 * k4 + h35 * k5
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return saved_in_cb
end

@muladd @inline function step!(integ::GPUARodas4I{false, S, T}, ts, us) where {T, S}
    beta1, beta2, qmax, qmin, gamma, qoldinit,
        _ = build_adaptive_controller_cache(integ.alg, T)

    t = integ.t
    p = integ.p
    tf = integ.tf
    dt, stop_gap = _adaptive_trial_dt(integ, tf, t)
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    abstol = integ.abstol
    reltol = integ.reltol
    mass_matrix = f.mass_matrix
    integ.u_modified = false

    @unpack a21, a31, a32, a41, a42, a43, a51, a52, a53, a54, C21, C31, C32, C41, C42, C43,
        C51, C52, C53, C54, C61, C62, C63, C64, C65, γ, c2, c3, c4, d1, d2, d3, d4 = integ.tab

    # `uprev`, `p`, and `t` are invariant across rejected steps.
    du0, J = _value_and_jacobian(integ.alg, f, uprev, p, t)
    dT = _eval_tgrad(integ.alg, f, uprev, p, t, du0)

    inv_γ = inv(γ)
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

        inv_dt = inv(dt)
        W_fact = factorize_W(J - mass_matrix * (inv_dt * inv_γ))

        # Step 1
        k1 = solve_factored(W_fact, -(du0 + (dt * d1) * dT))
        u = uprev + a21 * k1
        du = f(u, p, t + c2 * dt)

        # Step 2
        k2 = solve_factored(
            W_fact, -(du + (dt * d2) * dT + inv_dt * _mul_mm(mass_matrix, C21 * k1))
        )
        u = uprev + a31 * k1 + a32 * k2
        du = f(u, p, t + c3 * dt)

        # Step 3
        k3 = solve_factored(
            W_fact,
            -(du + (dt * d3) * dT + inv_dt * _mul_mm(mass_matrix, C31 * k1 + C32 * k2)),
        )
        u = uprev + a41 * k1 + a42 * k2 + a43 * k3
        du = f(u, p, t + c4 * dt)

        # Step 4
        k4 = solve_factored(
            W_fact,
            -(
                du + (dt * d4) * dT +
                    inv_dt * _mul_mm(mass_matrix, C41 * k1 + C42 * k2 + C43 * k3)
            ),
        )
        u = uprev + a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4
        du = f(u, p, t + dt)

        # Step 5
        k5 = solve_factored(
            W_fact,
            -(du + inv_dt * _mul_mm(mass_matrix, C51 * k1 + C52 * k2 + C53 * k3 + C54 * k4)),
        )
        u = u + k5
        du = f(u, p, t + dt)

        # Step 6
        k6 = solve_factored(
            W_fact,
            -(
                du +
                    inv_dt * _mul_mm(mass_matrix, C61 * k1 + C62 * k2 + C63 * k3 + C64 * k4 + C65 * k5)
            ),
        )
        u = u + k6

        if use_fast_pi
            err2 = _gpu_stiff_err2(k6, uprev, u, abstol, reltol)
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
            tmp = k6 ./ (abstol .+ max.(abs.(uprev), abs.(u)) * reltol)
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
            @unpack h21, h22, h23, h24, h25, h31, h32, h33, h34, h35 = integ.tab
            integ.k1 = h21 * k1 + h22 * k2 + h23 * k3 + h24 * k4 + h25 * k5
            integ.k2 = h31 * k1 + h32 * k2 + h33 * k3 + h34 * k4 + h35 * k5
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
