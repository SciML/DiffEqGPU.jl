@muladd @inline function step!(integ::GPUKvaerno5I{false, S, T}, ts, us) where {T, S}
    dt = integ.dt
    t = integ.t
    p = integ.p
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    @unpack γ, a31, a32, a41, a42, a43, a51, a52, a53, a54, a61, a63, a64,
        a65, a71, a73, a74, a75, a76, c3, c4, c5, c6 = integ.tab
    @unpack btilde1, btilde3, btilde4, btilde5, btilde6, btilde7 = integ.tab
    @unpack α31, α32, α41, α42, α43, α51, α52, α53, α61, α62, α63 = integ.tab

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

    k1, J = _value_and_jacobian(integ.alg, f, uprev, p, t)
    mass_matrix = f.mass_matrix
    W_fact = factorize_W(-mass_matrix + (γ * dt) * J)

    # FSAL Step 1
    z₁ = dt * k1

    # Step 2
    tmp2 = uprev + γ * z₁
    z₂, W_fact = _nlsolve_simplified_fixed(integ.alg, W_fact, f, mass_matrix, z₁, tmp2, γ, 2 * γ, t, dt, p)

    # Step 3
    z₃_init = α31 * z₁ + α32 * z₂
    tmp3 = uprev + a31 * z₁ + a32 * z₂
    z₃, W_fact = _nlsolve_simplified_fixed(integ.alg, W_fact, f, mass_matrix, z₃_init, tmp3, γ, c3, t, dt, p)

    # Step 4
    z₄_init = α41 * z₁ + α42 * z₂ + α43 * z₃
    tmp4 = uprev + a41 * z₁ + a42 * z₂ + a43 * z₃
    z₄, W_fact = _nlsolve_simplified_fixed(integ.alg, W_fact, f, mass_matrix, z₄_init, tmp4, γ, c4, t, dt, p)

    # Step 5
    z₅_init = α51 * z₁ + α52 * z₂ + α53 * z₃
    tmp5 = uprev + a51 * z₁ + a52 * z₂ + a53 * z₃ + a54 * z₄
    z₅, W_fact = _nlsolve_simplified_fixed(integ.alg, W_fact, f, mass_matrix, z₅_init, tmp5, γ, c5, t, dt, p)

    # Step 6
    z₆_init = α61 * z₁ + α62 * z₂ + α63 * z₃
    tmp6 = uprev + a61 * z₁ + a63 * z₃ + a64 * z₄ + a65 * z₅
    z₆, W_fact = _nlsolve_simplified_fixed(integ.alg, W_fact, f, mass_matrix, z₆_init, tmp6, γ, c6, t, dt, p)

    # Step 7
    z₇_init = a61 * z₁ + a63 * z₃ + a64 * z₄ + a65 * z₅ + γ * z₆
    tmp7 = uprev + a71 * z₁ + a73 * z₃ + a74 * z₄ + a75 * z₅ + a76 * z₆
    z₇, W_fact = _nlsolve_simplified_fixed(integ.alg, W_fact, f, mass_matrix, z₇_init, tmp7, γ, one(T), t, dt, p)

    integ.u = tmp7 + γ * z₇
    k2 = z₇ * inv(dt)

    @inbounds begin # Necessary for interpolation
        integ.k1 = k1
        integ.k2 = k2
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return saved_in_cb
end

@muladd @inline function step!(integ::GPUAKvaerno5I{false, S, T}, ts, us) where {T, S}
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

    @unpack γ, a31, a32, a41, a42, a43, a51, a52, a53, a54, a61, a63, a64,
        a65, a71, a73, a74, a75, a76, c3, c4, c5, c6 = integ.tab
    @unpack btilde1, btilde3, btilde4, btilde5, btilde6, btilde7 = integ.tab
    @unpack α31, α32, α41, α42, α43, α51, α52, α53, α61, α62, α63 = integ.tab

    # `uprev`, `p`, and `t` are invariant across rejected steps.
    k1, J = _value_and_jacobian(integ.alg, f, uprev, p, t)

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

        W_fact = factorize_W(-mass_matrix + (γ * dt) * J)

        # FSAL Step 1
        z₁ = dt * k1

        # Step 2
        tmp2 = uprev + γ * z₁
        z₂, W_fact, conv2 = _nlsolve_hybrid(
            integ.alg, W_fact, f, mass_matrix, z₁, tmp2, γ, 2 * γ, t, dt, p, abstol, reltol, uprev
        )
        if !conv2
            dt *= half
            continue
        end

        # Step 3
        z₃_init = α31 * z₁ + α32 * z₂
        tmp3 = uprev + a31 * z₁ + a32 * z₂
        z₃, W_fact, conv3 = _nlsolve_hybrid(
            integ.alg, W_fact, f, mass_matrix, z₃_init, tmp3, γ, c3, t, dt, p, abstol, reltol, uprev
        )
        if !conv3
            dt *= half
            continue
        end

        # Step 4
        z₄_init = α41 * z₁ + α42 * z₂ + α43 * z₃
        tmp4 = uprev + a41 * z₁ + a42 * z₂ + a43 * z₃
        z₄, W_fact, conv4 = _nlsolve_hybrid(
            integ.alg, W_fact, f, mass_matrix, z₄_init, tmp4, γ, c4, t, dt, p, abstol, reltol, uprev
        )
        if !conv4
            dt *= half
            continue
        end

        # Step 5
        z₅_init = α51 * z₁ + α52 * z₂ + α53 * z₃
        tmp5 = uprev + a51 * z₁ + a52 * z₂ + a53 * z₃ + a54 * z₄
        z₅, W_fact, conv5 = _nlsolve_hybrid(
            integ.alg, W_fact, f, mass_matrix, z₅_init, tmp5, γ, c5, t, dt, p, abstol, reltol, uprev
        )
        if !conv5
            dt *= half
            continue
        end

        # Step 6
        z₆_init = α61 * z₁ + α62 * z₂ + α63 * z₃
        tmp6 = uprev + a61 * z₁ + a63 * z₃ + a64 * z₄ + a65 * z₅
        z₆, W_fact, conv6 = _nlsolve_hybrid(
            integ.alg, W_fact, f, mass_matrix, z₆_init, tmp6, γ, c6, t, dt, p, abstol, reltol, uprev
        )
        if !conv6
            dt *= half
            continue
        end

        # Step 7
        z₇_init = a61 * z₁ + a63 * z₃ + a64 * z₄ + a65 * z₅ + γ * z₆
        tmp7 = uprev + a71 * z₁ + a73 * z₃ + a74 * z₄ + a75 * z₅ + a76 * z₆
        z₇, W_fact, conv7 = _nlsolve_hybrid(
            integ.alg, W_fact, f, mass_matrix, z₇_init, tmp7, γ, one(T), t, dt, p, abstol, reltol, uprev
        )
        if !conv7
            dt *= half
            continue
        end

        u = tmp7 + γ * z₇
        err = solve_factored(
            W_fact,
            _mul_mm(
                mass_matrix,
                btilde1 * z₁ + btilde3 * z₃ + btilde4 * z₄ + btilde5 * z₅ + btilde6 * z₆ +
                    btilde7 * z₇,
            ),
        )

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

        k2 = z₇ * inv(dt)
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
