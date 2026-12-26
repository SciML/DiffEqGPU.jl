@muladd @inline function step!(integ::GPURodas5PI{false, S, T}, ts, us) where {T, S}
    dt = integ.dt
    t = integ.t
    p = integ.p
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    @unpack a21, a31, a32, a41, a42, a43, a51, a52, a53, a54, a61, a62, a63, a64, a65,
        C21, C31, C32, C41, C42, C43, C51, C52, C53, C54, C61,
        C62, C63, C64, C65, C71, C72, C73, C74, C75, C76,
        C81, C82, C83, C84, C85, C86, C87, γ, d1, d2, d3, d4, d5, c2, c3, c4, c5 = integ.tab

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
        -(
            du + (dt * d4) * dT +
                inv_dt * _mul_mm(mass_matrix, C41 * k1 + C42 * k2 + C43 * k3)
        ),
    )
    u = uprev + a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4
    du = f(u, p, t + c5 * dt)

    # Step 5
    k5 = solve_factored(
        W_fact,
        -(
            du + (dt * d5) * dT +
                inv_dt * _mul_mm(mass_matrix, C51 * k1 + C52 * k2 + C53 * k3 + C54 * k4)
        ),
    )
    u = uprev + a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5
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
    du = f(u, p, t + dt)

    # Step 7
    k7 = solve_factored(
        W_fact,
        -(
            du + inv_dt * _mul_mm(
                mass_matrix, C71 * k1 + C72 * k2 + C73 * k3 + C74 * k4 + C75 * k5 + C76 * k6
            )
        ),
    )
    u = u + k7
    du = f(u, p, t + dt)

    # Step 8
    k8 = solve_factored(
        W_fact,
        -(
            du + inv_dt * _mul_mm(
                mass_matrix,
                C81 * k1 + C82 * k2 + C83 * k3 + C84 * k4 + C85 * k5 + C86 * k6 + C87 * k7,
            )
        ),
    )
    integ.u = u + k8

    @inbounds begin # Necessary for interpolation
        @unpack h21, h22, h23, h24, h25, h26, h27, h28, h31, h32, h33, h34,
            h35, h36, h37, h38, h41, h42, h43, h44, h45, h46, h47, h48 = integ.tab

        integ.k1 = h21 * k1 + h22 * k2 + h23 * k3 + h24 * k4 + h25 * k5 + h26 * k6 +
            h27 * k7 + h28 * k8
        integ.k2 = h31 * k1 + h32 * k2 + h33 * k3 + h34 * k4 + h35 * k5 + h36 * k6 +
            h37 * k7 + h38 * k8
        integ.k3 = h41 * k1 + h42 * k2 + h43 * k3 + h44 * k4 + h45 * k5 + h46 * k6 +
            h47 * k7 + h48 * k8
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return saved_in_cb
end

@muladd @inline function step!(integ::GPUARodas5PI{false, S, T}, ts, us) where {T, S}
    beta1, beta2, qmax, qmin, gamma, qoldinit,
        _ = build_adaptive_controller_cache(integ.alg, T)

    t = integ.t
    p = integ.p
    tf = integ.tf
    dt = integ.tdir * min(abs(integ.dtnew), abs(_next_stop(integ, tf) - t))
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    abstol = integ.abstol
    reltol = integ.reltol
    mass_matrix = f.mass_matrix
    integ.u_modified = false

    @unpack a21, a31, a32, a41, a42, a43, a51, a52, a53, a54, a61, a62, a63, a64, a65,
        C21, C31, C32, C41, C42, C43, C51, C52, C53, C54, C61,
        C62, C63, C64, C65, C71, C72, C73, C74, C75, C76,
        C81, C82, C83, C84, C85, C86, C87, γ, d1, d2, d3, d4, d5, c2, c3, c4, c5 = integ.tab

    # `uprev`, `p`, and `t` are invariant across rejected steps.
    du0, J = _value_and_jacobian(integ.alg, f, uprev, p, t)
    dT = _eval_tgrad(integ.alg, f, uprev, p, t, du0)

    inv_γ = inv(γ)
    dtmin = T(1.0e-14)
    use_fast_pi = _use_fast_stiff_pi(S, T)
    log2_qold2 = use_fast_pi ? 2.0f0 * _gpu_log2_f32(integ.qold) : 0.0f0
    qold = integ.qold

    while true
        if dt < dtmin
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
        du = f(u, p, t + c5 * dt)

        # Step 5
        k5 = solve_factored(
            W_fact,
            -(
                du + (dt * d5) * dT +
                    inv_dt * _mul_mm(mass_matrix, C51 * k1 + C52 * k2 + C53 * k3 + C54 * k4)
            ),
        )
        u = uprev + a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5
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
        du = f(u, p, t + dt)

        # Step 7
        k7 = solve_factored(
            W_fact,
            -(
                du + inv_dt * _mul_mm(
                    mass_matrix, C71 * k1 + C72 * k2 + C73 * k3 + C74 * k4 + C75 * k5 + C76 * k6
                )
            ),
        )
        u = u + k7
        du = f(u, p, t + dt)

        # Step 8
        k8 = solve_factored(
            W_fact,
            -(
                du + inv_dt * _mul_mm(
                    mass_matrix,
                    C81 * k1 + C82 * k2 + C83 * k3 + C84 * k4 + C85 * k5 + C86 * k6 + C87 * k7,
                )
            ),
        )
        u = u + k8

        if use_fast_pi
            err2 = _gpu_stiff_err2(k8, uprev, u, abstol, reltol)
            accepted, dtnew, next_log2_qold2 = _gpu_stiff_pi_control(
                err2, dt, log2_qold2, beta1, beta2, qmax, qmin, gamma, qoldinit
            )
            if !accepted
                dt = dtnew
                continue
            end
            integ.qold = _gpu_exp2(T, 0.5f0 * next_log2_qold2)
        else
            tmp = k8 ./ (abstol .+ max.(abs.(uprev), abs.(u)) * reltol)
            EEst = DiffEqBase.ODE_DEFAULT_NORM(tmp, t)
            accepted, dtnew, next_qold = _stiff_pi_control_generic(
                EEst, dt, qold, beta1, beta2, qmax, qmin, gamma, qoldinit
            )
            if !accepted
                dt = dtnew
                continue
            end
            integ.qold = next_qold
        end

        @inbounds begin # Necessary for interpolation
            @unpack h21, h22, h23, h24, h25, h26, h27, h28, h31, h32, h33, h34,
                h35, h36, h37, h38, h41, h42, h43, h44, h45, h46, h47, h48 = integ.tab

            integ.k1 = h21 * k1 + h22 * k2 + h23 * k3 + h24 * k4 + h25 * k5 + h26 * k6 +
                h27 * k7 + h28 * k8
            integ.k2 = h31 * k1 + h32 * k2 + h33 * k3 + h34 * k4 + h35 * k5 + h36 * k6 +
                h37 * k7 + h38 * k8
            integ.k3 = h41 * k1 + h42 * k2 + h43 * k3 + h44 * k4 + h45 * k5 + h46 * k6 +
                h47 * k7 + h48 * k8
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
        integ.dtnew = min(abs(dtnew), abs(_next_stop(integ, tf) - integ.t))
        break
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return saved_in_cb
end
