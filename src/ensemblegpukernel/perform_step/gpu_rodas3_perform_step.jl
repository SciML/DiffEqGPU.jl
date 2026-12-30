# A singular mass matrix has algebraic equations, whose endpoint derivatives `M⁻¹ f` do
# not exist.
_singular_mass_matrix(mm::LinearAlgebra.UniformScaling) = iszero(mm.λ)
_singular_mass_matrix(mm::LinearAlgebra.Diagonal) = any(iszero, mm.diag)
_singular_mass_matrix(mm::AbstractMatrix) = !LinearAlgebra.issuccess(LinearAlgebra.lu(mm; check = false))

_requests_saveat(::Nothing) = false
_requests_saveat(::Number) = true
_requests_saveat(saveat) = !isempty(saveat)

function _requests_dense_output(saveat, tstops, callback)
    _requests_saveat(saveat) && return true
    tstops !== nothing && !isempty(tstops) && return true
    return callback !== nothing && hasproperty(callback, :continuous_callbacks) &&
        !isempty(callback.continuous_callbacks)
end

_check_dense_output_support(alg, probs, prob, saveat, tstops, callback) = nothing

# `GPURodas3` has no dense output that is consistent with algebraic equations. `probs`
# holds the prepared trajectories when they are on the host, as `prob_func` can change a
# trajectory's mass matrix.
function _check_dense_output_support(::GPURodas3, probs, prob, saveat, tstops, callback)
    saveat = something(saveat, get(prob.kwargs, :saveat, nothing), Some(nothing))
    _requests_dense_output(saveat, tstops, callback) || return nothing
    singular = _singular_mass_matrix(prob.f.mass_matrix)
    if !singular && probs isa Array
        last_mm = prob.f.mass_matrix
        for p in probs
            mm = p.f.mass_matrix
            mm === last_mm && continue
            last_mm = mm
            if _singular_mass_matrix(mm)
                singular = true
                break
            end
        end
    end
    singular && throw(
        ArgumentError(
            "GPURodas3 has no dense output for problems with a singular mass matrix " *
                "(algebraic equations). Use GPURodas4, GPURodas42 or GPURodas5P with " *
                "saveat, tstops or continuous callbacks."
        )
    )
    return nothing
end

@inline _mass_matrix_slope(mm::LinearAlgebra.UniformScaling, F) = mm.λ == true ? F : F / mm.λ
@inline _mass_matrix_slope(mm::StaticMatrix, F) = solve_factored(factorize_W(mm), F)

# The Hermite dense output takes the endpoint derivatives `M⁻¹ f`, which are formed here
# rather than in every step.
@inline @muladd function _ode_interpolant(
        Θ, dt, y₀, integ::Union{GPURodas3I, GPUARodas3I}
    )
    mm = integ.f.mass_matrix
    k1 = _mass_matrix_slope(mm, integ.k1)
    k2 = _mass_matrix_slope(mm, integ.k2)
    y₁ = integ.u
    return (1 - Θ) * y₀ + Θ * y₁ +
        Θ * (Θ - 1) * ((1 - 2Θ) * (y₁ - y₀) + (Θ - 1) * dt * k1 + Θ * dt * k2)
end

@muladd @inline function step!(integ::GPURodas3I{false, S, T}, ts, us) where {T, S}
    dt = integ.dt
    t = integ.t
    p = integ.p
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    @unpack a21, a31, a32, a41, a42, a43, C21, C31, C32, C41, C42, C43,
        γ, c2, c3, d1, d2, d3, d4 = integ.tab

    integ.tprev = t
    if integ.tstops !== nothing && integ.tstops_idx <= length(integ.tstops) &&
            (integ.tstops[integ.tstops_idx] - integ.t - integ.dt - 100 * eps(T) < 0)
        integ.t = integ.tstops[integ.tstops_idx]
        dt = integ.t - integ.tprev
        integ.tstops_idx += 1
    elseif integ.t + dt >= integ.tf - 100 * eps(T)
        integ.t = integ.tf
        dt = integ.t - integ.tprev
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
    du = f(u, p, t + dt)

    # Step 4
    k4 = solve_factored(
        W_fact,
        -(du + (dt * d4) * dT + inv_dt * _mul_mm(mass_matrix, C41 * k1 + C42 * k2 + C43 * k3)),
    )
    integ.u = u + k4

    @inbounds begin # Necessary for interpolation
        integ.k1 = du0
        integ.k2 = f(integ.u, p, t + dt)
    end

    _, saved_in_cb = handle_callbacks!(integ, ts, us)
    return saved_in_cb
end

#############################Adaptive Version#####################################

@muladd @inline function step!(integ::GPUARodas3I{false, S, T}, ts, us) where {T, S}
    beta1, beta2, qmax, qmin, gamma, qoldinit,
        _ = build_adaptive_controller_cache(integ.alg, T)

    dt = integ.dtnew
    t = integ.t
    p = integ.p
    tf = integ.tf
    f = integ.f
    integ.uprev = integ.u
    uprev = integ.u
    abstol = integ.abstol
    reltol = integ.reltol
    mass_matrix = f.mass_matrix
    integ.u_modified = false

    @unpack a21, a31, a32, a41, a42, a43, C21, C31, C32, C41, C42, C43,
        γ, c2, c3, d1, d2, d3, d4 = integ.tab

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
        du = f(u, p, t + dt)

        # Step 4
        k4 = solve_factored(
            W_fact,
            -(
                du + (dt * d4) * dT +
                    inv_dt * _mul_mm(mass_matrix, C41 * k1 + C42 * k2 + C43 * k3)
            ),
        )
        u = u + k4

        if use_fast_pi
            err2 = _gpu_stiff_err2(k4, uprev, u, abstol, reltol)
            accepted, dtnew, next_log2_qold2 = _gpu_stiff_pi_control(
                err2, dt, log2_qold2, beta1, beta2, qmax, qmin, gamma, qoldinit
            )
            if !accepted
                dt = dtnew
                continue
            end
            integ.qold = _gpu_exp2(T, 0.5f0 * next_log2_qold2)
        else
            tmp = k4 ./ (abstol .+ max.(abs.(uprev), abs.(u)) * reltol)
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
            integ.k1 = du0
            integ.k2 = f(u, p, t + dt)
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
        elseif (tf - t - dt) < dtmin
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
