@muladd @inline function nlsolve(nlsolver::NLType, integrator::IntegType) where {NLType, IntegType}
    maxiters = nlsolver.maxiters
    dt = nlsolver.dt
    p = integrator.p
    t = nlsolver.t
    γ = nlsolver.γ
    tmp = nlsolver.tmp
    z_i = nlsolver.z
    c = nlsolver.c
    mass_matrix = integrator.f.mass_matrix
    t_stage = t + c * dt

    abstol = 100 * eps(eltype(z_i))
    f_eval = integrator.f(tmp + γ * z_i, p, t_stage)
    for _ in 1:maxiters
        u_stage = tmp + γ * z_i
        W_eval = nlsolver.W(u_stage, p, t_stage)
        f_rhs = dt * f_eval - _mul_mm(mass_matrix, z_i)
        Δz = linear_solve(W_eval, f_rhs)
        z_i = z_i - Δz
        f_eval = integrator.f(tmp + γ * z_i, p, t_stage)
        if diffeqgpunorm(dt * f_eval - _mul_mm(mass_matrix, z_i), t) < abstol
            break
        end
    end
    return @set! nlsolver.z = z_i
end

@muladd @noinline function _nlsolve_hybrid(
        alg, W_fact, f, mass_matrix, z_init::S, tmp::S, γ, c, t, dt, p,
        abstol, reltol, uprev::S; maxiters = 12
    ) where {T <: Union{Float32, Float64}, S <: StaticArrays.SArray{<:Any, T}}
    z_i = z_init
    t_stage = t + c * dt
    tol1_2 = T(1.0e-6)
    tol_2 = T(1.0e-4)
    ndz2_prev = T(Inf)
    refreshed = false

    for iter in 1:maxiters
        u_stage = tmp + γ * z_i
        f_eval = @inline f(u_stage, p, t_stage)
        f_rhs = dt * f_eval - _mul_mm(mass_matrix, z_i)
        Δz = solve_factored(W_fact, f_rhs)
        z_next = z_i - Δz

        ndz2 = _gpu_stiff_err2(γ * Δz, uprev, u_stage, abstol, reltol)
        if !isfinite(ndz2)
            return z_i, W_fact, false
        end
        if iszero(ndz2) || (iter == 1 && ndz2 <= tol1_2)
            return z_next, W_fact, true
        end
        if iter >= 2 && ndz2 <= tol_2 && ndz2 < ndz2_prev
            return z_next, W_fact, true
        end
        if iter >= 2 && ndz2 >= T(0.25) * ndz2_prev
            if !refreshed
                if ndz2 < ndz2_prev
                    z_i = z_next
                end
                u_cur = tmp + γ * z_i
                _, J_new = _value_and_jacobian(alg, f, u_cur, p, t_stage)
                W_fact = factorize_W(-mass_matrix + (γ * dt) * J_new)
                refreshed = true
                ndz2_prev = T(Inf)
                continue
            elseif ndz2 >= ndz2_prev
                return z_i, W_fact, false
            end
        end
        z_i = z_next
        ndz2_prev = ndz2
    end
    return z_i, W_fact, false
end

@muladd @inline function _nlsolve_hybrid(
        alg, W_fact, f, mass_matrix, z_init, tmp, γ, c, t, dt, p,
        abstol, reltol, uprev; maxiters = 12
    )
    z_i = z_init
    t_stage = t + c * dt
    tol = 100 * eps(RecursiveArrayTools.recursive_bottom_eltype(z_i))
    for _ in 1:maxiters
        u_stage = tmp + γ * z_i
        f_eval = @inline f(u_stage, p, t_stage)
        f_rhs = dt * f_eval - _mul_mm(mass_matrix, z_i)
        Δz = solve_factored(W_fact, f_rhs)
        z_i = z_i - Δz
        if diffeqgpunorm(Δz, t) < tol
            return z_i, W_fact, true
        end
    end
    return z_i, W_fact, true
end

@muladd @inline function _nlsolve_simplified_fixed(
        alg, W_fact, f, mass_matrix, z_init, tmp, γ, c, t, dt, p; maxiters = 15
    )
    z_i = z_init
    t_stage = t + c * dt
    abstol = 100 * eps(RecursiveArrayTools.recursive_bottom_eltype(z_i))
    ndz_prev = typemax(typeof(abstol))
    refreshed = false
    for iter in 1:maxiters
        u_stage = tmp + γ * z_i
        f_eval = @inline f(u_stage, p, t_stage)
        f_rhs = dt * f_eval - _mul_mm(mass_matrix, z_i)
        Δz = solve_factored(W_fact, f_rhs)
        z_next = z_i - Δz
        ndz = diffeqgpunorm(Δz, t)
        if ndz < abstol || diffeqgpunorm(f_rhs, t) < abstol
            return z_next, W_fact
        end
        if iter >= 2 && !refreshed && ndz >= ndz_prev * typeof(abstol)(0.5)
            if ndz < ndz_prev
                z_i = z_next
            end
            u_cur = tmp + γ * z_i
            _, J_new = _value_and_jacobian(alg, f, u_cur, p, t_stage)
            W_fact = factorize_W(-mass_matrix + (γ * dt) * J_new)
            refreshed = true
            ndz_prev = typemax(typeof(abstol))
            continue
        end
        z_i = z_next
        ndz_prev = ndz
    end
    return z_i, W_fact
end
