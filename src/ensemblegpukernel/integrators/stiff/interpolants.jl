@inline function _rodas_step_endpoint(Θ, dt, tprev)
    # Reconstruct the normalized endpoint in case time addition rounded.
    return isone(Θ) || Θ == ((tprev + dt) - tprev) / dt
end

@inline function _ode_interpolant(Θ, dt, y₀, integ::Union{GPURodas3I, GPUARodas3I})
    iszero(Θ) && return y₀
    _rodas_step_endpoint(Θ, dt, integ.tprev) && return integ.u

    # The stage cache holds f at the endpoints. Hermite needs u′, where M * u′ = f.
    k1, k2 = _rodas3_endpoint_slopes(integ.f.mass_matrix, integ.k1, integ.k2)
    return _hermite_interpolant(Θ, dt, y₀, integ.u, k1, k2)
end

@inline function _rodas3_endpoint_slopes(M::LinearAlgebra.UniformScaling, f₀, f₁)
    M === I && return f₀, f₁
    iszero(M.λ) && error("GPURodas3 off-grid interpolation requires a nonsingular mass matrix")
    return f₀ / M.λ, f₁ / M.λ
end

@inline function _rodas3_endpoint_slopes(M, f₀, f₁)
    factor = static_lu(M; check = false)
    _first_zero_on_diagonal(parent(factor.U)) == 0 ||
        error("GPURodas3 off-grid interpolation requires a nonsingular mass matrix")
    return @inbounds (
        factor.U \ (factor.L \ f₀[factor.p]),
        factor.U \ (factor.L \ f₁[factor.p]),
    )
end

@inline @muladd function _ode_interpolant(
        Θ, dt, y₀,
        integ::T
    ) where {
        T <:
        Union{GPURodas4I, GPUARodas4I},
    }
    _rodas_step_endpoint(Θ, dt, integ.tprev) && return integ.u
    Θ1 = 1 - Θ
    y₁ = integ.u
    return Θ1 * y₀ + Θ * (y₁ + Θ1 * (integ.k1 + Θ * integ.k2))
end

@inline @muladd function _ode_interpolant(
        Θ, dt, y₀,
        integ::T
    ) where {
        T <:
        Union{GPURodas5PI, GPUARodas5PI},
    }
    Θ1 = 1 - Θ
    y₁ = integ.u
    return Θ1 * y₀ + Θ * (y₁ + Θ1 * (integ.k1 + Θ * (integ.k2 + Θ * integ.k3)))
end
