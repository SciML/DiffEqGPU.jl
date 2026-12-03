module OrdinaryDiffEqCoreExt

import DiffEqGPU
import OrdinaryDiffEqCore

function DiffEqGPU.solve_vector_time_core(f, alg, u0, p, t0, tf; kwargs...)
    isdefined(OrdinaryDiffEqCore, :solve_batched) ||
        throw(ArgumentError("Independent adaptivity requires OrdinaryDiffEq with batched stepping support."))
    return OrdinaryDiffEqCore.solve_batched(f, alg, u0, p, t0, tf; kwargs...)
end

end
