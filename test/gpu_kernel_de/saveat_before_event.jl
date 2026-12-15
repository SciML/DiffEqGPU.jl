using DiffEqGPU, StaticArrays, SciMLBase, Test

include("../utils.jl")

# A ball dropped from 45 with g = 10 bounces elastically at t = 3. Every solver and its
# dense output integrate this quadratic motion exactly, up to rounding.
fall(u, p, t) = SVector{2}(u[2], -p[1])
fall_jac(u, p, t) = SMatrix{2, 2, eltype(u)}(0, 0, 1, 0)
fall_tgrad(u, p, t) = zero(u)
height(u, t, integrator) = u[1]
bounce!(integrator) = integrator.u = SVector(integrator.u[1], -integrator.u[2])

prob = ODEProblem{false}(
    ODEFunction{false}(fall, jac = fall_jac, tgrad = fall_tgrad),
    SVector(45.0f0, 0.0f0), (0.0f0, 7.0f0), SVector(10.0f0)
)
cb = ContinuousCallback(height, bounce!; save_positions = (false, false))

# The first step spans [0, 3.5], so it contains the saveat points 1 and 2 as well as the
# event that ends it early at t = 3.
saveat = [1.0f0, 2.0f0, 5.0f0]
exact = [SVector(40.0f0, -10.0f0), SVector(25.0f0, -20.0f0), SVector(40.0f0, 10.0f0)]

@testset "saveat before an event in the same step" begin
    # Dense output of the fixed-step Kvaerno solvers is inexact even without an event.
    algs = (
        GPUTsit5(), GPUVern7(), GPUVern9(), GPURosenbrock23(), GPURodas4(), GPURodas5P(),
    )
    adaptive_algs = (algs..., GPUKvaerno3(), GPUKvaerno5())
    cases = [
        ((alg, false) for alg in algs)...
        ((alg, true) for alg in adaptive_algs)...
    ]
    @testset "$(nameof(typeof(alg))), adaptive = $adaptive" for (alg, adaptive) in cases
        sol = solve(
            EnsembleProblem(prob, safetycopy = false), alg, EnsembleGPUKernel(backend);
            trajectories = 2, adaptive, dt = 3.5f0, saveat, callback = cb,
            merge_callbacks = true
        )
        for trajectory in sol.u
            @test trajectory.t == saveat
            @test all(isapprox.(trajectory.u, exact; atol = 5.0f-3))
        end
    end
end
