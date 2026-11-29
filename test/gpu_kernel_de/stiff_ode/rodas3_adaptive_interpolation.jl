using DiffEqGPU, KernelAbstractions, SciMLBase, StaticArrays, Test

@testset "GPURodas3 adaptive error estimate" begin
    f = ODEFunction{false}((u, p, t) -> SA[-u[1], -100 * u[2]])
    tf = 1.0
    u0 = SA[1.0, 1.0]
    integ = DiffEqGPU.init(
        GPURodas3(), f, false, u0, 0.0, tf, 0.5, nothing,
        1.0e-5, 1.0e-5, DiffEqGPU.DiffEqBase.ODE_DEFAULT_NORM,
        nothing, CallbackSet(nothing), nothing
    )
    ts, us = zeros(2), zeros(typeof(u0), 2)
    steps = 0
    while integ.t < tf && steps < 300_000
        DiffEqGPU.step!(integ, ts, us)
        steps += 1
    end
    @test integ.t == tf
    @test maximum(abs, integ.u - exp.(-tf .* SA[1.0, 100.0])) < 1.0e-5
    @test steps < 1_000
end

@testset "GPURodas3 mass matrix interpolation (adaptive = $adaptive)" for adaptive in (false, true)
    f = ODEFunction{false}((u, p, t) -> SA[2.0]; mass_matrix = SA[2.0;;])
    prob = ODEProblem(f, SA[0.0], (0.0, 0.5))
    save_time = 0.125
    sol = solve(
        EnsembleProblem(prob), GPURodas3(), EnsembleGPUKernel(CPU(), 0.0);
        trajectories = 2, adaptive, dt = 0.5, saveat = [save_time],
        abstol = 1.0e-5, reltol = 1.0e-5
    )
    @test length(sol.u) == 2
    for trajectory in sol.u
        @test only(trajectory.t) == save_time
        @test only(only(trajectory.u)) ≈ save_time atol = 1.0e-12
    end
end

@testset "GPURodas3 singular mass matrix interpolation (adaptive = $adaptive)" for adaptive in (false, true)
    f = ODEFunction{false}((u, p, t) -> SA[1.0, u[1] - u[2]]; mass_matrix = SA[1.0 0.0; 0.0 0.0])
    u0 = SA[0.0, 0.0]
    integ = if adaptive
        DiffEqGPU.init(
            GPURodas3(), f, false, u0, 0.0, 0.5, 0.5, nothing,
            1.0e-5, 1.0e-5, DiffEqGPU.DiffEqBase.ODE_DEFAULT_NORM,
            nothing, CallbackSet(nothing), nothing
        )
    else
        DiffEqGPU.init(
            GPURodas3(), f, false, u0, 0.0, 0.5, nothing,
            nothing, CallbackSet(nothing), false, nothing
        )
    end
    DiffEqGPU.step!(integ, zeros(2), zeros(typeof(u0), 2))
    endpoint = integ(integ.t)
    @test endpoint ≈ SA[integ.t, integ.t]
    @test endpoint[1] - endpoint[2] ≈ 0.0 atol = 1.0e-12
    @test_throws "GPURodas3 off-grid interpolation requires a nonsingular mass matrix" integ(integ.t / 2)
end
