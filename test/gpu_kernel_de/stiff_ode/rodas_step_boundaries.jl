using DiffEqGPU, ForwardDiff, KernelAbstractions, SciMLBase, StaticArrays, Test

const rodas_backend = EnsembleGPUKernel(CPU(), 0.0)
unit_rhs(u, p, t) = SA[1.0]

@testset "Fixed shortened step ($alg)" for alg in (GPURodas3(), GPURodas4(), GPURodas42())
    prob = ODEProblem(unit_rhs, SA[0.0], (0.0, 0.5))
    save_times = [0.125, 0.25]
    sol = solve(
        EnsembleProblem(prob), alg, rodas_backend;
        trajectories = 2, adaptive = false, dt = 0.5, tstops = [0.25], saveat = save_times
    ).u[1]
    @test sol.t == save_times
    @test only.(sol.u) ≈ save_times atol = 1.0e-12
end

@testset "Valid row counts for different callback histories ($alg)" for alg in (GPURodas3(), GPURodas4(), GPURodas42())
    prob = ODEProblem(unit_rhs, SA[0.0], (0.0, 0.5), 0.125)
    inputs = [DiffEqGPU.make_prob_compatible(remake(prob; p)) for p in (0.125, 0.75)]
    cb = CallbackSet(
        DiffEqGPU.GPUContinuousCallback((u, t, integ) -> t - integ.p, integ -> (integ.u += SA[10.0]))
    )
    ts, us, counts = DiffEqGPU.vectorized_solve(inputs, prob, alg; dt = 0.25, callback = cb, return_counts = true)
    @test counts == [4, 3]
    @test size(ts) == size(us) == (4, 2)
    @test ts[1:counts[1], 1] == [0.0, 0.125, 0.375, 0.5]
    @test ts[1:counts[2], 2] == [0.0, 0.25, 0.5]
    @test only.(us[1:counts[1], 1]) ≈ [0.0, 0.125, 10.375, 10.5] atol = 1.0e-12
    @test only.(us[1:counts[2], 2]) ≈ [0.0, 0.25, 0.5] atol = 1.0e-12
end

@testset "Fixed shortened step with a singular mass matrix ($alg)" for alg in (GPURodas3(), GPURodas42())
    f = ODEFunction((u, p, t) -> SA[1.0, u[1] - u[2]]; mass_matrix = SA[1.0 0.0; 0.0 0.0])
    prob = ODEProblem(f, SA[0.0, 0.0], (0.0, 0.25))
    sol = solve(
        EnsembleProblem(prob), alg, rodas_backend;
        trajectories = 2, adaptive = false, dt = 0.5, tstops = [0.25], saveat = [0.25]
    ).u[1]
    @test only(sol.t) == 0.25
    @test only(sol.u) ≈ SA[0.25, 0.25] atol = 1.0e-12
end

@testset "Adaptive callback at a stop ($alg)" for alg in (GPURodas3(), GPURodas42())
    prob = ODEProblem(unit_rhs, SA[0.0], (0.0, 0.5))
    condition(u, t, integ) = t == 0.25
    affect!(integ) = (integ.u += SA[10.0])
    cb = DiscreteCallback(condition, affect!; save_positions = (false, false))
    sol = solve(
        EnsembleProblem(prob), alg, rodas_backend;
        trajectories = 2, adaptive = true, dt = 0.5, tstops = [0.25], callback = cb,
        merge_callbacks = true, save_everystep = false
    ).u[1]
    @test sol.t[end] == 0.5
    @test only(sol.u[end]) ≈ 10.5 atol = 1.0e-12
end

@testset "Adaptive first step past the final time ($alg)" for alg in (GPURodas3(), GPURodas42())
    prob = ODEProblem(unit_rhs, SA[0.0], (0.0, 0.0625))
    sol = solve(
        EnsembleProblem(prob), alg, rodas_backend;
        trajectories = 2, adaptive = true, dt = 0.125, save_everystep = false
    ).u[1]
    @test sol.t[end] == 0.0625
    @test only(sol.u[end]) ≈ 0.0625 atol = 1.0e-12
end

@testset "Rodas ForwardDiff sensitivities ($alg, adaptive = $adaptive)" for
    alg in (GPURodas3(autodiff = false), GPURodas42(autodiff = false)), adaptive in (false, true)
    u0 = ForwardDiff.Dual(1.25f0, (1.0f0, 0.0f0))
    p = ForwardDiff.Dual(-1.0f0, (0.0f0, 1.0f0))
    prob = ODEProblem((u, p, t) -> p[1] * u, SA[u0], (0.0f0, 0.5f0), SA[p])
    save_times = [0.15625f0, 0.5f0]
    sol = solve(
        EnsembleProblem(prob), alg, rodas_backend;
        trajectories = 2, adaptive, dt = 0.0625f0, saveat = save_times,
        abstol = 1.0f-6, reltol = 1.0f-6
    ).u[1]
    @test sol.t == save_times
    for (t, u) in zip(sol.t, sol.u)
        decay = exp(-t)
        partials = ForwardDiff.partials(only(u))
        @test partials[1] ≈ decay atol = 1.0f-4
        @test partials[2] ≈ t * 1.25f0 * decay atol = 1.0f-4
    end
end
