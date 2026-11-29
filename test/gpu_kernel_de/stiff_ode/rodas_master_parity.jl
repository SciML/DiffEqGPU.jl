using DiffEqGPU, KernelAbstractions, SciMLBase, StaticArrays, Test

const parity_selectors = (
    GPURodas4(), GPURodas5P(),
    (isdefined(DiffEqGPU, :GPURodas3) ? (GPURodas3(), GPURodas42()) : ())...,
)
const parity_backend = EnsembleGPUKernel(CPU(), 0.0)
parity_rhs(u, p, t) = SA[one(t)]

function parity_problem(tf)
    prob = ODEProblem(parity_rhs, SA[zero(tf)], (zero(tf), tf))
    compatible = DiffEqGPU.make_prob_compatible(prob)
    return prob, [compatible, compatible]
end

@testset "Adaptive launcher reports minimum step ($alg)" for alg in parity_selectors
    prob, inputs = parity_problem(0.5)
    @test_throws "dt<dtmin" DiffEqGPU.vectorized_asolve(inputs, prob, alg; dt = 1.0e-16)
end

@testset "Fixed decimal step reaches the endpoint ($alg)" for alg in parity_selectors
    prob, inputs = parity_problem(1.0)
    ts, us = DiffEqGPU.vectorized_solve(inputs, prob, alg; dt = 0.1)
    @test size(ts) == size(us) == (11, 2)
    @test all(==(1.0), ts[end, :])
    @test all(u -> only(u) ≈ 1.0, us[end, :])

    sol = solve(EnsembleProblem(prob), alg, parity_backend; trajectories = 2, adaptive = false, dt = 0.1)
    for trajectory in sol.u
        @test trajectory.retcode == ReturnCode.Success
        @test length(trajectory.t) == 11
        @test trajectory.t[end] == 1.0
        @test only(trajectory.u[end]) ≈ 1.0
    end
end

@testset "A stop on the fixed grid adds no output row ($alg)" for alg in parity_selectors
    prob, inputs = parity_problem(0.5)
    ts, us = DiffEqGPU.vectorized_solve(inputs, prob, alg; dt = 0.25, tstops = [0.25])
    times = [0.0, 0.25, 0.5]
    @test ts == hcat(times, times)
    @test only.(us) ≈ ts atol = 1.0e-12

    inactive = CallbackSet(DiffEqGPU.GPUContinuousCallback((u, t, integ) -> t - 1.0, integ -> nothing))
    ts, us = DiffEqGPU.vectorized_solve(inputs, prob, alg; dt = 0.25, tstops = [0.25], callback = inactive)
    @test ts == hcat(times, times)
    @test only.(us) ≈ ts atol = 1.0e-12
end
