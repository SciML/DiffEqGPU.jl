using DiffEqGPU, StaticArrays, SciMLBase, Test

include("../utils.jl")

# The first component equals t, so the event is at t = 1. The step that contains it ends at
# the first tstop. The second component counts the tstops at which the solver stops.
drift(u, p, t) = SVector{2}(one(t), zero(t))
drift_jac(u, p, t) = zero(SMatrix{2, 2, eltype(u)})
drift_tgrad(u, p, t) = zero(u)
jump!(integrator) = integrator.u = integrator.u + SVector(5.0, 0.0)
count_stop!(integrator) = integrator.u = integrator.u + SVector(0.0, 1.0)

prob = ODEProblem{false}(
    ODEFunction{false}(drift, jac = drift_jac, tgrad = drift_tgrad),
    SVector(0.0, 0.0), (0.0, 2.0)
)
event = ContinuousCallback(
    (u, t, integrator) -> u[1] - 1.0, jump!; save_positions = (false, false)
)
at_tstop = DiscreteCallback(
    (u, t, integrator) -> t == 1.05 || t == 1.6, count_stop!; save_positions = (false, false)
)
cb = CallbackSet(event, at_tstop)
tstops = [1.05, 1.6]

algs = (
    GPUTsit5(), GPUVern7(), GPUVern9(), GPURosenbrock23(), GPURodas3(), GPURodas4(), GPURodas42(), GPURodas5P(),
    GPUKvaerno3(), GPUKvaerno5(),
)

@testset "tstops after an event in the same step" begin
    @testset "$(nameof(typeof(alg))), adaptive = $adaptive" for alg in algs,
            adaptive in (false, true)

        sol = solve(
            EnsembleProblem(prob, safetycopy = false), alg, EnsembleGPUKernel(backend, 0.0);
            trajectories = 2, adaptive, dt = 0.3, tstops, saveat = [1.02, 1.5, 2.0],
            callback = cb, merge_callbacks = true
        )
        exact = [SVector(6.02, 0.0), SVector(6.5, 1.0), SVector(7.0, 2.0)]
        for trajectory in sol.u
            @test all(isapprox.(trajectory.u, exact; atol = 1.0e-8))
        end
    end
end

# Both solves take more steps than the output has rows.
@testset "Fixed-step output stays within its rows" begin
    for (dt, kwargs, rows) in (
            (0.3, (;), [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 2.0]),
            (
                0.4, (; tstops = [1.05], callback = event, merge_callbacks = true),
                [0.0, 0.4, 0.8, 1.0, 1.05, 1.45, 2.0],
            ),
        )
        sol = solve(
            EnsembleProblem(prob, safetycopy = false), GPUTsit5(),
            EnsembleGPUKernel(backend, 0.0);
            trajectories = 2, adaptive = false, dt, save_everystep = true, kwargs...
        )
        for trajectory in sol.u
            @test trajectory.t ≈ rows
        end
    end
end
