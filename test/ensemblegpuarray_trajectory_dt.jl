using DiffEqGPU, StaticArrays, Test
using OrdinaryDiffEq: Tsit5
using SciMLBase: EnsembleProblem, ODEProblem, remake, solve

include("utils.jl")

rhs(u, p, t) = SVector(p * u[1] + t)
const steps = [1 / 8, 1 / 16, 1 / 8, 1 / 16, 1 / 8]
const prob = ODEProblem(rhs, SVector(1.0), (0.0, 0.5), 1.0)
const ens = EnsembleProblem(
    prob; safetycopy = false,
    prob_func = (prob, ctx) -> remake(prob; dt = steps[ctx.sim_id], p = Float64(ctx.sim_id)),
    output_func = (sol, ctx) -> ((ctx.sim_id, sol), false)
)

@testset "Array ensemble physical timesteps" begin
    for (ensemblealg, batch_size, trajectories) in (
            (EnsembleGPUArray(backend, 0.0), 5, 5),
            (EnsembleGPUArray(backend, 0.0), 3, 5),
            (EnsembleGPUArray(backend, 0.4), 5, 5),
            (EnsembleGPUArray(backend, 0.0), 1, 1),
        )
        sol = solve(ens, Tsit5(), ensemblealg; trajectories, batch_size, adaptive = false)
        @test first.(sol.u) == 1:trajectories
        for (i, trajectory) in sol.u
            reference = solve(remake(prob; p = Float64(i)), Tsit5(); dt = steps[i], adaptive = false)
            @test trajectory.t == reference.t
            @test length(trajectory.u) == length(reference.u) && trajectory.u ≈ reference.u
        end
    end

    sol = solve(
        ens, Tsit5(), EnsembleGPUArray(backend, 0.0);
        trajectories = 5, adaptive = false, dt = 1 / 4
    )
    @test all(trajectory.t == 0:(1 / 4):0.5 for (_, trajectory) in sol.u)

    adaptive_sol = solve(
        ens, Tsit5(), EnsembleGPUArray(backend, 0.0);
        trajectories = 5, abstol = 1.0, reltol = 1.0
    )
    @test all(trajectory.t[2] == steps[i] for (i, trajectory) in adaptive_sol.u)

    serial = solve(
        EnsembleProblem(remake(prob; dt = 1 / 8, adaptive = false)),
        Tsit5(), EnsembleGPUArray(backend, 0.0); trajectories = 1
    )
    @test only(serial.u).t == 0:(1 / 8):0.5
end

@testset "Physical timesteps with different time spans" begin
    tspans = [(0.0, 0.5), (1.0, 1.75), (0.0, 0.5), (0.5, 0.0)]
    ensemble = EnsembleProblem(
        prob; safetycopy = false,
        prob_func = (p, ctx) -> remake(
            p; tspan = tspans[ctx.sim_id], dt = steps[ctx.sim_id]
        )
    )
    trajectories = length(tspans)
    override = (; dt = 1 / 4)
    for (batch_size, solve_kwargs) in ((trajectories, (;)), (trajectories, override), (1, override))
        @testset "batch_size=$batch_size, solve_kwargs=$solve_kwargs" begin
            sol = solve(
                ensemble, Tsit5(), EnsembleGPUArray(backend, 0.0);
                trajectories, batch_size, adaptive = false, solve_kwargs...
            )
            for (i, trajectory) in enumerate(sol.u)
                dt = get(solve_kwargs, :dt, steps[i])
                reference = solve(remake(prob; tspan = tspans[i]), Tsit5(); dt, adaptive = false)
                @test trajectory.t == reference.t
                @test length(trajectory.u) == length(reference.u) && trajectory.u ≈ reference.u
            end
        end
    end
end
