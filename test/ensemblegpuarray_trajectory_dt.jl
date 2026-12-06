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

@testset "Callable time span shared by all trajectories" begin
    interval(p) = (0.0, 1.0)
    decay(u, p, t) = SVector(p * u[1])
    callable = ODEProblem(decay, SVector(1.0), interval, -1.0)
    tuple_span = remake(callable; tspan = (0.0, 1.0))
    hinted = EnsembleProblem(ODEProblem(decay, SVector(1.0), interval, -1.0; dt = 1 / 4))
    fixed = (; dt = 1 / 4, adaptive = false)
    for (ensemble, solve_kwargs, reference_kwargs) in (
            (EnsembleProblem(callable), (;), (;)),
            (EnsembleProblem(callable), fixed, fixed),
            (hinted, (; adaptive = false), fixed),
        )
        sol = solve(
            ensemble, Tsit5(), EnsembleGPUArray(backend, 0.0);
            trajectories = 2, solve_kwargs...
        )
        reference = solve(tuple_span, Tsit5(); reference_kwargs...)
        for trajectory in sol.u
            @test trajectory.t == reference.t
            @test length(trajectory.u) == length(reference.u) && trajectory.u ≈ reference.u
        end
    end
end

@testset "Solve-level dt is physical regardless of batch size" begin
    decay(u, p, t) = SVector(-8 * u[1])
    base = ODEProblem(decay, SVector(1.0), (0.0, 8.0))
    tspans = [(0.0, 8.0), (0.0, 8.0), (0.0, 8.0), (0.0, 2.0)]
    for hinted in ((1,), ())
        ensemble = EnsembleProblem(
            base; safetycopy = false,
            prob_func = (p, ctx) -> ctx.sim_id in hinted ?
                remake(p; tspan = tspans[ctx.sim_id], dt = 1 / 2) :
                remake(p; tspan = tspans[ctx.sim_id])
        )
        for batch_size in (4, 2, 1)
            @testset "hinted=$hinted, batch_size=$batch_size" begin
                sol = solve(
                    ensemble, Tsit5(), EnsembleGPUArray(backend, 0.0);
                    trajectories = 4, batch_size, adaptive = false, dt = 1 / 8
                )
                for (i, trajectory) in enumerate(sol.u)
                    reference = solve(
                        remake(base; tspan = tspans[i]), Tsit5(); dt = 1 / 8, adaptive = false
                    )
                    @test trajectory.t == reference.t
                    @test length(trajectory.u) == length(reference.u) &&
                        trajectory.u ≈ reference.u
                end
            end
        end
    end
end
