using DiffEqGPU, StaticArrays, Test
using OrdinaryDiffEq: Tsit5
using SciMLBase: EnsembleProblem, ODEProblem, remake, solve, successful_retcode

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
    unhinted = EnsembleProblem(
        prob; safetycopy = false,
        prob_func = (p, ctx) -> remake(p; tspan = tspans[ctx.sim_id])
    )
    ensemblealg = EnsembleGPUArray(backend, 0.0)
    override = (; dt = 1 / 4)
    for (batch_size, solve_kwargs) in ((trajectories, (;)), (trajectories, override), (1, override))
        @testset "batch_size=$batch_size, solve_kwargs=$solve_kwargs" begin
            kwargs = (; trajectories, batch_size, adaptive = false, solve_kwargs...)
            sol = solve(ensemble, Tsit5(), ensemblealg; kwargs...)
            references = if batch_size == trajectories && haskey(solve_kwargs, :dt)
                solve(unhinted, Tsit5(), ensemblealg; kwargs...).u
            else
                map(eachindex(tspans)) do i
                    dt = get(solve_kwargs, :dt, steps[i])
                    solve(remake(prob; tspan = tspans[i]), Tsit5(); dt, adaptive = false)
                end
            end
            for (trajectory, expected) in zip(sol.u, references)
                @test trajectory.t == expected.t
                @test length(trajectory.u) == length(expected.u) && trajectory.u ≈ expected.u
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

@testset "Unhinted shifted time spans share one solve" begin
    unit_rate(u, p, t) = SVector(1.0)
    tspans = [(t0, t0 + 1) for t0 in (0.0, 0.25, 0.5, 0.75)]
    base = ODEProblem(unit_rate, SVector(0.0), first(tspans))
    ensemble = EnsembleProblem(
        base; safetycopy = false,
        prob_func = (p, ctx) -> remake(p; tspan = tspans[ctx.sim_id])
    )
    trajectories = length(tspans)
    for dt in (nothing, 1 / 8)
        @testset "dt=$dt" begin
            sol = solve(
                ensemble, Tsit5(), EnsembleGPUArray(backend, 0.0);
                trajectories, batch_size = trajectories, dt, adaptive = isnothing(dt)
            )
            @test length(IdDict(trajectory.stats => nothing for trajectory in sol.u)) == 1
            for (trajectory, (t0, tf)) in zip(sol.u, tspans)
                @test successful_retcode(trajectory)
                @test (first(trajectory.t), last(trajectory.t)) == (t0, tf)
                @test getindex.(trajectory.u, 1) ≈ trajectory.t .- t0
                if !isnothing(dt)
                    @test trajectory.t == t0:dt:tf
                end
            end
        end
    end
end

@testset "Solve-level dt overrides problem-level timesteps" begin
    decay(u, p, t) = SVector(-8 * u[1])
    base = ODEProblem(decay, SVector(1.0), (0.0, 8.0))
    tspans = [(0.0, 8.0), (0.0, 8.0), (0.0, 8.0), (0.0, 2.0)]
    unhinted = EnsembleProblem(
        base; safetycopy = false,
        prob_func = (p, ctx) -> remake(p; tspan = tspans[ctx.sim_id])
    )
    ensemblealg = EnsembleGPUArray(backend, 0.0)
    for batch_size in (1, 2, 4)
        solve_kwargs = (; trajectories = length(tspans), batch_size, adaptive = false, dt = 1 / 8)
        reference = solve(unhinted, Tsit5(), ensemblealg; solve_kwargs...)
        @testset "batch_size=$batch_size, hinted trajectory=$hinted_index" for hinted_index in (1, 4)
            hinted = EnsembleProblem(
                base; safetycopy = false,
                prob_func = (p, ctx) -> ctx.sim_id == hinted_index ?
                    remake(p; tspan = tspans[ctx.sim_id], dt = 1 / 2) :
                    remake(p; tspan = tspans[ctx.sim_id])
            )
            sol = solve(hinted, Tsit5(), ensemblealg; solve_kwargs...)
            for (trajectory, expected) in zip(sol.u, reference.u)
                @test trajectory.t == expected.t
                @test length(trajectory.u) == length(expected.u) && trajectory.u ≈ expected.u
            end
        end
    end
end
