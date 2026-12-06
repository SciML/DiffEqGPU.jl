using DiffEqGPU, StaticArrays, Test
using SciMLBase: ODEProblem, ReturnCode, remake, solve

include("utils.jl")

function decay!(du, u, rate, t)
    for i in eachindex(du, u)
        du[i] = t - rate * u[i]
    end
    return nothing
end

function independent_solve(ensemble, trajectories; kwargs...)
    return solve(ensemble, GPUTsit5(), EnsembleGPUArray(backend); trajectories, kwargs...)
end

@testset "Each column controls its own adaptive steps" begin
    prob = ODEProblem(decay!, fill(1.0, 17), (0.0, 2.0), 1.0)
    rates = (1.0, 200.0, 1.0, 1.0)
    generated = Int[]
    completed = Int[]
    ensemble = EnsembleProblem(
        prob;
        prob_func = (p, ctx) -> begin
            push!(generated, ctx.sim_id)
            remake(p; p = rates[ctx.sim_id])
        end,
        output_func = (sol, ctx) -> begin
            push!(completed, ctx.sim_id)
            (sol, false)
        end
    )
    opts = (; dt = 0.125, abstol = 1.0e-8, reltol = 1.0e-6)
    mixed = independent_solve(ensemble, length(rates); batch_size = 3, opts...).u
    alone = only(independent_solve(EnsembleProblem(prob), 1; opts...).u)
    @test generated == collect(eachindex(rates))
    @test completed == collect(eachindex(rates))
    @test mixed[2].stats.naccept > 32
    @test mixed[2].stats.nreject > 0
    @test mixed[2].stats.naccept > alone.stats.naccept
    for i in eachindex(rates)
        sol = mixed[i]
        rate = rates[i]
        exact = exp(-2rate) + 2 / rate - (1 - exp(-2rate)) / rate^2
        @test sol.retcode == ReturnCode.Success
        @test first(sol.t) == 0.0
        @test last(sol.t) == 2.0
        @test issorted(sol.t)
        @test sol.stats.naccept == length(sol.t) - 1
        @test all(isapprox(v, exact; atol = 2.0e-8, rtol = 3.0e-5) for v in last(sol.u))
        if rate == 1.0
            @test sol.t == alone.t
            @test sol.u == alone.u
            @test sol.stats.nreject == alone.stats.nreject
        end
    end

    short = remake(prob; tspan = (0.0, 1.0), p = 0.0)
    limits = EnsembleProblem(short; prob_func = (p, ctx) -> remake(p; p = 200.0 * (ctx.sim_id - 1)))
    capped = independent_solve(limits, 2; dt = 1.0, maxiters = 2).u
    @test capped[1].retcode == ReturnCode.Success
    @test capped[1].t == [0.0, 1.0]
    @test capped[2].retcode == ReturnCode.MaxIters
    @test last(capped[2].t) < 1.0

    interrupted = only(
        independent_solve(
            EnsembleProblem(short), 1; dt = 0.1, dtmax = 0.1, maxiters = 2, save_everystep = false
        ).u
    )
    @test interrupted.retcode == ReturnCode.MaxIters
    @test interrupted.t ≈ [0.0, 0.2]
    @test last(interrupted.u) ≈ fill(1.02, 17)
end

@testset "Samples on forward, reverse and zero-length spans" begin
    rhs(u, p, t) = SVector(Float32(p * t))
    prob = ODEProblem(rhs, SVector(1.0f0), (0.0, 2.0), 2.0f0)
    spans = ((0.0, 2.0), (2.0, 0.0), (1.0, 1.0))
    ensemble = EnsembleProblem(
        prob; prob_func = (p, ctx) -> remake(p; tspan = spans[ctx.sim_id], dt = 0.7)
    )
    grid = [0.0, 0.15, 0.8, 1.0, 1.6, 2.0]
    sampled = independent_solve(ensemble, length(spans); saveat = grid).u
    steps = independent_solve(ensemble, length(spans)).u
    for (i, ts) in enumerate((grid, reverse(grid), [1.0]))
        sol = sampled[i]
        @test sol.retcode == ReturnCode.Success
        @test sol.t == ts
        @test only.(sol.u) ≈ 1 .+ (ts .^ 2 .- first(spans[i])^2)
        @test sol.stats.naccept == steps[i].stats.naccept
        @test sol.stats.nreject == steps[i].stats.nreject
    end

    bounded = EnsembleProblem(remake(prob; tspan = (0.0, 0.93)))
    opts = (; dt = 0.1, dtmin = 0.25, dtmax = 0.3)
    bounded_steps = only(independent_solve(bounded, 1; opts...).u)
    endpoints = only(independent_solve(bounded, 1; save_everystep = false, opts...).u)
    @test bounded_steps.t ≈ [0.0, 0.25, 0.55, 0.85, 0.93]
    @test endpoints.t == [0.0, 0.93]
    @test endpoints.u == bounded_steps.u[[1, end]]
end

@testset "Rejected steps shrink on the representable time grid" begin
    t0 = Float32(2^24)
    prob = ODEProblem((u, p, t) -> SVector(-0.2f0 * only(u)), SVector(1.0f0), (t0, t0 + 20.0f0))
    sol = only(
        independent_solve(
            EnsembleProblem(prob), 1; dt = 4.0f0, dtmax = 4.0f0,
            maxiters = 25, abstol = 1.0f-12, reltol = 5.298317f-5
        ).u
    )
    @test sol.retcode == ReturnCode.Success
    @test length(sol.t) > 1 && sol.t[2] == nextfloat(t0)
    @test last(sol.t) == t0 + 20.0f0
    @test sol.stats.nreject > 0
end

@testset "Step bounds on the representable time grid" begin
    pulse(u, start, t) = SVector(sinpi(8 * (t - start)))
    for T in (Float32, Float64)
        t0 = T(2^20)
        prob = ODEProblem(pulse, SVector(zero(T)), (t0, t0 + T(0.125)), t0)
        sol = only(
            independent_solve(
                EnsembleProblem(prob), 1; dt = T(0.07), dtmax = T(0.07),
                reltol = zero(T), abstol = T(1.0e-6)
            ).u
        )
        if T === Float32
            @test sol.retcode == ReturnCode.DtLessThanMin
            @test sol.t == [t0]
            @test sol.stats.naccept == sol.stats.nreject == sol.stats.nf == 0
        else
            @test sol.retcode == ReturnCode.Success
            @test all(dt -> 0 < dt <= 0.07, diff(sol.t))
            @test abs(only(last(sol.u)) - inv(4π)) < 1.0e-6
        end
    end

    t0 = Float32(2^20)
    for span in ((t0, t0 + 0.625f0), (t0 + 0.625f0, t0))
        prob = ODEProblem((u, p, t) -> SVector(1.0f0), SVector(0.0f0), span)
        ensemble = EnsembleProblem(prob)
        for (dt, dtmin, dtmax, expected) in (
                (0.15f0, 0.15f0, 0.27f0, [0.25f0, 0.25f0, 0.125f0]),
                (0.2f0, 0.0f0, 0.2f0, fill(0.125f0, 5)),
            )
            sol = only(independent_solve(ensemble, 1; dt, dtmin, dtmax).u)
            @test sol.retcode == ReturnCode.Success
            @test last(sol.t) == last(span)
            @test abs.(diff(sol.t)) == expected
        end
        blocked = only(independent_solve(ensemble, 1; dt = 0.15f0, dtmin = 0.15f0, dtmax = 0.2f0).u)
        @test blocked.retcode == ReturnCode.DtLessThanMin
        @test blocked.t == [first(span)]
    end
end
