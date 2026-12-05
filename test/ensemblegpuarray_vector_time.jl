using DiffEqGPU, Test
using OrdinaryDiffEqRosenbrock: Rodas5P
using OrdinaryDiffEqTsit5: Tsit5
using SciMLBase: ODEFunction, ODEProblem, ReturnCode, remake, solve
using StaticArrays: SVector

include("utils.jl")

function rhs_values(u, rate, t)
    return (rate * (-u[1] + u[2] / 4) + sin(t), rate * (u[1] / 2 - 2 * u[2]) + t^2)
end

rhs(u, rate, t) = SVector(rhs_values(u, rate, t))

function rhs!(du, u, rate, t)
    du[1], du[2] = rhs_values(u, rate, t)
    return nothing
end

function jac!(J, u, rate, t)
    J[1, 1] = -rate
    J[2, 1] = rate / 2
    J[1, 2] = rate / 4
    J[2, 2] = -2 * rate
    return nothing
end

function tgrad!(dT, u, rate, t)
    dT[1] = cos(t)
    dT[2] = 2 * t
    return nothing
end

const ode_f = ODEFunction(rhs!; jac = jac!, tgrad = tgrad!, jac_prototype = zeros(2, 2))
const prob = ODEProblem(ode_f, [1.0, 2.0], (0.0, 1.5), 1.0)
const array_alg = EnsembleGPUArray(backend, 0.0)
const rates = (1.0, 200.0, 1.0)
const opts = (; dt = 0.125, abstol = 1.0e-8, reltol = 1.0e-6)

@testset "Vector time with $name" for (name, alg, problem) in (
        ("Tsit5", Tsit5(), prob),
        ("Rodas5P with analytic derivatives", Rodas5P(), prob),
        ("Rodas5P with in-place RHS", Rodas5P(), ODEProblem(rhs!, prob.u0, prob.tspan, prob.p)),
        ("Rodas5P with out-of-place RHS", Rodas5P(), ODEProblem(rhs, SVector{2}(prob.u0), prob.tspan, prob.p)),
    )
    ensemble = EnsembleProblem(problem; prob_func = (p, ctx) -> remake(p; p = rates[ctx.sim_id]))
    mixed = solve(
        ensemble, alg, array_alg;
        trajectories = length(rates), independent_adaptivity = true, opts...
    ).u
    singleton = only(
        solve(
            EnsembleProblem(problem), alg, array_alg;
            trajectories = 1, independent_adaptivity = true, opts...
        ).u
    )
    @test mixed[2].stats.nreject > mixed[1].stats.nreject
    @test mixed[2].stats.naccept > mixed[1].stats.naccept
    for (i, trajectory) in enumerate(mixed)
        reference = solve(remake(problem; p = rates[i]), alg; opts...)
        @test trajectory.retcode == ReturnCode.Success
        @test first(trajectory.t) == first(problem.tspan)
        @test last(trajectory.t) == last(problem.tspan)
        @test trajectory.stats.naccept == length(trajectory.t) - 1
        @test last(trajectory.u) ≈ last(reference.u) atol = 5.0e-8 rtol = 2.0e-6
        if rates[i] == 1.0
            @test trajectory.t == singleton.t
            @test trajectory.stats.nreject == singleton.stats.nreject
        end
    end
end

@testset "Vector-time samples on different physical spans" begin
    spans = ((0.0, 1.0), (0.25, 1.5), (1.0, 2.0))
    problem = ODEProblem(rhs!, prob.u0, prob.tspan, prob.p)
    ensemble = EnsembleProblem(
        problem; prob_func = (p, ctx) -> remake(p; p = rates[ctx.sim_id], tspan = spans[ctx.sim_id])
    )
    alg = Rodas5P()
    steps = [1 / 32, 1 / 8, 1 / 64]
    tolerances = (; opts.abstol, opts.reltol)
    accepted_steps = solve(
        ensemble, alg, array_alg;
        trajectories = length(spans), independent_adaptivity = true, dt = steps, tolerances...
    ).u
    for i in (1, 3)
        @test accepted_steps[i].t[2] == first(spans[i]) + steps[i]
    end

    saveat = 0.25
    sampled = solve(
        ensemble, alg, array_alg;
        trajectories = length(spans), independent_adaptivity = true, dt = steps, saveat, tolerances...
    ).u
    for (i, trajectory) in enumerate(sampled)
        span = spans[i]
        reference = solve(remake(problem; p = rates[i], tspan = span), alg; dt = steps[i], saveat, tolerances...)
        @test trajectory.retcode == ReturnCode.Success
        @test trajectory.t == collect(first(span):saveat:last(span))
        @test trajectory.t == reference.t
        for (u, uref) in zip(trajectory.u, reference.u)
            @test u ≈ uref atol = 5.0e-8 rtol = 2.0e-6
        end
    end
end

@testset "Vector trials use the representable time increment" begin
    unit_speed!(du, u, p, t) = (du[1] = p; nothing)
    t0 = Float64(2^53)
    ensemble = EnsembleProblem(ODEProblem(unit_speed!, [0.0], (t0, t0 + 8.0), 1.0))
    sol = solve(
        ensemble, Tsit5(), array_alg;
        trajectories = 2, independent_adaptivity = true, dt = [3.0, 2.0]
    )
    @test sol.u[1].t[2] == t0 + 4.0
    @test sol.u[2].t[2] == t0 + 2.0
    for trajectory in sol.u
        @test trajectory.retcode == ReturnCode.Success
        @test only.(trajectory.u) ≈ trajectory.t .- t0 atol = 1.0e-14 rtol = 0
    end

    bounded = solve(
        ensemble, Tsit5(), array_alg;
        trajectories = 2, independent_adaptivity = true, dt = [3.0, 2.0], dtmax = 3.0
    )
    @test bounded.u[1].t[2] == t0 + 2.0
    for trajectory in bounded.u
        @test maximum(diff(trajectory.t)) <= 3.0
        @test only.(trajectory.u) ≈ trajectory.t .- t0 atol = 1.0e-14 rtol = 0
    end

    endpoints = solve(
        ensemble, Tsit5(), EnsembleGPUArray(backend);
        trajectories = 2, independent_adaptivity = true, dt = [3.0, 2.0], save_everystep = false
    )
    for (i, trajectory) in enumerate(endpoints.u)
        @test trajectory.t == [t0, t0 + 8.0]
        @test trajectory.u == sol.u[i].u[[1, end]]
    end

    @test_throws DimensionMismatch solve(
        ensemble, Tsit5(), array_alg;
        trajectories = 2, independent_adaptivity = true, dt = [3.0]
    )
end

@testset "Rodas5P isolates a nonfinite Jacobian block" begin
    function jac_or_inf!(J, u, rate, t)
        jac!(J, u, rate, t)
        if rate < 0
            J[1, 1] = Inf
        end
        return nothing
    end
    f = ODEFunction(rhs!; jac = jac_or_inf!, tgrad = tgrad!, jac_prototype = zeros(2, 2))
    problem = ODEProblem(f, [1.0, 2.0], (0.0, 0.5), 1.0)
    ensemble = EnsembleProblem(problem; prob_func = (p, ctx) -> remake(p; p = ctx.sim_id == 1 ? 1.0 : -1.0))
    alg = Rodas5P()
    limits = (; dtmin = 1 / 256, maxiters = 20)
    healthy, failed = solve(
        ensemble, alg, array_alg;
        trajectories = 2, independent_adaptivity = true, opts..., limits...
    ).u
    singleton = only(
        solve(
            EnsembleProblem(problem), alg, array_alg;
            trajectories = 1, independent_adaptivity = true, opts..., limits...
        ).u
    )
    @test healthy.retcode == ReturnCode.Success
    @test healthy.t == singleton.t
    @test healthy.u == singleton.u
    @test failed.retcode in (ReturnCode.MaxIters, ReturnCode.DtLessThanMin)
    @test failed.stats.naccept == 0
    @test failed.t == [0.0]
end

if GROUP == "CPU"
    @testset "The CPU backend supports broadcast into column views" begin
        function broadcast_rhs!(du, u, p, t)
            du .= p .* u
            return nothing
        end
        initial = [1.0, 2.0]
        decay_rates = [-1.0, -2.0]
        ensemble = EnsembleProblem(ODEProblem(broadcast_rhs!, initial, (0.0, 0.5), decay_rates))
        sol = solve(
            ensemble, Tsit5(), array_alg;
            trajectories = 2, independent_adaptivity = true, save_everystep = false, opts...
        )
        for trajectory in sol.u
            @test trajectory.retcode == ReturnCode.Success
            @test trajectory.t == [0.0, 0.5]
            @test last(trajectory.u) ≈ initial .* exp.(0.5 .* decay_rates) atol = 5.0e-8 rtol = 2.0e-6
        end
    end
end
