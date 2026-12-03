using DiffEqGPU, StaticArrays, Test
using OrdinaryDiffEq: Rodas5P, Rosenbrock23, Tsit5
using OrdinaryDiffEqSDIRK: TRBDF2
using SciMLBase: ODEFunction, ODEProblem, ReturnCode, remake, solve

include("utils.jl")

function independent_solve(ensemble, alg; kwargs...)
    return solve(ensemble, alg, EnsembleGPUArray(backend); independent_adaptivity = true, kwargs...)
end

function rhs!(du, u, rate, t)
    for i in eachindex(du, u)
        du[i] = t - rate * u[i]
    end
    return nothing
end

function jac!(J, u, rate, t)
    for j in axes(J, 2), i in axes(J, 1)
        J[i, j] = i == j ? -rate : zero(rate)
    end
    return nothing
end

function tgrad!(dT, u, rate, t)
    for i in eachindex(dT)
        dT[i] = one(t)
    end
    return nothing
end

@testset "Independent controllers with $(nameof(typeof(alg)))" for alg in (Tsit5(), Rosenbrock23(), Rodas5P(), TRBDF2())
    f = ODEFunction(rhs!; jac = jac!, tgrad = tgrad!, jac_prototype = zeros(2, 2))
    prob = ODEProblem(f, [1.0, 2.0], (0.0, 1.0), 1.0)
    rates = [1.0, 200.0, 1.0]
    ensemble = EnsembleProblem(prob; prob_func = (p, ctx) -> remake(p; p = rates[ctx.sim_id]))
    opts = (; dt = 0.1, abstol = 1.0e-6, reltol = 1.0e-4, dense = false)
    mixed = independent_solve(ensemble, alg; trajectories = 3, batch_size = 2, opts...).u
    alone = only(independent_solve(EnsembleProblem(prob), alg; trajectories = 1, opts...).u)
    @test mixed[2].stats.naccept > mixed[1].stats.naccept
    @test mixed[2].stats.nreject > 0
    for i in eachindex(mixed)
        sol = mixed[i]
        reference = solve(remake(prob; p = rates[i]), alg; opts...)
        @test sol.retcode == ReturnCode.Success
        @test last(sol.t) == 1.0
        @test last(sol.u) ≈ last(reference.u) atol = 2.0e-6 rtol = 1.0e-5
        if rates[i] == 1.0
            @test sol.t == alone.t
            @test sol.u == alone.u
            @test sol.stats.nreject == alone.stats.nreject
        end
    end
end

@testset "Out-of-place ODE and solver-generated derivatives" begin
    prob = ODEProblem((u, rate, t) -> SVector(t - rate * only(u)), SVector(1.0), (0.0, 1.0), 1.0)
    spans = ((0.0, 1.0), (0.0, 2.0))
    ensemble = EnsembleProblem(prob; prob_func = (p, ctx) -> remake(p; tspan = spans[ctx.sim_id]))
    opts = (; saveat = 0.25, abstol = 1.0e-7, reltol = 1.0e-5)
    sols = independent_solve(ensemble, Rosenbrock23(); trajectories = 2, opts...).u
    for (i, sol) in enumerate(sols)
        reference = solve(remake(prob; tspan = spans[i]), Rosenbrock23(); opts...)
        @test sol.retcode == ReturnCode.Success
        @test sol.t == reference.t
        @test only.(sol.u) ≈ only.(reference.u) rtol = 3.0e-5
    end
    @test_throws ArgumentError independent_solve(ensemble, Tsit5(); trajectories = 2, dense = true)
    @test_throws "Set p, u0, and tspan on the ODEProblem" independent_solve(
        ensemble, Tsit5(); trajectories = 2, p = 2.0
    )
end

if GROUP == "CPU"
    @testset "A failed device batch closes outstanding requests" begin
        f!(du, u, p, t) = p < 0 ? error("independent test RHS failure") : rhs!(du, u, p, t)
        prob = ODEProblem(f!, [1.0], (0.0, 0.5), 1.0)
        ensemble = EnsembleProblem(prob; prob_func = (p, ctx) -> remake(p; p = (-1.0)^ctx.sim_id))
        @test_throws "independent test RHS failure" independent_solve(ensemble, Tsit5(); trajectories = 2)
        out = independent_solve(EnsembleProblem(prob), Tsit5(); trajectories = 2)
        @test all(sol -> sol.retcode == ReturnCode.Success, out.u)
    end
end
