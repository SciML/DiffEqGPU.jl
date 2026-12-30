using DiffEqGPU, StaticArrays, SciMLBase, LinearAlgebra, Test

include("../../utils.jl")

algs = (GPURodas3(), GPURodas42())
orders = Dict(GPURodas3() => 3, GPURodas42() => 4)

# u₁ = exp(-t) and u₂ = cos(t) + exp(-λt) for the stiff rate λ
two_rate(u, p, t) = SA[-u[1], -p[1] * (u[2] - cos(t)) - sin(t)]
two_rate_exact(t, λ) = SA[exp(-t), cos(t) + exp(-λ * t)]
two_rate_prob = ODEProblem{false}(
    two_rate, SA[1.0f0, 2.0f0], (0.0f0, 1.0f0), SA[100.0f0]
)

# Drives `step!` directly to count accepted steps, with a cap that fails the test instead
# of running an overestimated error estimate to the end of the interval.
function adaptive_steps(alg, reltol)
    integ = DiffEqGPU.init(
        alg, ODEFunction{false}(two_rate), false, two_rate_prob.u0, 0.0f0, 1.0f0, 0.01f0,
        two_rate_prob.p, reltol, reltol, DiffEqGPU.DiffEqBase.ODE_DEFAULT_NORM, nothing,
        CallbackSet(nothing), nothing
    )
    ts, us = zeros(Float32, 2), zeros(SVector{2, Float32}, 2)
    nsteps = 0
    while integ.t < 1.0f0 && nsteps < 5000
        DiffEqGPU.step!(integ, ts, us)
        nsteps += 1
    end
    return nsteps, integ
end

@testset "$(nameof(typeof(alg))) adaptive accuracy and step count" for alg in algs
    nsteps, integ = adaptive_steps(alg, 1.0f-5)
    @test integ.t == 1.0f0
    @test nsteps < 1000
    @test maximum(abs, integ.u - two_rate_exact(1.0f0, 100.0f0)) < 1.0f-4

    sol = solve(
        EnsembleProblem(two_rate_prob, safetycopy = false), alg, EnsembleGPUKernel(backend);
        trajectories = 2, adaptive = true, dt = 0.01f0, abstol = 1.0f-5, reltol = 1.0f-5,
        save_everystep = false
    )
    for trajectory in sol.u
        @test trajectory.t[end] == 1.0f0
        @test maximum(abs, trajectory.u[end] - two_rate_exact(1.0f0, 100.0f0)) < 1.0f-4
    end
end

@testset "$(nameof(typeof(alg))) fixed-step order" for alg in algs
    GROUP in ("CPU", "CUDA", "AMDGPU") || continue
    function endpoint_error(dt)
        sol = solve(
            EnsembleProblem(
                ODEProblem{false}(
                    (u, p, t) -> SA[-u[1] + sin(t) + cos(t)], SA[0.0], (0.0, 1.0)
                ),
                safetycopy = false
            ), alg, EnsembleGPUKernel(backend);
            trajectories = 2, adaptive = false, dt, save_everystep = false
        )
        return abs(sol.u[1].u[end][1] - sin(1.0))
    end
    dts = (0.2, 0.1, 0.05)
    errs = endpoint_error.(dts)
    observed = log2(errs[1] / errs[2]), log2(errs[2] / errs[3])
    @test all(observed .> orders[alg] - 0.5)
end

# 2u′ = 2 has the exact solution u = t, but an interpolant that uses f in place of u′
# returns 0.171875 at t = 0.125 in a step of size 0.5.
@testset "$(nameof(typeof(alg))) dense output with a mass matrix" for alg in algs,
        adaptive in (false, true)

    mm_prob = ODEProblem{false}(
        ODEFunction{false}((u, p, t) -> SA[2.0f0], mass_matrix = SA[2.0f0;;]),
        SA[0.0f0], (0.0f0, 1.0f0)
    )
    sol = solve(
        EnsembleProblem(mm_prob, safetycopy = false), alg, EnsembleGPUKernel(backend);
        trajectories = 2, adaptive, dt = 0.5f0, saveat = [0.125f0, 0.5f0, 1.0f0]
    )
    @test sol.u[1].u ≈ [SA[0.125f0], SA[0.5f0], SA[1.0f0]] atol = 1.0f-5
end

@testset "GPURodas3 rejects dense output with algebraic equations" begin
    dae_prob = ODEProblem{false}(
        ODEFunction{false}(
            (u, p, t) -> SA[1.0f0, u[1] - u[2]], mass_matrix = SA[1.0f0 0.0f0; 0.0f0 0.0f0]
        ),
        SA[0.0f0, 0.0f0], (0.0f0, 1.0f0)
    )
    ensemble = EnsembleProblem(dae_prob, safetycopy = false)
    @test_throws ArgumentError solve(
        ensemble, GPURodas3(), EnsembleGPUKernel(backend);
        trajectories = 2, adaptive = false, dt = 0.5f0, saveat = [0.125f0]
    )
    @test_throws ArgumentError solve(
        ensemble, GPURodas3(), EnsembleGPUKernel(backend);
        trajectories = 2, adaptive = true, dt = 0.5f0, tstops = [0.25f0]
    )
    sol = solve(
        ensemble, GPURodas3(), EnsembleGPUKernel(backend);
        trajectories = 2, adaptive = false, dt = 0.5f0
    )
    @test sol.u[1].u[end] ≈ SA[1.0f0, 1.0f0] atol = 1.0f-5
end

dae_rhs(u, p, t) = SA[1.0f0, u[1] - u[2]]
dae_prob(mm) = ODEProblem{false}(
    ODEFunction{false}(dae_rhs, mass_matrix = mm), SA[0.0f0, 0.0f0], (0.0f0, 1.0f0)
)
dae_mm = SA[1.0f0 0.0f0; 0.0f0 0.0f0]

@testset "GPURodas3 rejects dense output with any singular mass matrix" begin
    singular_mms = (
        0.0f0 * I, SA[1.0f0 1.0f0; 1.0f0 1.0f0], SA[1.0f0 0.0f0; 1.0f0 0.0f0],
        Diagonal(SA[1.0f0, 0.0f0]),
    )
    for mm in singular_mms, adaptive in (false, true)
        ensemble = EnsembleProblem(dae_prob(mm), safetycopy = false)
        @test_throws ArgumentError solve(
            ensemble, GPURodas3(), EnsembleGPUKernel(backend);
            trajectories = 2, adaptive, dt = 0.5f0, saveat = [0.125f0, 1.0f0]
        )
    end
end

@testset "GPURodas3 checks the mass matrix of every trajectory" begin
    full = SA[1.0f0 0.0f0; 0.0f0 1.0f0]
    function mixed(mm2)
        return EnsembleProblem(
            dae_prob(full),
            prob_func = (prob, ctx) -> ctx.sim_id == 2 ?
                remake(prob, f = ODEFunction{false}(dae_rhs, mass_matrix = mm2)) : prob,
            safetycopy = false
        )
    end
    for adaptive in (false, true)
        @test_throws ArgumentError solve(
            mixed(dae_mm), GPURodas3(), EnsembleGPUKernel(backend);
            trajectories = 2, adaptive, dt = 0.5f0, saveat = [0.125f0]
        )
        sol = solve(
            mixed(2 * full), GPURodas3(), EnsembleGPUKernel(backend);
            trajectories = 2, adaptive, dt = 0.5f0, saveat = [1.0f0]
        )
        @test sol.u[2].u[1][1] ≈ 0.5f0 atol = 1.0f-4
    end
end

# A last step that crosses `tf` has to end there: an interpolant cannot give the algebraic
# variables.
@testset "GPURodas3 fixed-step DAE endpoint" for dt in (0.3f0, 0.375f0)
    for mm in (dae_mm, SA[2.0f0 0.0f0; 0.0f0 0.0f0])
        ensemble = EnsembleProblem(
            ODEProblem{false}(
                ODEFunction{false}((u, p, t) -> SA[mm[1] * 1.0f0, u[1] - u[2]], mass_matrix = mm),
                SA[0.0f0, 0.0f0], (0.0f0, 1.0f0)
            ), safetycopy = false
        )
        sol = solve(
            ensemble, GPURodas3(), EnsembleGPUKernel(backend);
            trajectories = 2, adaptive = false, dt, save_everystep = false
        )
        @test sol.u[1].t[end] == 1.0f0
        @test sol.u[1].u[end] ≈ SA[1.0f0, 1.0f0] atol = 1.0f-5
    end
end

# A fixed step that is shortened by a tstop interpolates with the shortened length, and a
# step that overshoots `tf` is interpolated back to it.
@testset "$(nameof(typeof(alg))) fixed-step tstops and endpoint" for alg in algs
    lin_prob = ODEProblem{false}((u, p, t) -> SA[1.0f0], SA[0.0f0], (0.0f0, 1.0f0))
    ensemble = EnsembleProblem(lin_prob, safetycopy = false)
    sol = solve(
        ensemble, alg, EnsembleGPUKernel(backend);
        trajectories = 2, adaptive = false, dt = 0.5f0, tstops = [0.25f0],
        saveat = [0.25f0]
    )
    @test sol.u[1].u[1][1] ≈ 0.25f0 atol = 1.0f-5

    sol = solve(
        ensemble, alg, EnsembleGPUKernel(backend);
        trajectories = 2, adaptive = false, dt = 0.3f0, save_everystep = false
    )
    @test sol.u[1].t[end] == 1.0f0
    @test sol.u[1].u[end][1] ≈ 1.0f0 atol = 1.0f-5
end
