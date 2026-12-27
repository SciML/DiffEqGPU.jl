using DiffEqGPU, OrdinaryDiffEq, StaticArrays, LinearAlgebra
include("../utils.jl")

function lorenz(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du1 = σ * (u[2] - u[1])
    du2 = u[1] * (ρ - u[3]) - u[2]
    du3 = u[1] * u[2] - β * u[3]
    return SVector{3}(du1, du2, du3)
end

u0 = @SVector [1.0f0; 0.0f0; 0.0f0]
tspan = (0.0f0, 10.0f0)
p = @SVector [10.0f0, 28.0f0, 8 / 3.0f0]
prob = ODEProblem{false}(lorenz, u0, tspan, p)

algs = (GPUTsit5(), GPUVern7(), GPUVern9())
for alg in algs
    prob_func = (prob, ctx) -> remake(prob; p)
    monteprob = EnsembleProblem(prob; prob_func, safetycopy = false)
    @info typeof(alg)

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 10,
        adaptive = false, dt = 0.01f0
    )
    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 10,
        adaptive = true, dt = 0.1f-1, abstol = 1.0f-7, reltol = 1.0f-7
    )

    @test sol.converged == true
    @test asol.converged == true

    ## Regression test

    bench_sol = solve(prob, Vern9(), adaptive = false, dt = 0.01f0)
    bench_asol = solve(
        prob, Vern9(), dt = 0.1f-1, save_everystep = false, abstol = 1.0f-7,
        reltol = 1.0f-7
    )

    @test norm(bench_sol.u[end] - sol.u[1].u[end]) < 5.0e-3
    @test norm(bench_asol.u - asol.u[1].u) < 1.0e-3

    ### solve parameters

    saveat = [2.0f0, 4.0f0]

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend); trajectories = 2,
        adaptive = false, dt = 0.01f0, saveat
    )

    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend); trajectories = 2,
        adaptive = true, dt = 0.1f-1, abstol = 1.0f-7, reltol = 1.0f-7,
        saveat
    )

    bench_sol = solve(prob, Vern9(); adaptive = false, dt = 0.01f0, saveat)
    bench_asol = solve(
        prob, Vern9(); dt = 0.1f-1, save_everystep = false, abstol = 1.0f-7,
        reltol = 1.0f-7, saveat
    )

    @test norm(asol.u[1].u[end] - sol.u[1].u[end]) < 5.0e-3

    @test norm(bench_sol.u - sol.u[1].u) < 5.0e-4
    @test norm(bench_asol.u - asol.u[1].u) < 5.0e-4

    @test length(sol.u[1].u) == length(saveat)
    @test length(asol.u[1].u) == length(saveat)

    saveat = collect(0.0f0:0.1f0:10.0f0)

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend); trajectories = 2,
        adaptive = false, dt = 0.01f0, saveat
    )

    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend); trajectories = 2,
        adaptive = true, dt = 0.1f-1, abstol = 1.0f-7, reltol = 1.0f-7,
        saveat
    )

    bench_sol = solve(prob, Vern9(); adaptive = false, dt = 0.01f0, saveat)
    bench_asol = solve(
        prob, Vern9(); dt = 0.1f-1, save_everystep = false, abstol = 1.0f-7,
        reltol = 1.0f-7, saveat
    )

    @test norm(asol.u[1].u[end] - sol.u[1].u[end]) < 1.0e-2

    @test norm(bench_sol.u - sol.u[1].u) < 5.0e-3
    @test norm(bench_asol.u - asol.u[1].u) < 1.0e-2

    @test length(sol.u[1].u) == length(saveat)
    @test length(asol.u[1].u) == length(saveat)

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 2,
        adaptive = false, dt = 0.01f0, save_everystep = false
    )

    bench_sol = solve(prob, Vern9(), adaptive = false, dt = 0.01f0, save_everystep = false)

    @test norm(bench_sol.u - sol.u[1].u) < 1.0e-2

    @test length(sol.u[1].u) == length(bench_sol.u)

    ### Huge number of threads
    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 10_000,
        adaptive = false, dt = 0.01f0, save_everystep = false
    )

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 10_000,
        adaptive = true, dt = 0.01f0, save_everystep = false
    )

    ## With random parameters

    prob_func = (prob, ctx) -> remake(prob, p = (@SVector rand(Float32, 3)) .* p)
    monteprob = EnsembleProblem(prob; prob_func, safetycopy = false)

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 10,
        adaptive = false, dt = 0.1f0
    )
    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 10,
        adaptive = true, dt = 0.1f-1, abstol = 1.0f-7, reltol = 1.0f-7
    )
end

@testset "Fixed-step final state after overshoot" begin
    unit_rate(u, p, t) = SVector(1.0f0)
    overshoot_prob = ODEProblem{false}(unit_rate, SVector(0.0f0), (0.0f0, 1.0f0))
    overshoot_ensemble = EnsembleProblem(overshoot_prob; safetycopy = false)
    overshoot_sol = solve(
        overshoot_ensemble, GPUTsit5(), EnsembleGPUKernel(backend);
        trajectories = 2, adaptive = false, dt = 0.3f0, save_everystep = false
    )

    @test overshoot_sol.u[1].t == Float32[0, 1]
    # OpenCL reassociates the endpoint interpolation by up to two Float32 ulps.
    @test isapprox(
        overshoot_sol.u[1].u[end], SVector(1.0f0); atol = 2eps(Float32), rtol = 0
    )
end

@testset "Vern7/Vern9 stage counts and DtLessThanMin ($T)" for T in (Float32, Float64)
    for (alg, fixed_stages, adaptive_stages) in ((GPUVern7(), 9, 10), (GPUVern9(), 15, 16))
        calls = Ref(0)
        harm_count(u, p, t) = (calls[] += 1; SVector(u[2], -u[1]))
        u0_t = SVector{2, T}(one(T), zero(T))

        # Fixed-step skips the error-estimator-only stage (k10 for Vern7, k16 for Vern9).
        integ_f = DiffEqGPU.init(
            alg, harm_count, false, u0_t, zero(T), T(0.05), nothing, nothing,
            CallbackSet(nothing), false, nothing
        )
        calls[] = 0
        DiffEqGPU.step!(integ_f, nothing, nothing)
        @test calls[] == fixed_stages

        # Adaptive computes k1 once per step (not twice on first step, not per rejection).
        integ_a = DiffEqGPU.init(
            alg, harm_count, false, u0_t, zero(T), one(T), T(0.05), nothing,
            T(1.0e-5), T(1.0e-5), DiffEqGPU.diffeqgpunorm, nothing,
            CallbackSet(nothing), nothing
        )
        calls[] = 0
        DiffEqGPU.step!(integ_a, nothing, nothing)
        @test calls[] == adaptive_stages

        # Force rejections with a large initial dt; k1 is evaluated once and each attempt adds `fixed_stages` calls.
        integ_r = DiffEqGPU.init(
            alg, harm_count, false, u0_t, zero(T), T(10), T(10), nothing,
            T(1.0e-6), T(1.0e-6), DiffEqGPU.diffeqgpunorm, nothing,
            CallbackSet(nothing), nothing
        )
        calls[] = 0
        DiffEqGPU.step!(integ_r, nothing, nothing)
        @test calls[] > adaptive_stages
        @test (calls[] - 1) % fixed_stages == 0

        # dt < dtmin sets DtLessThanMin without throwing.
        integ_min = DiffEqGPU.init(
            alg, harm_count, false, u0_t, zero(T), one(T), T(1.0e-15), nothing,
            T(1.0e-6), T(1.0e-6), DiffEqGPU.diffeqgpunorm, nothing,
            CallbackSet(nothing), nothing
        )
        DiffEqGPU.step!(integ_min, nothing, nothing)
        @test integ_min.retcode == SciMLBase.ReturnCode.DtLessThanMin
    end
end
