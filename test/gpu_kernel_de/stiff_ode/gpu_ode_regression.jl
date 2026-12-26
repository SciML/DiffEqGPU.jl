using DiffEqGPU, StaticArrays, OrdinaryDiffEq, LinearAlgebra

include("../../utils.jl")

function f(u, p, t)
    du1 = -p[1] * u[1]
    return SVector{1}(du1)
end

function f_jac(u, p, t)
    return @SMatrix [-1.0f0]
end

function f_tgrad(u, p, t)
    return SVector{1, eltype(u)}(0.0)
end

u0 = @SVector [10.0f0]
tspan = (0.0f0, 10.0f0)
p = @SVector [1.0f0]
func = ODEFunction(f, jac = f_jac, tgrad = f_tgrad)
prob = ODEProblem{false}(func, u0, tspan, p)

function f_large(u::AbstractArray{T}, p, t) where {T}
    return T(1.01) * u
end

large_u0 = @SVector rand(Float32, 15)
large_prob = ODEProblem(f_large, large_u0, (0.0f0, 10.0f0))

algs = (GPURosenbrock23(), GPURodas4(), GPURodas5P(), GPUKvaerno3(), GPUKvaerno5())
for alg in algs
    prob_func = (prob, ctx) -> remake(prob; p)
    monteprob = EnsembleProblem(prob; prob_func, safetycopy = false)
    @info typeof(alg)

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0), trajectories = 10,
        adaptive = false, dt = 0.01f0
    )
    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0), trajectories = 10,
        adaptive = true, dt = 0.1f-1
    )

    @test sol.converged == true
    @test asol.converged == true

    ## Regression test

    bench_sol = solve(prob, Rosenbrock23(), adaptive = false, dt = 0.01f0)
    bench_asol = solve(
        prob, Rosenbrock23(), dt = 0.1f-1, save_everystep = false,
        abstol = 1.0f-7,
        reltol = 1.0f-7
    )

    @test norm(bench_sol.u[end] - sol.u[1].u[end]) < 5.0e-3
    @test norm(bench_asol.u - asol.u[1].u) < 6.0e-3

    ### solve parameters

    saveat = [2.0f0, 4.0f0]

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0); trajectories = 2,
        adaptive = false, dt = 0.01f0, saveat
    )

    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0); trajectories = 2,
        adaptive = true, dt = 0.1f-1, abstol = 1.0f-7, reltol = 1.0f-7,
        saveat
    )

    bench_sol = solve(prob, Rosenbrock23(); adaptive = false, dt = 0.01f0, saveat)
    bench_asol = solve(
        prob, Rosenbrock23(); dt = 0.1f-1, save_everystep = false,
        abstol = 1.0f-7,
        reltol = 1.0f-7, saveat
    )

    @test norm(asol.u[1].u[end] - sol.u[1].u[end]) < 4.0e-2

    @test norm(bench_sol.u - sol.u[1].u) < 2.0e-4
    #Use to fail for 2e-4
    @test norm(bench_asol.u - asol.u[1].u) < 2.0e-3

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

    bench_sol = solve(prob, Rosenbrock23(); adaptive = false, dt = 0.01f0, saveat)
    bench_asol = solve(
        prob, Rosenbrock23(); dt = 0.1f-1, save_everystep = false,
        abstol = 1.0f-7,
        reltol = 1.0f-7, saveat
    )

    #Fails also OrdinaryDiffEq.jl
    # @test norm(asol.u[1].u[end] - sol.u[1].u[end]) < 6e-3

    @test norm(bench_sol.u - sol.u[1].u) < 2.0e-3
    @test norm(bench_asol.u - asol.u[1].u) < 3.0e-2

    @test length(sol.u[1].u) == length(saveat)
    @test length(asol.u[1].u) == length(saveat)

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend), trajectories = 2,
        adaptive = false, dt = 0.01f0, save_everystep = false
    )

    bench_sol = solve(
        prob, Rosenbrock23(), adaptive = false, dt = 0.01f0,
        save_everystep = false
    )

    @test norm(bench_sol.u - sol.u[1].u) < 5.0e-3

    @test length(sol.u[1].u) == length(bench_sol.u)

    ### Huge number of threads
    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0),
        trajectories = 10_000,
        adaptive = false, dt = 0.01f0, save_everystep = false
    )

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0),
        trajectories = 10_000,
        adaptive = true, dt = 0.01f0, save_everystep = false
    )

    ## With random parameters

    prob_func = (prob, ctx) -> remake(prob, p = (@SVector rand(Float32, 1)) .* p)
    monteprob = EnsembleProblem(prob; prob_func, safetycopy = false)

    local sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0), trajectories = 10,
        adaptive = false, dt = 0.1f0
    )
    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0), trajectories = 10,
        adaptive = true, dt = 0.1f-1, abstol = 1.0f-7, reltol = 1.0f-7
    )

    ## large no. of dimensions

    if GROUP == "CUDA"
        monteprob = EnsembleProblem(large_prob, safetycopy = false)

        local sol = solve(
            monteprob, alg, EnsembleGPUKernel(backend, 0.0), trajectories = 2,
            adaptive = true, dt = 0.1f0
        )
    end
end

@testset "Adaptive final state after overshoot ($alg)" for alg in
    (GPURosenbrock23(), GPURodas4(), GPURodas5P(), GPUKvaerno3(), GPUKvaerno5())
    unit_rate(u, p, t) = SVector(1.0f0)
    overshoot_prob = ODEProblem{false}(unit_rate, SVector(0.0f0), (0.0f0, 0.3f0))
    overshoot_ensemble = EnsembleProblem(overshoot_prob; safetycopy = false)
    overshoot_sol = solve(
        overshoot_ensemble, alg, EnsembleGPUKernel(backend, 0.0);
        trajectories = 2, adaptive = true, dt = 1.0f0, save_everystep = false
    )
    shrunk_sol = solve(
        overshoot_ensemble, alg, EnsembleGPUKernel(backend, 0.0);
        trajectories = 2, adaptive = false, dt = 0.3f0, save_everystep = false
    )

    @test overshoot_sol.u[1].t == Float32[0, 0.3]
    adaptive_u = overshoot_sol.u[1].u[end]
    shrunk_u = shrunk_sol.u[1].u[end]
    if alg isa GPURodas5P
        # Float32 stage-sum rounding differs by a few ulp between the two step!
        # methods; an unclamped step would be off by O(1).
        @test isapprox(adaptive_u, shrunk_u; rtol = 8 * eps(Float32))
    else
        @test adaptive_u == shrunk_u
    end
end
