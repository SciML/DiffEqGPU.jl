using DiffEqGPU, Adapt, SciMLBase, StaticArrays, Test

include("../utils.jl")

growth(u, p, t) = p[1] * u
noise(u, p, t) = zero(u)
const U0 = SVector(1.0f0)
const P = SVector(1.0f0)
const TSPAN = (0.0f0, 1.0f0)
ensemblealg = EnsembleGPUKernel(backend, 0.0)
same_output(a, b) = map(Array, a) == map(Array, b)

const ADAPTIVE_ALGS = (
    GPUTsit5(), GPUTsit5IController(), GPUVern7(), GPUVern9(),
    GPURosenbrock23(), GPURodas4(), GPURodas5P(), GPUKvaerno3(), GPUKvaerno5(),
)

# `saveat = ()` must give what leaving `saveat` out gives, whether it is passed to `solve`
# or stored in the problem.
function check_ensemble(make_prob, alg; kw...)
    ensemble(; prob_kw...) = EnsembleProblem(make_prob(; prob_kw...); safetycopy = false)
    ref = solve(ensemble(), alg, ensemblealg; trajectories = 2, kw...)
    keyword = solve(ensemble(), alg, ensemblealg; trajectories = 2, saveat = (), kw...)
    stored = solve(ensemble(; saveat = ()), alg, ensemblealg; trajectories = 2, kw...)
    for sol in (keyword, stored), i in 1:2
        @test sol.u[i].t == ref.u[i].t
        @test sol.u[i].u == ref.u[i].u
    end
    return
end

make_ode(; kw...) = ODEProblem{false}(growth, U0, TSPAN, P; kw...)
make_sde(; kw...) = SDEProblem{false}(growth, noise, U0, TSPAN, P; seed = 1, kw...)

@testset "Adaptive $(nameof(typeof(alg)))" for alg in ADAPTIVE_ALGS
    check_ensemble(make_ode, alg; abstol = 1.0f-7, reltol = 1.0f-6)
end

@testset "Fixed step, save_everystep = $save_everystep" for save_everystep in (false, true)
    check_ensemble(make_ode, GPUTsit5(); adaptive = false, dt = 0.125f0, save_everystep)
end

# The CPU backend has no device random numbers.
if GROUP == "CUDA"
    @testset "SDE $(nameof(typeof(alg)))" for alg in (GPUEM(), GPUSIEA())
        check_ensemble(make_sde, alg; adaptive = false, dt = 0.125f0)
    end
end

@testset "Problems with different time spans" begin
    prob = make_ode(; saveat = ())
    ensemble = EnsembleProblem(
        prob; safetycopy = false,
        prob_func = (prob, ctx) -> remake(prob; tspan = (0.0f0, Float32(ctx.sim_id)))
    )
    kw = (; trajectories = 2, adaptive = false, dt = 0.125f0)
    @test_throws "Using different time-spans" solve(ensemble, GPUTsit5(), ensemblealg; kw...)
end

@testset "Arrays of trajectory data, $solver" for (solver, kw) in (
        (DiffEqGPU.vectorized_solve, (; dt = 0.125f0)),
        (DiffEqGPU.vectorized_asolve, (; dt = 0.125f0, abstol = 1.0f-7, reltol = 1.0f-6)),
    )
    ps = adapt(backend, Float32[1; 2;;])
    ref = solver(make_ode(), GPUTsit5(); ps, kw...)
    @test same_output(solver(make_ode(), GPUTsit5(); ps, saveat = (), kw...), ref)
    @test same_output(solver(make_ode(; saveat = ()), GPUTsit5(); ps, kw...), ref)
end

# The kernels save at the problem's own points, so a different `saveat` keyword must not
# change the size of the output.
const STORED = SVector(0.0f0, 0.25f0, 0.5f0, 0.75f0, 1.0f0)
const KEYWORDS = ((), SVector(0.0f0, 1.0f0), SVector{9}(0.0f0:0.125f0:1.0f0))

function check_stored(make_prob, alg; kw...)
    ensemble = EnsembleProblem(make_prob(; saveat = STORED); safetycopy = false)
    ref = solve(ensemble, alg, ensemblealg; trajectories = 2, kw...)
    for saveat in KEYWORDS
        sol = solve(ensemble, alg, ensemblealg; trajectories = 2, saveat, kw...)
        for i in 1:2
            @test size(parent(sol.u[i].t)) == (length(STORED), 2)
            @test sol.u[i].t == STORED
            @test sol.u[i].u == ref.u[i].u
        end
    end
    return
end

@testset "Save points of the problem and a keyword" begin
    check_stored(make_ode, GPUTsit5(); abstol = 1.0f-7, reltol = 1.0f-6)
    check_stored(make_ode, GPURodas5P(); abstol = 1.0f-7, reltol = 1.0f-6)
    check_stored(make_ode, GPUTsit5(); adaptive = false, dt = 0.5f0)
    GROUP == "CUDA" && check_stored(make_sde, GPUEM(); adaptive = false, dt = 0.5f0)

    # `prob_func` may replace the save points of the ensemble's problem.
    replaced = EnsembleProblem(
        make_ode(; saveat = STORED); safetycopy = false,
        prob_func = (prob, ctx) -> remake(prob; saveat = SVector(0.0f0, 1.0f0))
    )
    sol = solve(replaced, GPUTsit5(), ensemblealg; trajectories = 2, saveat = ())
    @test size(parent(sol.u[1].t)) == (2, 2)
    @test sol.u[1].t == Float32[0, 1]
end

@testset "Save points of the problem and a keyword, $solver" for (solver, kw) in (
        (DiffEqGPU.vectorized_solve, (; dt = 0.5f0)),
        (DiffEqGPU.vectorized_asolve, (; dt = 0.125f0, abstol = 1.0f-7, reltol = 1.0f-6)),
    )
    prob = make_ode(; saveat = STORED)
    ps = adapt(backend, Float32[1; 2;;])
    for saveat in (nothing, KEYWORDS...)
        ts, us = solver(prob, GPUTsit5(); ps, saveat, kw...)
        @test size(ts) == (2, length(STORED))
        @test Array(ts)[1, :] == STORED
    end
    probs = adapt(backend, fill(DiffEqGPU.make_prob_compatible(prob), 2))
    ts, us = solver(probs, prob, GPUTsit5(); saveat = (), kw...)
    @test size(ts) == (length(STORED), 2)
    @test Array(ts)[:, 1] == STORED
end
