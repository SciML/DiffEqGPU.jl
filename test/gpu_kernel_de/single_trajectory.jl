using DiffEqGPU, OrdinaryDiffEq, SciMLBase, StaticArrays, Test

include("../utils.jl")

growth(u, p, t) = u
prob = ODEProblem{false}(growth, SVector(1.0f0), (0.0f0, 1.0f0))
ensembleprob = EnsembleProblem(prob; safetycopy = false)
ensemblealg = EnsembleGPUKernel(backend, 0.0)

const ALGS = (
    GPUTsit5(), GPUTsit5IController(), GPUVern7(), GPUVern9(),
    GPURosenbrock23(), GPURodas4(), GPURodas5P(), GPUKvaerno3(), GPUKvaerno5(),
)

@testset "$(nameof(typeof(alg)))" for alg in ALGS
    single, batch = map((1, 2)) do trajectories
        solve(
            ensembleprob, alg, ensemblealg; trajectories,
            abstol = 1.0f-7, reltol = 1.0f-6, save_everystep = false
        )
    end
    @test only(single.u).t == batch.u[1].t
    @test only(single.u).u == batch.u[1].u
    @test only(single.u).u[end][1] ≈ exp(1.0f0) rtol = 1.0f-4
end

@testset "Fixed step" begin
    sol = solve(
        ensembleprob, GPUTsit5(), ensemblealg; trajectories = 1, adaptive = false,
        dt = 0.01f0, save_everystep = false
    )
    @test only(sol.u).u[end][1] ≈ exp(1.0f0) rtol = 1.0f-5
end

@testset "Reduction" begin
    reduced = EnsembleProblem(
        prob; safetycopy = false, output_func = (sol, ctx) -> (sol.u[end][1], false),
        reduction = (u, batch, I) -> (append!(u, batch), false), u_init = Float32[]
    )
    sol = solve(
        reduced, GPUTsit5(), ensemblealg; trajectories = 1,
        abstol = 1.0f-7, reltol = 1.0f-6, save_everystep = false
    )
    @test only(sol.u) ≈ exp(1.0f0) rtol = 1.0f-5
end

@testset "OrdinaryDiffEq algorithms still run serially" begin
    sol = solve(ensembleprob, Tsit5(), ensemblealg; trajectories = 1)
    @test only(sol.u).u[end][1] ≈ exp(1.0f0) rtol = 1.0f-2
end
