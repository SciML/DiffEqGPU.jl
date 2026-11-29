using DiffEqGPU, OrdinaryDiffEq, StaticArrays, LinearAlgebra
include("../utils.jl")

using ForwardDiff
using Test

function lorenz(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du1 = σ * (u[2] - u[1])
    du2 = u[1] * (ρ - u[3]) - u[2]
    du3 = u[1] * u[2] - β * u[3]
    return SVector{3}(du1, du2, du3)
end

u0 = @SVector [
    ForwardDiff.Dual(1.0f0, (1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0));
    ForwardDiff.Dual(0.0f0, (0.0f0, 1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0));
    ForwardDiff.Dual(0.0f0, (0.0f0, 0.0f0, 1.0f0, 0.0f0, 0.0f0, 0.0f0))
]

p = @SVector [
    ForwardDiff.Dual(10.0f0, (0.0f0, 0.0f0, 0.0f0, 1.0f0, 0.0f0, 0.0f0)),
    ForwardDiff.Dual(28.0f0, (0.0f0, 0.0f0, 0.0f0, 0.0f0, 1.0f0, 0.0f0)),
    ForwardDiff.Dual(8 / 3.0f0, (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 1.0f0)),
]

tspan = (0.0f0, 10.0f0)

prob = ODEProblem{false}(lorenz, u0, tspan, p)

prob_func = (prob, ctx) -> remake(prob; p)
monteprob = EnsembleProblem(prob; prob_func, safetycopy = false)

for alg in (
        GPUTsit5(), GPUVern7(), GPUVern9(), GPURosenbrock23(autodiff = false),
        GPURodas3(autodiff = false), GPURodas4(autodiff = false),
        GPURodas42(autodiff = false), GPURodas5P(autodiff = false),
        GPUKvaerno3(autodiff = false), GPUKvaerno5(autodiff = false),
    )
    @info alg
    sol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0),
        trajectories = 2, save_everystep = false, adaptive = false, dt = 0.01f0
    )
    asol = solve(
        monteprob, alg, EnsembleGPUKernel(backend, 0.0),
        trajectories = 2, adaptive = true, dt = 0.01f0
    )
end

@testset "Analytic Rodas sensitivities on the selected backend" begin
    # y(t) = y₀ exp(p t), with the initial state and rate seeded separately.
    y0 = ForwardDiff.Dual(1.25f0, (1.0f0, 0.0f0))
    rate = ForwardDiff.Dual(-1.0f0, (0.0f0, 1.0f0))
    decay(u, p, t) = p[1] * u
    decay_prob = ODEProblem(decay, SA[y0, y0], (0.0f0, 0.5f0), SA[rate])
    save_times = [0.15625f0, 0.5f0]
    for alg in (GPURodas3(autodiff = false), GPURodas42(autodiff = false)), adaptive in (false, true)
        sol = solve(
            EnsembleProblem(decay_prob), alg, EnsembleGPUKernel(backend, 0.0);
            trajectories = 2, adaptive, dt = 0.0625f0, saveat = save_times,
            abstol = 1.0f-6, reltol = 1.0f-6
        ).u[1]
        @test sol.t == save_times
        for (t, u) in zip(sol.t, sol.u), component in u
            partials = ForwardDiff.partials(component)
            @test partials[1] ≈ exp(-t) atol = 1.0f-4
            @test partials[2] ≈ t * 1.25f0 * exp(-t) atol = 1.0f-4
        end
    end
end
