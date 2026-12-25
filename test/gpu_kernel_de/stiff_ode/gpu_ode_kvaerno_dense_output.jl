using DiffEqGPU, StaticArrays, SciMLBase, Test

include("../../utils.jl")

decay_and_forcing(u, p, t) = SVector(-u[1], cos(t))
exact(t) = SVector(exp(-t), 1 + sin(t))

# Cubic Hermite interpolation limits the dense output of GPUKvaerno5 to fourth order.
@testset "Fixed-step dense output of $(nameof(typeof(alg)))" for (alg, order) in (
        (GPUKvaerno3(), 3), (GPUKvaerno5(), 4),
    )
    prob = ODEProblem{false}(decay_and_forcing, exact(0.0), (0.0, 2.0))
    saveat = collect(range(0.0, 2.0, length = 41))
    errors = map((8, 16, 32, 64)) do n
        sol = solve(
            EnsembleProblem(prob, safetycopy = false), alg,
            EnsembleGPUKernel(backend, 0.0);
            trajectories = 2, adaptive = false, dt = 2 / n, saveat
        )
        maximum(maximum(abs, u - exact(t)) for (t, u) in zip(sol.u[1].t, sol.u[1].u))
    end
    for i in 1:3
        @test log2(errors[i] / errors[i + 1]) ≈ order atol = 0.2
    end
end
