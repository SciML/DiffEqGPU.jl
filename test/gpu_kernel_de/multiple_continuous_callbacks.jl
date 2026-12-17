using DiffEqGPU, StaticArrays, SciMLBase, Test

include("../utils.jl")

drift(u, p, t) = SVector(one(eltype(u)), zero(eltype(u)))
first_condition(u, t, integrator) = u[1] - 1
second_condition(u, t, integrator) = u[1] - 2
first_affect!(integrator) = integrator.u = integrator.u + SVector(0, 1)
second_affect!(integrator) = integrator.u = integrator.u + SVector(0, 10)
distinct = CallbackSet(
    ContinuousCallback(first_condition, first_affect!; save_positions = (false, false)),
    ContinuousCallback(second_condition, second_affect!; save_positions = (false, false))
)

@testset "Each event runs its own callback, adaptive = $adaptive" for adaptive in (false, true)
    prob = ODEProblem{false}(drift, SVector(0.0f0, 0.0f0), (0.0f0, 3.0f0))
    sol = solve(
        EnsembleProblem(prob, safetycopy = false), GPUTsit5(), EnsembleGPUKernel(backend, 0.0);
        trajectories = 2, adaptive, dt = 0.07f0, callback = distinct, merge_callbacks = true,
        save_everystep = false
    )
    @test all(trajectory -> trajectory.u[end][2] == 11, sol.u)
end
