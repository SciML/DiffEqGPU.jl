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

# Whether the state at the event rounds to the far side of the root depends on the last bits of
# the solution, so many nearby drop heights are solved.
fall(u, p, t) = SVector(u[2], -oftype(u[2], 10))
height(u, t, integrator) = u[1]
bounce!(integrator) = integrator.u = SVector(integrator.u[1], -integrator.u[2])
bounce = ContinuousCallback(height, bounce!; save_positions = (false, false))

@testset "Equal callbacks bounce once, $(nameof(typeof(alg))), adaptive = $adaptive" for alg in
        (GPUTsit5(), GPUVern7(), GPUVern9()), adaptive in (false, true)

    heights = range(45.0f0, 45.5f0; length = 5000)
    tf = 9.5f0
    prob = ODEProblem{false}(fall, SVector(45.0f0, 0.0f0), (0.0f0, tf))
    sol = solve(
        EnsembleProblem(
            prob; safetycopy = false,
            prob_func = (prob, ctx) -> remake(prob, u0 = SVector(heights[ctx.sim_id], 0.0f0))
        ),
        alg, EnsembleGPUKernel(backend, 0.0);
        trajectories = length(heights), adaptive, dt = 0.1f0, merge_callbacks = true,
        callback = CallbackSet(bounce, bounce), save_everystep = false
    )
    errors = map(heights, sol.u) do h, trajectory
        fall_time = sqrt(Float64(h) / 5)
        since_top = mod(tf + fall_time, 2 * fall_time) - fall_time
        abs(trajectory.u[end][1] - (h - 5 * since_top^2))
    end
    # An undone or missed bounce changes the final height by more than 10.
    @test maximum(errors) < 0.1
end

vector_callback = VectorContinuousCallback(
    (out, u, t, integrator) -> (out[1] = u[1] - 1; nothing),
    (integrator, idx) -> nothing, 1; save_positions = (false, false)
)

@testset "VectorContinuousCallback is refused, $(nameof(typeof(callback)))" for callback in
    (vector_callback, CallbackSet(vector_callback, bounce))

    prob = ODEProblem{false}(drift, SVector(0.0f0, 0.0f0), (0.0f0, 3.0f0))
    @test_throws ArgumentError solve(
        EnsembleProblem(prob, safetycopy = false), GPUTsit5(), EnsembleGPUKernel(backend, 0.0);
        trajectories = 2, dt = 0.07f0, callback, merge_callbacks = true, save_everystep = false
    )
end
