using DiffEqGPU, StaticArrays, SciMLBase, Test

include("../utils.jl")

# The condition changes sign immediately after the tstop, so root finding in the step that
# starts there brackets the event between the tstop and the next floating-point number.
constant(u, p, t) = zero(u)
constant_jac(u, p, t) = zero(SMatrix{2, 2, eltype(u)})
crossed(u, t, integrator) = t > integrator.p[1] || u[1] > 0 ? one(t) : -one(t)
count_event!(integrator) = integrator.u = integrator.u + SVector(1, 0)
count_stop!(integrator) = integrator.u = integrator.u + SVector(0, 1)
cb = CallbackSet(
    ContinuousCallback(crossed, count_event!; save_positions = (false, false)),
    DiscreteCallback(
        (u, t, integrator) -> t == integrator.p[1], count_stop!;
        save_positions = (false, false)
    )
)

@testset "DiscreteCallback at a tstop runs once before an event" begin
    algs = (
        GPUTsit5(), GPUVern7(), GPUVern9(), GPURosenbrock23(), GPURodas3(), GPURodas4(), GPURodas42(), GPURodas5P(),
        GPUKvaerno3(), GPUKvaerno5(),
    )
    @testset "$(nameof(typeof(alg))), $T, adaptive = $adaptive" for alg in algs,
            T in (Float32, Float64), adaptive in (false, true)

        tstop = T(1.05)
        prob = ODEProblem{false}(
            ODEFunction{false}(constant, jac = constant_jac, tgrad = constant),
            zero(SVector{2, T}), (zero(T), T(2)), SVector(tstop)
        )
        sol = solve(
            EnsembleProblem(prob, safetycopy = false), alg, EnsembleGPUKernel(backend, 0.0);
            trajectories = 2, adaptive, dt = T(0.3), tstops = [tstop], saveat = [T(2)],
            callback = cb, merge_callbacks = true
        )
        for trajectory in sol.u
            events, stops = trajectory.u[end]
            @test events == 1
            @test stops == 1
        end
    end
end
