using DiffEqGPU, StaticArrays, SciMLBase, Test

include("../utils.jl")

# A ball dropped from 5 with g = 10 bounces elastically at t = 1. Every solver steps this
# quadratic motion exactly, up to rounding.
fall(u, p, t) = SVector{2}(u[2], -p[1])
fall_jac(u, p, t) = SMatrix{2, 2, eltype(u)}(0, 0, 1, 0)
fall_tgrad(u, p, t) = zero(u)
bounce!(integrator) = integrator.u = SVector(integrator.u[1], -integrator.u[2])

prob = ODEProblem{false}(
    ODEFunction{false}(fall, jac = fall_jac, tgrad = fall_tgrad),
    SVector(5.0, 0.0), (0.0, 1.5), SVector(10.0)
)
cb = ContinuousCallback((u, t, integrator) -> u[1], bounce!; save_positions = (false, false))

# The tstop shortens the step that starts at 0.9 from 0.3 to 0.12. That step contains the
# first saveat point and the bounce. The second saveat point ends the next, full step.
cases = [
    ("no callback", (;), [0.97, 1.32], [SVector(0.2955, -9.7), SVector(-3.712, -13.2)]),
    (
        "event in the shortened step", (; callback = cb, merge_callbacks = true),
        [0.97, 1.3], [SVector(0.2955, -9.7), SVector(2.55, 7.0)],
    ),
]

# The dense output of the fixed-step Kvaerno solvers has an error of up to
# 4/27 * g * h^2 = 0.02 in this step of size h = 0.12, which also shifts the bounce.
# Interpolating with the unshortened step size gives errors above 0.4.
algs = [
    GPUTsit5() => 1.0e-8, GPUVern7() => 1.0e-8, GPUVern9() => 1.0e-8,
    GPURosenbrock23() => 1.0e-8, GPURodas3() => 1.0e-8, GPURodas4() => 1.0e-8, GPURodas42() => 1.0e-8, GPURodas5P() => 1.0e-8,
    GPUKvaerno3() => 0.05, GPUKvaerno5() => 0.05,
]

@testset "saveat in a step shortened by a tstop" begin
    @testset "$(nameof(typeof(alg))), $name" for (alg, atol) in algs,
            (name, kwargs, saveat, exact) in cases

        sol = solve(
            EnsembleProblem(prob, safetycopy = false), alg, EnsembleGPUKernel(backend);
            trajectories = 2, adaptive = false, dt = 0.3, tstops = [1.02], saveat, kwargs...
        )
        for trajectory in sol.u
            @test trajectory.t == saveat
            @test all(isapprox.(trajectory.u, exact; atol))
        end
    end
end
