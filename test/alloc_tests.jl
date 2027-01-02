# DiffEqGPU Allocation Tests
# These tests verify that critical inner-loop functions do not allocate

using Test
using StaticArrays
using DiffEqGPU
using AllocCheck: check_allocs
using SciMLBase: CallbackSet

# @allocated must be evaluated inside a function: measured at top-level scope,
# older Julia versions also count boxing the measured call's result.

# Test Lorenz system for allocation tests
function lorenz(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du1 = σ * (u[2] - u[1])
    du2 = u[1] * (ρ - u[3]) - u[2]
    du3 = u[1] * u[2] - β * u[3]
    return SVector{3}(du1, du2, du3)
end

falling_ball(u, p, t) = SVector(u[2], -10.0f0)
ball_height(u, t, integrator) = u[1]
ball_below_floor(u, t, integrator) = u[1] + 1.0f0
bounce_ball!(integrator) = integrator.u = SVector(integrator.u[1], -integrator.u[2])

# Construct the integrator inside the checked call so AllocCheck sees its allocation site.
function vern_callback_step(alg, u0, dt, callbacks, ts, us, ::Val{adaptive}) where {adaptive}
    integrator = if adaptive
        DiffEqGPU.init(
            alg, falling_ball, false, u0, 0.0f0, 1.0f0, dt, nothing, 1.0f-6, 1.0f-6,
            DiffEqGPU.diffeqgpunorm, nothing, callbacks, nothing
        )
    else
        DiffEqGPU.init(alg, falling_ball, false, u0, 0.0f0, dt, nothing, nothing, callbacks, false, nothing)
    end
    DiffEqGPU.step!(integrator, ts, us)
    return integrator.u
end

function tsit5_adaptive_step(alg, u0, p, dt, callbacks, ts, us)
    integrator = DiffEqGPU.init(
        alg, lorenz, false, u0, 0.0f0, 1.0f0, dt, p, 1.0f-8, 1.0f-5,
        DiffEqGPU.diffeqgpunorm, nothing, callbacks, nothing
    )
    DiffEqGPU.step!(integrator, ts, us)
    return integrator.u
end

@testset "Allocation Tests" begin
    @testset "Tsit5 Float32 helpers and adaptive step do not allocate" begin
        u = SVector(1.0f0, 0.0f0, 0.0f0)
        rate = SVector(0.0f0, 10.0f0, 0.0f0)
        p = SVector(10.0f0, 28.0f0, 8.0f0 / 3.0f0)
        @test isempty(check_allocs(DiffEqGPU._tsit5_stage_state, typeof((u, 0.01f0, rate))))
        @test isempty(
            check_allocs(
                DiffEqGPU._tsit5_lincomb,
                typeof((0.1f0, rate, 0.2f0, rate, 0.3f0, rate, 0.4f0, rate, 0.5f0, rate, 0.6f0, rate))
            )
        )
        @test isempty(check_allocs(DiffEqGPU._tsit5_err_scale, typeof((u, 1.0f-5, 1.0f-8))))
        ts = Float32[]
        us = typeof(u)[]
        callbacks = CallbackSet(nothing)
        for alg in (GPUTsit5(), GPUTsit5IController())
            args = (alg, u, p, 0.01f0, callbacks, ts, us)
            @test isempty(check_allocs(tsit5_adaptive_step, typeof(args)))
        end
    end

    @testset "Vern callback step does not allocate" begin
        callbacks = CallbackSet(
            DiffEqGPU.GPUContinuousCallback(ball_height, bounce_ball!),
            DiffEqGPU.GPUContinuousCallback(ball_below_floor, bounce_ball!)
        )
        u0 = SVector(1.0f0, -4.0f0)
        ts = Float32[]
        us = typeof(u0)[]
        @testset "$(nameof(typeof(alg))), adaptive = $adaptive" for alg in
                (GPUVern7(), GPUVern9()), adaptive in (false, true)
            args = (alg, u0, 0.5f0, callbacks, ts, us, Val(adaptive))
            @test last(vern_callback_step(args...)) > 0
            @test isempty(check_allocs(vern_callback_step, typeof(args)))
        end
    end

    @testset "User-defined function should not allocate with SVector" begin
        u = @SVector [1.0f0, 0.0f0, 0.0f0]
        p = @SVector [10.0f0, 28.0f0, 8.0f0 / 3.0f0]
        t = 0.0f0

        # Warmup
        measure() = @allocated lorenz(u, p, t)
        measure()

        # Test allocations
        @test measure() == 0
    end

    @testset "make_prob_compatible should be low allocation" begin
        using OrdinaryDiffEq

        u0 = @SVector [1.0f0, 0.0f0, 0.0f0]
        tspan = (0.0f0, 10.0f0)
        p = @SVector [10.0f0, 28.0f0, 8.0f0 / 3.0f0]
        prob = ODEProblem{false}(lorenz, u0, tspan, p)

        # Warmup
        measure() = @allocated DiffEqGPU.make_prob_compatible(prob)
        measure()

        # Test - some allocations are expected for problem conversion
        # Should be reasonably low (less than 1KB)
        @test measure() < 1024
    end

    @testset "diffeqgpunorm should not allocate for SVector" begin
        u = @SVector [1.0f0, 2.0f0, 3.0f0]
        t = 0.0f0

        # Warmup
        measure() = @allocated DiffEqGPU.diffeqgpunorm(u, t)
        measure()

        # Test allocations
        @test measure() == 0
    end

    @testset "diffeqgpunorm should not allocate for scalars" begin
        u = 3.14f0
        t = 0.0f0

        # Warmup
        measure() = @allocated DiffEqGPU.diffeqgpunorm(u, t)
        measure()

        # Test allocations
        @test measure() == 0
    end
end
