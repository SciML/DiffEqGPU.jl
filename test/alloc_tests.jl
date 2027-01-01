# DiffEqGPU Allocation Tests
# These tests verify that critical inner-loop functions do not allocate

using Test
using StaticArrays
using DiffEqGPU
using AllocCheck: check_allocs
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal
using SciMLBase: CallbackSet, ODEFunction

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

@testset "Allocation Tests" begin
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

    @testset "Static value and Jacobian do not allocate" begin
        residual(u) = SA[2u[1] + 3u[2], 5u[1] + 7u[2]]
        u = SA[1.0f0, 2.0f0]
        value, jacobian = @inferred DiffEqGPU._static_value_and_jacobian(residual, u)
        @test value == SA[8.0f0, 19.0f0]
        @test jacobian == SA[2.0f0 3.0f0; 5.0f0 7.0f0]
        @test isempty(check_allocs(DiffEqGPU._static_value_and_jacobian, Tuple{typeof(residual), typeof(u)}))
    end

    @testset "Stiff Jacobian with $N states" for N in (16, 32)
        f = ODEFunction{false}((u, p, t) -> -p .* u)
        p = SVector{N, Float32}(ntuple(i -> i / Float32(N), Val(N)))
        args = (GPURodas4(), f, one.(p), p, 0.0f0)
        value, jacobian = @inferred DiffEqGPU._value_and_jacobian(args...)
        @test value === -p
        @test jacobian isa SMatrix{N, N, Float32, N * N}
        @test jacobian == Diagonal(-p)
        @test isempty(check_allocs(DiffEqGPU._value_and_jacobian, typeof(args)))
    end

    @testset "Single RHS evaluation with nested ForwardDiff" begin
        calls = Ref(0)
        function nested(u, p, t)
            calls[] += 1
            dx = ForwardDiff.derivative(z -> z^3 + z * u[1], u[1])
            return SA[dx, u[1] * u[2]]
        end
        value, jacobian = @inferred DiffEqGPU._value_and_jacobian(
            GPURodas4(), ODEFunction{false}(nested), SA[2.0f0, 3.0f0], nothing, 0.0f0
        )
        @test calls[] == 1
        @test value == SA[14.0f0, 6.0f0]
        @test jacobian == SA[13.0f0 0.0f0; 3.0f0 2.0f0]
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
