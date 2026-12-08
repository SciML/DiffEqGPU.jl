using DiffEqGPU, KernelAbstractions, SciMLBase, StaticArrays, Test

function final_state(f, tspan, alg; kwargs...)
    prob = ODEProblem{false}(f, SVector(1.0), tspan)
    sol = solve(
        EnsembleProblem(prob), alg, EnsembleGPUKernel(CPU(), 0.0);
        trajectories = 2, save_everystep = false, kwargs...
    )
    return sol.u[1].u[end][1]
end

@testset "Kvaerno stage times" begin
    @testset "$(nameof(typeof(alg)))" for (alg, order) in ((GPUKvaerno3(), 3), (GPUKvaerno5(), 5))
        # u(t) = 1 / (1 + t^2)
        nonautonomous(u, p, t) = SVector(-2t * u[1]^2)
        errors = map((8, 16, 32, 64)) do n
            abs(final_state(nonautonomous, (0.0, 1.0), alg; adaptive = false, dt = 1 / n) - 0.5)
        end
        for i in 1:3
            @test log2(errors[i] / errors[i + 1]) ≈ order atol = 0.2
        end

        # u(t) = 1 / (1 + t). The tstops only shorten steps, so they cannot increase the error.
        autonomous(u, p, t) = SVector(-u[1]^2)
        error_without, error_with = map((Float64[], [0.3, 0.5])) do tstops
            u = final_state(autonomous, (0.0, 1.0), alg; adaptive = false, dt = 1 / 8, tstops)
            abs(u - 0.5)
        end
        @test error_with <= error_without

        # u(t) = 1 + sin(t)
        forced(u, p, t) = SVector(cos(t))
        u = final_state(
            forced, (0.0, 1.0), alg; adaptive = true, dt = 0.01, abstol = 1.0e-10, reltol = 1.0e-10
        )
        @test u ≈ 1 + sin(1.0) atol = 1.0e-9
    end
end
