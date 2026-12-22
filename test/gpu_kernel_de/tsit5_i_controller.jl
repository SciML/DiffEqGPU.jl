function controller_integrator(alg, rhs, ::Type{T}; qold = T(1.0e-4)) where {T}
    integ = DiffEqGPU.init(
        alg, rhs, false, SVector(one(T)), zero(T), T(10), T(0.5),
        nothing, T(1.0e-10), T(1.0e-8), nothing, nothing, CallbackSet(), nothing
    )
    integ.qold = qold
    return integ
end

@testset "I-controller convergence beyond Lorenz ($T)" for T in
    (GROUP in ("CPU", "CUDA", "AMDGPU") ? (Float32, Float64) : (Float32,))
    # The slow decay component reaches Float32 roundoff before the tighter tolerance.
    # Keep the coarse solve above that floor so the error-ratio check measures convergence.
    tolerances = T === Float64 ? (T(1.0e-4), T(1.0e-8)) : (T(1.0e-2), T(1.0e-5))
    cases = (
        ((u, p, t) -> SVector(10 * u[2], -10 * u[1]), SVector(one(T), zero(T)), T(10), SVector(cos(T(100)), -sin(T(100)))),
        ((u, p, t) -> SVector(-u[1], -100 * u[2]), SVector(one(T), one(T)), one(T), SVector(exp(-one(T)), exp(T(-100)))),
    )
    for (rhs, u0, tf, exact) in cases
        prob = ODEProblem{false}(rhs, u0, (zero(T), tf))
        errors = map(tolerances) do tol
            sol = solve(
                EnsembleProblem(prob), GPUTsit5IController(), EnsembleGPUKernel(backend, 0.0);
                trajectories = 2, adaptive = true, dt = T(0.1),
                abstol = tol / T(1000), reltol = tol, save_everystep = false
            )
            maximum(abs.(sol.u[1].u[end] - exact))
        end
        @test errors[2] < errors[1] / 10
        @test errors[2] < (T === Float64 ? 1.0e-5 : 1.0e-3)
    end
end

@testset "Tsit5 controller step response ($T)" for T in (Float32, Float64)
    for (alg, growth) in ((GPUTsit5(), T(9)), (GPUTsit5IController(), T(5)))
        integ = controller_integrator(alg, (u, p, t) -> zero(u), T)
        initial_dt = integ.dtnew
        DiffEqGPU.step!(integ, nothing, nothing)
        @test integ.dt == initial_dt
        @test integ.dtnew ≈ growth * initial_dt
    end

    for alg in (GPUTsit5(), GPUTsit5IController())
        first_history = controller_integrator(alg, (u, p, t) -> u, T; qold = T(0.01))
        second_history = controller_integrator(alg, (u, p, t) -> u, T; qold = one(T))
        DiffEqGPU.step!(first_history, nothing, nothing)
        DiffEqGPU.step!(second_history, nothing, nothing)
        @test first_history.dt < T(0.5)
        @test first_history.u ≈ SVector(exp(first_history.t))
        if alg isa GPUTsit5IController
            @test first_history.dtnew == second_history.dtnew
            @test T(0.2) <= first_history.dtnew / first_history.dt <= T(5)
        else
            @test first_history.dtnew != second_history.dtnew
        end
    end
end

@testset "Tsit5 fixed-step equivalence" begin
    rhs(u, p, t) = SVector(10 * (u[2] - u[1]), u[1] * (28 - u[3]) - u[2], u[1] * u[2] - (8.0f0 / 3.0f0) * u[3])
    prob = ODEProblem{false}(rhs, SVector(1.0f0, 0.0f0, 0.0f0), (0.0f0, 1.0f0))
    ensemble = EnsembleProblem(prob)
    results = map((GPUTsit5(), GPUTsit5IController())) do alg
        solve(
            ensemble, alg, EnsembleGPUKernel(backend, 0.0);
            trajectories = 2, adaptive = false, dt = 0.01f0, saveat = Float32[0, 0.5, 1]
        )
    end
    @test all(results[1].u[i].u == results[2].u[i].u for i in 1:2)
    @test_throws ArgumentError solve(
        ensemble, GPUTsit5IController(), EnsembleGPUKernel(backend, 0.5);
        trajectories = 2, adaptive = true, dt = 0.01f0
    )
end

@testset "I-controller history factor is exactly one ($T)" for T in (Float32, Float64)
    for qold in (T(1.0e-4), T(0.3), one(T), T(7), floatmax(T), T(Inf), T(NaN))
        @test DiffEqGPU._qold_factor(GPUTsit5IController(), qold, zero(T)) === qold^zero(T)
        @test DiffEqGPU._qold_factor(GPUTsit5(), qold, T(0.08)) ===
            DiffEqGPU._controller_pow(qold, T(0.08))
    end
end

@testset "Controller power ($T)" for T in (Float32, Float64)
    for y in (T(0.08), T(1 / 7), T(0.2), T(0.35)),
            x in (T(1.0e-30), T(1.0e-4), T(0.3), one(T), T(7), T(1.0e30), floatmax(Float32))
        # For the controller exponents (7/(10k), 2/(5k), 1/5 for orders k = 2:9), `fastpower`
        # has relative error below 3.4e-5 over the normal Float32 range.
        @test DiffEqGPU._controller_pow(x, y) ≈ x^y rtol = 1.0e-4
    end
    outside = (zero(T), nextfloat(zero(T)), prevfloat(T(floatmin(Float32))), T(Inf), T(NaN))
    outside = T === Float64 ? (outside..., 1.0e-300, 1.0e300, floatmax(T)) : outside
    for y in (T(0.08), T(0.2)), x in outside
        @test DiffEqGPU._controller_pow(x, y) === x^y
    end
end

@testset "Step controller power ($T)" for T in (Float32, Float64)
    for y in (T(0.08), T(0.14), T(0.2)),
            x in (T(1.0e-30), T(1.0e-4), T(0.3), one(T), T(7), T(1.0e30), floatmax(Float32))
        @test DiffEqGPU._step_controller_pow(x, y) === DiffEqGPU._controller_pow(x, y)
    end
    @test DiffEqGPU._step_controller_pow(zero(T), T(0.14)) === zero(T)
    @test DiffEqGPU._step_controller_pow(T(Inf), T(0.14)) === T(Inf)
    @test isnan(DiffEqGPU._step_controller_pow(T(NaN), T(0.14)))
    if T === Float64
        # Sub-Float32-min and super-Float32-max positive values clamp safely without calling `pow`
        @test DiffEqGPU._step_controller_pow(1.0e-300, 0.14) < 1.0e-4
        @test DiffEqGPU._step_controller_pow(1.0e300, 0.14) > 1.0e3
    end
end

@testset "DtLessThanMin retcode ($T)" for T in (Float32, Float64)
    integ = DiffEqGPU.init(
        GPUTsit5(), (u, p, t) -> u, false, SVector(one(T)), zero(T), one(T), T(1.0e-15),
        nothing, T(1.0e-9), T(1.0e-6), nothing, nothing, CallbackSet(nothing), nothing
    )
    saved = DiffEqGPU.step!(integ, nothing, nothing)
    @test saved == false
    @test integ.retcode == SciMLBase.ReturnCode.DtLessThanMin
end

@testset "vectorized_solve/asolve save_start=false ($T)" for T in
    (GROUP in ("CPU", "CUDA", "AMDGPU") ? (Float32, Float64) : (Float32,))
    rhs(u, p, t) = SVector(p[1] * (u[2] - u[1]), u[1] * (p[2] - u[3]) - u[2], u[1] * u[2] - p[3] * u[3])
    prob = ODEProblem{false}(rhs, SVector(T(1), T(0), T(0)), (zero(T), one(T)), SVector(T(10), T(28), T(8 / 3)))
    probs = DiffEqGPU.adapt(backend, [DiffEqGPU.make_prob_compatible(prob) for _ in 1:4])

    for alg in (GPUTsit5(), GPUTsit5IController())
        ts2, us2 = DiffEqGPU.vectorized_asolve(
            probs, prob, alg; dt = T(0.01), abstol = T(1.0e-6), reltol = T(1.0e-4),
            save_everystep = false, save_start = true
        )
        ts1, us1 = DiffEqGPU.vectorized_asolve(
            probs, prob, alg; dt = T(0.01), abstol = T(1.0e-6), reltol = T(1.0e-4),
            save_everystep = false, save_start = false
        )
        @test size(ts1) == (1, 4)
        @test size(us1) == (1, 4)
        @test Array(ts1)[1, :] == Array(ts2)[2, :]
        @test Array(us1)[1, :] == Array(us2)[2, :]

        tsf2, usf2 = DiffEqGPU.vectorized_solve(
            probs, prob, alg; dt = T(0.1), save_everystep = false, save_start = true
        )
        tsf1, usf1 = DiffEqGPU.vectorized_solve(
            probs, prob, alg; dt = T(0.1), save_everystep = false, save_start = false
        )
        @test size(tsf1) == (1, 4)
        @test size(usf1) == (1, 4)
        @test Array(tsf1)[1, :] == Array(tsf2)[2, :]
        @test Array(usf1)[1, :] == Array(usf2)[2, :]
    end
end
