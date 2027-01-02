function rk4_lorenz_ref(rho, u0, t0, t1, nsteps)
    h = (t1 - t0) / nsteps
    f(u) = SVector(
        10.0 * (u[2] - u[1]),
        rho * u[1] - u[2] - u[1] * u[3],
        u[1] * u[2] - (8.0 / 3.0) * u[3]
    )
    u = u0
    for _ in 1:nsteps
        k1 = f(u)
        k2 = f(u + 0.5 * h * k1)
        k3 = f(u + 0.5 * h * k2)
        k4 = f(u + h * k3)
        u = u + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    end
    return u
end

@testset "No-op callback at a tstop" begin
    rhos = collect(range(0.0f0, 21.0f0; length = 32))
    prob = ODEProblem{false}(
        lorenz_soa, SVector(1.0f0, 0.0f0, 0.0f0), (0.0f0, 1.0f0), SVector(21.0f0)
    )
    aos_probs = adapt(
        soa_backend,
        [DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(rho))) for rho in rhos]
    )
    ps = adapt(soa_backend, rhos)
    callback = CallbackSet(
        DiffEqGPU.GPUDiscreteCallback((u, t, integ) -> t == 0.5f0, integ -> nothing)
    )
    options = (;
        dt = 0.01f0, reltol = 1.0f-5, abstol = 1.0f-8,
        save_everystep = false, save_start = false, callback, tstops = Float32[0.5],
    )
    refs = [
        SVector{3, Float32}(
            rk4_lorenz_ref(
                Float64(rho),
                rk4_lorenz_ref(Float64(rho), SVector(1.0, 0.0, 0.0), 0.0, 0.5, 1000),
                0.5, 1.0, 1000
            )
        ) for rho in rhos
    ]
    for alg in (GPUTsit5(), GPUTsit5IController())
        ts_aos, aos = DiffEqGPU.vectorized_asolve(aos_probs, prob, alg; options...)
        ts_soa, soa = DiffEqGPU.vectorized_asolve(prob, alg; ps, options...)
        @test Array(ts_aos)[end, :] == fill(1.0f0, length(rhos))
        @test Array(ts_soa) == fill(1.0f0, length(rhos))
        aos_final = Array(aos)[end, :]
        soa_final = Array(soa)
        ref_rtol = alg isa GPUTsit5 ? 5.0f-5 : 2.0f-4
        for i in eachindex(rhos)
            u_soa = SVector{3}(soa_final[i, 1], soa_final[i, 2], soa_final[i, 3])
            @test u_soa ≈ aos_final[i] rtol = 1.0f-6
            @test aos_final[i] ≈ refs[i] rtol = ref_rtol
            @test u_soa ≈ refs[i] rtol = ref_rtol
        end
    end
end

@testset "Callback single increment at a tstop" begin
    f_inc(u, p, t) = SVector(p[1] * u[1], zero(eltype(u)))
    rates = collect(range(-0.5f0, 0.5f0; length = 16))
    prob = ODEProblem{false}(
        f_inc, SVector(1.0f0, 0.0f0), (0.0f0, 1.0f0), SVector(rates[1])
    )
    aos_probs = adapt(
        soa_backend,
        [DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(r))) for r in rates]
    )
    ps = adapt(soa_backend, rates)
    callback = CallbackSet(
        DiffEqGPU.GPUDiscreteCallback(
            (u, t, integ) -> t == 0.5f0,
            integ -> (integ.u = SVector(integ.u[1], integ.u[2] + 1.0f0))
        )
    )
    options = (;
        dt = 0.01f0, reltol = 1.0f-5, abstol = 1.0f-8,
        save_everystep = false, save_start = false, callback, tstops = Float32[0.5],
    )
    for alg in (GPUTsit5(), GPUTsit5IController())
        ts_aos, aos = DiffEqGPU.vectorized_asolve(aos_probs, prob, alg; options...)
        ts_soa, soa = DiffEqGPU.vectorized_asolve(prob, alg; ps, options...)
        @test Array(ts_aos)[end, :] == fill(1.0f0, length(rates))
        @test Array(ts_soa) == fill(1.0f0, length(rates))
        aos_final = Array(aos)[end, :]
        soa_final = Array(soa)
        for (i, r) in enumerate(rates)
            u_soa = SVector{2}(soa_final[i, 1], soa_final[i, 2])
            @test aos_final[i][2] == 1.0f0
            @test u_soa[2] == 1.0f0
            @test aos_final[i][1] ≈ exp(r) rtol = 2.0f-5
            @test u_soa[1] ≈ exp(r) rtol = 2.0f-5
            @test u_soa ≈ aos_final[i] rtol = 1.0f-6
        end
    end
end

@testset "No-op callback at tstop layout sensitivity" begin
    rhos = collect(range(0.0f0, 32.0f0; length = 128))
    prob = ODEProblem{false}(
        lorenz_soa, SVector(1.0f0, 0.0f0, 0.0f0), (0.0f0, 4.0f0), SVector(rhos[1])
    )
    aos_probs = adapt(
        soa_backend,
        [DiffEqGPU.make_prob_compatible(remake(prob; p = SVector(rho))) for rho in rhos]
    )
    ps = adapt(soa_backend, rhos)
    callback = CallbackSet(
        DiffEqGPU.GPUDiscreteCallback((u, t, integ) -> t == 0.35f0, integ -> nothing)
    )
    options = (;
        dt = 0.01f0, reltol = 1.0f-6, abstol = 1.0f-9,
        save_everystep = false, save_start = false, callback, tstops = Float32[0.35],
    )
    ts_aos, aos = DiffEqGPU.vectorized_asolve(aos_probs, prob, GPUTsit5(); options...)
    ts_soa, soa = DiffEqGPU.vectorized_asolve(prob, GPUTsit5(); ps, options...)
    idx = 90
    rho = rhos[idx]
    ref = SVector{3, Float32}(
        rk4_lorenz_ref(
            Float64(rho),
            rk4_lorenz_ref(Float64(rho), SVector(1.0, 0.0, 0.0), 0.0, 0.35, 1000),
            0.35, 4.0, 4000
        )
    )
    aos_final = Array(aos)[end, :]
    soa_final = Array(soa)
    u_soa = SVector{3}(soa_final[idx, 1], soa_final[idx, 2], soa_final[idx, 3])
    @test Array(ts_aos)[end, idx] == 4.0f0
    @test Array(ts_soa)[idx] == 4.0f0
    @test u_soa ≈ aos_final[idx] rtol = 1.0f-6
    @test aos_final[idx] ≈ ref rtol = 5.0f-5
    @test u_soa ≈ ref rtol = 5.0f-5
end
