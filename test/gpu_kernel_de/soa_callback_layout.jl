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
    _, aos = DiffEqGPU.vectorized_asolve(aos_probs, prob, GPUTsit5(); options...)
    _, soa = DiffEqGPU.vectorized_asolve(prob, GPUTsit5(); ps, options...)
    aos_final = Array(aos)[end, :]
    soa_final = Array(soa)
    for i in eachindex(rhos)
        @test SVector{3}(soa_final[i, 1], soa_final[i, 2], soa_final[i, 3]) ≈ aos_final[i] rtol = 1.0f-6
    end
end
