using DiffEqGPU, SciMLBase, StaticArrays, Adapt, KernelAbstractions, ForwardDiff, Test

const soa_backend = if get(ENV, "GROUP", "CPU") == "CUDA"
    using CUDA
    CUDA.CUDABackend()
else
    KernelAbstractions.CPU()
end

function lorenz_soa(u, p, t)
    T = eltype(u)
    return SVector(
        T(10) * (u[2] - u[1]),
        p[1] * u[1] - u[2] - u[1] * u[3],
        u[1] * u[2] - T(8 / 3) * u[3]
    )
end

function lorenz3_soa(u, p, t)
    return SVector(
        p[1] * (u[2] - u[1]),
        u[1] * (p[2] - u[3]) - u[2],
        u[1] * u[2] - p[3] * u[3]
    )
end

@testset "SoA vectorized_solve and vectorized_asolve" begin
    n = 32
    T = Float32
    u0 = SVector{3, T}(1, 0, 0)
    tspan = (zero(T), one(T))
    rhos = collect(range(zero(T), T(21); length = n))
    prob = ODEProblem{false}(lorenz_soa, u0, tspan, SVector{1, T}(21))

    aos_probs = adapt(
        soa_backend,
        [DiffEqGPU.make_prob_compatible(remake(prob; p = SVector{1, T}(r))) for r in rhos]
    )
    ps_vec = adapt(soa_backend, rhos)
    u0s_mat = adapt(soa_backend, repeat(reshape(T[1, 0, 0], 1, 3), n, 1))

    # 1. ps-only 1D vector with save_start=false and save_start=true
    for alg in (GPUTsit5(), GPUTsit5IController())
        ts_aos, us_aos = DiffEqGPU.vectorized_asolve(
            aos_probs, prob, alg; dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8),
            save_everystep = false, save_start = false
        )
        ts_soa, us_soa = DiffEqGPU.vectorized_asolve(
            prob, alg; ps = ps_vec, dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8),
            save_everystep = false, save_start = false
        )
        @test size(ts_soa) == (n,)
        @test size(us_soa) == (n, 3)
        @test Array(ts_soa) ≈ Array(ts_aos)[end, :]
        ua = Array(us_aos)[end, :]
        us_h = Array(us_soa)
        for i in 1:n
            @test SVector{3, T}(us_h[i, 1], us_h[i, 2], us_h[i, 3]) ≈ ua[i] rtol = T(1.0e-6)
        end

        ts_aos2, us_aos2 = DiffEqGPU.vectorized_asolve(
            aos_probs, prob, alg; dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8),
            save_everystep = false, save_start = true
        )
        ts_soa2, us_soa2 = DiffEqGPU.vectorized_asolve(
            prob, alg; ps = ps_vec, dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8),
            save_everystep = false, save_start = true
        )
        @test size(ts_soa2) == (n, 2)
        @test size(us_soa2) == (n, 3, 2)
        @test Array(ts_soa2) ≈ permutedims(Array(ts_aos2))
        ua2 = Array(us_aos2)
        us_h2 = Array(us_soa2)
        for i in 1:n, k in 1:2
            @test SVector{3, T}(us_h2[i, 1, k], us_h2[i, 2, k], us_h2[i, 3, k]) ≈ ua2[k, i] rtol = T(1.0e-6)
        end
    end

    # 2. Both u0s and ps (2D parameter matrix), fixed and adaptive
    p3_mat = hcat(fill(T(10), n), rhos, fill(T(8 / 3), n))
    prob3 = ODEProblem{false}(lorenz3_soa, u0, tspan, SVector{3, T}(10, 28, 8 / 3))
    aos3 = adapt(
        soa_backend,
        [
            DiffEqGPU.make_prob_compatible(
                remake(
                    prob3;
                    u0 = SVector{3, T}(u0_row[1], u0_row[2], u0_row[3]),
                    p = SVector{3, T}(p3_mat[i, 1], p3_mat[i, 2], p3_mat[i, 3])
                )
            ) for (i, u0_row) in enumerate(eachrow(Array(u0s_mat)))
        ]
    )
    ps3_dev = adapt(soa_backend, p3_mat)
    ts_f_aos, us_f_aos = DiffEqGPU.vectorized_solve(
        aos3, prob3, GPUTsit5(); dt = T(0.01), save_everystep = false, save_start = false
    )
    ts_f_soa, us_f_soa = DiffEqGPU.vectorized_solve(
        prob3, GPUTsit5(); u0s = u0s_mat, ps = ps3_dev, dt = T(0.01),
        save_everystep = false, save_start = false
    )
    @test size(ts_f_soa) == (n,)
    @test size(us_f_soa) == (n, 3)
    @test Array(ts_f_soa) ≈ Array(ts_f_aos)[end, :]
    ufa = Array(us_f_aos)[end, :]
    ufs = Array(us_f_soa)
    for i in 1:n
        @test SVector{3, T}(ufs[i, 1], ufs[i, 2], ufs[i, 3]) ≈ ufa[i] rtol = T(1.0e-6)
    end

    # 3. u0s-only and saveat
    saveat = range(zero(T), one(T); length = 6)
    ts_sv_aos, us_sv_aos = DiffEqGPU.vectorized_asolve(
        adapt(
            soa_backend,
            [
                DiffEqGPU.make_prob_compatible(remake(prob; u0 = SVector{3, T}(1 + T(i) / 100, 0, 0)))
                    for i in 1:n
            ]
        ),
        prob, GPUTsit5(); dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8), saveat
    )
    u0s_var = adapt(soa_backend, hcat(T[1 + T(i) / 100 for i in 1:n], zeros(T, n), zeros(T, n)))
    ts_sv_soa, us_sv_soa = DiffEqGPU.vectorized_asolve(
        prob, GPUTsit5(); u0s = u0s_var, dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8), saveat
    )
    @test size(ts_sv_soa) == (n, length(saveat))
    @test size(us_sv_soa) == (n, 3, length(saveat))
    @test Array(ts_sv_soa) ≈ permutedims(Array(ts_sv_aos))
    usva = Array(us_sv_aos)
    usvs = Array(us_sv_soa)
    for i in 1:n, k in eachindex(saveat)
        @test SVector{3, T}(usvs[i, 1, k], usvs[i, 2, k], usvs[i, 3, k]) ≈ usva[k, i] rtol = T(1.0e-5)
    end

    # 4. Callbacks and tstops
    cb = DiffEqGPU.GPUDiscreteCallback((u, t, integ) -> t == oftype(t, 0.5), integ -> (integ.u = integ.u * oftype(integ.t, 0.5)))
    tstops = T[0.5]
    ts_cb_aos, us_cb_aos = DiffEqGPU.vectorized_asolve(
        aos_probs, prob, GPUTsit5(); dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8),
        save_everystep = false, save_start = false, callback = CallbackSet(cb), tstops = tstops
    )
    ts_cb_soa, us_cb_soa = DiffEqGPU.vectorized_asolve(
        prob, GPUTsit5(); ps = ps_vec, dt = T(0.01), reltol = T(1.0e-5), abstol = T(1.0e-8),
        save_everystep = false, save_start = false, callback = CallbackSet(cb), tstops = tstops
    )
    ucba = Array(us_cb_aos)[end, :]
    ucbs = Array(us_cb_soa)
    for i in 1:n
        @test SVector{3, T}(ucbs[i, 1], ucbs[i, 2], ucbs[i, 3]) ≈ ucba[i] rtol = T(1.0e-6)
    end

    # 5. 1D SVector state ODE with scalar parameter vector
    f_1d(u, p, t) = p * u
    prob_s = ODEProblem{false}(f_1d, SVector{1, T}(1), tspan, T(0.2))
    rates = adapt(soa_backend, T.(range(0.1, 0.5; length = n)))
    ts_sc, us_sc = DiffEqGPU.vectorized_asolve(
        prob_s, GPUTsit5(); ps = rates, dt = T(0.05), reltol = T(1.0e-6), abstol = T(1.0e-8),
        save_everystep = false, save_start = false
    )
    @test size(ts_sc) == (n,)
    @test size(us_sc) == (n, 1)
    @test vec(Array(us_sc)) ≈ exp.(Array(rates)) rtol = T(1.0e-5)

    # 6. Float64 on backends supporting it
    if get(ENV, "GROUP", "CPU") in ("CPU", "CUDA", "AMDGPU")
        prob64 = ODEProblem{false}(lorenz_soa, SVector{3, Float64}(1, 0, 0), (0.0, 1.0), SVector{1, Float64}(21))
        ps64 = adapt(soa_backend, collect(range(0.0, 21.0; length = n)))
        aos64 = adapt(
            soa_backend,
            [DiffEqGPU.make_prob_compatible(remake(prob64; p = SVector{1, Float64}(r))) for r in Array(ps64)]
        )
        _, ua64 = DiffEqGPU.vectorized_asolve(
            aos64, prob64, GPUTsit5(); dt = 0.01, reltol = 1.0e-8, abstol = 1.0e-10,
            save_everystep = false, save_start = false
        )
        _, us64 = DiffEqGPU.vectorized_asolve(
            prob64, GPUTsit5(); ps = ps64, dt = 0.01, reltol = 1.0e-8, abstol = 1.0e-10,
            save_everystep = false, save_start = false
        )
        ua64_h = Array(ua64)[end, :]
        us64_h = Array(us64)
        for i in 1:n
            @test SVector{3, Float64}(us64_h[i, 1], us64_h[i, 2], us64_h[i, 3]) ≈ ua64_h[i] rtol = 1.0e-12
        end
    end

    # 7. ForwardDiff.Dual parameter vector promotion on SoA path
    if get(ENV, "GROUP", "CPU") in ("CPU", "CUDA")
        prob_d = ODEProblem{false}(lorenz_soa, SVector{3, Float64}(1, 0, 0), (0.0, 1.0), SVector{1, Float64}(21))
        rhos_d = collect(range(5.0, 21.0; length = 8))
        ps_d = adapt(soa_backend, [ForwardDiff.Dual{Nothing}(r, 1.0) for r in rhos_d])
        ts_d, us_d = DiffEqGPU.vectorized_asolve(
            prob_d, GPUTsit5(); ps = ps_d, dt = 0.01, reltol = 1.0e-8, abstol = 1.0e-10,
            save_everystep = false, save_start = false
        )
        @test size(ts_d) == (8,)
        @test size(us_d) == (8, 3)
        @test eltype(us_d) <: ForwardDiff.Dual
        us_dh = Array(us_d)
        eps_fd = 1.0e-6
        ps_fd = adapt(soa_backend, vcat(rhos_d .+ eps_fd, rhos_d .- eps_fd))
        _, us_fd = DiffEqGPU.vectorized_asolve(
            prob_d, GPUTsit5(); ps = ps_fd, dt = 0.01, reltol = 1.0e-10, abstol = 1.0e-12,
            save_everystep = false, save_start = false
        )
        us_fdh = Array(us_fd)
        for i in 1:8, d in 1:3
            g_ad = ForwardDiff.partials(us_dh[i, d], 1)
            g_fd = (us_fdh[i, d] - us_fdh[i + 8, d]) / (2 * eps_fd)
            @test g_ad ≈ g_fd rtol = 1.0e-4 atol = 1.0e-4
        end
    end

    # 8. Validation errors
    @test_throws ArgumentError DiffEqGPU.vectorized_asolve(prob, GPUTsit5(); dt = T(0.01))
    @test_throws ArgumentError DiffEqGPU.vectorized_solve(prob, GPUTsit5(); dt = T(0.01))
    bad_u0s = adapt(soa_backend, zeros(T, n + 1, 3))
    @test_throws ArgumentError DiffEqGPU.vectorized_asolve(prob, GPUTsit5(); u0s = bad_u0s, ps = ps_vec, dt = T(0.01))
    bad_u0s_dim = adapt(soa_backend, zeros(T, n, 2))
    @test_throws ArgumentError DiffEqGPU.vectorized_asolve(prob, GPUTsit5(); u0s = bad_u0s_dim, dt = T(0.01))
    bad_ps_dim = adapt(soa_backend, zeros(T, n, 2))
    @test_throws ArgumentError DiffEqGPU.vectorized_asolve(prob3, GPUTsit5(); ps = bad_ps_dim, dt = T(0.01))
    scalar_prob = ODEProblem{false}((u, p, t) -> p * u, one(T), tspan, T(0.2))
    @test_throws ArgumentError DiffEqGPU.vectorized_asolve(scalar_prob, GPUTsit5(); ps = rates, dt = T(0.05))
end
