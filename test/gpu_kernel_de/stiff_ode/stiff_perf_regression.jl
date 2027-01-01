using DiffEqGPU, OrdinaryDiffEq, SciMLBase, StaticArrays, Adapt, KernelAbstractions, LinearAlgebra, Test

const stiff_reg_backend = if get(ENV, "GROUP", "CPU") == "CUDA"
    using CUDA
    CUDA.CUDABackend()
else
    KernelAbstractions.CPU()
end

function rober_ode_reg(u, p, t)
    y1, y2, y3 = u[1], u[2], u[3]
    k1, k2, k3 = p[1], p[2], p[3]
    return SVector(
        -k1 * y1 + k3 * y2 * y3,
        k1 * y1 - k2 * y2 * y2 - k3 * y2 * y3,
        k2 * y2 * y2
    )
end

function rober_dae_reg(u, p, t)
    y1, y2, y3 = u[1], u[2], u[3]
    k1, k2, k3 = p[1], p[2], p[3]
    return SVector(
        -k1 * y1 + k3 * y2 * y3,
        k1 * y1 - k2 * y2 * y2 - k3 * y2 * y3,
        y1 + y2 + y3 - one(y1)
    )
end

function hires_ode_reg(u, p, t)
    y1, y2, y3, y4, y5, y6, y7, y8 = u
    s = p[1]
    return SVector(
        -s * 1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
        s * 1.71 * y1 - 8.75 * y2,
        -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
        8.32 * y2 + 1.71 * y3 - 1.12 * y4,
        -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
        -280.0 * y6 * y8 + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
        280.0 * y6 * y8 - 1.81 * y7,
        -280.0 * y6 * y8 + 1.81 * y7
    )
end

@testset "factorize_W and solve_factored ($T, N=$N)" for T in (Float32, Float64), N in (1, 2, 3, 4, 8)
    A = SMatrix{N, N, T}(
        ntuple(Val(N * N)) do idx
            j = (idx - 1) ÷ N + 1
            i = (idx - 1) % N + 1
            T(i == j ? N + 1 + i : (i - j) / (i + j))
        end
    )
    b = SVector{N, T}(ntuple(i -> T(i) / T(N), Val(N)))
    F = DiffEqGPU.factorize_W(A)
    x = DiffEqGPU.solve_factored(F, b)
    @test x ≈ Matrix(A) \ Vector(b) rtol = (T === Float32 ? 1.0f-4 : 1.0e-11)
    @test DiffEqGPU.linear_solve(A, b) ≈ x rtol = (T === Float32 ? 1.0f-5 : 1.0e-12)
end

@testset "HIRES 8D stiff ODE across all stiff solvers" begin
    u0 = SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057)
    p = SVector(1.0)
    prob = ODEProblem{false}(hires_ode_reg, u0, (0.0, 321.8122), p)
    ref = solve(prob, Rodas5P(); reltol = 1.0e-12, abstol = 1.0e-14, save_everystep = false).u[end]
    ps = adapt(stiff_reg_backend, [1.0, 1.0])
    for alg in (GPURosenbrock23(), GPURodas4(), GPURodas5P(), GPUKvaerno3(), GPUKvaerno5())
        ts, us = DiffEqGPU.vectorized_asolve(
            prob, alg; ps, dt = 1.0e-3, reltol = 1.0e-6, abstol = 1.0e-9,
            save_everystep = false, save_start = false
        )
        @test Array(ts) == [321.8122, 321.8122]
        uh = Array(us)
        err = norm(uh[1, :] .- ref) / max(norm(ref), 1.0)
        @test err < 1.0e-4
    end
end

@testset "Robertson 3D finite-difference Jacobian" begin
    p = SVector(0.04, 3.0e7, 1.0e4)
    prob = ODEProblem{false}(rober_ode_reg, SVector(1.0, 0.0, 0.0), (0.0, 1.0e4), p)
    ref = solve(prob, Rodas5P(); reltol = 1.0e-12, abstol = 1.0e-14, save_everystep = false).u[end]
    ps = adapt(stiff_reg_backend, [0.04 3.0e7 1.0e4; 0.04 3.0e7 1.0e4])
    ts, us = DiffEqGPU.vectorized_asolve(
        prob, GPURosenbrock23(autodiff = false); ps, dt = 1.0e-5, reltol = 1.0e-6, abstol = 1.0e-9,
        save_everystep = false, save_start = false
    )
    @test Array(ts) == [1.0e4, 1.0e4]
    uh = Array(us)
    @test norm(uh[1, :] .- ref) / max(norm(ref), 1.0) < 1.0e-4
end

@testset "Robertson 3D mass-matrix DAE across all stiff solvers" begin
    M = @SMatrix [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.0]
    p = SVector(0.04, 3.0e7, 1.0e4)
    prob = ODEProblem{false}(ODEFunction{false}(rober_dae_reg; mass_matrix = M), SVector(1.0, 0.0, 0.0), (0.0, 1.0e5), p)
    ref = solve(
        prob, Rodas5P(); reltol = 1.0e-12, abstol = 1.0e-14, save_everystep = false,
        initializealg = BrownFullBasicInit()
    ).u[end]
    ps = adapt(stiff_reg_backend, [0.04 3.0e7 1.0e4; 0.04 3.0e7 1.0e4])
    for alg in (GPURosenbrock23(), GPURodas4(), GPURodas5P(), GPUKvaerno3(), GPUKvaerno5())
        ts, us = DiffEqGPU.vectorized_asolve(
            prob, alg; ps, dt = 1.0e-5, reltol = 1.0e-6, abstol = 1.0e-9,
            save_everystep = false, save_start = false
        )
        @test Array(ts) == [1.0e5, 1.0e5]
        uh = Array(us)
        err = norm(uh[1, :] .- ref) / max(norm(ref), 1.0)
        @test err < 1.0e-4
    end
end

@testset "Stiff DtLessThanMin retcode without throwing" begin
    f = ODEFunction{false}((u, p, t) -> -u)
    for alg in (GPURosenbrock23(), GPURodas4(), GPURodas5P(), GPUKvaerno3(), GPUKvaerno5())
        integ = DiffEqGPU.init(
            alg, f, false, SVector(1.0), 0.0, 1.0, 1.0e-15, nothing,
            1.0e-9, 1.0e-6, DiffEqGPU.DiffEqBase.ODE_DEFAULT_NORM, nothing, CallbackSet(), nothing
        )
        DiffEqGPU.step!(integ, nothing, nothing)
        @test integ.retcode == SciMLBase.ReturnCode.DtLessThanMin
    end
end
