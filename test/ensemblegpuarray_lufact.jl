using DiffEqGPU, Test
using KernelAbstractions: Backend, allocate
using LinearAlgebra: UnitLowerTriangular, UpperTriangular
using OrdinaryDiffEq: Rodas5P
using OrdinaryDiffEqSDIRK: ImplicitEuler
using SciMLBase: EnsembleProblem, EnsembleSerial, ODEFunction, ODEProblem, ReturnCode,
    remake, solve

include("utils.jl")

function portable_lufact!(backend, W, ipiv = nothing)
    return invoke(DiffEqGPU.lufact!, Tuple{Backend, Any, Any}, backend, W, ipiv)
end

@testset "Batched LU $T, size $n, batches $nbatch" for T in (Float32, Float64),
        n in (1, 3, 5), nbatch in (1, 257)
    A = [T(i == j ? 3n + i + k / 257 : (i - 2j) / (n + k)) for i in 1:n, j in 1:n, k in 1:nbatch]
    for factorize! in (DiffEqGPU.lufact!, portable_lufact!)
        W = allocate(backend, T, n, n, nbatch)
        copyto!(W, A)
        b = reshape(T.(1:(n * nbatch)), n, nbatch)
        x = allocate(backend, T, n, nbatch)
        rhs = allocate(backend, T, n, nbatch)
        copyto!(rhs, b)
        @test factorize!(backend, W) === nothing
        DiffEqGPU.LinSolveGPUSplitFactorize(n, nbatch)(x, W, rhs)
        factors = Array(W)
        for k in 1:nbatch
            F = factors[:, :, k]
            @test UnitLowerTriangular(F) * UpperTriangular(F) ≈ A[:, :, k]
        end
        solutions = Array(x)
        @test all(k -> isapprox(A[:, :, k] * solutions[:, k], b[:, k]), 1:nbatch)
    end
end

@testset "Empty batched LU" begin
    W = allocate(backend, Float32, 3, 3, 0)
    @test portable_lufact!(backend, W) === nothing
    @test size(W) == (3, 3, 0)
end

@testset "Pivoted batched LU $T, batches $nbatch" for T in (Float32, Float64), nbatch in (1, 257)
    matrices = (
        "zero leading pivot" => T[0 1 0; 1 0 1; 0 1 2],
        "row swap after the first column" => T[4 2 1; 2 1 3; 1 5 1],
        "swaps in every column" => T[1 2 7; 2 9 1; 8 1 1],
        "tiny leading pivot" => T[1.0e-20 1 0; 1 1 1; 0 1 2],
        "no swaps" => T[4 1 0; 1 4 1; 0 1 4],
    )
    # Mix the matrices in one batch, so that every one needs its own pivots.
    A = stack(k -> matrices[mod1(k, length(matrices))][2] .* T(1 + k / 257), 1:max(nbatch, 5))
    n, _, nfacts = size(A)
    b = reshape(T.(1:(n * nfacts)), n, nfacts)
    for factorize! in (DiffEqGPU.lufact!, portable_lufact!)
        W = allocate(backend, T, n, n, nfacts)
        copyto!(W, A)
        ipiv = allocate(backend, Int32, size(W, 1), size(W, 3))
        x = allocate(backend, T, n, nfacts)
        rhs = allocate(backend, T, n, nfacts)
        copyto!(rhs, b)
        @test factorize!(backend, W, ipiv) === nothing
        DiffEqGPU.LinSolveGPUSplitFactorize(n, nfacts, ipiv)(x, W, rhs)
        factors, pivots, solutions = Array(W), Array(ipiv), Array(x)
        for k in 1:nfacts
            PA = A[:, :, k]
            for i in 1:n
                PA[[i, pivots[i, k]], :] = PA[[pivots[i, k], i], :]
            end
            L, U = UnitLowerTriangular(factors[:, :, k]), UpperTriangular(factors[:, :, k])
            @test L * U ≈ PA
            @test maximum(abs, L) <= 1
            @test A[:, :, k] * solutions[:, k] ≈ b[:, k]
        end
    end
end

@testset "Singular matrix in a batched LU" begin
    A = stack((Float32[4 1 0; 1 4 1; 0 1 4], Float32[1 2 3; 2 4 6; 0 1 1]))
    for factorize! in (DiffEqGPU.lufact!, portable_lufact!)
        W = allocate(backend, Float32, 3, 3, 2)
        copyto!(W, A)
        ipiv = allocate(backend, Int32, size(W, 1), size(W, 3))
        x = allocate(backend, Float32, 3, 2)
        rhs = allocate(backend, Float32, 3, 2)
        copyto!(rhs, ones(Float32, 3, 2))
        factorize!(backend, W, ipiv)
        DiffEqGPU.LinSolveGPUSplitFactorize(3, 2, ipiv)(x, W, rhs)
        solutions = Array(x)
        @test A[:, :, 1] * solutions[:, 1] ≈ ones(3)
        @test !all(isfinite, solutions[:, 2])
    end
end

# The `W` of `ImplicitEuler` is `J - I / dt`, which here has a zero in the first entry for
# the first trajectory and none for the second.
@testset "Zero leading pivot in an EnsembleGPUArray solve" begin
    f!(du, u, p, t) = (du[1] = p * u[1] + u[2]; du[2] = -u[1]; nothing)
    jac!(J, u, p, t) = (J[1, 1] = p; J[1, 2] = 1; J[2, 1] = -1; J[2, 2] = 0; nothing)
    prob = ODEProblem(ODEFunction(f!; jac = jac!), Float32[1, 1], (0.0f0, 1.0f0), 4.0f0)
    ens = EnsembleProblem(
        prob; prob_func = (prob, ctx) -> remake(prob; p = prob.p / ctx.sim_id), safetycopy = false
    )
    kw = (; trajectories = 2, adaptive = false, dt = 0.25f0)
    ref = solve(ens, ImplicitEuler(), EnsembleSerial(); kw...)
    sol = solve(ens, ImplicitEuler(), EnsembleGPUArray(backend, 0.0); kw...)
    for i in 1:2
        @test sol.u[i].retcode == ReturnCode.Success
        @test sol.u[i].u[end] ≈ ref.u[i].u[end] rtol = 1.0f-4
    end
end

# Integrators like `PDIRK44` factorize several matrices before solving with any of them.
@testset "Pivots belong to their matrix" begin
    As = (Float32[1 2; 4 1;;;], Float32[4 1; 1 2;;;])
    pivots = DiffEqGPU.LUPivots(allocate(backend, Float32, 2, 2, 1))
    Ws = map(As) do A
        W = allocate(backend, Float32, 2, 2, 1)
        copyto!(W, A)
        DiffEqGPU.pivoted_lufact!(backend, W, pivots)
        W
    end
    linsolve = DiffEqGPU.LinSolveGPUSplitFactorize(2, 1, pivots)
    rhs = allocate(backend, Float32, 2, 1)
    copyto!(rhs, Float32[1, 2])
    for (A, W) in zip(As, Ws)
        x = similar(rhs)
        linsolve(x, W, rhs)
        @test A[:, :, 1] * vec(Array(x)) ≈ Float32[1, 2]
    end
    @test_throws ErrorException linsolve(similar(rhs), copy(Ws[1]), rhs)
end

# `I / (γ dt)` is lost in rounding next to the Jacobian entries of the second trajectory, so
# its `W` is singular for every step size.
@testset "Singular W of one trajectory in an EnsembleGPUArray solve" begin
    f!(du, u, p, t) = (du[1] = p * (u[1] + u[2]); du[2] = p * (u[1] + u[2]); nothing)
    jac!(J, u, p, t) = (J[1, 1] = J[1, 2] = J[2, 1] = J[2, 2] = p; nothing)
    prob = ODEProblem(ODEFunction(f!; jac = jac!), Float32[1, 2], (0.0f0, 1.0f0), -1.0f0)
    ps = (-1.0f0, 1.0f20, -2.0f0)
    ens = EnsembleProblem(
        prob; prob_func = (prob, ctx) -> remake(prob; p = ps[ctx.sim_id]), safetycopy = false
    )
    kw = (; adaptive = false, dt = 0.25f0)
    sol = solve(ens, Rodas5P(), EnsembleGPUArray(backend, 0.0); trajectories = 3, kw...)
    @test !all(isfinite, sol.u[2].u[end])
    for i in (1, 3)
        ref = solve(remake(prob; p = ps[i]), Rodas5P(); kw...)
        @test sol.u[i].t == ref.t
        @test sol.u[i].u[end] ≈ ref.u[end] rtol = 1.0f-5
    end
end
