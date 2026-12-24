using DiffEqGPU, Test
using Adapt: adapt
using OrdinaryDiffEq: Rodas5P, Rosenbrock23, Tsit5
using OrdinaryDiffEqSDIRK: ImplicitEuler
using OrdinaryDiffEqNonlinearSolve: NLFunctional
using SciMLBase: EnsembleProblem, EnsembleSerial, ODEFunction, ODEProblem, ReturnCode,
    remake, solve
using StaticArrays: SMatrix, SVector

include("utils.jl")

# Implicit methods in `EnsembleGPUArray` factorize one Jacobian block per trajectory when
# `f.jac` is given and use the algorithm's own linear solver otherwise. Both must agree with
# solving each trajectory separately.

function lorenz!(du, u, p, t)
    du[1] = p[1] * (u[2] - u[1])
    du[2] = u[1] * (p[2] - u[3]) - u[2]
    du[3] = u[1] * u[2] - p[3] * u[3]
    return nothing
end

function lorenz_jac!(J, u, p, t)
    J[1, 1] = -p[1]
    J[1, 2] = p[1]
    J[1, 3] = 0
    J[2, 1] = p[2] - u[3]
    J[2, 2] = -1
    J[2, 3] = -u[1]
    J[3, 1] = u[2]
    J[3, 2] = u[1]
    J[3, 3] = -p[3]
    return nothing
end

const u0 = Float32[1, 0, 0]
const tspan = (0.0f0, 1.0f0)
const p = Float32[10, 28, 8 / 3]
prob_func(prob, ctx) = remake(prob; p = prob.p .* (1 + ctx.sim_id / 10))

cases = (
    ("Rosenbrock23 without jac", Rosenbrock23(), lorenz!, (;)),
    ("Rodas5P without jac", Rodas5P(), lorenz!, (;)),
    ("Rosenbrock23 with jac", Rosenbrock23(), ODEFunction(lorenz!; jac = lorenz_jac!), (;)),
    ("Rodas5P with jac", Rodas5P(), ODEFunction(lorenz!; jac = lorenz_jac!), (;)),
    (
        "ImplicitEuler with NLFunctional", ImplicitEuler(nlsolve = NLFunctional()), lorenz!,
        (; adaptive = false, dt = 1.0f-3),
    ),
    ("Tsit5", Tsit5(), lorenz!, (;)),
)

@testset "EnsembleGPUArray $name matches EnsembleSerial" for (name, alg, f, extra) in cases
    ens = EnsembleProblem(ODEProblem(f, u0, tspan, p); prob_func)
    kw = (;
        trajectories = 3, save_everystep = false, abstol = 1.0f-6, reltol = 1.0f-3, extra...,
    )
    ref = solve(ens, alg, EnsembleSerial(); kw...)
    sol = solve(ens, alg, EnsembleGPUArray(backend); kw...)
    for i in 1:3
        @test sol.u[i].retcode == ReturnCode.Success
        @test sol.u[i].t[end] == tspan[2]
        @test isapprox(Array(sol.u[i].u[end]), ref.u[i].u[end]; rtol = 1.0e-2)
    end
end

@testset "EnsembleGPUArray time gradients with affine time scaling" begin
    rhs!(du, u, p, t) = (du[1] = -p * u[1] + t; nothing)
    rhs(u, p, t) = SVector(-p * u[1] + t)
    jac!(J, u, p, t) = (J[1, 1] = -p; nothing)
    jac(u, p, t) = SMatrix{1, 1}(-p)
    tgrad!(dT, u, p, t) = (dT[1] = one(t); nothing)
    tgrad(u, p, t) = SVector(one(t))
    tspans = ((0.0f0, 0.5f0), (1.0f0, 3.0f0), (2.0f0, 6.0f0))
    dt = 0.25f0
    alg = Rosenbrock23()
    for iip in (true, false)
        f = iip ? ODEFunction(rhs!; jac = jac!, tgrad = tgrad!) :
            ODEFunction(rhs; jac, tgrad)
        state = iip ? [1.0f0] : SVector(1.0f0)
        prob = ODEProblem(f, state, first(tspans), 2.0f0)
        prob_func = (prob, ctx) -> remake(prob; tspan = tspans[ctx.sim_id])
        ens = EnsembleProblem(prob; prob_func, safetycopy = false)
        sol = solve(
            ens, alg, EnsembleGPUArray(backend, 0.0);
            trajectories = length(tspans), adaptive = false, dt
        )
        for (i, tspan) in enumerate(tspans)
            ref = solve(remake(prob; tspan), alg; adaptive = false, dt = (tspan[2] - tspan[1]) * dt)
            @test sol.u[i].retcode == ReturnCode.Success
            @test sol.u[i].t == ref.t
            @test only.(sol.u[i].u) ≈ only.(ref.u) rtol = 1.0f-5
        end
    end
end

@testset "EnsembleGPUArray coupled Jacobians with affine time scaling" begin
    rhs!(du, u, p, t) = (du[1] = -u[1] + p * u[2]; du[2] = -p * u[1] - u[2]; nothing)
    rhs(u, p, t) = SVector(-u[1] + p * u[2], -p * u[1] - u[2])
    jac!(J, u, p, t) = (J[1, 1] = J[2, 2] = -1; J[1, 2] = p; J[2, 1] = -p; nothing)
    jac(u, p, t) = SMatrix{2, 2}(-one(p), -p, p, -one(p))
    tspans = ((0.0f0, 0.5f0), (1.0f0, 3.0f0), (2.0f0, 6.0f0))
    dt = 0.05f0
    alg = Rodas5P()
    for iip in (true, false)
        f = iip ? ODEFunction(rhs!; jac = jac!) : ODEFunction(rhs; jac)
        state = iip ? [1.0f0, 0.0f0] : SVector(1.0f0, 0.0f0)
        prob = ODEProblem(f, state, first(tspans), 5.0f0)
        prob_func = (prob, ctx) -> remake(prob; tspan = tspans[ctx.sim_id])
        ens = EnsembleProblem(prob; prob_func, safetycopy = false)
        sol = solve(
            ens, alg, EnsembleGPUArray(backend, 0.0);
            trajectories = length(tspans), adaptive = false, dt, save_everystep = false
        )
        for (i, tspan) in enumerate(tspans)
            ref = solve(
                remake(prob; tspan), alg;
                adaptive = false, dt = (tspan[2] - tspan[1]) * dt, save_everystep = false
            )
            @test isapprox(Array(sol.u[i].u[end]), ref.u[end]; atol = 1.0f-5)
        end
    end
end

@testset "EnsembleGPUArray affine time gradient scaling range" begin
    tgrad!(dT, u, p, t) = (dT[1] = p; nothing)
    tgrad(u, p, t) = SVector(p)
    gradients = (1.0f-36, 1.0f36)
    durations = (1.0f20, 1.0f-26)
    params = adapt(
        backend,
        [DiffEqGPU.ParamWrapper(gradient, (0.0f0, duration)) for (gradient, duration) in zip(gradients, durations)]
    )
    state = adapt(backend, zeros(Float32, 1, length(gradients)))
    result = similar(state)
    for (kernel, f) in ((DiffEqGPU.gpu_kernel, tgrad!), (DiffEqGPU.gpu_kernel_oop, tgrad))
        kernel(backend)(
            DiffEqGPU.ODETimeGradient(f), result, state, params, 0.25f0;
            ndrange = length(gradients), workgroupsize = length(gradients)
        )
        for (scaled, gradient, duration) in zip(Array(result), gradients, durations)
            @test isapprox(scaled, Float64(gradient) * Float64(duration)^2; rtol = 1.0e-6)
        end
    end
end
