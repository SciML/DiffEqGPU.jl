using DiffEqGPU, StaticArrays
using OrdinaryDiffEq: Tsit5
using OrdinaryDiffEqRosenbrock: Rosenbrock23
using SciMLBase: ContinuousCallback, DiscreteCallback, EnsembleProblem, EnsembleSerial,
    ODEFunction, ODEProblem, ReturnCode, remake, solve
using Test

include("utils.jl")
ensemble = GROUP == "CPU" ? EnsembleCPUArray() : EnsembleGPUArray(backend, 0.0)

# Each column of the 2×3 state is a harmonic oscillator, U[1, j] the position and U[2, j]
# the velocity, with a different stiffness `k` per trajectory. The right-hand sides index
# the state as a matrix, so they only work if every trajectory sees the shape of its `u0`.
function osc!(dU, U, p, t)
    for j in axes(U, 2)
        dU[1, j] = U[2, j]
        dU[2, j] = -p[1] * U[1, j]
    end
    return nothing
end
osc_static(U, p, t) = SMatrix{2, 3}(
    U[2, 1], -p[1] * U[1, 1], U[2, 2], -p[1] * U[1, 2], U[2, 3], -p[1] * U[1, 3]
)
function osc(U, p, t)
    dU = zeros(eltype(U), size(U))
    osc!(dU, U, p, t)
    return dU
end

# Jacobian with respect to `vec(U)`: entry (i, j) of the state is row i + 2(j - 1).
function osc_jac!(J, U, p, t)
    for c in axes(J, 2), r in axes(J, 1)
        J[r, c] = 0
    end
    for j in axes(U, 2)
        x, v = 1 + 2(j - 1), 2 + 2(j - 1)
        J[x, v] = 1
        J[v, x] = -p[1]
    end
    return nothing
end

U0 = Float32[1 0 2; 0 1 -1]
tspan = (0.0f0, 2.0f0)
ks = Float32[1, 2, 3, 4]
prob_func = (prob, ctx) -> remake(prob, p = Float32[ks[ctx.sim_id]])

function exact(k, t)
    w = sqrt(k)
    x, v = U0[1, :], U0[2, :]
    return permutedims(hcat(x .* cos(w * t) .+ v ./ w .* sin(w * t), -w .* x .* sin(w * t) .+ v .* cos(w * t)))
end

probs = [
    "in place" => ODEProblem{true}(osc!, U0, tspan, Float32[1]),
    "out of place, static" => ODEProblem{false}(osc_static, SMatrix{2, 3}(U0), tspan, Float32[1]),
]
# `osc` allocates, and the implicit solves need the batched LU, so these only run on the CPU
if GROUP == "CPU"
    push!(probs, "out of place" => ODEProblem{false}(osc, U0, tspan, Float32[1]))
end

@testset "$name" for (name, prob) in probs
    ens = EnsembleProblem(prob; prob_func, safetycopy = false)
    kw = (; trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7, saveat = 0.5f0)
    sol = solve(ens, Tsit5(), ensemble; kw...)
    ref = solve(ens, Tsit5(), EnsembleSerial(); kw...)
    for (i, k) in enumerate(ks)
        @test sol.u[i].retcode == ReturnCode.Success
        @test sol.u[i].t ≈ ref.u[i].t
        @test all(u -> size(u) == size(U0), sol.u[i].u)
        @test Array(sol.u[i].u[end]) ≈ exact(k, tspan[2]) rtol = 1.0f-3
        @test all(Array(u) ≈ Array(r) for (u, r) in zip(sol.u[i].u, ref.u[i].u))
    end
end

@testset "different time spans" begin
    # different time spans need isbits parameters
    prob = ODEProblem{true}(osc!, U0, tspan, SVector(1.0f0))
    spans = [(0.0f0, 1.0f0), (0.0f0, 2.0f0), (1.0f0, 1.5f0), (0.0f0, 0.5f0)]
    ens = EnsembleProblem(
        prob; safetycopy = false,
        prob_func = (prob, ctx) -> remake(prob, p = SVector(ks[ctx.sim_id]), tspan = spans[ctx.sim_id])
    )
    kw = (; trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7)
    sol = solve(ens, Tsit5(), ensemble; kw...)
    for (i, k) in enumerate(ks)
        @test sol.u[i].t[end] ≈ spans[i][2]
        @test size(sol.u[i].u[end]) == size(U0)
        # the oscillator is autonomous, so only the length of the span matters
        @test Array(sol.u[i].u[end]) ≈ exact(k, spans[i][2] - spans[i][1]) rtol = 1.0f-3
    end
end

# The callbacks index the state linearly, which means the same for a matrix and for the
# column of the batch it's flattened into: `u[4]` is `U[2, 2]`.
callbacks = Pair{String, Any}[
    "discrete" => DiscreteCallback(
        (u, t, integrator) -> t == 1.0f0,
        integrator -> (@inbounds integrator.u[4] = 3.0f0; nothing)
    ),
]
# Skipped on OpenCL: `Tsit5` copies an array onto itself at an event, which fails there with
# `CL_MEM_COPY_OVERLAP`, for vector states as well.
if GROUP != "OpenCL"
    push!(
        callbacks, "continuous" => ContinuousCallback(
            (u, t, integrator) -> @inbounds(u[5]),
            integrator -> (@inbounds integrator.u[6] = -integrator.u[6]; nothing)
        )
    )
end

@testset "$name callback" for (name, callback) in callbacks
    prob = ODEProblem{true}(osc!, U0, tspan, Float32[1]; callback)
    ens = EnsembleProblem(prob; prob_func, safetycopy = false)
    kw = (;
        trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7,
        tstops = [1.0f0], save_everystep = false,
    )
    sol = solve(ens, Tsit5(), ensemble; kw...)
    ref = solve(ens, Tsit5(), EnsembleSerial(); kw...)
    for (i, k) in enumerate(ks)
        @test sol.u[i].retcode == ReturnCode.Success
        @test size(sol.u[i].u[end]) == size(U0)
        @test Array(sol.u[i].u[end]) ≈ Array(ref.u[i].u[end]) rtol = 1.0f-3
        # the callback changed the solution
        @test !isapprox(Array(sol.u[i].u[end]), exact(k, tspan[2]); rtol = 1.0f-1)
    end
end

if GROUP == "CPU"
    @testset "Rosenbrock23 with jac" begin
        prob = ODEProblem(ODEFunction{true}(osc!; jac = osc_jac!), U0, tspan, Float32[1])
        ens = EnsembleProblem(prob; prob_func, safetycopy = false)
        kw = (; trajectories = length(ks), abstol = 1.0f-6, reltol = 1.0f-4, save_everystep = false)
        sol = solve(ens, Rosenbrock23(), ensemble; kw...)
        ref = solve(ens, Rosenbrock23(), EnsembleSerial(); kw...)
        for i in eachindex(ks)
            @test sol.u[i].retcode == ReturnCode.Success
            @test size(sol.u[i].u[end]) == size(U0)
            @test sol.u[i].u[end] ≈ ref.u[i].u[end] rtol = 1.0f-3
        end
    end

    @testset "vectorized_map_solve" begin
        prob = ODEProblem{true}(osc!, U0, tspan, Float32[1])
        batch = [remake(prob, p = Float32[k]) for k in ks]
        sol = DiffEqGPU.vectorized_map_solve(
            batch, Tsit5(), ensemble, 1:length(ks), true;
            abstol = 1.0f-7, reltol = 1.0f-7, save_everystep = false
        )
        @test sol.retcode == ReturnCode.Success
        for (i, k) in enumerate(ks)
            @test sol.u[end][:, i] ≈ vec(exact(k, tspan[2])) rtol = 1.0f-3
        end
    end

    @testset "unsupported batches" begin
        prob = ODEProblem{true}(osc!, U0, tspan, Float32[1])
        vector_prob = ODEProblem{true}(osc!, vec(U0), tspan, Float32[1])
        mixed = EnsembleProblem(
            prob; safetycopy = false,
            prob_func = (prob, ctx) -> ctx.sim_id == 1 ? prob : vector_prob
        )
        @test_throws ArgumentError solve(mixed, Tsit5(), ensemble; trajectories = 2)
    end
end
