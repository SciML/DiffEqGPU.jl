using DiffEqGPU, StaticArrays
using OrdinaryDiffEq: Tsit5
using OrdinaryDiffEqRosenbrock: Rosenbrock23
using SciMLBase: DynamicalODEFunction, DynamicalODEProblem, SecondOrderODEProblem,
    ODEFunction, ODEProblem, EnsembleProblem, EnsembleSerial, ReturnCode, remake, solve
using LinearAlgebra: Diagonal
using Test

include("utils.jl")
ensemble = GROUP == "CPU" ? EnsembleCPUArray() : EnsembleGPUArray(backend, 0.0)

# harmonic oscillators: dv/dt = -k x, dx/dt = v, with a different k per trajectory
dv(v, x, p, t) = -p[1] .* x
dx(v, x, p, t) = v # returns the state itself: a view of it in the GPU kernels
dv_static(v, x, p, t) = SVector(-p[1] * x[1], -p[1] * x[2])
function dv!(a, v, x, p, t)
    for j in eachindex(a)
        a[j] = -p[1] * x[j]
    end
    return nothing
end
function dx!(a, v, x, p, t)
    for j in eachindex(a)
        a[j] = v[j]
    end
    return nothing
end

v0 = Float32[0.5, 0]
x0 = Float32[1, -2]
tspan = (0.0f0, 2.0f0)
ks = Float32[1, 2, 3, 4]
prob_func = (prob, ctx) -> remake(prob, p = Float32[ks[ctx.sim_id]])

function exact(k, t)
    w = sqrt(k)
    return vcat(-w .* x0 .* sin(w * t) .+ v0 .* cos(w * t), x0 .* cos(w * t) .+ v0 ./ w .* sin(w * t))
end

v0_static, x0_static = SVector{2}(v0), SVector{2}(x0)

# `dv` allocates, so these out-of-place cases only run on the CPU
cpu_probs = [
    "DynamicalODEProblem oop" => DynamicalODEProblem{false}(dv, dx, v0, x0, tspan, Float32[1]),
    "SecondOrderODEProblem" => SecondOrderODEProblem{false}(dv, v0, x0, tspan, Float32[1]),
]
# allocation-free right-hand sides that also compile for GPUs
probs = [
    "DynamicalODEProblem iip" => DynamicalODEProblem{true}(dv!, dx!, v0, x0, tspan, Float32[1]),
    # the built-in `du .= v` for `u`
    "SecondOrderODEProblem iip" => SecondOrderODEProblem{true}(dv!, v0, x0, tspan, Float32[1]),
    "DynamicalODEProblem oop, static" =>
        DynamicalODEProblem{false}(dv_static, dx, v0_static, x0_static, tspan, Float32[1]),
    "SecondOrderODEProblem oop, static" =>
        SecondOrderODEProblem{false}(dv_static, v0_static, x0_static, tspan, Float32[1]),
]
GROUP == "CPU" && append!(probs, cpu_probs)

@testset "$name" for (name, prob) in probs
    ens = EnsembleProblem(prob; prob_func, safetycopy = false)
    kw = (; trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7, save_everystep = false)
    sol = solve(ens, Tsit5(), ensemble; kw...)
    ref = solve(ens, Tsit5(), EnsembleSerial(); kw...)
    for (i, k) in enumerate(ks)
        @test collect(sol.u[i].u[end]) ≈ exact(k, tspan[2]) atol = 1.0f-3
        @test collect(sol.u[i].u[end]) ≈ collect(ref.u[i].u[end]) atol = 1.0f-3
    end
end

# a different tspan per trajectory takes the reparameterized kernel; the oscillators are
# autonomous, so each one ends at `exact(k, duration)`. The parameters must be isbits there.
starts = Float32[0, 0.5, 1, 2]
durations = Float32[2, 1, 3, 0.5]
tspan_func = (prob, ctx) -> remake(
    prob; p = ks[ctx.sim_id],
    tspan = (starts[ctx.sim_id], starts[ctx.sim_id] + durations[ctx.sim_id])
)
@testset "per-trajectory tspan, $name" for (name, prob) in probs
    ens = EnsembleProblem(prob; prob_func = tspan_func, safetycopy = false)
    kw = (; trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7, save_everystep = false)
    sol = solve(ens, Tsit5(), ensemble; kw...)
    ref = solve(ens, Tsit5(), EnsembleSerial(); kw...)
    for (i, k) in enumerate(ks)
        @test sol.u[i].t[end] ≈ starts[i] + durations[i]
        @test collect(sol.u[i].u[end]) ≈ exact(k, durations[i]) atol = 1.0f-3
        @test collect(sol.u[i].u[end]) ≈ collect(ref.u[i].u[end]) atol = 1.0f-3
    end
end

# dv/dt = t without parameters: v = v0 + (t^2 - a^2) / 2 from t = a
function acc_t!(a, v, x, p, t)
    for j in eachindex(a)
        a[j] = t
    end
    return nothing
end
acc_t_static(v, x, p, t) = SVector(t, t)
function exact_t(a, b)
    d = b - a
    return vcat(v0 .+ (b^2 - a^2) / 2, x0 .+ v0 .* d .+ ((b^3 - a^3) / 6 - a^2 * d / 2))
end
time_probs = [
    "SecondOrderODEProblem iip" => SecondOrderODEProblem{true}(acc_t!, v0, x0, tspan),
    "DynamicalODEProblem oop, static" =>
        DynamicalODEProblem{false}(acc_t_static, dx, v0_static, x0_static, tspan),
]
@testset "per-trajectory tspan, time-dependent $name" for (name, prob) in time_probs
    ens = EnsembleProblem(
        prob; safetycopy = false,
        prob_func = (prob, ctx) -> remake(
            prob; tspan = (starts[ctx.sim_id], starts[ctx.sim_id] + durations[ctx.sim_id])
        )
    )
    kw = (; trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7, save_everystep = false)
    sol = solve(ens, Tsit5(), ensemble; kw...)
    ref = solve(ens, Tsit5(), EnsembleSerial(); kw...)
    for i in eachindex(ks)
        @test collect(sol.u[i].u[end]) ≈ exact_t(starts[i], starts[i] + durations[i]) atol = 1.0f-3
        @test collect(sol.u[i].u[end]) ≈ collect(ref.u[i].u[end]) atol = 1.0f-3
    end
    # the lower-level API integrates every column over the first time span
    batch = [remake(prob; tspan = (starts[i], starts[i] + durations[i])) for i in eachindex(ks)]
    @test_throws ArgumentError DiffEqGPU.vectorized_map_solve(
        batch, Tsit5(), ensemble, 1:length(batch), true; abstol = 1.0f-7, reltol = 1.0f-7
    )
end

# halves wrapped in `ODEFunction`s with non-isbits fields must still compile for kernels
@testset "ODEFunction halves" begin
    f = DynamicalODEFunction{true}(ODEFunction{true}(dv!; colorvec = [1, 2]), ODEFunction{true}(dx!))
    prob = DynamicalODEProblem(f, v0, x0, tspan, Float32[1])
    @test isbits(DiffEqGPU.column_rhs(prob.f, prob))
    ens = EnsembleProblem(prob; prob_func, safetycopy = false)
    kw = (; trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7, save_everystep = false)
    sol = solve(ens, Tsit5(), ensemble; kw...)
    for (i, k) in enumerate(ks)
        @test collect(sol.u[i].u[end]) ≈ exact(k, tspan[2]) atol = 1.0f-3
    end
end

# only the built-in `du .= v` of a `SecondOrderODEProblem` is replaced, not an `f2` of its own
function dx2!(a, v, x, p, t)
    for j in eachindex(a)
        a[j] = 2 * v[j]
    end
    return nothing
end
@testset "SecondOrderODEProblem iip, own f2" begin
    prob = SecondOrderODEProblem(DynamicalODEFunction{true}(dv!, dx2!), v0, x0, tspan, Float32[1])
    ens = EnsembleProblem(prob; prob_func, safetycopy = false)
    kw = (; trajectories = length(ks), abstol = 1.0f-7, reltol = 1.0f-7, save_everystep = false)
    sol = solve(ens, Tsit5(), ensemble; kw...)
    ref = solve(ens, Tsit5(), EnsembleSerial(); kw...)
    for i in eachindex(ks)
        @test collect(sol.u[i].u[end]) ≈ collect(ref.u[i].u[end]) atol = 1.0f-3
    end
end

GROUP == "CPU" && @testset "SecondOrderODEProblem iip, Float64" begin
    prob = SecondOrderODEProblem{true}(dv!, [0.0], [1.0], (0.0, 1.0), [1.0])
    sol = solve(
        EnsembleProblem(prob; safetycopy = false), Tsit5(), ensemble;
        trajectories = 2, abstol = 1.0e-8, reltol = 1.0e-8, save_everystep = false
    )
    for s in sol.u
        @test s.retcode == ReturnCode.Success
        @test collect(s.u[end]) ≈ [-sin(1.0), cos(1.0)] atol = 1.0e-7 # [v; x]
    end
end

# each column is split where the first trajectory's state is, and the batched problem
# has no mass matrix, so these batches must be rejected instead of solved wrongly
@testset "unsupported batches" begin
    kw = (; abstol = 1.0f-7, reltol = 1.0f-7, save_everystep = false)
    p = Float32[1]
    widths = [
        DynamicalODEProblem{true}(dx!, dx!, Float32[0], Float32[0, 0], tspan, p),
        DynamicalODEProblem{true}(dx!, dx!, Float32[0, 0], Float32[0], tspan, p),
    ]
    u_widths = [
        DynamicalODEProblem{true}(dx!, dx!, Float32[0], Float32[0], tspan, p),
        DynamicalODEProblem{true}(dx!, dx!, Float32[0], Float32[0, 0], tspan, p),
    ]
    # the built-in `du .= v` needs `v` and `u` of the same length
    zero_acc!(a, v, x, p, t) = (fill!(a, 0.0f0); nothing)
    zero_acc(v, x, p, t) = zero(v)
    v_longer = fill(SecondOrderODEProblem{true}(zero_acc!, Float32[1, 2], Float32[0], tspan), 2)
    v_shorter = fill(SecondOrderODEProblem{true}(zero_acc!, Float32[1], Float32[0, 0], tspan), 2)
    v_longer_oop = fill(SecondOrderODEProblem{false}(zero_acc, Float32[1, 2], Float32[0], tspan), 2)
    mf = DynamicalODEFunction{true}(dv!, dx!; mass_matrix = Diagonal(Float32[2, 1]))
    mass = fill(DynamicalODEProblem(mf, Float32[0], Float32[0], tspan, p), 2) # 1 runs serially
    # every column runs the first problem's right-hand side
    v_shorter_second = [
        DynamicalODEProblem{true}(zero_acc!, zero_acc!, Float32[1], Float32[0, 0], tspan),
        SecondOrderODEProblem{true}(zero_acc!, Float32[1], Float32[0, 0], tspan),
    ]
    one_rate!(du, u, p, t) = (fill!(du, 1.0f0); nothing)
    ordinary = ODEProblem{true}(one_rate!, Float32[0, 0], tspan)
    dynamical = DynamicalODEProblem{true}(zero_acc!, zero_acc!, Float32[1], Float32[0], tspan)
    # each column holds `[v; u]` as a vector
    matrices = fill(DynamicalODEProblem{true}(zero_acc!, zero_acc!, zeros(Float32, 2, 2), zeros(Float32, 2, 2), tspan), 2)
    @testset "$name" for (name, alg, probs) in [
            ("different widths", Tsit5(), widths), ("different u widths", Tsit5(), u_widths),
            ("SecondOrderODEProblem, v longer", Tsit5(), v_longer),
            ("SecondOrderODEProblem, v shorter", Tsit5(), v_shorter),
            ("SecondOrderODEProblem oop, v longer", Tsit5(), v_longer_oop),
            ("mass matrix", Rosenbrock23(), mass),
            ("SecondOrderODEProblem second, v shorter", Tsit5(), v_shorter_second),
            ("ordinary, then dynamical", Tsit5(), [ordinary, dynamical]),
            ("dynamical, then ordinary", Tsit5(), [dynamical, ordinary]),
            ("matrix v and u", Tsit5(), matrices),
        ]
        ens = EnsembleProblem(
            probs[1]; prob_func = (prob, ctx) -> probs[ctx.sim_id], safetycopy = false
        )
        @test_throws ArgumentError solve(ens, alg, ensemble; trajectories = length(probs), kw...)
        @test_throws ArgumentError DiffEqGPU.vectorized_map_solve(
            probs, alg, ensemble, 1:length(probs), true; kw...
        )
    end
end
