using DiffEqGPU, StaticArrays, Adapt, OrdinaryDiffEq
using Test

include("utils.jl")

@info "Testing lower level API for EnsembleGPUKernel"

trajectories = 10_000
function lorenz(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du1 = σ * (u[2] - u[1])
    du2 = u[1] * (ρ - u[3]) - u[2]
    du3 = u[1] * u[2] - β * u[3]
    return SVector{3}(du1, du2, du3)
end

function lorenz_jac(u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    x = u[1]
    y = u[2]
    z = u[3]
    J11 = -σ
    J21 = ρ - z
    J31 = y
    J12 = σ
    J22 = -1
    J32 = x
    J13 = 0
    J23 = -x
    J33 = -β
    return SMatrix{3, 3}(J11, J21, J31, J12, J22, J32, J13, J23, J33)
end

function lorenz_tgrad(u, p, t)
    return SVector{3, eltype(u)}(0.0, 0.0, 0.0)
end

u0 = @SVector [1.0f0; 0.0f0; 0.0f0]
tspan = (0.0f0, 10.0f0)
p = @SVector [10.0f0, 28.0f0, 8 / 3.0f0]

func = ODEFunction(lorenz, jac = lorenz_jac, tgrad = lorenz_tgrad)
prob = ODEProblem{false}(func, u0, tspan, p)

## Building different problems for different parameters
batch = 1:trajectories
probs = map(batch) do i
    DiffEqGPU.make_prob_compatible(remake(prob, p = (@SVector rand(Float32, 3)) .* p))
end

## Move the arrays to the GPU
gpu_probs = adapt(backend, probs)

## Finally use the lower API for faster solves! (Fixed time-stepping)

algs = (GPUTsit5(), GPUVern7(), GPUVern9(), GPURosenbrock23(), GPURodas3(), GPURodas4(), GPURodas42())

for alg in algs
    @info alg

    DiffEqGPU.vectorized_solve(
        gpu_probs, prob, alg;
        save_everystep = false, dt = 0.1f0
    )

    DiffEqGPU.vectorized_asolve(
        gpu_probs, prob, alg;
        save_everystep = false, dt = 0.1f0
    )
end

@info "Testing lower level API for EnsembleGPUArray"

@time sol = DiffEqGPU.vectorized_map_solve(
    probs, Tsit5(), EnsembleGPUArray(backend, 0.0),
    batch, false, dt = 0.001f0,
    save_everystep = false, dense = false
)

## Adaptive time-stepping (Notice the boolean argument)
@time sol = DiffEqGPU.vectorized_map_solve(
    probs, Tsit5(), EnsembleGPUArray(backend, 0.0),
    batch, true, dt = 0.001f0,
    save_everystep = false, dense = false
)

@testset "Analytic Rodas states through the lower-level API" begin
    rhs(u, p, t) = SA[1.0f0, -2.0f0]
    initial = SA[0.0f0, 1.0f0]
    ode = ODEProblem(rhs, initial, (0.0f0, 0.5f0))
    compatible = DiffEqGPU.make_prob_compatible(ode)
    inputs = adapt(backend, [compatible, compatible])
    save_times = [0.125f0, 0.25f0, 0.5f0]
    expected = [initial + t * SA[1.0f0, -2.0f0] for t in save_times]
    for alg in (GPURodas3(), GPURodas42()), solver in (DiffEqGPU.vectorized_solve, DiffEqGPU.vectorized_asolve)
        ts, us = solver(inputs, ode, alg; dt = 0.5f0, tstops = [0.25f0], saveat = save_times)
        @test Array(ts) == hcat(save_times, save_times)
        @test Array(us) ≈ hcat(expected, expected) atol = 1.0f-5 rtol = 0
    end
end
