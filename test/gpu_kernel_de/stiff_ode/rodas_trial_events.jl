using DiffEqGPU, KernelAbstractions, SciMLBase, StaticArrays, Test

const event_backend = EnsembleGPUKernel(CPU(), 0.0)
const default_rodas = isdefined(DiffEqGPU, :GPURodas3) ?
    (GPURodas3(), GPURodas4(), GPURodas42()) : (GPURodas4(), GPURodas5P())
const adaptive_rodas = isdefined(DiffEqGPU, :GPURodas3) ?
    (default_rodas..., GPURodas5P()) : default_rodas
const rodas_modes = (
    ((alg, false) for alg in default_rodas)...,
    ((alg, true) for alg in adaptive_rodas)...,
)
const singular_rodas_trials = (
    (GPURodas4(), 8.0), (GPURodas5P(), inv(0.5 * 0.21193756319429014)),
    (isdefined(DiffEqGPU, :GPURodas3) ? ((GPURodas3(), 4.0), (GPURodas42(), 8.0)) : ())...,
)
unit_event_rhs(u, p, t) = SA[one(t)]
add_ten!(integ) = (integ.u += SA[oftype(integ.t, 10)])

@testset "Singular first adaptive trial ($alg, rate = $rate)" for
    (alg, rate) in singular_rodas_trials, u0 in (SA[1.0], SA[1.0, 1.0, 1.0, 1.0])
    prob = ODEProblem((u, p, t) -> p * u, u0, (0.0, 0.5), rate)
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive = true, dt = 0.5, save_everystep = false,
        abstol = 1.0e-8, reltol = 1.0e-8
    ).u[1]
    @test sol.retcode == ReturnCode.Success
    @test sol.t[end] == 0.5
    @test sol.u[end] ≈ exp(rate / 2) * u0 rtol = 1.0e-5
end

@testset "Keep samples accepted before trial failure ($alg)" for alg in adaptive_rodas
    rhs(u, p, t) = SA[t <= 0.25 ? 1.0 : NaN]
    prob = ODEProblem(rhs, SA[0.0], (0.0, 0.5))
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive = true, dt = 0.5, tstops = [0.25], saveat = [0.125, 0.25, 0.375]
    ).u[1]
    @test sol.retcode == ReturnCode.DtLessThanMin
    @test sol.t == [0.125, 0.25]
    @test only.(sol.u) ≈ [0.125, 0.25] atol = 1.0e-11
end

@testset "Exhausted nonfinite adaptive trials ($alg, saveat = $save_times)" for
    alg in adaptive_rodas, save_times in (nothing, [0.125, 0.5], [0.0, 0.125, 0.5])
    prob = ODEProblem((u, p, t) -> SA[NaN], SA[1.0], (0.0, 0.5))
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive = true, dt = 0.5, save_everystep = false, saveat = save_times
    ).u[1]
    @test sol.retcode == ReturnCode.DtLessThanMin
    @test sol.t == (save_times == [0.125, 0.5] ? Float64[] : [0.0])
    @test sol.u == (save_times == [0.125, 0.5] ? SVector{1, Float64}[] : [SA[1.0]])
end

@testset "Host launcher reports exhausted nonfinite trials ($alg)" for alg in adaptive_rodas
    prob = ODEProblem((u, p, t) -> SA[NaN], SA[1.0], (0.0, 0.5))
    compatible = DiffEqGPU.make_prob_compatible(prob)
    @test_throws "dt<dtmin" DiffEqGPU.vectorized_asolve([compatible, compatible], prob, alg; dt = 0.5)
end

@testset "Save through continuous event ($alg, adaptive = $adaptive)" for
    (alg, adaptive) in rodas_modes
    prob = ODEProblem(unit_event_rhs, SA[0.0], (0.0, 0.5))
    cb = ContinuousCallback(
        (u, t, integ) -> t - 0.25, add_ten!;
        save_positions = (false, false)
    )
    save_times = [0.125, 0.25, 0.375, 0.5]
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive, dt = 0.5, callback = cb, merge_callbacks = true,
        saveat = save_times
    ).u[1]
    @test sol.t == save_times
    @test only.(sol.u) ≈ [0.125, 0.25, 10.375, 10.5] atol = 1.0e-12
end

@testset "Initial or duplicate stops ($alg, adaptive = $adaptive, $stops)" for
    (alg, adaptive) in rodas_modes, stops in ([0.0, 0.25], [0.25, 0.25])
    prob = ODEProblem(unit_event_rhs, SA[0.0], (0.0, 0.5))
    save_times = [0.125, 0.25, 0.375, 0.5]
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive, dt = 0.5, tstops = stops, saveat = save_times
    ).u[1]
    @test sol.t == save_times
    @test only.(sol.u) ≈ save_times atol = 1.0e-12
end

@testset "Continuous rewind preserves the next stop ($alg, adaptive = $adaptive)" for
    (alg, adaptive) in rodas_modes
    prob = ODEProblem(unit_event_rhs, SA[0.0], (0.0, 0.5))
    continuous = ContinuousCallback(
        (u, t, integ) -> t - 0.125, integ -> nothing;
        save_positions = (false, false)
    )
    discrete = DiscreteCallback(
        (u, t, integ) -> t == 0.25, add_ten!; save_positions = (false, false)
    )
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive, dt = 0.5, tstops = [0.25],
        callback = CallbackSet(continuous, discrete), merge_callbacks = true, save_everystep = false
    ).u[1]
    @test sol.t[end] == 0.5
    @test only(sol.u[end]) ≈ 10.5 atol = 1.0e-12
end

@testset "Float32 stop and event sweep ($alg, adaptive = $adaptive)" for
    (alg, adaptive) in rodas_modes
    # A stop lies between samples and another lies beyond the time span.
    rhs(u, p, t) = t > 0.5f0 ? error("RHS evaluated past the final time") : SA[1.0f0]
    prob = ODEProblem(rhs, SA[0.0f0], (0.0f0, 0.5f0))
    continuous = ContinuousCallback(
        (u, t, integ) -> t - 0.125f0, add_ten!;
        save_positions = (false, false)
    )
    discrete = DiscreteCallback(
        (u, t, integ) -> t == 0.25f0, add_ten!; save_positions = (false, false)
    )
    save_times = Float32[0, 0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5]
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive, dt = 0.5f0, tstops = Float64[0, 0.25, 0.25, 0.75],
        callback = CallbackSet(continuous, discrete), merge_callbacks = true, saveat = save_times
    ).u[1]
    @test sol.t == save_times
    @test only.(sol.u) ≈ save_times + Float32[0, 0, 0, 10, 10, 20, 20] atol = 5.0f-5 rtol = 0
end

@testset "Fixed history contains the start, event, stop, and end ($alg)" for
    alg in (isdefined(DiffEqGPU, :GPURodas3) ? default_rodas : (GPURodas4(),))
    prob = ODEProblem(unit_event_rhs, SA[0.0], (0.0, 0.5))
    continuous = ContinuousCallback(
        (u, t, integ) -> t - 0.125, add_ten!; save_positions = (false, false)
    )
    discrete = DiscreteCallback(
        (u, t, integ) -> t == 0.25, add_ten!; save_positions = (false, false)
    )
    sol = solve(
        EnsembleProblem(prob), alg, event_backend;
        trajectories = 2, adaptive = false, dt = 0.5, tstops = [0.25],
        callback = CallbackSet(continuous, discrete), merge_callbacks = true, save_everystep = true
    ).u[1]
    @test sol.retcode == ReturnCode.Success
    @test sol.t == [0.0, 0.125, 0.25, 0.5]
    @test only.(sol.u) ≈ [0.0, 0.125, 10.25, 20.5] atol = 1.0e-12
end
