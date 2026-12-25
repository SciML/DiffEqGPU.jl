using DiffEqGPU, ForwardDiff, StaticArrays, Test
using OrdinaryDiffEq: Rosenbrock23, Tsit5
using SciMLBase: ContinuousCallback, DiscreteCallback, DynamicalODEProblem, EnsembleProblem,
    ODEProblem, remake, solve

include("utils.jl")

const tols = (; abstol = 1.0e-9, reltol = 1.0e-9)
const ensemblealgs = backend isa DiffEqGPU.CPU ?
    (EnsembleGPUArray(backend, 0.0), EnsembleCPUArray()) : (EnsembleGPUArray(backend, 0.0),)

# Largest difference at the end of the solve from solving each trajectory on its own.
function final_error(prob, prob_func, ensemblealg, n; alg = Tsit5(), kwargs...)
    ensemble = EnsembleProblem(prob; prob_func, safetycopy = false)
    options = (; save_everystep = false, tols..., kwargs...)
    sol = solve(ensemble, alg, ensemblealg; trajectories = n, options...)
    return maximum(1:n) do i
        reference = solve(prob_func(prob, (; sim_id = i)), alg; options...)
        maximum(abs, collect(sol.u[i].u[end]) .- collect(reference.u[end]))
    end
end

# u' = -k u from 1 falls through 0.5 once for every k used here.
decay(du, u, p, t) = (du[1] = -p[1] * u[1]; nothing)
const ks = (0.5, 1.0, 1.5, 2.0)
const decay_prob = ODEProblem(decay, [1.0], (0.0, 3.0), (1.0,))
decay_func(prob, ctx) = remake(prob; p = (ks[ctx.sim_id],))

level(c) = (u, t, integrator) -> u[1] - c
add(x) = integrator -> (integrator.u[1] += x; nothing)
const bump = ContinuousCallback(level(0.5), add(0.3); save_positions = (false, false))
const sink = ContinuousCallback(level(0.3), add(-0.1); save_positions = (false, false))
const switch_off = DiscreteCallback(
    (u, t, integrator) -> u[1] < 0.4, integrator -> (integrator.u[1] = 0.0; nothing);
    save_positions = (false, false)
)

@testset "callback keyword, $(nameof(typeof(ensemblealg)))" for ensemblealg in ensemblealgs
    with_sink = remake(decay_prob; callback = sink)
    for (prob, kwargs) in (
            (decay_prob, (; callback = bump)),
            (decay_prob, (; callback = switch_off)),
            (decay_prob, (; callback = bump, merge_callbacks = true)),
            (decay_prob, (; callback = bump, merge_callbacks = false)),
            (with_sink, (;)),
            (with_sink, (; callback = bump)),
            (with_sink, (; callback = bump, merge_callbacks = false)),
            (with_sink, (; callback = nothing)),
            (with_sink, (; callback = nothing, merge_callbacks = false)),
            (with_sink, (; merge_callbacks = false)),
        )
        @test final_error(prob, decay_func, ensemblealg, 4; kwargs...) < 1.0e-6
    end
    @test final_error(decay_prob, decay_func, ensemblealg, 4; alg = Rosenbrock23(), callback = bump) < 1.0e-4
end

@testset "callback keyword, EnsembleGPUKernel" begin
    push = DiscreteCallback(
        (u, t, integrator) -> t == 1.0f0,
        integrator -> (integrator.u += SVector(1.0f0); nothing); save_positions = (false, false)
    )
    still = ODEProblem{false}((u, p, t) -> zero(u), SVector(1.0f0), (0.0f0, 2.0f0))
    sol = solve(
        EnsembleProblem(still; safetycopy = false), GPUTsit5(), EnsembleGPUKernel(backend, 0.0);
        trajectories = 2, adaptive = false, dt = 0.5f0, save_everystep = false, callback = push
    )
    @test all(trajectory.u[end][1] == 2.0f0 for trajectory in sol.u)
end

# u = a sin(t) rises and then falls through 0.5, except for a = 0.4, which stays below.
wave(du, u, p, t) = (du[1] = p[1] * cos(t); nothing)
const amplitudes = (1.0, 0.8, 0.6, 0.4)
const wave_prob = ODEProblem(wave, [0.0], (0.0, 3.0), (1.0,))
wave_func(prob, ctx) = remake(prob; p = (amplitudes[ctx.sim_id],))

@testset "one-sided callback, $(nameof(typeof(ensemblealg)))" for ensemblealg in ensemblealgs
    for affects in ((add(0.2), nothing), (nothing, add(-0.2)))
        callback = ContinuousCallback(level(0.5), affects...; save_positions = (false, false))
        prob = remake(wave_prob; callback)
        @test final_error(prob, wave_func, ensemblealg, 4) < 1.0e-6
    end
end

@testset "different time spans, $(nameof(typeof(ensemblealg)))" for ensemblealg in ensemblealgs
    tspans = ((0.0, 3.0), (1.0, 3.5), (0.5, 4.5), (-1.0, 2.0))
    span_func(prob, ctx) = remake(prob; p = (ks[ctx.sim_id],), tspan = tspans[ctx.sim_id])
    # The condition and affect use the parameters and the time as well as the state.
    timed = ContinuousCallback(
        (u, t, integrator) -> t - 1.0 - integrator.p[1] / 4,
        integrator -> (integrator.u[1] += integrator.p[1] * integrator.t; nothing);
        save_positions = (false, false)
    )
    # Applies after the last step too, so the result doesn't depend on the step sizes.
    clamp_late = DiscreteCallback(
        (u, t, integrator) -> t > 1.9 && integrator.p[1] < 1.2,
        integrator -> (integrator.u[1] = integrator.p[1]; nothing); save_positions = (false, false)
    )
    for callback in (bump, timed, clamp_late)
        prob = remake(decay_prob; callback)
        @test final_error(prob, span_func, ensemblealg, 4) < 1.0e-6
    end

    # (0.9 - 0.2) * 1 + 0.2 < 0.9, but the last step must still reach the end.
    end_spans = ((0.2, 0.9), (0.1, 0.7), (0.0, 3.0), (1.0, 3.5))
    end_func(prob, ctx) = remake(prob; p = (ks[ctx.sim_id], end_spans[ctx.sim_id][2]), tspan = end_spans[ctx.sim_id])
    for reached in (>=, ==)
        at_end = DiscreteCallback(
            (u, t, integrator) -> reached(t, integrator.p[2]), add(1.0); save_positions = (false, false)
        )
        @test final_error(remake(decay_prob; callback = at_end), end_func, ensemblealg, 4) < 1.0e-6
    end

    # x'' = -k x, bouncing off x = 0.
    spring = DynamicalODEProblem(
        (dv, v, x, p, t) -> (dv[1] = -p[1] * x[1]; nothing),
        (dx, v, x, p, t) -> (dx[1] = v[1]; nothing),
        [0.0], [1.0], (0.0, 3.0), (1.0,);
        callback = ContinuousCallback(
            (u, t, integrator) -> u[2], integrator -> (integrator.u[1] *= -0.8; nothing);
            save_positions = (false, false)
        )
    )
    @test final_error(spring, span_func, ensemblealg, 4) < 1.0e-6
end

@testset "different time steps, $(nameof(typeof(ensemblealg)))" for ensemblealg in ensemblealgs
    dts = (1 / 8, 1 / 16, 1 / 8, 1 / 16)
    dt_func(prob, ctx) = remake(prob; p = (ks[ctx.sim_id],), dt = dts[ctx.sim_id])
    @test final_error(decay_prob, dt_func, ensemblealg, 4; callback = switch_off, adaptive = false) < 1.0e-12
end

@testset "callback keyword in the reverse rule, $(nameof(typeof(ensemblealg)))" for ensemblealg in ensemblealgs
    # Scales the state after the step that ends at t = 1, so u(3) = p exp(-3p).
    scale = DiscreteCallback(
        (u, t, integrator) -> t == 1.0, integrator -> (integrator.u[1] *= integrator.p[1]; nothing);
        save_positions = (false, false)
    )
    probs = [remake(decay_prob; p = [k]) for k in ks]
    (_, solus), pullback = DiffEqGPU.ChainRulesCore.rrule(
        DiffEqGPU.batch_solve_up, EnsembleProblem(first(probs)), probs, Tsit5(), ensemblealg,
        1:4, ones(1, 4), reduce(hcat, [[k] for k in ks]);
        adaptive = false, dt = 1 / 64, callback = scale, save_everystep = false, save_start = false
    )
    @test [only(us)[1] for us in solus] ≈ [k * exp(-3k) for k in ks] rtol = 1.0e-6
    gradient = last(pullback((nothing, [[[1.0]] for _ in ks])))
    @test vec(gradient) ≈ [(1 - 3k) * exp(-3k) for k in ks] rtol = 1.0e-6
end

@testset "continuous callback in the reverse rule, $(nameof(typeof(ensemblealg)))" for ensemblealg in ensemblealgs
    rule(prob, ks; kwargs...) = DiffEqGPU.ChainRulesCore.rrule(
        DiffEqGPU.batch_solve_up, EnsembleProblem(prob), [remake(prob; p = [k]) for k in ks],
        Tsit5(), ensemblealg, eachindex(ks), ones(1, length(ks)), reduce(hcat, [[k] for k in ks]);
        adaptive = false, dt = 1 / 64, kwargs...
    )
    for k in ks
        (sol, solus), pullback = rule(decay_prob, [k]; callback = bump)
        saved(p) = first.(solve(remake(decay_prob; p), Tsit5(); adaptive = false, dt = 1 / 64, callback = bump).u)
        @test eltype(sol.t) === Float64
        @test first.(only(solus)) ≈ saved([k])
        gradient = last(pullback((nothing, [[[1.0] for _ in sol.t]])))
        @test vec(gradient) ≈ ForwardDiff.gradient(p -> sum(saved(p)), [k]) rtol = 1.0e-6
    end
    # The event is at t = log(2) / k, where the saved state is always 0.5. Cotangents of the
    # times come as a `Tangent` of the solution.
    event = ContinuousCallback(level(0.5), add(1.0); save_positions = (true, false))
    only_event = (; callback = event, save_everystep = false, save_start = false, save_end = false)
    time_cotangent(Δt) = DiffEqGPU.ChainRulesCore.Tangent{Any}(; t = Δt)
    no_cotangent = DiffEqGPU.ChainRulesCore.ZeroTangent()
    for k in ks[1:2]
        (sol, _), pullback = rule(remake(decay_prob; tspan = (0.0, 1.5)), [k]; only_event...)
        @test sol.t ≈ [log(2) / k]
        for (Δ, expected) in (
                ((time_cotangent([1.0]), no_cotangent), -log(2) / k^2),
                ((time_cotangent([3.0]), [[[1.0]]]), -3log(2) / k^2),
                ((time_cotangent(no_cotangent), [[[1.0]]]), 0.0),
                ((no_cotangent, [[[1.0]]]), 0.0),
            )
            @test only(last(pullback(Δ))) ≈ expected atol = 1.0e-6
        end
    end
    # Without a continuous callback the times don't depend on the parameters.
    (sol, solus), pullback = rule(decay_prob, ks; callback = switch_off)
    Δu = [[[1.0] for _ in us] for us in solus]
    @test last(pullback((time_cotangent(ones(length(sol.t))), Δu))) == last(pullback((nothing, Δu)))
    # An event in one trajectory would give the others wrong gradients.
    @test_throws ArgumentError rule(decay_prob, ks; callback = bump)
    @test_throws ArgumentError rule(remake(decay_prob; callback = bump), ks)
end
