function SciMLBase.__solve(
        ensembleprob::SciMLBase.AbstractEnsembleProblem,
        alg::Union{
            SciMLBase.AbstractDEAlgorithm, Nothing,
            DiffEqGPU.GPUODEAlgorithm, DiffEqGPU.GPUSDEAlgorithm,
        },
        ensemblealg::Union{
            EnsembleArrayAlgorithm,
            EnsembleKernelAlgorithm,
        };
        trajectories, batch_size = trajectories,
        unstable_check = (dt, u, p, t) -> false, adaptive = nothing,
        seed = nothing,
        rng = nothing,
        rng_func = SciMLBase.default_rng_func,
        kwargs...
    )
    cpu_kwargs = if ensemblealg isa EnsembleArrayAlgorithm && adaptive !== nothing
        (; kwargs..., adaptive)
    else
        kwargs
    end
    adaptive = something(adaptive, true)
    if trajectories == 1
        return SciMLBase.__solve(
            ensembleprob, alg, EnsembleSerial(); trajectories = 1,
            seed, rng, rng_func, cpu_kwargs...
        )
    end

    # Pre-generate per-trajectory seeds for reproducibility (matching SciMLBase v3 protocol)
    sim_seeds = (rng !== nothing || seed !== nothing) ?
        SciMLBase.generate_sim_seeds(rng, seed, trajectories) : nothing

    # Bundle ensemble RNG state for passing to SciMLBase.solve_batch (CPU offload path)
    ensemble_rng_state = (;
        sim_seeds,
        _solve_rng_mode = Val(:none),
        rng_func,
        master_rng = rng,
    )

    cpu_trajectories = (
            (
                ensemblealg isa EnsembleGPUArray ||
                ensemblealg isa EnsembleGPUKernel
            ) &&
            ensembleprob.reduction === SciMLBase.DEFAULT_REDUCTION
        ) &&
        (haskey(kwargs, :callback) ? kwargs[:callback] === nothing : true) ?
        round(Int, trajectories * ensemblealg.cpu_offload) : 0
    gpu_trajectories = trajectories - cpu_trajectories

    if alg isa GPUTsit5IController && cpu_trajectories != 0
        throw(ArgumentError("GPUTsit5IController requires cpu_offload = 0."))
    end

    num_batches = gpu_trajectories ÷ batch_size
    num_batches * batch_size != gpu_trajectories && (num_batches += 1)

    cpu_work = if cpu_trajectories != 0 &&
            ensembleprob.reduction === SciMLBase.DEFAULT_REDUCTION
        cpu_II = (gpu_trajectories + 1):trajectories
        _alg = if alg isa GPUODEAlgorithm
            if adaptive == false
                cpu_alg[typeof(alg)][1]
            else
                cpu_alg[typeof(alg)][2]
            end
        elseif alg isa GPUSDEAlgorithm
            if adaptive == false
                SimpleEM()
            else
                error("Adaptive EM is not supported yet.")
            end
        else
            alg
        end

        function f()
            return SciMLBase.solve_batch(
                ensembleprob, _alg, EnsembleThreads(), cpu_II, nothing,
                ensemble_rng_state; cpu_kwargs...
            )
        end

        cpu_sols = Channel{Core.Compiler.return_type(f, Tuple{})}(1)
        t = @task begin
            put!(cpu_sols, f())
        end
        schedule(t)
        (; cpu_sols, t)
    else
        nothing
    end

    if num_batches == 1 && ensembleprob.reduction === SciMLBase.DEFAULT_REDUCTION
        time = @elapsed sol = batch_solve(
            ensembleprob, alg, ensemblealg,
            1:gpu_trajectories, adaptive;
            sim_seeds, rng_func, master_rng = rng,
            unstable_check, kwargs...
        )
        if cpu_work !== nothing
            wait(cpu_work.t)
            sol = vcat(sol, take!(cpu_work.cpu_sols))
        end
        return SciMLBase.EnsembleSolution(sol, time, true)
    end

    converged::Bool = false
    u = ensembleprob.u_init === nothing ?
        similar(
            batch_solve(
                ensembleprob, alg, ensemblealg, 1:batch_size, adaptive;
                sim_seeds, rng_func, master_rng = rng,
                unstable_check, kwargs...
            ),
            0
        ) :
        ensembleprob.u_init

    if nprocs() == 1
        # While pmap works, this makes much better error messages.
        time = @elapsed begin
            sols = map(1:num_batches) do i
                if i == num_batches
                    I = (batch_size * (i - 1) + 1):gpu_trajectories
                else
                    I = (batch_size * (i - 1) + 1):(batch_size * i)
                end
                batch_data = batch_solve(
                    ensembleprob, alg, ensemblealg, I, adaptive;
                    sim_seeds, rng_func, master_rng = rng,
                    unstable_check, kwargs...
                )
                if ensembleprob.reduction !== SciMLBase.DEFAULT_REDUCTION
                    u, _ = ensembleprob.reduction(u, batch_data, I)
                    return u
                else
                    batch_data
                end
            end
        end
    else
        time = @elapsed begin
            sols = pmap(1:num_batches) do i
                if i == num_batches
                    I = (batch_size * (i - 1) + 1):gpu_trajectories
                else
                    I = (batch_size * (i - 1) + 1):(batch_size * i)
                end
                x = batch_solve(
                    ensembleprob, alg, ensemblealg, I, adaptive;
                    sim_seeds, rng_func, master_rng = rng,
                    unstable_check, kwargs...
                )
                yield()
                if ensembleprob.reduction !== SciMLBase.DEFAULT_REDUCTION
                    u, _ = ensembleprob.reduction(u, x, I)
                else
                    x
                end
            end
        end
    end

    return if ensembleprob.reduction === SciMLBase.DEFAULT_REDUCTION
        if cpu_work !== nothing
            wait(cpu_work.t)
            sols = vcat(reduce(vcat, vec.(sols)), take!(cpu_work.cpu_sols))
        else
            sols = reduce(vcat, sols)
        end
        SciMLBase.EnsembleSolution(sols, time, true)
    else
        SciMLBase.EnsembleSolution(sols[end], time, true)
    end
end

@inline _make_ensemble_context(
    i, ::Nothing, ::typeof(SciMLBase.default_rng_func), ::Nothing
) = SciMLBase.EnsembleContext(i, 1, 0, nothing, nothing, nothing)
function _make_ensemble_context(i, sim_seeds, rng_func, master_rng)
    sim_seed = sim_seeds !== nothing ? sim_seeds[i] : nothing
    pre_ctx = SciMLBase.EnsembleContext(i, 1, 0, sim_seed, nothing, master_rng)
    sim_rng = rng_func(pre_ctx)
    return @set pre_ctx.rng = sim_rng
end

# Enzyme needs numeric fields first and uninlined construction to retain aggregate type information.
struct KernelODEProblem{U, T, IIP, P, F, K, PT} <: SciMLBase.AbstractODEProblem{U, T, IIP}
    p::P
    u0::U
    tspan::T
    f::F
    kwargs::K
    problem_type::PT
end
_kernel_record(prob) = prob
@noinline function _kernel_record(prob::SciMLBase.ImmutableODEProblem{U, T, IIP, P, F, K, PT}) where {U, T, IIP, P, F, K, PT}
    kwargs = NamedTuple(prob.kwargs)
    return KernelODEProblem{U, T, IIP, P, F, typeof(kwargs), PT}(prob.p, prob.u0, prob.tspan, prob.f, kwargs, prob.problem_type)
end

@inline function _ensemble_problem_fields_isbits(prob)
    @inbounds for i in 1:nfields(prob)
        isbits(getfield(prob, i)) || return false
    end
    return true
end

# Mutable ODEProblem wrappers are never `isbits`, but their fields often are. Reconstructing
# the wrapper shares those fields and still isolates `prob_func` field reassignment.
function _shallow_reconstruct_problem(prob::ODEProblem{uType, tType, iip}) where {uType, tType, iip}
    if isempty(prob.kwargs)
        return ODEProblem{iip}(prob.f, prob.u0, prob.tspan, prob.p, prob.problem_type)
    end
    return ODEProblem{iip}(prob.f, prob.u0, prob.tspan, prob.p, prob.problem_type; prob.kwargs...)
end
_shallow_reconstruct_problem(prob) = deepcopy(prob)

@inline function _safety_copy_ensemble_prob(prob)
    isbits(prob) && return prob
    return _ensemble_problem_fields_isbits(prob) ? _shallow_reconstruct_problem(prob) :
        deepcopy(prob)
end

@inline function _make_kernel_problem_primal(ensembleprob, i, sim_seeds, rng_func::F, master_rng) where {F}
    ctx = _make_ensemble_context(i, sim_seeds, rng_func, master_rng)
    prob = ensembleprob.safetycopy ? _safety_copy_ensemble_prob(ensembleprob.prob) :
        ensembleprob.prob
    return make_prob_compatible(ensembleprob.prob_func(prob, ctx))
end

@noinline function _make_kernel_problem(ensembleprob, i, sim_seeds, rng_func::F, master_rng) where {F}
    return _make_kernel_problem_primal(ensembleprob, i, sim_seeds, rng_func, master_rng)
end

# Enzyme needs reference storage for host aggregate shadows, but primal solves do not.
@inline _wrap_kernel_host(prob) = within_autodiff() ? Ref(prob) : prob
@inline _unwrap_kernel_host(prob) = prob
@inline _unwrap_kernel_host(prob::Ref) = prob[]

# Kernels read problem fields (`f`, `u0`, `tspan`, `p`, `kwargs`) directly, so
# outside autodiff kernels can consume the adapted problem without the
# `KernelODEProblem` repackaging. Enzyme needs the record layout for host
# aggregate shadows.
@inline function _adapt_kernel_problem(backend, prob)
    adapted = adapt(backend, prob)
    return within_autodiff() ? _kernel_record(adapted) : adapted
end

function _prepare_kernel_problems_with_tspan_check(
        ensembleprob, backend, I, sim_seeds, rng_func::F, master_rng
    ) where {F}
    n = length(I)
    if within_autodiff()
        first_prob = _make_kernel_problem(ensembleprob, first(I), sim_seeds, rng_func, master_rng)
        first_adapted = _adapt_kernel_problem(backend, first_prob)
        first_ref = _wrap_kernel_host(first_prob)
        first_tspan = first_prob.tspan
        same_tspan = true
        probs = Vector{typeof(first_ref)}(undef, n)
        adapted_probs = Vector{typeof(first_adapted)}(undef, n)
        @inbounds probs[1] = first_ref
        @inbounds adapted_probs[1] = first_adapted
        # Adapt during construction: a separate broadcast over isbits problems loses Enzyme gradients.
        @inbounds for j in 2:n
            prob = _make_kernel_problem(ensembleprob, I[j], sim_seeds, rng_func, master_rng)
            probs[j] = _wrap_kernel_host(prob)
            adapted_probs[j] = _adapt_kernel_problem(backend, prob)
            same_tspan &= isequal(prob.tspan, first_tspan)
        end
        return probs, adapted_probs, same_tspan
    end

    first_prob = _make_kernel_problem_primal(ensembleprob, first(I), sim_seeds, rng_func, master_rng)
    first_adapted = _adapt_kernel_problem(backend, first_prob)
    first_tspan = first_prob.tspan
    same_tspan = true
    adapted_probs = Vector{typeof(first_adapted)}(undef, n)
    @inbounds adapted_probs[1] = first_adapted

    # Outside autodiff, share one vector when `adapt` returns the same object,
    # allocating a separate host vector lazily on the first mismatch. Every
    # trajectory is still adapted exactly once in order.
    if first_adapted === first_prob
        probs = nothing
        @inbounds for j in 2:n
            prob = _make_kernel_problem_primal(ensembleprob, I[j], sim_seeds, rng_func, master_rng)
            adapted = _adapt_kernel_problem(backend, prob)
            adapted_probs[j] = adapted
            if probs === nothing
                if adapted !== prob
                    probs = Vector{typeof(first_prob)}(undef, n)
                    copyto!(probs, 1, adapted_probs, 1, j - 1)
                    probs[j] = prob
                end
            else
                probs[j] = prob
            end
            same_tspan &= isequal(prob.tspan, first_tspan)
        end
        return probs === nothing ? adapted_probs : probs, adapted_probs, same_tspan
    end

    probs = Vector{typeof(first_prob)}(undef, n)
    @inbounds probs[1] = first_prob
    @inbounds for j in 2:n
        prob = _make_kernel_problem_primal(ensembleprob, I[j], sim_seeds, rng_func, master_rng)
        probs[j] = prob
        adapted_probs[j] = _adapt_kernel_problem(backend, prob)
        same_tspan &= isequal(prob.tspan, first_tspan)
    end
    return probs, adapted_probs, same_tspan
end

function _prepare_kernel_problems(ensembleprob, backend, I, sim_seeds, rng_func::F, master_rng) where {F}
    probs, adapted_probs, _ = _prepare_kernel_problems_with_tspan_check(
        ensembleprob, backend, I, sim_seeds, rng_func, master_rng
    )
    return probs, adapted_probs
end

@inline function _kernel_solution(prob, alg, ts, us, i)
    t0 = prob.tspan[1]
    n = size(ts, 1)
    sol_idx = 0
    @inbounds for k in n:-1:1
        if ts[k, i] != t0
            sol_idx = k
            break
        end
    end
    if sol_idx == 0
        @error "No solution found" tspan = t0 times = @view(ts[:, i])
        error("Batch solve failed")
    end
    return SciMLBase.build_solution(
        prob, alg, @view(ts[1:sol_idx, i]), @view(us[1:sol_idx, i]);
        k = nothing, stats = nothing, calculate_error = false, dense = false,
        retcode = sol_idx != n ? ReturnCode.Terminated : ReturnCode.Success
    )
end

function _build_kernel_solutions(
        ensembleprob, kernel_probs, alg, solts, kernel_solus, I, sim_seeds, rng_func::F, master_rng
    ) where {F}
    n = length(kernel_probs)
    if !within_autodiff() && ensembleprob.output_func === SciMLBase.DEFAULT_OUTPUT_FUNC
        first_sol = _kernel_solution(
            _unwrap_kernel_host(kernel_probs[1]), alg, solts, kernel_solus, 1
        )
        sols = Vector{typeof(first_sol)}(undef, n)
        @inbounds sols[1] = first_sol
        if Threads.nthreads() > 1 && n >= 4096
            Threads.@threads :static for i in 2:n
                @inbounds sols[i] = _kernel_solution(
                    _unwrap_kernel_host(kernel_probs[i]), alg, solts, kernel_solus, i
                )
            end
        else
            @inbounds for i in 2:n
                sols[i] = _kernel_solution(
                    _unwrap_kernel_host(kernel_probs[i]), alg, solts, kernel_solus, i
                )
            end
        end
        return sols
    end
    return [
        begin
            ensembleprob.output_func(
                _kernel_solution(
                    _unwrap_kernel_host(kernel_probs[i]), alg, solts, kernel_solus, i
                ),
                _make_ensemble_context(I[i], sim_seeds, rng_func, master_rng)
            )[1]
        end
            for i in eachindex(kernel_probs)
    ]
end

function batch_solve(
        ensembleprob, alg,
        ensemblealg::Union{EnsembleArrayAlgorithm, EnsembleKernelAlgorithm}, I,
        adaptive;
        sim_seeds = nothing,
        rng_func = SciMLBase.default_rng_func,
        master_rng = nothing,
        kwargs...
    )
    @assert !isempty(I)

    return if ensemblealg isa EnsembleGPUKernel
        kernel_probs, adapted_kernel_probs, same_tspan = _prepare_kernel_problems_with_tspan_check(
            ensembleprob, ensemblealg.dev, I, sim_seeds, rng_func, master_rng
        )
        if !same_tspan
            if !iszero(ensemblealg.cpu_offload)
                error("Different time spans in an Ensemble Simulation with CPU offloading is not supported yet.")
            end
            if get(_unwrap_kernel_host(kernel_probs[1]).kwargs, :saveat, nothing) === nothing && !adaptive &&
                    get(kwargs, :save_everystep, true)
                error("Using different time-spans require either turning off save_everystep or using saveat. If using saveat, it should be of same length across the ensemble.")
            end
            if !all(
                    Base.Fix2(
                        (
                            prob1,
                            prob2,
                        ) -> isequal(
                            sizeof(get(_unwrap_kernel_host(prob1).kwargs, :saveat, nothing)),
                            sizeof(get(_unwrap_kernel_host(prob2).kwargs, :saveat, nothing))
                        ),
                        kernel_probs[1]
                    ),
                    kernel_probs
                )
                error("Using different saveat in EnsembleGPUKernel requires all of them to be of same length. Use saveats of same size only.")
            end
        end

        if !(alg isa Union{GPUODEAlgorithm, GPUSDEAlgorithm})
            error("We don't have solvers implemented for this algorithm yet")
        end

        _saveat = get(_unwrap_kernel_host(kernel_probs[1]).kwargs, :saveat, nothing)
        saveat = _saveat === nothing ? get(kwargs, :saveat, nothing) : _saveat
        solts, kernel_solus = batch_solve_up_kernel(
            ensembleprob, kernel_probs, adapted_kernel_probs, alg, ensemblealg, I,
            adaptive; saveat, kwargs...
        )
        _build_kernel_solutions(
            ensembleprob, kernel_probs, alg, solts, kernel_solus, I, sim_seeds, rng_func, master_rng
        )
    else
        if ensembleprob.safetycopy
            probs = map(I) do i
                ctx = _make_ensemble_context(i, sim_seeds, rng_func, master_rng)
                ensembleprob.prob_func(deepcopy(ensembleprob.prob), ctx)
            end
        else
            probs = map(I) do i
                ctx = _make_ensemble_context(i, sim_seeds, rng_func, master_rng)
                ensembleprob.prob_func(ensembleprob.prob, ctx)
            end
        end
        check_array_batch(probs)
        solutions = if !haskey(kwargs, :dt) && first(probs) isa SciMLBase.AbstractODEProblem &&
                any(prob -> get(prob.kwargs, :dt, nothing) !== nothing, probs)
            solve_array_dt_groups(ensembleprob, probs, alg, ensemblealg, I; adaptive, kwargs...)
        else
            solve_array_batch(ensembleprob, probs, alg, ensemblealg, I; adaptive, kwargs...)
        end
        map(eachindex(solutions)) do i
            ctx = _make_ensemble_context(I[i], sim_seeds, rng_func, master_rng)
            return ensembleprob.output_func(solutions[i], ctx)[1]
        end
    end
end

array_step_group(prob) = (prob.tspan, get(prob.kwargs, :dt, nothing))

function solve_array_dt_groups(ensembleprob, probs, alg, ensemblealg, I; kwargs...)
    first_group = array_step_group(first(probs))
    if all(prob -> isequal(array_step_group(prob), first_group), probs)
        return solve_array_batch(ensembleprob, probs, alg, ensemblealg, I; kwargs...)
    end

    indices_by_group, order = ChainRulesCore.ignore_derivatives() do
        groups = Dict{Tuple{Any, Any}, Vector{Int}}()
        for (i, prob) in enumerate(probs)
            push!(get!(Vector{Int}, groups, array_step_group(prob)), i)
        end
        indices = collect(values(groups))
        indices, invperm(reduce(vcat, indices))
    end
    batches = map(indices_by_group) do indices
        return solve_array_batch(ensembleprob, probs[indices], alg, ensemblealg, I[indices]; kwargs...)
    end
    return reduce(vcat, batches)[order]
end

function solve_array_batch(ensembleprob, probs, alg, ensemblealg, I; kwargs...)
    u0 = _hcat_batch([Array(prob.u0) for prob in probs])
    first_prob = first(probs)
    shared_tspan = all(prob -> isequal(prob.tspan, first_prob.tspan), probs)
    batched_probs, p = if shared_tspan
        probs, pack_ordinary_parameters(probs)
    else
        @assert all(prob -> isbits(prob.p), probs)
        params = _hcat_batch([ParamWrapper(prob.p, prob.tspan) for prob in probs])
        t0, tf = first_prob.tspan
        normalized = remake(first_prob; tspan = (zero(t0), one(tf)))
        vcat(normalized, @view(probs[2:end])), params
    end
    sol, solus = batch_solve_up(ensembleprob, batched_probs, alg, ensemblealg, I, u0, p; kwargs...)

    return map(eachindex(probs)) do i
        prob = probs[i]
        ts = if shared_tspan
            sol.t
        else
            t0, tf = prob.tspan
            map(t -> t0 + (tf - t0) * t, sol.t)
        end
        return SciMLBase.build_solution(prob, alg, ts, solus[i]; stats = sol.stats, retcode = sol.retcode)
    end
end

function batch_solve_up_kernel(
        ensembleprob, probs, adapted_probs, alg, ensemblealg, I, adaptive;
        kwargs...
    )
    _callback = CallbackSet(generate_callback(_unwrap_kernel_host(probs[1]), length(I), ensemblealg; kwargs...))

    _callback = CallbackSet(
        convert.(
            DiffEqGPU.GPUDiscreteCallback,
            _callback.discrete_callbacks
        )...,
        convert.(
            DiffEqGPU.GPUContinuousCallback,
            _callback.continuous_callbacks
        )...
    )

    dev = ensemblealg.dev
    probs = _kernel_transfer(dev, adapted_probs)

    if adaptive
        ts,
            us = vectorized_asolve(
            probs, ensembleprob.prob, alg;
            kwargs..., callback = _callback
        )
    else
        ts,
            us = vectorized_solve(
            probs, ensembleprob.prob, alg;
            kwargs..., callback = _callback
        )
    end
    solus = _kernel_transfer(CPU(), us)
    solts = _kernel_transfer(CPU(), ts)
    return (solts, solus)
end

function batch_solve_up(ensembleprob, probs, alg, ensemblealg, I, u0, p; kwargs...)
    if ensemblealg isa EnsembleGPUArray
        backend = ensemblealg.backend
        u0 = adapt(backend, u0)
        p = adapt(backend, p)
    end

    len = length(probs[1].u0)

    if SciMLBase.has_jac(probs[1].f)
        if ensemblealg isa EnsembleGPUArray
            backend = ensemblealg.backend
            jac_prototype = allocate(backend, Float32, (len, len, length(I)))
            fill!(jac_prototype, 0.0)
        else
            jac_prototype = zeros(Float32, len, len, length(I))
        end

        if probs[1].f.colorvec !== nothing
            colorvec = repeat(probs[1].f.colorvec, length(I))
        else
            colorvec = repeat(1:length(probs[1].u0), length(I))
        end
    else
        jac_prototype = nothing
        colorvec = nothing
    end

    _alg = ensemble_array_alg(alg, probs[1].f, len)
    _callback = generate_callback(probs[1], length(I), ensemblealg; kwargs...)
    prob = generate_problem(probs[1], u0, p, jac_prototype, colorvec)

    sol = solve(
        prob, _alg; kwargs..., callback = _callback, merge_callbacks = false,
        internalnorm = diffeqgpunorm
    )

    us = Array.(sol.u)
    solus = [[@view(us[i][:, j]) for i in 1:length(us)] for j in 1:length(probs)]
    return (sol, solus)
end

function seed_duals(
        x::Matrix{V}, ::Type{T},
        ::ForwardDiff.Chunk{N} = ForwardDiff.Chunk(
            @view(x[:, 1]),
            typemax(Int64)
        )
    ) where {
        V, T,
        N,
    }
    seeds = ForwardDiff.construct_seeds(ForwardDiff.Partials{N, V})
    return duals = [
        ForwardDiff.Dual{T}(x[i, j], seeds[i])
            for i in 1:size(x, 1), j in 1:size(x, 2)
    ]
end

# Scalar-per-trajectory packs from `pack_ordinary_parameters` are 1-D. Seed one Dual
# partial per entry so kernels still receive scalar Dual parameters via `ensemble_param`.
function seed_duals(
        x::AbstractVector{V}, ::Type{T},
        ::ForwardDiff.Chunk{N} = ForwardDiff.Chunk{1}()
    ) where {V, T, N}
    seeds = ForwardDiff.construct_seeds(ForwardDiff.Partials{N, V})
    return [ForwardDiff.Dual{T}(xj, seeds[1]) for xj in x]
end

function extract_dus(us)
    jsize = size(us[1], 1), ForwardDiff.npartials(us[1][1])
    utype = typeof(ForwardDiff.value(us[1][1]))
    return map(1:size(us[1], 2)) do k
        map(us) do u
            du_i = zeros(utype, jsize)
            for i in size(u, 1)
                du_i[i, :] = ForwardDiff.partials(u[i, k])
            end
            du_i
        end
    end
end

# Match the packed `p` layout: matrix packs → matrix cotangent; scalar vector packs → vector.
_batch_param_cotangent(::AbstractMatrix, adj) = Array(VectorOfArray(adj))
function _batch_param_cotangent(::AbstractVector, adj)
    return map(adj) do a
        a isa Number ? a : a[1]
    end
end

is_zero_cotangent(Δ) = Δ isa Union{Nothing, ChainRulesCore.AbstractZero}

struct DiffEqGPUAdjTag end

function ChainRulesCore.rrule(
        ::typeof(batch_solve_up), ensembleprob, probs, alg,
        ensemblealg, I, u0, p; kwargs...
    )
    pdual = seed_duals(p, DiffEqGPUAdjTag)
    u0 = convert.(eltype(pdual), u0)

    if ensemblealg isa EnsembleGPUArray
        backend = ensemblealg.backend
        u0 = adapt(backend, u0)
        pdual = adapt(backend, pdual)
    end

    len = length(probs[1].u0)

    if SciMLBase.has_jac(probs[1].f)
        if ensemblealg isa EnsembleGPUArray
            backend = ensemblealg.backend
            jac_prototype = allocate(backend, Float32, (len, len, length(I)))
            fill!(jac_prototype, 0.0)
        else
            jac_prototype = zeros(Float32, len, len, length(I))
        end
        if probs[1].f.colorvec !== nothing
            colorvec = repeat(probs[1].f.colorvec, length(I))
        else
            colorvec = repeat(1:length(probs[1].u0), length(I))
        end
    else
        jac_prototype = nothing
        colorvec = nothing
    end

    _alg = ensemble_array_alg(alg, probs[1].f, len)
    _callback = generate_callback(probs[1], length(I), ensemblealg; kwargs...)
    # An event time depends on the parameters of its own trajectory, but the partials of the
    # shared time would count as derivatives with respect to every trajectory's parameters.
    if length(probs) > 1 && _callback !== nothing && !isempty(_callback.continuous_callbacks)
        throw(ArgumentError("reverse-mode gradients of array ensembles don't support continuous callbacks in batches of more than one trajectory; use `batch_size = 1`"))
    end
    prob = generate_problem(probs[1], u0, pdual, jac_prototype, colorvec)

    sol = solve(
        prob, _alg; kwargs..., callback = _callback, merge_callbacks = false,
        internalnorm = diffeqgpunorm
    )

    us = Array.(sol.u)
    solus = [
        [ForwardDiff.value.(@view(us[i][:, j])) for i in 1:length(us)]
            for j in 1:length(probs)
    ]

    function batch_solve_up_adjoint(Δ)
        dus = extract_dus(us)
        _Δ = is_zero_cotangent(Δ[2]) ? [zero.(u) for u in solus] : Δ[2]
        adj = map(eachindex(dus)) do j
            sum(eachindex(dus[j])) do i
                J = dus[j][i]
                if _Δ[j] isa AbstractVector
                    v = _Δ[j][i]
                else
                    v = @view _Δ[j][i]
                end
                J'v
            end
        end
        # Event times depend on the parameters, and then there is only one trajectory.
        Δt = is_zero_cotangent(Δ[1]) ? nothing : ChainRulesCore.unthunk(Δ[1].t)
        if eltype(sol.t) <: ForwardDiff.Dual && !is_zero_cotangent(Δt)
            adj[1] += sum(δ * collect(ForwardDiff.partials(t)) for (δ, t) in zip(Δt, sol.t))
        end
        return (ntuple(_ -> NoTangent(), 7)..., _batch_param_cotangent(p, adj))
    end
    # Times after a continuous event carry partials too.
    primal = SciMLBase.build_solution(
        sol.prob, sol.alg, ForwardDiff.value.(sol.t), sol.u; sol.stats, sol.retcode
    )
    return (primal, solus), batch_solve_up_adjoint
end

function solve_batch(
        prob, alg, ensemblealg::EnsembleThreads, II, pmap_batch_size,
        ensemble_rng_state; kwargs...
    )
    if length(II) == 1 || Threads.nthreads() == 1
        return SciMLBase.solve_batch(
            prob, alg, EnsembleSerial(), II, pmap_batch_size,
            ensemble_rng_state; kwargs...
        )
    end

    if prob.prob isa SciMLBase.AbstractJumpProblem && length(II) != 1
        probs = [deepcopy(prob.prob) for i in 1:Threads.nthreads()]
    else
        probs = prob.prob
    end

    #
    batch_size = length(II) ÷ (Threads.nthreads() - 1)

    batch_data = tmap(1:(Threads.nthreads() - 1)) do i
        if i == Threads.nthreads() - 1
            I_local = II[(batch_size * (i - 1) + 1):end]
        else
            I_local = II[(batch_size * (i - 1) + 1):(batch_size * i)]
        end
        SciMLBase.solve_batch(
            prob, alg, EnsembleSerial(), I_local, pmap_batch_size,
            ensemble_rng_state; kwargs...
        )
    end
    return SciMLBase.tighten_container_eltype(batch_data)
end

function tmap(f, args...)
    batch_data = Vector{
        Core.Compiler.return_type(f, Tuple{typeof.(getindex.(args, 1))...}),
    }(
        undef,
        length(args[1])
    )
    Threads.@threads for i in 1:length(args[1])
        batch_data[i] = f(getindex.(args, i)...)
    end
    return reduce(vcat, batch_data)
end
