independent_adaptive_array(alg, ensemblealg) = alg isa GPUTsit5 && ensemblealg isa EnsembleGPUArray

function independent_array_inputs(probs)
    first_prob = first(probs)
    first_prob isa ODEProblem || throw(ArgumentError("Independent GPUTsit5 requires ODEProblem trajectories."))
    u0 = first_prob.u0
    u0 isa AbstractVector{<:AbstractFloat} && !isempty(u0) ||
        throw(ArgumentError("Independent GPUTsit5 requires nonempty floating-point vector states."))
    val_iip = Val(SciMLBase.isinplace(first_prob))
    for prob in probs
        prob isa ODEProblem && prob.f isa ODEFunction && prob.f.mass_matrix === I &&
            !SciMLBase.has_initialization_data(prob.f) ||
            throw(ArgumentError("Independent GPUTsit5 requires explicit ODEs without initialization problems."))
        SciMLBase.isinplace(prob) == _unwrap_val(val_iip) && prob.f.f === first_prob.f.f ||
            throw(ArgumentError("Independent GPUTsit5 requires a common RHS across trajectories."))
        prob.u0 isa AbstractVector{eltype(u0)} && length(prob.u0) == length(u0) ||
            throw(ArgumentError("Independent GPUTsit5 requires a common state length and element type."))
        all(key -> key in (:dt,), keys(prob.kwargs)) ||
            throw(ArgumentError("Independent GPUTsit5 accepts only dt as a trajectory problem keyword."))
        prob.tspan isa Tuple{Real, Real} ||
            throw(ArgumentError("Independent GPUTsit5 requires explicitly specified time spans."))
    end
    t0, tf = float.(first_prob.tspan)
    time_type = promote_type(typeof(t0), typeof(tf))
    spans = map(probs) do prob
        start, stop = float.(prob.tspan)
        promote_type(typeof(start), typeof(stop)) === time_type && isfinite(stop - start) ||
            throw(ArgumentError("Independent GPUTsit5 requires finite time spans with a common time type."))
        return (time_type(start), time_type(stop))
    end
    return first_prob.f.f, val_iip, stack(Array(prob.u0) for prob in probs), spans
end

function independent_initial_clock(::Type{T}, span, dt, dtmin, dtmax) where {T}
    t0, tf = span
    dt isa Union{Nothing, Real} || throw(ArgumentError("GPUTsit5 requires a real scalar dt."))
    step = dt === nothing ? zero(T) : T(abs(dt))
    isfinite(step) || throw(ArgumentError("GPUTsit5 requires a finite dt."))
    if iszero(step)
        step = max(abs(tf - t0) / T(100), eps(t0))
    end
    tnext = independent_tsit5_step_time(t0, tf, step, dtmin, dtmax, tf >= t0)
    return IndependentTsit5Clock(t0, tnext, T(1.0e-4), 0, 0, 0, ReturnCode.Default)
end

function independent_sample_times(::Type{T}, span, saveat, save_start, save_end) where {T}
    t0, tf = span
    forward = tf >= t0
    times = if saveat === nothing
        T[]
    elseif saveat isa Real
        step = T(abs(saveat))
        isfinite(step) && !iszero(step) || throw(ArgumentError("saveat must be finite and nonzero."))
        collect(t0:(forward ? step : -step):tf)
    else
        values = T.(collect(saveat))
        all(isfinite, values) || throw(ArgumentError("saveat must contain finite times."))
        filter!(t -> min(t0, tf) <= t <= max(t0, tf), values)
    end
    start = something(save_start, saveat === nothing || saveat isa Real || t0 in times)
    stop = something(save_end, saveat === nothing || saveat isa Real || tf in times)
    filter!(t -> t != t0 && t != tf, times)
    start && push!(times, t0)
    stop && push!(times, tf)
    return sort!(unique!(times); rev = !forward)
end

function solve_independent_tsit5(
        probs, alg, backend; dt = nothing, abstol = 1.0e-6, reltol = 1.0e-3,
        dtmin = 0, dtmax = Inf, maxiters = 100_000, saveat = nothing,
        save_everystep = nothing, save_start = nothing, save_end = nothing, dense = false,
        callback = nothing, unstable_check = nothing, kwargs...
    )
    isempty(kwargs) || throw(ArgumentError("Unsupported independent GPUTsit5 options: $(join(keys(kwargs), ", "))."))
    callback === nothing && unstable_check === nothing && !dense ||
        throw(ArgumentError("Independent GPUTsit5 supports neither callbacks, unstable_check, nor dense solution objects."))
    f, iip, host_u, spans = independent_array_inputs(probs)
    T = typeof(first(spans)[1])
    U = eltype(host_u)
    nstate, nprobs = size(host_u)

    options = (; abstol = T(abstol), reltol = T(reltol), dtmin = T(dtmin), dtmax = T(dtmax), maxiters = Int(maxiters))
    isfinite(options.abstol) && isfinite(options.reltol) && options.abstol > 0 && options.reltol >= 0 ||
        throw(ArgumentError("GPUTsit5 requires finite scalar tolerances with abstol > 0 and reltol >= 0."))
    isfinite(options.dtmin) && 0 <= options.dtmin <= options.dtmax &&
        options.dtmax > 0 && options.maxiters > 0 ||
        throw(ArgumentError("GPUTsit5 requires 0 <= dtmin <= dtmax, dtmax > 0, and maxiters > 0."))

    if saveat !== nothing && (saveat isa Real ? iszero(saveat) : isempty(saveat))
        saveat = nothing
    end
    save_steps = something(save_everystep, saveat === nothing)
    save_steps && saveat !== nothing &&
        throw(ArgumentError("Independent GPUTsit5 supports either save_everystep or saveat."))

    clocks = map(probs, spans) do prob, span
        initial_dt = dt === nothing ? get(prob.kwargs, :dt, nothing) : dt
        independent_initial_clock(T, span, initial_dt, options.dtmin, options.dtmax)
    end
    u = adapt(backend, host_u)
    p = adapt(backend, pack_ordinary_parameters(probs))
    ends = adapt(backend, last.(spans))
    device_clocks = adapt(backend, clocks)
    work = allocate(backend, U, (nstate, 9, nprobs))
    out_counts = allocate(backend, Int, nprobs)
    grids = save_steps ? [T[] for _ in probs] :
        [independent_sample_times(T, span, saveat, save_start, save_end) for span in spans]
    counts = length.(grids)
    nslots = save_steps ? independent_tsit5_chunk : maximum(counts)
    host_samples = zeros(T, save_steps ? 0 : nslots, nprobs)
    for i in eachindex(grids)
        host_samples[1:counts[i], i] .= grids[i]
    end
    samples = adapt(backend, host_samples)
    sample_counts = adapt(backend, counts)
    out_t = allocate(backend, T, (nslots, nprobs))
    out_u = allocate(backend, U, (nstate, nslots, nprobs))
    times = [T[] for _ in probs]
    states = [Vector{U}[] for _ in probs]
    host_out_t = Matrix{T}(undef, nslots, nprobs)
    host_out_u = Array{U}(undef, nstate, nslots, nprobs)
    host_out_counts = Vector{Int}(undef, nprobs)
    if save_steps
        for i in eachindex(probs)
            t0, tf = spans[i]
            start = something(save_start, true)
            stop = something(save_end, true)
            if (t0 != tf && start) || (t0 == tf && (start || stop))
                push!(times[i], t0)
                push!(states[i], host_u[:, i])
            end
        end
    end

    coeffs = independent_tsit5_coefficients(T)
    kernel = independent_tsit5_kernel(backend)
    wgs = workgroupsize(backend, nprobs)
    while any(clock -> clock.retcode == ReturnCode.Default, clocks)
        kernel(
            f, iip, u, p, work, device_clocks, ends, samples, sample_counts,
            out_t, out_u, out_counts, coeffs, options, Val(save_steps);
            ndrange = nprobs, workgroupsize = wgs
        )
        copyto!(clocks, device_clocks)
        if save_steps
            copyto!(host_out_t, out_t)
            copyto!(host_out_u, out_u)
            copyto!(host_out_counts, out_counts)
            independent_collect_samples!(times, states, host_out_t, host_out_u, host_out_counts)
        end
    end
    if !save_steps
        copyto!(host_out_t, out_t)
        copyto!(host_out_u, out_u)
        independent_collect_samples!(times, states, host_out_t, host_out_u, [clock.nsaved for clock in clocks])
    end

    failed_ends = filter(eachindex(probs)) do i
        clock = clocks[i]
        clock.retcode == ReturnCode.Success && return false
        save_reached_end = something(save_end, save_steps || last(spans[i]) in grids[i])
        return save_reached_end && (isempty(times[i]) || last(times[i]) != clock.t)
    end
    if !isempty(failed_ends)
        reached_states = Array(u)
        for i in failed_ends
            push!(times[i], clocks[i].t)
            push!(states[i], reached_states[:, i])
        end
    end

    return map(eachindex(probs)) do i
        t0, tf = spans[i]
        if save_steps && save_end === false && t0 != tf && !isempty(times[i]) && last(times[i]) == tf
            pop!(times[i])
            pop!(states[i])
        end
        clock = clocks[i]
        stats = SciMLBase.DEStats(0)
        stats.naccept = clock.naccept
        stats.nreject = clock.nreject
        nsteps = clock.naccept + clock.nreject
        stats.nf = iszero(nsteps) ? 0 : 6 * nsteps + 1
        return SciMLBase.build_solution(
            probs[i], alg, times[i], states[i]; stats, retcode = clock.retcode,
            dense = false, calculate_error = false
        )
    end
end

function independent_collect_samples!(times, states, ts, us, counts)
    for i in eachindex(times)
        for j in 1:counts[i]
            push!(times[i], ts[j, i])
            push!(states[i], us[:, j, i])
        end
    end
    return nothing
end
