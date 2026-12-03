const independent_tsit5_chunk = 32

struct IndependentTsit5Clock{T}
    t::T
    dt::T
    qold::T
    naccept::Int
    nreject::Int
    nsaved::Int
    retcode::ReturnCode.T
end

function independent_tsit5_coefficients(::Type{T}) where {T}
    nodes, weights, residual, interpolation = tsit5_adaptive_tableau(T)
    a21, a31, a32, a41, a42, a43, a51, a52, a53, a54,
        a61, a62, a63, a64, a65, a71, a72, a73, a74, a75, a76 = weights
    rows = (
        (a21,), (a31, a32), (a41, a42, a43), (a51, a52, a53, a54),
        (a61, a62, a63, a64, a65), (a71, a72, a73, a74, a75, a76),
    )
    controller = build_adaptive_controller_cache(GPUTsit5(), T)
    return (; nodes, rows, residual, interpolation, controller)
end

@inline function independent_rhs!(f, ::Val{true}, dest, u, p, t)
    f(dest, u, p, t)
    return nothing
end

@inline function independent_rhs!(f, ::Val{false}, dest, u, p, t)
    value = f(u, p, t)
    @inbounds for j in eachindex(dest)
        dest[j] = value[j]
    end
    return nothing
end

@inline @muladd function independent_tsit5_increment(work, j, weights)
    z = zero(promote_type(eltype(work), eltype(weights)))
    @inbounds for k in eachindex(weights)
        z += weights[k] * work[j, k]
    end
    return z
end

@inline @inbounds @muladd function independent_tsit5_stage!(
        f, iip, dest, u, work, p, stage_time, dt, weights, stage
    )
    for j in eachindex(dest)
        dest[j] = u[j] + dt * independent_tsit5_increment(work, j, weights)
    end
    independent_rhs!(f, iip, @view(work[:, stage]), dest, p, stage_time)
    return nothing
end

@inline @inbounds @muladd function independent_tsit5_trial!(f, iip, u, work, p, t, tnext, coeffs, options)
    dt = tnext - t
    c1, c2, c3, c4 = coeffs.nodes
    a2, a3, a4, a5, a6, a7 = coeffs.rows
    stage_state = @view work[:, 8]
    trial = @view work[:, 9]
    independent_tsit5_stage!(f, iip, stage_state, u, work, p, t + c1 * dt, dt, a2, 2)
    independent_tsit5_stage!(f, iip, stage_state, u, work, p, t + c2 * dt, dt, a3, 3)
    independent_tsit5_stage!(f, iip, stage_state, u, work, p, t + c3 * dt, dt, a4, 4)
    independent_tsit5_stage!(f, iip, stage_state, u, work, p, t + c4 * dt, dt, a5, 5)
    independent_tsit5_stage!(f, iip, stage_state, u, work, p, tnext, dt, a6, 6)
    independent_tsit5_stage!(f, iip, trial, u, work, p, tnext, dt, a7, 7)

    err = zero(promote_type(eltype(u), typeof(dt)))
    for j in eachindex(u)
        isfinite(trial[j]) || return oftype(dt, Inf)
        residual = dt * independent_tsit5_increment(work, j, coeffs.residual)
        scale = options.abstol + options.reltol * max(abs(u[j]), abs(trial[j]))
        err += iszero(residual) ? zero(err) : abs2(residual / scale)
    end
    return oftype(dt, sqrt(err / length(u)))
end

@inline @inbounds function independent_tsit5_save!(times, states, slot, t, u)
    times[slot] = t
    for j in eachindex(u)
        states[j, slot] = u[j]
    end
    return nothing
end

@inline @inbounds @muladd function independent_tsit5_save_samples!(
        times, states, requests, nsaved, nrequested,
        t, tnext, u, work, interpolation, forward
    )
    dt = tnext - t
    while nsaved < nrequested
        slot = nsaved + 1
        ts = requests[slot]
        (forward ? ts > tnext : ts < tnext) && break
        if ts == tnext
            independent_tsit5_save!(times, states, slot, ts, @view(work[:, 9]))
        else
            weights = tsit5_interpolation_weights(interpolation, (ts - t) / dt)
            times[slot] = ts
            for j in eachindex(u)
                states[j, slot] = u[j] + dt * independent_tsit5_increment(work, j, weights)
            end
        end
        nsaved = slot
    end
    return nsaved
end

@inline function independent_tsit5_retry(t, tnext, magnitude, dt, dtmin, forward)
    retry = t + (forward ? dt : -dt)
    if dt >= magnitude || retry == tnext
        # A smaller proposal can round back to the rejected stage time.
        interior = forward ? prevfloat(tnext) : nextfloat(tnext)
        dt = min(dt, abs(interior - t), prevfloat(magnitude))
        retry = t + (forward ? dt : -dt)
        if retry == tnext
            dt = prevfloat(dt)
            retry = t + (forward ? dt : -dt)
        end
    end
    interior = forward ? t < retry < tnext : tnext < retry < t
    return dt, interior && dt >= dtmin && abs(retry - t) >= dtmin
end

@inline @inbounds @muladd function advance_independent_tsit5!(
        f, iip, u, p, work, clock, tf, requests, nrequested,
        times, states, coeffs, options, ::Val{save_steps}
    ) where {save_steps}
    (; t, dt, qold, naccept, nreject, nsaved, retcode) = clock
    nchunk = 0
    if !save_steps
        while nsaved < nrequested && requests[nsaved + 1] == t
            nsaved += 1
            independent_tsit5_save!(times, states, nsaved, t, u)
        end
    end

    beta1, beta2, qmax, qmin, gamma, qoldinit, _ = coeffs.controller
    forward = tf >= t
    attempts = save_steps ? independent_tsit5_chunk : 4 * independent_tsit5_chunk
    for _ in 1:attempts
        t == tf && break
        if naccept + nreject >= options.maxiters
            retcode = ReturnCode.MaxIters
            break
        end

        remaining = abs(tf - t)
        proposed = clamp(dt, options.dtmin, options.dtmax)
        tnext = proposed >= remaining ? tf : t + (forward ? proposed : -proposed)
        if tnext == t
            retcode = ReturnCode.DtLessThanMin
            break
        end
        magnitude = abs(tnext - t)
        if iszero(naccept + nreject)
            independent_rhs!(f, iip, @view(work[:, 1]), u, p, t)
        end
        err = independent_tsit5_trial!(f, iip, u, work, p, t, tnext, coeffs, options)
        if isfinite(err) && err <= one(err)
            q = iszero(err) ? inv(qmax) : _controller_pow(err, beta1) / _controller_pow(qold, beta2) / gamma
            dt = magnitude / clamp(q, inv(qmax), inv(qmin))
            qold = max(err, qoldinit)
            if save_steps
                nchunk += 1
                independent_tsit5_save!(times, states, nchunk, tnext, @view(work[:, 9]))
            else
                nsaved = independent_tsit5_save_samples!(
                    times, states, requests, nsaved, nrequested,
                    t, tnext, u, work, coeffs.interpolation, forward
                )
            end
            for j in eachindex(u)
                u[j] = work[j, 9]
                work[j, 1] = work[j, 7]
            end
            t = tnext
            naccept += 1
        else
            nreject += 1
            reduction = isfinite(err) ? min(inv(qmin), _controller_pow(err, beta1) / gamma) : inv(qmin)
            proposed = max(options.dtmin, magnitude / reduction)
            dt, can_retry = independent_tsit5_retry(t, tnext, magnitude, proposed, options.dtmin, forward)
            if !can_retry
                retcode = isfinite(err) ? ReturnCode.DtLessThanMin : ReturnCode.Failure
                break
            end
        end
    end
    t == tf && (retcode = ReturnCode.Success)
    return IndependentTsit5Clock(t, dt, qold, naccept, nreject, nsaved, retcode), nchunk
end

@muladd @kernel function independent_tsit5_kernel(
        f, iip, u, @Const(p), work, clocks, @Const(endpoints),
        @Const(sample_times), @Const(sample_counts), saved_times, saved_states, chunk_counts,
        coeffs, options, save_steps
    )
    i = @index(Global, Linear)
    @inbounds begin
        clock = clocks[i]
        chunk_counts[i] = 0
        if clock.retcode == ReturnCode.Default
            updated, nchunk = advance_independent_tsit5!(
                f, iip, @view(u[:, i]), ensemble_param(p, i), @view(work[:, :, i]),
                clock, endpoints[i], @view(sample_times[:, i]), sample_counts[i],
                @view(saved_times[:, i]), @view(saved_states[:, :, i]), coeffs, options, save_steps
            )
            clocks[i] = updated
            chunk_counts[i] = nchunk
        end
    end
end
