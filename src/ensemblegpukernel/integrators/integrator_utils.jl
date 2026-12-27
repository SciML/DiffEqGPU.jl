function build_adaptive_controller_cache(alg::A, ::Type{T}) where {A, T}
    beta1 = T(7 / (10 * alg_order(alg)))
    beta2 = T(2 / (5 * alg_order(alg)))
    qmax = T(10.0)
    qmin = T(1 / 5)
    gamma = T(9 / 10)
    qoldinit = T(1.0e-4)
    qold = qoldinit

    return beta1, beta2, qmax, qmin, gamma, qoldinit, qold
end

function build_adaptive_controller_cache(::GPUTsit5IController, ::Type{T}) where {T}
    return T(1 / 5), zero(T), T(5), T(1 / 5), T(9 / 10), T(1.0e-4), T(1.0e-4)
end

# Step-size controller power, through `fastpower` as in the OrdinaryDiffEq controllers.
# `fastpower` evaluates in Float32, so zero, NaN, Inf and values outside the normal Float32
# range use `^`, and a non-finite error estimate keeps producing a non-finite step size.
@inline _controller_pow(x, y) = floatmin(Float32) <= x <= floatmax(Float32) ?
    fastpower(x, y) : x^y

# `qold^beta2` of the PI controller. The I controller has `beta2 = 0`, so the factor is
# exactly one.
@inline _qold_factor(alg, qold, beta2) = _controller_pow(qold, beta2)
@inline _qold_factor(::GPUTsit5IController, qold, beta2) = one(qold)

# Step-size controller power for the hot loop: clamps positive finite IEEE floats to the
# normal Float32 range before calling `fastpower`, avoiding compiling a libdevice `pow`
# fallback into the GPU kernel. Values outside `[floatmin(Float32), floatmax(Float32)]`
# produce step-size ratios well outside `[inv(qmax), inv(qmin)]`, so the subsequent clamp
# yields identical step sizes while preserving `0`, `Inf`, and `NaN` behavior.
@inline function _step_controller_pow(x::T, y::T) where {T <: Union{Float16, Float32, Float64}}
    if isfinite(x) && x > zero(T)
        return fastpower(clamp(x, T(floatmin(Float32)), T(floatmax(Float32))), y)
    end
    if iszero(x)
        return y < zero(T) ? T(Inf) : zero(T)
    end
    return isinf(x) && x > zero(T) && y < zero(T) ? zero(T) : x
end
@inline _step_controller_pow(x, y) = _controller_pow(x, y)

@inline _step_qold_factor(alg, qold, beta2) = _step_controller_pow(qold, beta2)
@inline _step_qold_factor(
    ::GPUTsit5, qold::T, beta2::T
) where {T <: Union{Float16, Float32, Float64}} = fastpower(qold, beta2)
@inline _step_qold_factor(::GPUTsit5IController, qold, beta2) = one(qold)


@inline function _gpu_max(a::T, b::T) where {T <: Union{Float32, Float64}}
    return @fastmath max(a, b)
end
@inline function _gpu_min(a::T, b::T) where {T <: Union{Float32, Float64}}
    return @fastmath min(a, b)
end
@inline function _gpu_err2(tmp::StaticArrays.SArray{<:Any, T}) where {T <: Union{Float32, Float64}}
    return sum(abs2, tmp) * inv(T(length(tmp)))
end
@inline function _gpu_log2_f32(x::T) where {T <: Union{Float32, Float64}}
    return @fastmath log2(Float32(clamp(x, T(floatmin(Float32)), T(floatmax(Float32)))))
end
@inline _gpu_exp2(::Type{T}, x::Float32) where {T <: Union{Float32, Float64}} = T(@fastmath exp2(x))

@inline function _use_fast_stiff_pi(
        ::Type{<:StaticArrays.SArray{<:Any, T}}, ::Type{T}
    ) where {T <: Union{Float32, Float64}}
    return true
end
@inline _use_fast_stiff_pi(::Type, ::Type) = false

@inline function _gpu_stiff_err2(
        err::S, uprev::S, u::S, abstol, reltol
    ) where {T <: Union{Float32, Float64}, S <: StaticArrays.SArray{<:Any, T}}
    tmp = err ./ (abstol .+ _gpu_max.(abs.(uprev), abs.(u)) .* reltol)
    return _gpu_err2(tmp)
end

@inline function _gpu_stiff_pi_control(
        err2::T, dt::T, log2_qold2::Float32,
        beta1::T, beta2::T, qmax::T, qmin::T, gamma::T, qoldinit::T
    ) where {T <: Union{Float32, Float64}}
    if err2 > one(T)
        if isinf(err2)
            return false, dt * qmin, log2_qold2
        end
        log2_e2 = _gpu_log2_f32(err2)
        return false, dt * _gpu_max(qmin, gamma * _gpu_exp2(T, Float32(-beta1 * 0.5) * log2_e2)), log2_qold2
    end
    log2_qoldinit2 = Float32(log2(Float32(qoldinit) * Float32(qoldinit)))
    if isnan(err2)
        return true, dt * err2, log2_qoldinit2
    elseif iszero(err2)
        return true, dt * min(qmax, gamma * qmax), log2_qoldinit2
    else
        log2_e2 = _gpu_log2_f32(err2)
        expo = muladd(Float32(-beta1 * 0.5), log2_e2, Float32(beta2 * 0.5) * log2_qold2)
        fac = _gpu_max(qmin, _gpu_min(qmax, gamma * _gpu_exp2(T, expo)))
        return true, dt * fac, _gpu_max(log2_e2, log2_qoldinit2)
    end
end

@inline function _stiff_pi_control_generic(
        EEst, dt, qold, beta1, beta2, qmax, qmin, gamma, qoldinit
    )
    inv_q11 = _step_controller_pow(EEst, -beta1)
    if EEst > 1
        return false, dt * max(qmin, gamma * inv_q11), qold
    end
    if iszero(EEst)
        fac = min(qmax, gamma * qmax)
    else
        fac = max(qmin, min(qmax, gamma * inv_q11 * _step_controller_pow(qold, beta2)))
    end
    return true, dt * fac, max(EEst, qoldinit)
end

# Whether a pending tstop before `tf` falls inside the step just accepted from `integ.t`.
@inline function _tstop_in_step(integ, tf, ::Type{T}) where {T}
    tstops = integ.tstops
    (tstops === nothing || integ.tstops_idx > length(tstops)) && return false
    stop = @inbounds tstops[integ.tstops_idx]
    return stop < tf && stop - integ.t - integ.dt - T(100) * eps(T) < T(0)
end

# The next time the adaptive integrator has to land on exactly: the next pending
# tstop after `integ.t` and before `tf`, otherwise `tf`.
@inline function _next_stop(integ, tf)
    tstops = integ.tstops
    if tstops !== nothing && integ.tstops_idx <= length(tstops)
        stop = @inbounds tstops[integ.tstops_idx]
        integ.t < stop < tf && return stop
    end
    return tf
end

@inline function _adaptive_trial_dt(integ, tf, t)
    gap = abs(_next_stop(integ, tf) - t)
    return integ.tdir * min(abs(integ.dtnew), gap), gap
end

@inline function _reject_adaptive_dt(dt, gap, dtmin, at_stop_gap)
    dt < dtmin || return false
    return !(at_stop_gap && dt > zero(dt) && abs(dt) == gap)
end

@inline function _adaptive_next_dtnew(dtnew, dt, dtmin, next_gap)
    proposed = abs(dtnew)
    abs(dt) < dtmin && (proposed = max(proposed, dtmin))
    return min(proposed, next_gap)
end

# A step that ends at a tstop marks it as reached. When a callback then moves `t` back to
# before that tstop, make it pending again and keep the next adaptive step from passing it.
@inline function _restore_tstop_after_t!(integ)
    tstops = integ.tstops
    (tstops === nothing || integ.tstops_idx == 1) && return nothing
    stop = @inbounds tstops[integ.tstops_idx - 1]
    if integ.t < stop
        integ.tstops_idx -= 1
        if hasfield(typeof(integ), :dtnew)
            integ.dtnew = min(integ.dtnew, stop - integ.t)
        end
    end
    return nothing
end

@inline function savevalues!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S,
            T,
        }, ts,
        us,
        force = false
    ) where {AlgType <: GPUODEAlgorithm, IIP, S, T}
    saved, savedexactly = false, false

    saveat = integrator.saveat
    save_everystep = integrator.save_everystep

    if saveat === nothing && save_everystep
        saved = true
        savedexactly = true
        # The rows are allocated from `dt` and `tstops`. Events and a last step past the end of
        # the time span can take more steps than that.
        if integrator.step_idx <= length(us)
            @inbounds us[integrator.step_idx] = integrator.u
            @inbounds ts[integrator.step_idx] = integrator.t
        end
        integrator.step_idx += 1
    elseif saveat !== nothing
        saved = true
        savedexactly = true
        _save_saveat_through!(integrator, ts, us, integrator.t)
    end

    return saved, savedexactly
end

# Size of the latest step, from `tprev` to its end before any callback moved `t`. The
# adaptive integrators keep it in `dt`; the fixed-step ones keep the requested step size
# there, which a step that ends at a tstop does not cover in full.
@inline _step_dt(integrator) = hasfield(typeof(integrator), :dtstep) ?
    integrator.dtstep : integrator.dt

# Interpolate and store the pending `saveat` points up to and including `t`.
@inline function _save_saveat_through!(integrator, ts, us, t)
    saveat = integrator.saveat
    dt = _step_dt(integrator)
    while integrator.cur_t <= length(saveat) && saveat[integrator.cur_t] <= t
        savet = saveat[integrator.cur_t]
        Θ = (savet - integrator.tprev) / dt
        @inbounds us[integrator.cur_t] = _ode_interpolant(
            Θ, dt,
            integrator.uprev, integrator
        )
        @inbounds ts[integrator.cur_t] = savet
        integrator.cur_t += 1
    end
    return nothing
end

@inline function DiffEqBase.terminate!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP, S,
            T,
        },
        retcode = ReturnCode.Terminated
    ) where {
        AlgType <:
        GPUODEAlgorithm,
        IIP,
        S,
        T,
    }
    return integrator.retcode = retcode
end

@inline function apply_discrete_callback!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S, T,
        },
        ts, us,
        callback::GPUDiscreteCallback
    ) where {
        AlgType <:
        GPUODEAlgorithm,
        IIP, S, T,
    }
    saved_in_cb = false
    if callback.condition(integrator.u, integrator.t, integrator)
        # handle saveat
        _, savedexactly = savevalues!(integrator, ts, us)
        saved_in_cb = true
        integrator.u_modified = true
        callback.affect!(integrator)
    end
    return integrator.u_modified, saved_in_cb
end

@inline function apply_discrete_callback!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S, T,
        },
        ts, us,
        callback::GPUDiscreteCallback,
        args...
    ) where {
        AlgType <: GPUODEAlgorithm, IIP,
        S, T,
    }
    return apply_discrete_callback!(
        integrator, ts, us,
        apply_discrete_callback!(integrator, ts, us, callback)...,
        args...
    )
end

@inline function apply_discrete_callback!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S, T,
        },
        ts, us,
        discrete_modified::Bool,
        saved_in_cb::Bool, callback::GPUDiscreteCallback,
        args...
    ) where {
        AlgType <: GPUODEAlgorithm, IIP,
        S, T,
    }
    bool,
        saved_in_cb2 = apply_discrete_callback!(
        integrator, ts, us,
        apply_discrete_callback!(
            integrator, ts,
            us, callback
        )...,
        args...
    )
    return discrete_modified || bool, saved_in_cb || saved_in_cb2
end

@inline function apply_discrete_callback!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S, T,
        },
        ts, us,
        discrete_modified::Bool,
        saved_in_cb::Bool,
        callback::GPUDiscreteCallback
    ) where {
        AlgType <:
        GPUODEAlgorithm,
        IIP, S, T,
    }
    bool, saved_in_cb2 = apply_discrete_callback!(integrator, ts, us, callback)
    return discrete_modified || bool, saved_in_cb || saved_in_cb2
end

@inline function interpolate(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S,
            T,
        },
        t
    ) where {AlgType <: GPUODEAlgorithm, IIP, S, T}
    dt = _step_dt(integrator)
    θ = (t - integrator.tprev) / dt
    b1θ, b2θ, b3θ, b4θ, b5θ, b6θ, b7θ = SimpleDiffEq.bθs(integrator.rs, θ)
    return integrator.uprev +
        dt *
        (
        b1θ * integrator.k1 + b2θ * integrator.k2 + b3θ * integrator.k3 +
            b4θ * integrator.k4 + b5θ * integrator.k5 + b6θ * integrator.k6 +
            b7θ * integrator.k7
    )
end

@inline function _change_t_via_interpolation!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S,
            T,
        },
        t,
        modify_save_endpoint::Type{Val{T1}}
    ) where {
        AlgType <:
        GPUODEAlgorithm,
        IIP,
        S,
        T,
        T1,
    }
    # Can get rid of an allocation here with a function
    # get_tmp_arr(integrator.cache) which gives a pointer to some
    # cache array which can be modified.
    return if integrator.tdir * t < integrator.tdir * integrator.tprev
        error("Current interpolant only works between tprev and t")
    elseif t != integrator.t
        integrator.u = integrator(t)
        integrator.step_idx -= Int(round((integrator.t - t) / integrator.dt))
        integrator.t = t
        #integrator.dt = integrator.t - integrator.tprev
    end
end
@inline function DiffEqBase.change_t_via_interpolation!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S,
            T,
        },
        t,
        modify_save_endpoint::Type{Val{T1}} = Val{
            false,
        }
    ) where {
        AlgType <:
        GPUODEAlgorithm,
        IIP,
        S,
        T,
        T1,
    }
    return _change_t_via_interpolation!(integrator, t, modify_save_endpoint)
end

@inline function apply_callback!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType, IIP,
            S, T,
        },
        callback::GPUContinuousCallback,
        cb_time, prev_sign, event_idx, ts,
        us
    ) where {AlgType <: GPUODEAlgorithm, IIP, S, T}
    state_t, state = _event_state(integrator, callback, cb_time, prev_sign)
    # An event at `tprev` itself would leave `t` where the previous step ended and run the
    # discrete callbacks there a second time, so `t` moves on by one floating-point number.
    # The state stays the one before the root: past it, another callback with the same
    # condition would see the sign change again.
    event_t = max(state_t, nextfloat(integrator.tprev))
    # The Rodas and Hermite interpolants read the end-of-step state from `integrator.u`,
    # which moving to the event overwrites, so `saveat` points are interpolated first.
    integrator.saveat === nothing || _save_saveat_through!(integrator, ts, us, event_t)
    DiffEqBase.change_t_via_interpolation!(integrator, state_t)
    integrator.u = state
    integrator.t = event_t
    _restore_tstop_after_t!(integrator)

    # The new absolute-time callback handling can leave dtnew ≈ 0 when
    # the step controller clamped it at tf before the callback moved t back.
    if hasfield(typeof(integrator), :dtnew) &&
            integrator.dtnew < convert(T, 1.0e-12)
        remaining = abs(integrator.tf - integrator.t)
        integrator.dtnew = min(
            callback.dtrelax * integrator.dt,
            remaining
        )
    end

    # handle saveat
    _, savedexactly = savevalues!(integrator, ts, us)
    saved_in_cb = true

    integrator.u_modified = true

    if prev_sign < 0
        if callback.affect! === nothing
            integrator.u_modified = false
        else
            callback.affect!(integrator)
        end
    elseif prev_sign > 0
        if callback.affect_neg! === nothing
            integrator.u_modified = false
        else
            callback.affect_neg!(integrator)
        end
    end

    return true, saved_in_cb
end

# Apply the callback at position `idx`. Recursion over the tuple keeps the call static when the
# callbacks have different types.
@inline function _apply_callback_at!(integrator, idx, callbacks::Tuple{Any}, args...)
    return apply_callback!(integrator, callbacks[1], args...)
end
@inline function _apply_callback_at!(integrator, idx, callbacks::Tuple, args...)
    return idx == 1 ? apply_callback!(integrator, callbacks[1], args...) :
        _apply_callback_at!(integrator, idx - 1, Base.tail(callbacks), args...)
end

@inline function handle_callbacks!(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP, S, T,
        },
        ts, us
    ) where {AlgType <: GPUODEAlgorithm, IIP, S, T}
    discrete_callbacks = integrator.callback.discrete_callbacks
    continuous_callbacks = integrator.callback.continuous_callbacks
    atleast_one_callback = false

    continuous_modified = false
    discrete_modified = false
    saved_in_cb = false
    if !(continuous_callbacks isa Tuple{})
        event_occurred = false

        # Inline the generated tuple method so the mutable integrator can stay off the device heap.
        time, upcrossing,
            event_occurred,
            event_idx,
            idx,
            counter = @inline DiffEqBase.find_first_continuous_callback(
            integrator,
            continuous_callbacks
        )

        if event_occurred
            integrator.event_last_time = idx
            integrator.vector_event_last_time = event_idx
            continuous_modified,
                saved_in_cb = _apply_callback_at!(
                integrator, idx, continuous_callbacks,
                time, upcrossing,
                event_idx, ts, us
            )
        else
            integrator.event_last_time = 0
            integrator.vector_event_last_time = 1
        end
    end
    if !(discrete_callbacks isa Tuple{})
        discrete_modified,
            saved_in_cb = apply_discrete_callback!(
            integrator, ts, us,
            discrete_callbacks...
        )
        return discrete_modified, saved_in_cb
    end

    return false, saved_in_cb
end

@inline function gpu_find_root(f, tup, rootfind)
    # Hand-written ITP (Interpolate, Truncate, Project) root finder.
    # GPU-compatible: no dynamic dispatch, no allocations, no SciMLBase wrappers.
    # Algorithm matches BracketingNonlinearSolve.ITP() defaults (scaled_k1=0.2, k2=2, n0=10).
    left, right = tup
    fl = f(left)
    fr = f(right)

    T = typeof(left)
    span0 = right - left
    k1 = T(0.2) / span0              # scaled_k1 * span0^(1-k2), k2=2
    ϵ_s = span0 * T(512)             # span0/2 * 2^n0, n0=10
    T0 = zero(fl)

    for _ in 1:100
        span = right - left
        mid = (left + right) / 2
        r = ϵ_s - span / 2

        # Interpolate: regula falsi
        x_f = left + span * fl / (fl - fr)

        # Truncate: limit step toward bisection midpoint
        δ = max(k1 * span * span, eps(x_f))
        diff = mid - x_f
        xt = ifelse(δ ≤ abs(diff), x_f + copysign(δ, diff), mid)

        # Project: keep within trust region around midpoint
        xp = ifelse(abs(xt - mid) ≤ r, xt, mid - copysign(r, diff))

        # Evaluate and update bracket
        yp = f(xp)
        yps = yp * sign(fr)
        if yps > T0
            right = xp
            fr = yp
        elseif yps < T0
            left = xp
            fl = yp
        else
            left = xp
            right = xp
            break
        end

        ϵ_s /= 2

        if nextfloat(left) ≥ right
            break
        end
    end

    if rootfind == SciMLBase.LeftRootFind
        return left
    else
        return right
    end
end

@inline function DiffEqBase.find_callback_time(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S,
            T,
        },
        callback::DiffEqGPU.GPUContinuousCallback,
        callback_idx
    ) where {
        AlgType <: GPUODEAlgorithm,
        IIP, S, T,
    }
    # Compute previous sign
    bottom_t = integrator.tprev
    bottom_condition = callback.condition(
        integrator.uprev, integrator.tprev,
        integrator
    )

    if integrator.event_last_time == callback_idx
        # If there was a previous event, nudge tprev on the right
        # side of the root (if necessary) to avoid repeat detection
        if abs(bottom_condition - integrator.last_event_error) <= callback.abstol
            bottom_t = integrator.tprev + _step_dt(integrator) * callback.repeat_nudge
            bottom_condition = DiffEqBase.get_condition(integrator, callback, bottom_t)
        end
    end
    bottom_sign = sign(bottom_condition)

    # Check if an event occurred
    top_t = integrator.t
    top_condition = DiffEqBase.get_condition(integrator, callback, top_t)
    top_sign = sign(top_condition)

    event_occurred = (
        (bottom_sign < 0 && callback.affect! !== nothing) ||
            (bottom_sign > 0 && callback.affect_neg! !== nothing)
    ) &&
        bottom_sign * top_sign <= 0

    event_idx = 1

    if !event_occurred
        callback_t = integrator.t
        residual = zero(bottom_condition)
    elseif callback.rootfind == SciMLBase.NoRootFind || iszero(top_sign)
        callback_t = top_t
        residual = zero(bottom_condition)
    else
        # The root function captures the mutable integrator and must inline into the kernel.
        @inline zero_func(abst) = DiffEqBase.get_condition(integrator, callback, abst)
        callback_t = gpu_find_root(zero_func, (bottom_t, top_t), callback.rootfind)
        residual = zero_func(callback_t)
    end

    return callback_t, bottom_sign, event_occurred, event_idx, residual
end

@inline function SciMLBase.get_tmp_cache(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S, T,
        }
    ) where {
        AlgType <:
        GPUODEAlgorithm,
        IIP,
        S,
        T,
    }
    return nothing
end

@inline function _state_at(integrator, t)
    return if t == integrator.t
        integrator.u
    elseif t == integrator.tprev
        integrator.uprev
    else
        integrator(t)
    end
end

# The time and state to apply an event at. `LeftRootFind` promises a state before the root, but
# the interpolant evaluated here can round differently than inside root finding, depending on
# where the compiler fuses multiply-adds. While the state is past the root, move back towards
# `tprev` in steps that double from one floating-point number.
@inline function _event_state(integrator, callback, t, prev_sign)
    u = _state_at(integrator, t)
    callback.rootfind == SciMLBase.LeftRootFind || return t, u
    shift = eps(t)
    while t > integrator.tprev && prev_sign * callback.condition(u, t, integrator) < 0
        t = max(t - shift, integrator.tprev)
        u = _state_at(integrator, t)
        shift += shift
    end
    return t, u
end

@inline function DiffEqBase.get_condition(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S, T,
        },
        callback,
        abst
    ) where {
        AlgType <: GPUODEAlgorithm, IIP, S, T,
    }
    return callback.condition(_state_at(integrator, abst), abst, integrator)
end
