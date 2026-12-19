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
    elseif within_autodiff()
        # An event exactly at the step end leaves the values unchanged, but its time may
        # carry a different sensitivity than the step end, which must reach the state.
        # The difference of equal interpolated values is +0.0, so `u` is unchanged.
        integrator.u = integrator.u - (integrator(integrator.t) - integrator(t))
        integrator.t = t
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

        time, upcrossing,
            event_occurred,
            event_idx,
            idx,
            counter = DiffEqBase.find_first_continuous_callback(
            integrator,
            continuous_callbacks...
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

    root = rootfind == SciMLBase.LeftRootFind ? left : right
    return within_autodiff() ? _implicit_root(f, root) : root
end

struct EventTimeTag end

@inline _event_time_derivative(y::ForwardDiff.Dual{EventTimeTag}) = ForwardDiff.partials(y, 1)
@inline _event_time_derivative(y) = zero(y)
@inline _event_value(y::ForwardDiff.Dual{EventTimeTag}) = ForwardDiff.value(y)
@inline _event_value(y) = y

# The bracketing iterations carry no derivative information about the root, so attach
# the implicit-function-theorem sensitivity dτ = -∂f/∂θ / ∂f/∂t at the converged root.
# Both partials come from one dual evaluation at the detached root, which interpolates
# the state even at a step endpoint, so ∂f/∂θ holds the evaluation time fixed instead of
# following a moving endpoint. The correction is identically zero in the primal, so the
# root is unchanged, and its zero numerator makes the slope's own sensitivity drop out.
@inline function _implicit_root(f, root)
    t = ignore_derivatives(root)
    y = f(ForwardDiff.Dual{EventTimeTag}(t, one(t)))
    slope = _event_time_derivative(y)
    ft = _event_value(y)
    if iszero(slope) || !isfinite(slope) || !isfinite(ft)
        error("Cannot differentiate a continuous callback event time: the condition's time derivative at the event is zero or non-finite (tangential or singular crossing).")
    end
    return t - convert(typeof(t), (ft - ignore_derivatives(ft)) / slope)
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
    zero_func(abst, p = nothing) = DiffEqBase.get_condition(integrator, callback, abst)

    if !event_occurred
        callback_t = integrator.t
        residual = zero(bottom_condition)
    elseif callback.rootfind == SciMLBase.NoRootFind
        callback_t = top_t
        residual = zero(bottom_condition)
    elseif iszero(top_sign)
        callback_t = within_autodiff() ? _implicit_root(zero_func, top_t) : top_t
        residual = zero(bottom_condition)
    else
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

# Event-time derivatives must include the interpolated state's dependence on time, so
# they always interpolate instead of reusing the stored endpoint states.
@inline function DiffEqBase.get_condition(
        integrator::SciMLBase.AbstractODEIntegrator{
            AlgType,
            IIP,
            S, T,
        },
        callback,
        abst::ForwardDiff.Dual{EventTimeTag}
    ) where {
        AlgType <: GPUODEAlgorithm, IIP, S, T,
    }
    return callback.condition(integrator(abst), abst, integrator)
end
