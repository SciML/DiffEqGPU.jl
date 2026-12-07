struct OrdinaryBatchRequest{Kind, Y, U, T}
    lane::Int
    dest::Y
    state::U
    time::T
    reply::Channel{Nothing}
end

struct OrdinaryBatchFunction{Kind, C}
    requests::C
    lane::Int
    owner::Task
    reply::Channel{Nothing}
end

function (f::OrdinaryBatchFunction{Kind})(dest::Y, u::U, p, t::T) where {Kind, Y, U, T}
    reply = current_task() === f.owner ? f.reply : Channel{Nothing}(1)
    put!(f.requests, OrdinaryBatchRequest{Kind, Y, U, T}(f.lane, dest, u, t, reply))
    take!(reply)
    return nothing
end

function ordinary_batch_trajectory(prob, alg, requests, lane; kwargs...)
    f = prob.f
    owner = current_task()
    reply = Channel{Nothing}(1)
    batch_f = OrdinaryBatchFunction{:rhs, typeof(requests)}(requests, lane, owner, reply)
    jac = SciMLBase.has_jac(f) ? OrdinaryBatchFunction{:jac, typeof(requests)}(requests, lane, owner, reply) : nothing
    tgrad = SciMLBase.has_tgrad(f) ? OrdinaryBatchFunction{:tgrad, typeof(requests)}(requests, lane, owner, reply) : nothing
    ode_f = ODEFunction{true, SciMLBase.FullSpecialize}(
        batch_f; jac, tgrad, f.mass_matrix, f.jac_prototype, f.sparsity, f.colorvec,
        f.observed, f.sys
    )
    wrapped = ODEProblem(ode_f, Array(prob.u0), prob.tspan, prob.p, prob.problem_type; prob.kwargs...)
    sol = solve(wrapped, alg; kwargs..., dense = false)
    return SciMLBase.build_solution(prob, alg, sol.t, sol.u; sol.stats, sol.retcode)
end

function check_ordinary_batch(probs)
    prob = first(probs)
    prob isa ODEProblem && prob.f isa ODEFunction ||
        throw(ArgumentError("Independent array adaptivity requires ODEProblem trajectories."))
    f = prob.f
    param_layout = ordinary_batch_param_layout(prob.p)
    for candidate in probs
        candidate isa ODEProblem && candidate.f isa ODEFunction ||
            throw(ArgumentError("Independent array adaptivity requires ODEProblem trajectories."))
        cf = candidate.f
        cf.f === f.f && cf.jac === f.jac && cf.tgrad === f.tgrad &&
            SciMLBase.isinplace(candidate) == SciMLBase.isinplace(prob) ||
            throw(ArgumentError("Independent array adaptivity requires common RHS and derivative functions."))
        candidate.u0 isa AbstractVector && !isempty(candidate.u0) && length(candidate.u0) == length(prob.u0) ||
            throw(ArgumentError("Independent array adaptivity requires nonempty vector states with a common length."))
        ordinary_batch_param_layout(candidate.p) === param_layout ||
            throw(ArgumentError("Independent array adaptivity requires a common parameter layout."))
        if any(!isnothing, (cf.jvp, cf.vjp, cf.paramjac, cf.vjp_p, cf.Wfact, cf.Wfact_t, cf.W_prototype)) ||
                SciMLBase.has_initialization_data(cf) ||
                (hasproperty(cf, :nlstep_data) && cf.nlstep_data !== nothing)
            throw(ArgumentError("Use an ODEFunction with RHS, jac, and tgrad evaluations for independent array adaptivity."))
        end
        get(candidate.kwargs, :callback, nothing) === nothing && !get(candidate.kwargs, :dense, false) ||
            throw(ArgumentError("Independent array adaptivity requires plain ODEs with callback = nothing and dense = false."))
        check_ordinary_problem_keywords(candidate.kwargs)
    end
    return nothing
end

ordinary_batch_param_layout(p) = typeof(p)
ordinary_batch_param_layout(p::AbstractVector{T}) where {T <: Number} = (T, length(p))
function ordinary_batch_param_layout(p::AbstractArray)
    throw(ArgumentError("Use a scalar, a numeric vector, or a GPU-compatible struct for trajectory parameters."))
end

function check_ordinary_problem_keywords(kwargs)
    any(key -> haskey(kwargs, key), (:p, :u0, :tspan)) &&
        throw(ArgumentError("Set p, u0, and tspan on the ODEProblem returned by prob_func."))
    return nothing
end

function run_ordinary_evaluations!(backend, params, funcs, iip, bucket::Vector{<:OrdinaryBatchRequest{Kind}}, caches, n) where {Kind}
    isempty(bucket) && return nothing
    return run_ordinary_batch!(backend, params, getproperty(funcs, Kind), iip, bucket, caches, n)
end

function enqueue_ordinary_batch!(buckets, event)
    event isa Int && return 1
    bucket = get!(Vector{typeof(event)}, buckets, typeof(event))
    push!(bucket, event)
    return 0
end

function serve_ordinary_batches!(requests, backend, params, f, iip, n)
    buckets = Dict{DataType, Vector}()
    caches = Dict{DataType, Any}()
    remaining = n
    event = nothing
    failure = nothing
    try
        while remaining > 0
            event = take!(requests)
            remaining -= enqueue_ordinary_batch!(buckets, event)
            event = nothing
            yield()
            while isready(requests)
                event = take!(requests)
                remaining -= enqueue_ordinary_batch!(buckets, event)
                event = nothing
            end
            for bucket in values(buckets)
                run_ordinary_evaluations!(backend, params, f, iip, bucket, caches, max(n, length(bucket)))
                for request in bucket
                    put!(request.reply, nothing)
                end
                empty!(bucket)
            end
        end
    catch err
        failure = err isa Exception ? err : ErrorException(string(err))
        rethrow()
    finally
        if failure === nothing
            close(requests)
        else
            close(requests, failure)
            event isa OrdinaryBatchRequest && close(event.reply, failure)
            for bucket in values(buckets), request in bucket
                close(request.reply, failure)
            end
            while isready(requests)
                event = take!(requests)
                event isa OrdinaryBatchRequest && close(event.reply, failure)
            end
        end
    end
    return nothing
end

function solve_independent_ordinary(
        probs, alg, backend;
        unstable_check = default_unstable_check, callback = nothing, dense = false, kwargs...
    )
    alg isa SciMLBase.AbstractODEAlgorithm && !(alg isa GPUODEAlgorithm) ||
        throw(ArgumentError("Independent array adaptivity requires an OrdinaryDiffEq ODE solver."))
    callback === nothing && !dense ||
        throw(ArgumentError("Independent array adaptivity requires callback = nothing and dense = false."))
    check_ordinary_problem_keywords(kwargs)
    check_ordinary_batch(probs)
    n = length(probs)
    requests = Channel{Union{Int, OrdinaryBatchRequest}}(n)
    params = adapt(backend, pack_ordinary_parameters(probs))
    f = first(probs).f
    funcs = (; rhs = f.f, jac = f.jac, tgrad = f.tgrad)
    iip = Val(SciMLBase.isinplace(first(probs)))
    opts = unstable_check === default_unstable_check ? kwargs : (; kwargs..., unstable_check)

    local workers
    try
        @sync begin
            workers = map(eachindex(probs)) do lane
                @async try
                    ordinary_batch_trajectory(probs[lane], alg, requests, lane; opts...)
                finally
                    isopen(requests) && put!(requests, lane)
                end
            end
            @async serve_ordinary_batches!(requests, backend, params, funcs, iip, n)
        end
    finally
        isopen(requests) && close(requests)
    end
    return map(fetch, workers)
end
