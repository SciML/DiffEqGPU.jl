@inline ordinary_batch_column(A::AbstractMatrix, i) = @inbounds view(A, :, i)
@inline ordinary_batch_column(A::AbstractArray{T, 3}, i) where {T} = @inbounds view(A, :, :, i)

@muladd @kernel function ordinary_batch_device_kernel!(
        dest, @Const(states), @Const(lane_times), @Const(params),
        f, ::Val{IIP}, ::Val{Kind}
    ) where {IIP, Kind}
    i = @index(Global, Linear)
    out = ordinary_batch_column(dest, i)
    state = ordinary_batch_column(states, i)
    @inbounds begin
        lane, time = lane_times[i]
        p = ensemble_param(params, lane)
        if IIP
            if Kind === :jac
                for j in 1:length(out)
                    out[j] = zero(eltype(out))
                end
            end
            f(out, state, p, time)
        else
            result = f(state, p, time)
            for j in 1:length(out)
                out[j] = result[j]
            end
        end
    end
end

function ordinary_batch_device_cache(backend, request, capacity)
    host = (
        states = Matrix{eltype(request.state)}(undef, length(request.state), capacity),
        dest = Array{eltype(request.dest)}(undef, size(request.dest)..., capacity),
        lane_times = Vector{Tuple{Int, typeof(request.time)}}(undef, capacity),
    )
    device = map(buffer -> allocate(backend, eltype(buffer), size(buffer)), host)
    return (; host, device)
end

function run_ordinary_batch!(
        backend, device_params, f, iip::Val,
        bucket::Vector{OrdinaryBatchRequest{Kind, Y, U, T}}, caches, capacity
    ) where {Kind, Y, U, T}
    n = length(bucket)
    iszero(n) && return nothing
    n <= capacity || throw(ArgumentError("Device evaluation batch exceeds its capacity."))
    request = first(bucket)
    request_type = typeof(request)
    cache = get(caches, request_type, nothing)
    if cache === nothing || length(cache.host.lane_times) < n ||
            size(cache.host.states, 1) != length(request.state) ||
            size(cache.host.dest) != (size(request.dest)..., length(cache.host.lane_times))
        cache = ordinary_batch_device_cache(backend, request, min(capacity, nextpow(2, n)))
        caches[request_type] = cache
    end
    return run_ordinary_batch_cached!(backend, device_params, f, iip, Val(Kind), bucket, cache)
end

function run_ordinary_batch_cached!(backend, device_params, f, iip, kind, bucket, cache)
    (; host, device) = cache
    ns = size(host.states, 1)
    dest_size = size(first(bucket).dest)
    ny = length(first(bucket).dest)
    n = length(bucket)
    for (i, request) in enumerate(bucket)
        length(request.state) == ns && size(request.dest) == dest_size || throw(
            ArgumentError("A device evaluation batch must share a state length and destination shape.")
        )
        copyto!(host.states, (i - 1) * ns + 1, request.state, firstindex(request.state), ns)
        host.lane_times[i] = (request.lane, request.time)
    end

    copyto!(device.states, 1, host.states, 1, ns * n)
    copyto!(device.lane_times, 1, host.lane_times, 1, n)
    ordinary_batch_device_kernel!(backend)(
        device.dest, device.states, device.lane_times, device_params, f, iip, kind;
        ndrange = n, workgroupsize = workgroupsize(backend, n)
    )
    copyto!(host.dest, 1, device.dest, 1, ny * n)
    for (i, request) in enumerate(bucket)
        copyto!(request.dest, firstindex(request.dest), host.dest, (i - 1) * ny + 1, ny)
    end
    return nothing
end
