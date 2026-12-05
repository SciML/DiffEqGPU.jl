@inline vector_time_column(A::AbstractMatrix, i) = @inbounds view(A, :, i)
@inline vector_time_column(A::AbstractArray{T, 3}, i) where {T} = @inbounds view(A, :, :, i)

@inline vector_time_active(::Nothing, i) = true
@inline vector_time_active(active, i) = @inbounds active[i]
@inline vector_time_active(masks::Tuple, i) = @inbounds masks[1][i] && !masks[2][i]

struct VectorTimeEvaluation{Kind, B, F, IIP, M}
    backend::B
    f::F
    iip::Val{IIP}
    active::M
end

function VectorTimeEvaluation{Kind}(backend, f, iip::Val{IIP}, active = nothing) where {Kind, IIP}
    return VectorTimeEvaluation{Kind, typeof(backend), typeof(f), IIP, typeof(active)}(backend, f, iip, active)
end

function VectorTimeEvaluation{Kind}(backend, f, iip::Bool, active = nothing) where {Kind}
    return VectorTimeEvaluation{Kind}(backend, f, Val(iip), active)
end

const VectorTimeRHS = VectorTimeEvaluation{:rhs}
const VectorTimeJacobian = VectorTimeEvaluation{:jac}
const VectorTimeGradient = VectorTimeEvaluation{:tgrad}

function (evaluation::VectorTimeEvaluation{Kind})(dest, states, params, t) where {Kind}
    n = size(states, 2)
    iszero(n) && return nothing
    backend = evaluation.backend
    vector_time_evaluation_kernel!(backend)(
        dest, states, params, adapt(backend, t.values), adapt(backend, evaluation.active),
        evaluation.f, evaluation.iip, Val(Kind); ndrange = n, workgroupsize = workgroupsize(backend, n)
    )
    return nothing
end

@muladd @kernel function vector_time_evaluation_kernel!(
        dest, states, params, @Const(times), @Const(active),
        f, ::Val{IIP}, ::Val{Kind}
    ) where {IIP, Kind}
    i = @index(Global, Linear)
    out = vector_time_column(dest, i)
    if vector_time_active(active, i)
        u = vector_time_column(states, i)
        p = ensemble_param(params, i)
        @inbounds t = times[i]
        if IIP
            if Kind === :jac
                for j in 1:length(out)
                    @inbounds out[j] = zero(eltype(out))
                end
            end
            f(out, u, p, t)
        else
            result = f(u, p, t)
            for j in 1:length(out)
                @inbounds out[j] = result[j]
            end
        end
    else
        for j in 1:length(out)
            @inbounds out[j] = zero(eltype(out))
        end
    end
end

struct VectorTimeLinearSolve{B}
    backend::B
end

function (::VectorTimeLinearSolve)(::Val{:init}, W)
    return similar(W, Int, (size(W, 1), size(W, 3)))
end

function (linsolve::VectorTimeLinearSolve)(::Val{:factor}, pivots, W, active, failed)
    n = size(W, 3)
    iszero(n) && return nothing
    backend = linsolve.backend
    vector_time_factor_kernel!(backend)(
        W, pivots, active, failed; ndrange = n, workgroupsize = workgroupsize(backend, n)
    )
    return nothing
end

function (linsolve::VectorTimeLinearSolve)(::Val{:solve}, pivots, dest, W, rhs, active, failed)
    n = size(W, 3)
    iszero(n) && return nothing
    backend = linsolve.backend
    vector_time_solve_kernel!(backend)(
        dest, W, pivots, rhs, active, failed; ndrange = n, workgroupsize = workgroupsize(backend, n)
    )
    return nothing
end

@muladd @kernel function vector_time_factor_kernel!(W, pivots, @Const(active), failed)
    i = @index(Global, Linear)
    @inbounds if active[i] && !failed[i]
        failed[i] = !vector_time_lu!(view(W, :, :, i), view(pivots, :, i))
    end
end

@muladd @inline function vector_time_lu!(A, pivots)
    n = size(A, 1)
    @inbounds for k in 1:n
        pivot = k
        largest = abs(A[k, k])
        isfinite(largest) || return false
        for i in (k + 1):n
            magnitude = abs(A[i, k])
            isfinite(magnitude) || return false
            if magnitude > largest
                largest = magnitude
                pivot = i
            end
        end
        iszero(largest) && return false
        pivots[k] = pivot
        if pivot != k
            for j in 1:n
                A[k, j], A[pivot, j] = A[pivot, j], A[k, j]
            end
        end
        d = A[k, k]
        for i in (k + 1):n
            A[i, k] /= d
        end
        for j in (k + 1):n
            u = A[k, j]
            for i in (k + 1):n
                A[i, j] -= A[i, k] * u
            end
        end
    end
    @inbounds for j in 1:n, i in 1:j
        isfinite(A[i, j]) || return false
    end
    return true
end

@muladd @kernel function vector_time_solve_kernel!(
        dest, @Const(W), @Const(pivots), rhs, @Const(active), failed
    )
    i = @index(Global, Linear)
    @inbounds begin
        x = view(dest, :, i)
        if active[i] && !failed[i]
            failed[i] = !vector_time_ldiv!(x, view(W, :, :, i), view(pivots, :, i), view(rhs, :, i))
        end
        if !active[i] || failed[i]
            for j in 1:length(x)
                x[j] = zero(eltype(x))
            end
        end
    end
end

@muladd @inline function vector_time_ldiv!(x, factors, pivots, b)
    n = length(x)
    @inbounds begin
        for i in 1:n
            x[i] = b[i]
        end
        for k in 1:n
            pivot = pivots[k]
            x[k], x[pivot] = x[pivot], x[k]
        end
        for k in 1:n
            for i in (k + 1):n
                x[i] -= factors[i, k] * x[k]
            end
        end
        for k in n:-1:1
            x[k] /= factors[k, k]
            isfinite(x[k]) || return false
            for i in 1:(k - 1)
                x[i] -= factors[i, k] * x[k]
            end
        end
    end
    return true
end
