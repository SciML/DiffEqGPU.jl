# A single column is returned unchanged. Array columns are concatenated; other columns form a row.
# Ordinary scalar parameters must not use this helper: keep them as a 1-D vector so kernels can
# pass `p[i]` (see `ensemble_param` and `pack_ordinary_parameters`).
function _hcat_batch(cols)
    length(cols) == 1 && return cols[1]
    return cols[1] isa AbstractArray ? reduce(hcat, cols) : reshape(cols, 1, :)
end

# Pack per-trajectory `prob.p` values for `EnsembleGPUArray` kernels.
#
# Scalar parameters become a 1-D vector so `ensemble_param` returns `p[i]` as a `Number`.
# Array parameters (including a singleton trajectory or a length-1 vector) become an
# `nparam × ntraj` matrix so `ensemble_param` returns the full column `p[:, i]`.
function pack_ordinary_parameters(probs)
    cols = [prob.p isa AbstractArray ? Array(prob.p) : prob.p for prob in probs]
    if cols[1] isa AbstractArray
        # Always a matrix — including n = 1 — so singleton array packs are not mistaken
        # for scalar batches by `ensemble_param`'s 1-D branch.
        return length(cols) == 1 ? hcat(cols[1]) : reduce(hcat, cols)
    else
        return cols
    end
end

# A `DynamicalODEFunction` (also used by `SecondOrderODEProblem`) has no single `f`: `f1`
# gives the derivative of `v` and `f2` the derivative of `u`. Each column of the batched
# state holds one trajectory's `ArrayPartition(v, u)` flattened to `[v; u]`, so split it
# and call both halves, writing each derivative into its slice of `du`. Out-of-place
# halves are copied element by element: concatenating them (e.g. with `vcat`) is generic
# array code that doesn't compile for GPUs when a half returns a view of the state.
struct DynamicalColumnRHS{iip, F1, F2}
    f1::F1
    f2::F2
    n::Int # length of `v`
end
DynamicalColumnRHS{iip}(f1::F1, f2::F2, n) where {iip, F1, F2} =
    DynamicalColumnRHS{iip, F1, F2}(f1, f2, n)

@inline function (f::DynamicalColumnRHS{true})(du, u, p, t)
    n = f.n
    @views begin
        v, x = u[1:n], u[(n + 1):end]
        f.f1(du[1:n], v, x, p, t)
        f.f2(du[(n + 1):end], v, x, p, t)
    end
    return nothing
end

@inline function (f::DynamicalColumnRHS{false})(du, u, p, t)
    n = f.n
    @views v, x = u[1:n], u[(n + 1):end]
    dv = f.f1(v, x, p, t)
    @inbounds for j in 1:n
        du[j] = dv[j]
    end
    dx = f.f2(v, x, p, t)
    @inbounds for j in 1:(length(du) - n)
        du[n + j] = dx[j]
    end
    return nothing
end

column_rhs(f, prob) = shaped_state(f.f, prob)
# The halves can be `ODEFunction`s, whose fields (like a `colorvec`) needn't be isbits.
function column_rhs(f::SciMLBase.DynamicalODEFunction, prob)
    iip = SciMLBase.isinplace(f)
    f2 = iip && builtin_velocity(prob) ? copy_velocity! : unwrap_rhs(f.f2)
    return DynamicalColumnRHS{iip}(unwrap_rhs(f.f1), f2, length(prob.u0.x[1]))
end
unwrap_rhs(f) = f isa SciMLBase.AbstractODEFunction ? f.f : f

# Each trajectory's state is flattened into a column of the batch, so when `u0` isn't a
# vector (a matrix, say), the column is given the shape of `u0` again before it's passed
# on. `reshape` can't do that in the kernels: its size check formats an error message,
# which doesn't compile for GPUs.
struct ShapedColumn{T, N, C <: AbstractVector{T}} <: AbstractArray{T, N}
    column::C
    dims::NTuple{N, Int}
end
Base.size(u::ShapedColumn) = u.dims
Base.IndexStyle(::Type{<:ShapedColumn}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(u::ShapedColumn, i::Int) = u.column[i]
Base.@propagate_inbounds function Base.setindex!(u::ShapedColumn, x, i::Int)
    u.column[i] = x
    return u
end

# `ShapedState` shapes the state and the derivative, as `f(du, u, p, t)`, `f(u, p, t)`, `g`
# and `tgrad` take them; `ShapedJacobian` only the state, as the Jacobian is always
# `length(u0) × length(u0)`.
struct ShapedState{F, N}
    f::F
    dims::NTuple{N, Int}
end
@inline (f::ShapedState)(du, u, p, t) =
    f.f(ShapedColumn(du, f.dims), ShapedColumn(u, f.dims), p, t)
@inline (f::ShapedState)(u, p, t) = f.f(ShapedColumn(u, f.dims), p, t)

struct ShapedJacobian{F, N}
    jac::F
    dims::NTuple{N, Int}
end
@inline (f::ShapedJacobian)(J, u, p, t) = f.jac(J, ShapedColumn(u, f.dims), p, t)
@inline (f::ShapedJacobian)(u, p, t) = f.jac(ShapedColumn(u, f.dims), p, t)

shaped_state(f, prob) = prob.u0 isa AbstractVector ? f : ShapedState(f, size(prob.u0))
shaped_jacobian(jac, prob) = prob.u0 isa AbstractVector ? jac : ShapedJacobian(jac, size(prob.u0))

# The solutions get the shape of `u0` back as well. This runs on the host, where `reshape`
# is fine.
solution_column(u, j, u0) = u0 isa AbstractVector ? @view(u[:, j]) : reshape(@view(u[:, j]), size(u0))

# A `SecondOrderODEProblem` fills in `f2` as `du .= v` (in place) or `v`, defined in
# SciMLBase. The broadcast can throw a `DimensionMismatch`, and formatting its message in a
# kernel doesn't compile with AMDGPU on Julia 1.10, so the in-place `f2` is replaced by a
# loop, and `check_array_batch` checks the lengths on the host instead.
function builtin_velocity(prob)
    prob.problem_type isa SciMLBase.SecondOrderODEProblem || return false
    return parentmodule(typeof(unwrap_rhs(prob.f.f2))) === SciMLBase
end

function copy_velocity!(dx, v, x, p, t)
    for j in 1:length(dx)
        dx[j] = v[j]
    end
    return nothing
end

# Every column is split where the first trajectory's state is, and the batched
# `ODEFunction` has no mass matrix, so reject batches that would be solved wrongly.
function check_array_batch(probs)
    dynamical = first(probs).f isa SciMLBase.DynamicalODEFunction
    if any(prob -> (prob.f isa SciMLBase.DynamicalODEFunction) != dynamical, probs)
        throw(ArgumentError("array ensembles can't mix dynamical and ordinary problems"))
    end
    if !dynamical
        # every column is reshaped to the first trajectory's `size(u0)`
        dims = size(first(probs).u0)
        for prob in probs
            if size(prob.u0) != dims
                throw(ArgumentError("array ensembles need the same size of `u0` in every trajectory, got $dims and $(size(prob.u0))"))
            end
        end
        return nothing
    end
    nv, nu = map(length, first(probs).u0.x)
    for prob in probs
        if !all(half -> half isa AbstractVector, prob.u0.x)
            throw(ArgumentError("array ensembles need `v` and `u` to be vectors for a dynamical problem, got $(join(map(half -> typeof(half), prob.u0.x), " and "))"))
        end
        if map(length, prob.u0.x) != (nv, nu)
            throw(ArgumentError("array ensembles need the same lengths of `v` and `u` in every trajectory of a dynamical problem, got $((nv, nu)) and $(map(length, prob.u0.x))"))
        end
        if builtin_velocity(prob) && nv != nu
            throw(ArgumentError("array ensembles need `v` and `u` of the same length for a `SecondOrderODEProblem`, got $nv and $nu"))
        end
        if prob.f.mass_matrix != I
            throw(ArgumentError("array ensembles don't support mass matrices for dynamical problems, only the identity"))
        end
    end
    return nothing
end

# `DynamicalColumnRHS` always writes into `du`, so it runs in an in-place kernel. That
# kernel leaves `u` writable: on the CPU, `@Const` wraps it in `Base.Experimental.Const`,
# and broadcasting from a view of that (like the `du .= v` of a `SecondOrderODEProblem`)
# throws a `MethodError` in Base's aliasing check.
column_kernel(f, prob) = DiffEqBase.isinplace(prob) ? gpu_kernel : gpu_kernel_oop
column_kernel(::DynamicalColumnRHS, prob) = dynamical_kernel

function generate_problem(
        prob::SciMLBase.AbstractODEProblem,
        u0,
        p,
        jac_prototype,
        colorvec
    )
    _f = let f = column_rhs(prob.f, prob), kernel = column_kernel(f, prob)
        function (du, u, p, t)
            version = get_backend(u)
            wgs = workgroupsize(version, size(u, 2))
            return kernel(version)(
                f, du, u, p, t; ndrange = size(u, 2),
                workgroupsize = wgs
            )
        end
    end

    if SciMLBase.has_jac(prob.f)
        _Wfact! = let jac = shaped_jacobian(prob.f.jac, prob),
                kernel = DiffEqBase.isinplace(prob) ? W_kernel : W_kernel_oop

            function (W, u, p, gamma, t)
                version = get_backend(u)
                wgs = workgroupsize(version, size(u, 2))
                kernel(version)(
                    jac, W, u, p, gamma, t;
                    ndrange = size(u, 2),
                    workgroupsize = wgs
                )
                return lufact!(version, W)
            end
        end
        _Wfact!_t = let jac = shaped_jacobian(prob.f.jac, prob),
                kernel = DiffEqBase.isinplace(prob) ? Wt_kernel : Wt_kernel_oop

            function (W, u, p, gamma, t)
                version = get_backend(u)
                wgs = workgroupsize(version, size(u, 2))
                kernel(version)(
                    jac, W, u, p, gamma, t;
                    ndrange = size(u, 2),
                    workgroupsize = wgs
                )
                return lufact!(version, W)
            end
        end
    else
        _Wfact! = nothing
        _Wfact!_t = nothing
    end

    if SciMLBase.has_tgrad(prob.f)
        _tgrad = let tgrad = ODETimeGradient(shaped_state(prob.f.tgrad, prob)),
                kernel = DiffEqBase.isinplace(prob) ? gpu_kernel : gpu_kernel_oop

            function (J, u, p, t)
                version = get_backend(u)
                wgs = workgroupsize(version, size(u, 2))
                return kernel(version)(
                    tgrad, J, u, p, t;
                    ndrange = size(u, 2),
                    workgroupsize = wgs
                )
            end
        end
    else
        _tgrad = nothing
    end

    f_func = ODEFunction(
        _f; Wfact = _Wfact!,
        Wfact_t = _Wfact!_t,
        #colorvec,
        jac_prototype,
        sparsity = nothing,
        tgrad = _tgrad
    )
    return prob = ODEProblem(
        f_func, u0, prob.tspan, p;
        prob.kwargs...
    )
end

function generate_problem(prob::SDEProblem, u0, p, jac_prototype, colorvec)
    if prob.noise_rate_prototype !== nothing
        error("Incompatible problem detected. EnsembleGPUArray currently requires `prob.noise_rate_prototype === nothing`, i.e. only diagonal noise is currently supported. Track https://github.com/SciML/DiffEqGPU.jl/issues/331 for more information.")
    end

    _f = let f = shaped_state(prob.f.f, prob), kernel = DiffEqBase.isinplace(prob) ? gpu_kernel : gpu_kernel_oop
        function (du, u, p, t)
            version = get_backend(u)
            wgs = workgroupsize(version, size(u, 2))
            return kernel(version)(
                f, du, u, p, t;
                ndrange = size(u, 2),
                workgroupsize = wgs
            )
        end
    end

    _g = let f = shaped_state(prob.f.g, prob), kernel = DiffEqBase.isinplace(prob) ? gpu_kernel : gpu_kernel_oop
        function (du, u, p, t)
            version = get_backend(u)
            wgs = workgroupsize(version, size(u, 2))
            return kernel(version)(
                f, du, u, p, t;
                ndrange = size(u, 2),
                workgroupsize = wgs
            )
        end
    end

    if SciMLBase.has_jac(prob.f)
        _Wfact! = let jac = shaped_jacobian(prob.f.jac, prob),
                kernel = DiffEqBase.isinplace(prob) ? W_kernel : W_kernel_oop

            function (W, u, p, gamma, t)
                version = get_backend(u)
                wgs = workgroupsize(version, size(u, 2))
                kernel(version)(
                    jac, W, u, p, gamma, t;
                    ndrange = size(u, 2),
                    workgroupsize = wgs
                )
                return lufact!(version, W)
            end
        end
        _Wfact!_t = let jac = shaped_jacobian(prob.f.jac, prob),
                kernel = DiffEqBase.isinplace(prob) ? Wt_kernel : Wt_kernel_oop

            function (W, u, p, gamma, t)
                version = get_backend(u)
                wgs = workgroupsize(version, size(u, 2))
                kernel(version)(
                    jac, W, u, p, gamma, t;
                    ndrange = size(u, 2),
                    workgroupsize = wgs
                )
                return lufact!(version, W)
            end
        end
    else
        _Wfact! = nothing
        _Wfact!_t = nothing
    end

    if SciMLBase.has_tgrad(prob.f)
        _tgrad = let tgrad = shaped_state(prob.f.tgrad, prob),
                kernel = DiffEqBase.isinplace(prob) ? gpu_kernel : gpu_kernel_oop

            function (J, u, p, t)
                version = get_backend(u)
                wgs = workgroupsize(version, size(u, 2))
                return kernel(version)(
                    tgrad, J, u, p, t;
                    ndrange = size(u, 2),
                    workgroupsize = wgs
                )
            end
        end
    else
        _tgrad = nothing
    end

    f_func = SDEFunction(
        _f, _g; Wfact = _Wfact!,
        Wfact_t = _Wfact!_t,
        #colorvec,
        jac_prototype,
        sparsity = nothing,
        tgrad = _tgrad
    )
    return prob = SDEProblem(
        f_func, _g, u0, prob.tspan, p;
        prob.kwargs...
    )
end
