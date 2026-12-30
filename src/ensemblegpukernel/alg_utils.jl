function alg_order(alg::Union{GPUODEAlgorithm, GPUSDEAlgorithm})
    error("Order is not defined for this algorithm")
end

alg_order(alg::GPUTsit5) = 5
alg_order(alg::GPUTsit5IController) = 5
alg_order(alg::GPUVern7) = 7
alg_order(alg::GPUVern9) = 9
alg_order(alg::GPURosenbrock23) = 2
alg_order(alg::GPURodas3) = 3
alg_order(alg::GPURodas4) = 4
alg_order(alg::GPURodas42) = 4
alg_order(alg::GPURodas5P) = 5
alg_order(alg::GPUKvaerno3) = 3
alg_order(alg::GPUKvaerno5) = 5

alg_order(alg::GPUEM) = 1
alg_order(alg::GPUSIEA) = 2

@inline function finite_diff_jac(
        f::F, jac_prototype, x::SVector{N, T}, fx = f(x)
    ) where {F, N, T}
    dx = sqrt(eps(RecursiveArrayTools.recursive_bottom_eltype(x)))
    inv_dx = inv(dx)
    cols = ntuple(Val(N)) do j
        @inbounds x_dx = _sv_setindex(x, x[j] + dx, j)
        (f(x_dx) - fx) * inv_dx
    end
    return SMatrix{N, N}(
        ntuple(Val(N * N)) do idx
            j = (idx - 1) ÷ N + 1
            i = (idx - 1) % N + 1
            @inbounds cols[j][i]
        end
    )
end

@inline function finite_diff_jac(
        f::F, jac_prototype, x::SArray, fx = f(x)
    ) where {F}
    N = length(x)
    dx = sqrt(eps(RecursiveArrayTools.recursive_bottom_eltype(x)))
    inv_dx = inv(dx)
    cols = ntuple(Val(N)) do j
        @inbounds x_dx = StaticArrays.setindex(x, x[j] + dx, j)
        (f(x_dx) - fx) * inv_dx
    end
    return SMatrix{N, N}(
        ntuple(Val(N * N)) do idx
            j = (idx - 1) ÷ N + 1
            i = (idx - 1) % N + 1
            @inbounds cols[j][i]
        end
    )
end

function alg_autodiff(alg::GPUODEAlgorithm)
    error("This algorithm does not have an autodifferentiation option defined.")
end

alg_autodiff(::GPUODEImplicitAlgorithm{AD}) where {AD} = AD
