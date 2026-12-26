# Credits: StaticArrays.jl
# https://github.com/JuliaArrays/StaticArrays.jl/blob/master/src/solve.jl

@inline function _sv_setindex(v::SVector{N}, val, idx) where {N}
    return SVector{N}(ntuple(j -> ifelse(j == idx, val, @inbounds(v[j])), Val(N)))
end

struct _ScalarFactor{T}
    inv_a::T
end

struct _Mat2Factor{T}
    W_inv::SMatrix{2, 2, T, 4}
end

struct _Mat3Factor{T}
    W_inv::SMatrix{3, 3, T, 9}
end

struct _PackedLUFactor{N, T}
    rows::SVector{N, SVector{N, T}}
    p::SVector{N, Int32}
end

@inline function factorize_W(W::StaticMatrix)
    return _factorize_W(Size(W), W)
end

@inline function _factorize_W(::Size{(1, 1)}, a::StaticMatrix{1, 1})
    @inbounds return _ScalarFactor(inv(a[1]))
end

@inline function _factorize_W(::Size{(2, 2)}, a::StaticMatrix{2, 2})
    @inbounds begin
        a11, a21, a12, a22 = a[1, 1], a[2, 1], a[1, 2], a[2, 2]
        inv_d = inv(a11 * a22 - a12 * a21)
        return _Mat2Factor(
            SMatrix{2, 2}(a22 * inv_d, -a21 * inv_d, -a12 * inv_d, a11 * inv_d)
        )
    end
end

@inline function _factorize_W(::Size{(3, 3)}, a::StaticMatrix{3, 3})
    @inbounds begin
        a11, a21, a31 = a[1, 1], a[2, 1], a[3, 1]
        a12, a22, a32 = a[1, 2], a[2, 2], a[3, 2]
        a13, a23, a33 = a[1, 3], a[2, 3], a[3, 3]
        c11 = a22 * a33 - a23 * a32
        c21 = a23 * a31 - a21 * a33
        c31 = a21 * a32 - a22 * a31
        inv_d = inv(a11 * c11 + a12 * c21 + a13 * c31)
        return _Mat3Factor(
            SMatrix{3, 3}(
                c11 * inv_d,
                c21 * inv_d,
                c31 * inv_d,
                (a13 * a32 - a12 * a33) * inv_d,
                (a11 * a33 - a13 * a31) * inv_d,
                (a12 * a31 - a11 * a32) * inv_d,
                (a12 * a23 - a13 * a22) * inv_d,
                (a13 * a21 - a11 * a23) * inv_d,
                (a11 * a22 - a12 * a21) * inv_d,
            )
        )
    end
end

@inline function _factorize_W(::Size, a::StaticMatrix{N, N}) where {N}
    return _packed_lu(a, Val(N))
end

@muladd @inline function _packed_lu(a::StaticMatrix{N, N}, ::Val{N}) where {N}
    T = typeof(one(eltype(a)) / one(eltype(a)))
    rows = SVector{N}(
        ntuple(i -> SVector{N, T}(ntuple(j -> T(@inbounds(a[i, j])), Val(N))), Val(N))
    )
    p = SVector{N, Int32}(ntuple(i -> Int32(i), Val(N)))
    @inbounds for k in 1:(N - 1)
        kp = k
        amax = abs(rows[k][k])
        for i in (k + 1):N
            absi = abs(rows[i][k])
            if absi > amax
                kp = i
                amax = absi
            end
        end
        if kp != k
            rk = rows[k]
            rkp = rows[kp]
            rows = _sv_setindex(rows, rkp, k)
            rows = _sv_setindex(rows, rk, kp)
            pk = p[k]
            pkp = p[kp]
            p = _sv_setindex(p, pkp, k)
            p = _sv_setindex(p, pk, kp)
        end
        rk = rows[k]
        piv = rk[k]
        inv_piv = inv(piv)
        if !isfinite(inv_piv)
            inv_piv = zero(T)
        end
        rk = _sv_setindex(rk, inv_piv, k)
        rows = _sv_setindex(rows, rk, k)
        for i in (k + 1):N
            ri = rows[i]
            l_ik = ri[k] * inv_piv
            ri = _sv_setindex(ri, l_ik, k)
            for j in (k + 1):N
                ri = _sv_setindex(ri, ri[j] - l_ik * rk[j], j)
            end
            rows = _sv_setindex(rows, ri, i)
        end
    end
    @inbounds begin
        rN = rows[N]
        inv_piv = inv(rN[N])
        if !isfinite(inv_piv)
            inv_piv = zero(T)
        end
        rN = _sv_setindex(rN, inv_piv, N)
        rows = _sv_setindex(rows, rN, N)
    end
    return _PackedLUFactor{N, T}(rows, p)
end

@inline function solve_factored(F::_ScalarFactor, b::StaticVector{1})
    @inbounds v = F.inv_a * b[1]
    return similar_type(b, typeof(v))(v)
end

@inline function solve_factored(F::_Mat2Factor, b::StaticVector{2})
    v = F.W_inv * b
    return similar_type(b, eltype(v))(v)
end

@inline function solve_factored(F::_Mat3Factor, b::StaticVector{3})
    v = F.W_inv * b
    return similar_type(b, eltype(v))(v)
end

@muladd @inline function solve_factored(
        F::_PackedLUFactor{N, Tf}, b::StaticVector{N, Tb}
    ) where {N, Tf, Tb}
    T = typeof(zero(Tf) * zero(Tb))
    rows = F.rows
    p = F.p
    y = SVector{N, T}(ntuple(i -> T(@inbounds(b[p[i]])), Val(N)))
    @inbounds for i in 2:N
        ri = rows[i]
        s = y[i]
        for j in 1:(i - 1)
            s -= ri[j] * y[j]
        end
        y = _sv_setindex(y, s, i)
    end
    @inbounds for i in N:-1:1
        ri = rows[i]
        s = y[i]
        for j in (i + 1):N
            s -= ri[j] * y[j]
        end
        y = _sv_setindex(y, s * ri[i], i)
    end
    return similar_type(b, T)(y)
end

@inline function linear_solve(A::StaticMatrix, b::StaticVecOrMat)
    return _linear_solve(Size(A), Size(b), A, b)
end

@inline function _linear_solve(
        ::Size, ::Size, a::StaticMatrix{N, N}, b::StaticVector{N}
    ) where {N}
    return solve_factored(factorize_W(a), b)
end

for Sa in [(2, 2), (3, 3)]  # not needed for Sa = (1, 1);
    @eval begin
        @inline function _linear_solve(
                ::Size{$Sa},
                ::Size{Sb},
                a::StaticMatrix{<:Any, <:Any, Ta},
                b::StaticMatrix{<:Any, <:Any, Tb}
            ) where {Sb, Ta, Tb}
            F = factorize_W(a)
            T = typeof(zero(eltype(F.W_inv)) * zero(Tb))
            if isbitstype(T)
                return SMatrix{$(Sa[1]), Sb[2], T}(
                    ntuple(Val($(Sa[1]) * Sb[2])) do idx
                        col = (idx - 1) ÷ $(Sa[1]) + 1
                        row = (idx - 1) % $(Sa[1]) + 1
                        @inbounds solve_factored(F, b[:, col])[row]
                    end
                )
            else
                return _linear_solve_general($(Size(Sa)), Size(Sb), a, b)
            end
        end
    end # @eval
end

@inline function _linear_solve(sa::Size, sb::Size, a::StaticMatrix, b::StaticVecOrMat)
    return _linear_solve_general(sa, sb, a, b)
end

@generated function _linear_solve_general(
        ::Size{Sa},
        ::Size{Sb},
        a::StaticMatrix{<:Any, <:Any, Ta},
        b::StaticVecOrMat{Tb}
    ) where {Sa, Sb, Ta, Tb}
    if Sa[1] != Sb[1]
        return quote
            throw(DimensionMismatch("Left and right hand side first dimensions do not match in backdivide (got sizes $Sa and $Sb)"))
        end
    end
    return quote
        @_inline_meta
        LUp = static_lu(a)
        LUp.U \ (LUp.L \ $(length(Sb) > 1 ? :(b[LUp.p, :]) : :(b[LUp.p])))
    end
end
