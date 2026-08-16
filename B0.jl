using CUDA
include("kernel.jl")

"""
    B0(R, P, M; threads=256) -> Matrix{Float32}

Función: calcula el campo dipolar en los puntos `R` dadas las posiciones
`P` y momentos `M` de los imanes.

Convención de dimensiones: `n` = puntos de evaluación (sensores o grilla, según
quién llame), `m` = dipolos/imanes (2320 en la geometría nominal: 1936 + 384 en
dos arreglos concéntricos).

Parámetros
----------
- `R` :: Matrix{Float32}, shape `[n, 3]`, posiciones de los `n` puntos de
  evaluación, en **mm** (xyz).
- `P` :: Matrix{Float32}, shape `[3, m]`, posiciones de los `m` imanes, en **mm**.
- `M` :: Matrix{Float32}, shape `[3, m]`, momento dipolar de cada uno de los `m`
  imanes, en **A·m²**.
- `threads` :: hilos CUDA por bloque (default = 256).

Retorna `B::Matrix{Float32}` shape `[n, 3]` en **Tesla**.

"""
function B0(R::AbstractMatrix, P::AbstractMatrix, M::AbstractMatrix;
        threads::Int = 256)

    n = size(R, 1)
    m = size(P, 2)

    R_gpu = CuArray(Float32.(R) .* 0.001f0)
    P_gpu = CuArray(Float32.(P) .* 0.001f0)
    M_gpu = CuArray(Float32.(M))
    B_gpu = CUDA.zeros(Float32, n, 3)

    blocks = cld(n, threads)
    @cuda threads=threads blocks=blocks _Bnu!(R_gpu, P_gpu, M_gpu, B_gpu, n, m)

    B_cpu = Array(B_gpu)

    CUDA.unsafe_free!(R_gpu)
    CUDA.unsafe_free!(P_gpu)
    CUDA.unsafe_free!(M_gpu)
    CUDA.unsafe_free!(B_gpu)

    return B_cpu
end
