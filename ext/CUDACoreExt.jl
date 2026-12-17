module CUDACoreExt
using CUDACore: CUDABackend
import DiffEqGPU

DiffEqGPU.maxthreads(::CUDABackend) = 256
DiffEqGPU.maybe_prefer_blocks(::CUDABackend) = CUDABackend(; prefer_blocks = true)

end
