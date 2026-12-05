module OrdinaryDiffEqCoreExt

import DiffEqGPU
import OrdinaryDiffEqCore

if isdefined(OrdinaryDiffEqCore, :batch_stats)
    import OrdinaryDiffEqCore: batch_stats
    DiffEqGPU.vector_time_batch_stats() = batch_stats
end

end
