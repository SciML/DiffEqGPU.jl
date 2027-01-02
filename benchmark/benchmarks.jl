using DiffEqGPU, BenchmarkTools
using OrdinaryDiffEqTsit5, StableRNGs
using Adapt, KernelAbstractions, SciMLBase, StaticArrays

const SUITE = BenchmarkGroup()
const rng = StableRNG(123)

function lorenz(du, u, p, t)
    du[1] = p[1] * (u[2] - u[1])
    du[2] = u[1] * (p[2] - u[3]) - u[2]
    return du[3] = u[1] * u[2] - p[3] * u[3]
end

u0 = Float32[1.0; 0.0; 0.0]
tspan = (0.0f0, 50.0f0)
p = (10.0f0, 28.0f0, 8 / 3.0f0)
prob = ODEProblem(lorenz, u0, tspan, p)
pre_p = [rand(rng, Float32, 3) for i in 1:32]
prob_func = (prob, ctx) -> remake(prob, p = pre_p[ctx.sim_id] .* p)
monteprob = EnsembleProblem(prob; prob_func)

# =============================================================================
# Ensemble solving on the CPU-array backend
# =============================================================================

SUITE["ensemble"] = BenchmarkGroup()

SUITE["ensemble"]["cpu_array_16"] = @benchmarkable solve(
    $monteprob, Tsit5(), EnsembleCPUArray(); trajectories = 16, saveat = 1.0f0
)
SUITE["ensemble"]["cpu_array_32"] = @benchmarkable solve(
    $monteprob, Tsit5(), EnsembleCPUArray(); trajectories = 32, saveat = 1.0f0
)
SUITE["ensemble"]["threads_16"] = @benchmarkable solve(
    $monteprob, Tsit5(), EnsembleThreads(); trajectories = 16, saveat = 1.0f0
)
SUITE["ensemble"]["cpu_array_batch"] = @benchmarkable solve(
    $monteprob, Tsit5(), EnsembleCPUArray(); trajectories = 32,
    batch_size = 8, saveat = 1.0f0
)

# =============================================================================
# Adaptive Float32 kernel ensemble solving on CPU (AoS vs SoA)
# =============================================================================

diagonal_ode(u, p, t) = p .* u

const diag_n = 16_384
const diag_backend = KernelAbstractions.CPU()
const diag_rates1 = collect(range(-0.9f0, 0.3f0; length = diag_n))
const diag_p_mat = hcat(diag_rates1, fill(-0.6f0, diag_n), fill(0.3f0, diag_n))
const diag_prob = ODEProblem{false}(
    diagonal_ode, SVector(1.0f0, 2.0f0, 3.0f0), (0.0f0, 4.0f0), SVector(-0.9f0, -0.6f0, 0.3f0)
)
const diag_aos_probs = adapt(
    diag_backend,
    [
        DiffEqGPU.make_prob_compatible(
            remake(diag_prob; p = SVector(diag_p_mat[i, 1], diag_p_mat[i, 2], diag_p_mat[i, 3]))
        ) for i in 1:diag_n
    ]
)
const diag_soa_ps = adapt(diag_backend, diag_p_mat)
const diag_opts = (;
    dt = 0.05f0, reltol = 1.0f-6, abstol = 1.0f-8, save_everystep = false, save_start = false,
)

function run_diag_aos(probs, prob, opts)
    return Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        result = DiffEqGPU.vectorized_asolve(probs, prob, GPUTsit5(); opts...)
        KernelAbstractions.synchronize(diag_backend)
        return result
    end
end

function run_diag_soa(prob, ps, opts)
    return Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        result = DiffEqGPU.vectorized_asolve(prob, GPUTsit5(); ps, opts...)
        KernelAbstractions.synchronize(diag_backend)
        return result
    end
end

SUITE["kernel_tsit5"] = BenchmarkGroup()

SUITE["kernel_tsit5"]["aos_float32_diagonal"] = @benchmarkable run_diag_aos(
    $diag_aos_probs, $diag_prob, $diag_opts
)
SUITE["kernel_tsit5"]["soa_float32_diagonal"] = @benchmarkable run_diag_soa(
    $diag_prob, $diag_soa_ps, $diag_opts
)
