# Pkg.test runs with --check_bounds=1, forcing all bounds checks.
# This is incompatible with GPUifyLoops.
# TODO: Is this needed any longer?
if Base.JLOptions().check_bounds == 1
    cmd = Cmd(filter(arg -> !startswith(arg, "--check-bounds"), Base.julia_cmd().exec))
    code = """
    $(Base.load_path_setup_code(false))
    cd($(repr(@__DIR__)))
    include($(repr(@__FILE__)))
    """
    run(`$cmd --eval $code`)
    exit()
end
@assert Base.JLOptions().check_bounds == 0

const SUPPORTS_LUFACT = Set(["CUDA", "AMDGPU"])
const SUPPORTS_DOUBLE_PRECISION = Set(["CUDA", "AMDGPU"])
const GROUP = get(ENV, "GROUP", "CUDA")

using SafeTestsets, Test

if GROUP == "Enzyme"
    @time @safetestset "Enzyme ensemble gradients" begin
        include("enzyme_environment.jl")
    end
    exit()
end

if GROUP == "QA"
    import Pkg
    Pkg.activate(joinpath(@__DIR__, "qa"))
    Pkg.develop(Pkg.PackageSpec(path = dirname(@__DIR__)))
    Pkg.instantiate()
    @time @safetestset "Quality Assurance" begin
        include("qa/qa.jl")
    end
    @time @safetestset "JET static analysis" begin
        include("jet_tests.jl")
    end
    exit()
end

if GROUP in ("CPU", "JLArrays", "CUDA", "AMDGPU")
    @time @safetestset "EnsembleGPUArray batched LU" begin
        include("ensemblegpuarray_lufact.jl")
    end
    @time @safetestset "EnsembleGPUArray trajectory timesteps" begin
        include("ensemblegpuarray_trajectory_dt.jl")
    end
end

if GROUP == "CPU" || GROUP in SUPPORTS_LUFACT
    @time @safetestset "EnsembleGPUArray implicit methods" begin
        include("ensemblegpuarray_implicit_jac.jl")
    end
end

@time @safetestset "GPU Kernelized Stiff ODE Mass Matrix" begin
    include("gpu_kernel_de/stiff_ode/gpu_ode_mass_matrix.jl")
end
@time @safetestset "GPU Kernelized DAE Mass Matrix" begin
    include("gpu_kernel_de/stiff_ode/gpu_ode_modelingtoolkit_dae.jl")
end
@time @safetestset "GPU Kernelized Non Stiff ODE Regression" begin
    include("gpu_kernel_de/gpu_ode_regression.jl")
end
@time @safetestset "Tsit5 accuracy" begin
    include("gpu_kernel_de/tsit5_accuracy.jl")
    include("gpu_kernel_de/tsit5_i_controller.jl")
end
@time @safetestset "GPU Kernelized Non Stiff ODE DiscreteCallback" begin
    include("gpu_kernel_de/gpu_ode_discrete_callbacks.jl")
end
@time @safetestset "GPU Kernelized Stiff ODE Regression" begin
    include("gpu_kernel_de/stiff_ode/gpu_ode_regression.jl")
end
@time @safetestset "GPU Kernelized Stiff ODE DiscreteCallback" begin
    include("gpu_kernel_de/stiff_ode/gpu_ode_discrete_callbacks.jl")
end

@time @safetestset "GPU Kernelized ForwardDiff tests" begin
    include("gpu_kernel_de/forward_diff.jl")
end

# Skipped on OpenCL: the LLVM SPIR-V backend (llc) crashes on functions returning
# SMatrix{1,1,Float32} (lowered to `[1 x float]`), miscompiling the return type to i32.
# See https://github.com/JuliaGPU/OpenCL.jl/issues/422
if GROUP != "OpenCL"
    @time @safetestset "GPU Kernelized FiniteDiff tests" begin
        include("gpu_kernel_de/finite_diff.jl")
    end
end

@time @safetestset "GPU Kernelized Auto-Conversion tests" begin
    include("gpu_kernel_de/conversions.jl")
end

if GROUP in SUPPORTS_LUFACT
    @time @safetestset "EnsembleGPUArray" begin
        include("ensemblegpuarray.jl")
    end
    @time @safetestset "EnsembleGPUArray OOP" begin
        include("ensemblegpuarray_oop.jl")
    end
end

# EnsembleGPUArray kernels has Int64 arguments, causing them to fail with Metal and oneAPI
if GROUP in SUPPORTS_DOUBLE_PRECISION
    @time @safetestset "EnsembleGPUArray SDE" begin
        include("ensemblegpuarray_sde.jl")
    end
    @time @safetestset "EnsembleGPUArray Input Types" begin
        include("ensemblegpuarray_inputtypes.jl")
    end
    @time @safetestset "EnsembleGPUArray scalar batch parameters" begin
        include("ensemblegpuarray_scalar_batch.jl")
    end
    @time @safetestset "EnsembleGPUArray per-trajectory error norm" begin
        include("ensemblegpuarray_trajectory_norm.jl")
    end
    @time @safetestset "Reduction" begin
        include("reduction.jl")
    end

    @time @safetestset "Lower level API" begin
        include("lower_level_api.jl")
    end

    # Not safe because distributed doesn't play nicely with modules.
    @time @testset "Distributed Multi-GPU" begin
        include("distributed_multi_gpu.jl")
    end

    #=
    @time @safetestset "Reverse Mode AD" begin
        include("reverse_ad_tests.jl")
    end
    =#
end

if GROUP in ("JLArrays", "OpenCL", "CUDA", "AMDGPU", "Metal")
    @time @safetestset "EnsembleGPUArray DynamicalODEFunction" begin
        include("ensemblegpuarray_dynamical.jl")
    end
end

if GROUP == "CPU"
    @time @safetestset "Public generic interfaces" begin
        include("public_interface.jl")
    end
    @time @safetestset "EnsembleGPUArray host concatenation" begin
        include("ensemblegpuarray_hcat.jl")
    end
    @time @safetestset "EnsembleGPUArray scalar batch parameters" begin
        include("ensemblegpuarray_scalar_batch.jl")
    end
    @time @safetestset "EnsembleGPUArray DynamicalODEFunction" begin
        include("ensemblegpuarray_dynamical.jl")
    end
    @time @safetestset "EnsembleGPUArray per-trajectory error norm" begin
        include("ensemblegpuarray_trajectory_norm.jl")
    end
    @time @safetestset "Kernel ensemble host storage" begin
        include("gpu_kernel_de/host_fastpath.jl")
    end
    @time @safetestset "GPUKvaerno stage times" begin
        include("gpu_kernel_de/stiff_ode/gpu_ode_kvaerno_stage_times.jl")
    end
    @time @safetestset "Adaptive endpoint termination" begin
        include("gpu_kernel_de/adaptive_endpoint.jl")
    end
    @time @safetestset "Allocation Tests" begin
        include("alloc_tests.jl")
    end
end

if GROUP in ("CPU", "CUDA")
    @time @safetestset "SoA vectorized_solve and vectorized_asolve" begin
        include("gpu_kernel_de/soa_vectorized_api.jl")
    end
    @time @safetestset "saveat in a step shortened by a tstop" begin
        include("gpu_kernel_de/saveat_tstops.jl")
    end
    @time @safetestset "tstops after a ContinuousCallback event" begin
        include("gpu_kernel_de/tstops_after_event.jl")
    end
    @time @safetestset "saveat before a ContinuousCallback event" begin
        include("gpu_kernel_de/saveat_before_event.jl")
    end
    @time @safetestset "GPUKvaerno fixed-step dense output" begin
        include("gpu_kernel_de/stiff_ode/gpu_ode_kvaerno_dense_output.jl")
    end
    @time @safetestset "Stiff and DAE solver regressions" begin
        include("gpu_kernel_de/stiff_ode/stiff_perf_regression.jl")
    end
    @time @safetestset "ContinuousCallback event right after a tstop" begin
        include("gpu_kernel_de/event_after_tstop.jl")
    end
    @time @safetestset "Multiple ContinuousCallbacks" begin
        include("gpu_kernel_de/multiple_continuous_callbacks.jl")
    end
end

if GROUP == "JLArrays"
    @time @safetestset "GPU callback event detection" begin
        include("callback_event_detection.jl")
    end
end

if GROUP in ("CUDA", "JLArrays")
    @time @safetestset "Kernel problem adaptation" begin
        include("gpu_kernel_de/problem_adaptation.jl")
    end
end

if GROUP in ("CPU", "CUDA")
    @testset "Callbacks" begin
        # Causes dynamic function invocation
        @time @safetestset "GPU Kernelized Non Stiff ODE ContinuousCallback" begin
            include("gpu_kernel_de/gpu_ode_continuous_callbacks.jl")
        end
        @time @safetestset "GPU Kernelized Stiff ODE ContinuousCallback" begin
            include("gpu_kernel_de/stiff_ode/gpu_ode_continuous_callbacks.jl")
        end
    end
end

if GROUP == "CUDA"
    @testset "SDE" begin
        # device Random not implemented yet
        @time @safetestset "GPU Kernelized SDE Regression" begin
            include("gpu_kernel_de/gpu_sde_regression.jl")
        end
        @time @safetestset "GPU Kernelized SDE Convergence" begin
            include("gpu_kernel_de/gpu_sde_convergence.jl")
        end
    end
end

if GROUP == "CUDA"
    @time @safetestset "Enzyme ensemble gradients" begin
        include("enzyme_environment.jl")
    end
end
