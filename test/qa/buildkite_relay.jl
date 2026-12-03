using Test

workflow = read(joinpath(@__DIR__, "..", "..", ".github", "workflows", "BuildkiteRelay.yml"), String)
@test occursin(
    r"(?m)^  relay:\n    uses: JuliaCI/buildkite-pr-relay/\.github/workflows/relay\.yml@[0-9a-f]{40}$",
    workflow,
)
