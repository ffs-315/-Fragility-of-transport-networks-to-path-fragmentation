# Fragility of transport networks to path fragmentation

This repository contains Julia code for generating route-based transport networks and analyzing their responses to disruption.

## Code organization

- **`route_network_structure.jl`**: network generation, route-intersection graphs, structural statistics, and growth diagnostics for Figures 1–2.
- **`route_network_resilience.jl`**: disruption simulations and plotting functions for Figures 4–5 and Supplementary Figures S1–S2. This file automatically includes `route_network_structure.jl`.

Keep both files in the same directory.

## Requirements

Install the required packages in Julia:

```julia
using Pkg
Pkg.add(["Graphs", "StatsBase", "Plots", "NetworkLayout",
         "SimpleWeightedGraphs", "JLD2"])

## usage
include("route_network_resilience.jl")
mkpath("results")

# Example seeds; not verified manuscript seeds.
network_seed = 1234
attack_seed = 5678

Random.seed!(network_seed)
routes = generate_network_to_fixed_phi(10, 0.25)

result = run_resilience_case(
    routes, 10, 0.25;
    runs=2, seed=attack_seed,
    outfile="results/example.jld2"
)

JLD2.jldsave(
    "results/example_network.jld2";
    routes=routes, L=10, phi=0.25, network_seed=network_seed
)

cases = Dict((10, 0.25) => result)
for metric in (:Q, :C)
    plot_resilience_grid(
        cases; metric=metric,
        L_values=[10], phi_values=[0.25],
        outfile="results/example_$(metric).pdf"
    )
end

## Random seeds

For Figures 2c and 2d, 100 independent network realizations are
generated for each system size using the following seeds:

- Figure 2c: `1_000_000 + 1_000 * L + r`
- Figure 2d: `2_000_000 + 1_000 * L + r`

For the six disruption protocols, the seed-generation rules in
`run_resilience_case()` are:

- P1: `seed + 100_000 * L + r`
- P2: `seed + 200_000 * L + r`
- P3: `seed + 300_000 * L + 1_000 * round(Int, 100 * phi) + r`
- P4: `seed + 400_000 * L + 1_000 * round(Int, 100 * phi) + r`
- P5: `seed + 500_000 * L + 1_000 * round(Int, 100 * phi) + r`
- P6: `seed + 100_000 * L + 1_000 * round(Int, 100 * phi) + r`

Here, `seed = 1234`, `L` is the lattice size, `phi` is the initial
coverage, and `r` is the realization index (1–100 for Figures 2c–d
and 1–10 for disruption simulations).

