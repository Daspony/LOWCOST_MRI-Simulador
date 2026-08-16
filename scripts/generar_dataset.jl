include(joinpath(@__DIR__, "..", "simulate.jl"))

# Ejemplo de driver: ajustar geometrias/perturb_cfg/n_samples/name a gusto.
geometrias = [
    geom_grilla_xyz(:grid, -60:10:60, -60:10:60, -60:10:60),
    geom_sensores_csv(:sens),
]

simular_dataset(
    name        = "canon_v1",
    geometrias  = geometrias,
    perturb_cfg = (kind=:both, sigma_deg=1f0,
                   mu1=2.035f0, sigma1=0.1f0,
                   mu2=8.48f0,  sigma2=0.85f0),
    n_samples   = 50_000,
    seed_base   = 0,
    out_dir     = joinpath(@__DIR__, "..", "data", "datasets"),
    verbose     = true,
)
