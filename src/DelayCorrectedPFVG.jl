module DelayCorrectedPFVG

    using Random, Distributions, LinearAlgebra, Distances

    using Optimization, OptimizationNLopt, Optim

    using JLD2, Printf, MiscUtil

    using Statistics

    using StatsFuns: logsumexp

    using StatsFuns: softplus

    using FasterGPCC: posteriordelay
    using GPCC: infercommonlengthscale, delayedCovariance,
                Qvector, Qmatrix, rbf, OU, matern32, matern52,
                simulatetwolightcurves, simulatethreelightcurves

    export simulatetwolightcurves, simulatethreelightcurves, rbf, OU, matern32, matern52

    using ExponentialExpectations: E as __E, V as __V

    expE(μ, σ) = __E(a=1.0, μ=μ, σ=σ, b=0.0)

    expV(μ, σ) = __V(a=1.0, μ=μ, σ=σ, b=0.0)


    include("ObjectiveWrapper.jl")
    
    include("inducingpoints.jl")
    include("variational_sparse_ab_optimise_lengthscale_fixeddelay.jl")

    export variational_sparse_ab

    include("variational_ab_fixeddelay.jl")

    export variational_ab

    include("ScaleShiftFactorisedPosterior.jl")

    include("noisyintersection.jl")

    export intersectionprobabilities

    include("posteriors_a_b.jl")

    export posteriors_a_b

    include("warmup.jl")

    export warmup

end
