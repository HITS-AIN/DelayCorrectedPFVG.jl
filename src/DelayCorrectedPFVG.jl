module DelayCorrectedPFVG

    using Random, Optim, Distributions, LinearAlgebra, Distances

    using Printf, MiscUtil

    using Statistics

    using StatsFuns: logsumexp

    using StatsFuns: softplus

    using ExponentialExpectations: E as __E, V as __V

    expE(μ, σ) = __E(a=1.0, μ=μ, σ=σ, b=0.0)

    expV(μ, σ) = __V(a=1.0, μ=μ, σ=σ, b=0.0)


    include("infercommonlengthscale.jl")

    export infercommonlengthscale

    include("util.jl")

    include("variational_ab.jl")

    export variational_ab

    include("ScaleShiftFactorisedPosterior.jl")

    # include("delayedCovariance.jl"); 
    include("newdelayedCovariance.jl")

    include("simulatedata.jl")

    export simulatetwolightcurves, simulatethreelightcurves, simulatefourlightcurves

    include("noisyintersection.jl")

    export intersectionprobabilities

end
