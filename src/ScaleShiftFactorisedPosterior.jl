struct ScaleShiftFactorisedPosterior{T1,T2} <: ContinuousMultivariateDistribution
    qa::T1
    qb::T2
end

Base.eltype(::ScaleShiftFactorisedPosterior) = Float64

Base.length(c::ScaleShiftFactorisedPosterior) = length(c.qa) + length(c.qb) # return the length of each sample


function Distributions._rand!(rng::AbstractRNG, c::ScaleShiftFactorisedPosterior, x::AbstractVector{T}) where T<:Real

    copyto!(x, [rand(rng, c.qa);rand(rng, c.qb)])

end


function Distributions._logpdf(d::ScaleShiftFactorisedPosterior, x::AbstractArray)

    Dhalf = round(Int, length(d)/2)

    @assert(Dhalf*2 == length(x))

    xa, xb = x[1:Dhalf], x[Dhalf+1:end]

    logpdf(d.qa, xa) + logpdf(d.qb, xb)

end

function Statistics.mean(d::ScaleShiftFactorisedPosterior)

    [mean(d.qa); mean(d.qb)]

end

function Statistics.var(d::ScaleShiftFactorisedPosterior)

    [var(d.qa); var(d.qb)]

end


