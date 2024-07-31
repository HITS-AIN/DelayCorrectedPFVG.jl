function delayedCovariance(kernel, scale, delays, ρ, x, y)

    # Check positivity of parameters
    
    @assert(all(scale .> 0))

    ρ <= 0 ? error(@sprintf("ρ=%.8f is <= 0", ρ)) : nothing
    
    # number of bands

    L = length(scale) ; @assert(L == length(x) == length(y))

    # number of observations per band

    Nx = map(length, x)

    Ny = map(length, y)

    
    B = zeros(eltype(delays), sum(Nx), sum(Ny))

    function aux(x, y, dx, dy)
        local D² = pairwise(SqEuclidean(), x .- dx, y .- dy)
        exp.(-0.5*D²/(2ρ))
    end

    for i in 1:L, j in 1:L

        st = (1+sum(Nx[1:i-1])):sum(Nx[1:i])

        en = (1+sum(Ny[1:j-1])):sum(Ny[1:j])
        
        B[st,en] = scale[i] * scale[j] * aux(x[i], y[j], delays[i], delays[j])

    end

    return B
    
end


delayedCovariance(kernel, scale, delays, ρ, x) = delayedCovariance(kernel, scale, delays, ρ, x, x)
