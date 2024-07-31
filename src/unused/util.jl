function OU(xᵢ,xⱼ ; ρ=1.0)

    ℓ = ρ

    r = abs(xᵢ - xⱼ)

    exp(-r/ℓ)

end


#---------------------------------------------------

rbf(xᵢ,xⱼ ; ρ=1.0) = exp(-0.5*(xᵢ-xⱼ)^2/(2ρ))

#---------------------------------------------------

function matern32(xᵢ,xⱼ ; ρ=1.0)

    ℓ = ρ

    r = abs(xᵢ - xⱼ)

    (1 + sqrt(3)*r/ℓ) * exp(- sqrt(3)*r/ℓ)

end

#---------------------------------------------------

function matern52(xᵢ,xⱼ ; ρ=1.0)

    ℓ = ρ

    r = abs(xᵢ - xⱼ)

    (1 + sqrt(5)*r/ρ +( 5*r^2)/(3*ℓ^2)) * exp(- sqrt(5)*r/ℓ)

end

#---------------------------------------------------

function Qmatrix(Narray)

    L = length(Narray) # number of time series

    local Q = zeros(sum(Narray), L)

    for l in 1:L

        Q[1+sum(Narray[1:l-1]):sum(Narray[1:l]) ,l] .= 1.0

    end

    Q

end

#---------------------------------------------------

function Qvector(Narray, entries)

    L = length(Narray) # number of time series

    @assert(L == length(entries))

    local Q = zeros(sum(Narray))

    for l in 1:L

        Q[1+sum(Narray[1:l-1]):sum(Narray[1:l])] .= entries[l]

    end

    Q

end