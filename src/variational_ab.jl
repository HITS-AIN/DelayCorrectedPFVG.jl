function variational_ab(tarray, yarray, stdarray; JITTER = 1e-8, kernel = kernel, iterations = iterations, seed = 1,  ρfixed =  ρfixed, τmax = 30.0)

    #---------------------------------------------------------------------
    # Fix random seed, get number of filters and check dimesions
    #---------------------------------------------------------------------

    rg = MersenneTwister(seed)
    
    L = length(tarray)
    
    @assert(L == length(yarray) == length(tarray) == length(stdarray))


    #---------------------------------------------------------------------
    # Auxiliary matrices
    #---------------------------------------------------------------------

    Y = reduce(vcat, yarray)                    # concatenated fluxes

    Q = Qmatrix(length.(tarray))                # matrix for replicating elements

    𝛃⁻¹ = Diagonal(reduce(vcat, stdarray).^2)

    𝛃 = inv(𝛃⁻¹) # observed noise matrix of precisions

    N = length(Y)
    

    # prior for scaling parameter before exponentiation

    Sa = Diagonal(10 * ones(L)) # this prior requires more thinking❗
    
    ma = log.(map(var, yarray))


    Sb = 100 * Diagonal(map(var, yarray)) # inflated prior covariance
    
    mb = map(mean, yarray) # prior mean
    


    𝟎 = zeros(N)

    # Sanity checks
    
    @assert(size(Sa) == size(Sb))

    @assert(length(ma) == length(mb))


    #---------------------------------------------------------------------
    # Split parameter vector into arguments
    #---------------------------------------------------------------------
  
    makepos(x) = softplus(x)

    function unpack(param)

        @assert(length(param) == 5L-1)

        local MARK = 0

        local ā = param[MARK+1:MARK + L]; MARK += L
        
        local Σa = Diagonal(makepos.(param[MARK+1:MARK+L])); MARK += L

        local b̄ = param[MARK+1:MARK + L]; MARK += L
        
        local Σb = Diagonal(makepos.(param[MARK+1:MARK+L])); MARK += L

        local dτ = transformbetween.(param[MARK+1:MARK+L-1], 0.0, τmax); MARK += L-1

        @assert(MARK == length(param))

        ā, Σa, b̄, Σb, [0; cumsum(dτ)]

    end

    auxiliaryB(K, Λ½) = I + Symmetric(Λ½*K*Λ½)

    function inversion_1(K, Λ)

        local Λ½ = sqrt.(Λ)
        
        local B = auxiliaryB(K, Λ½)

        Symmetric(K - K*Λ½*(B\(Λ½*K)))

    end
 
    
    #---------------------------------------------------------------------
    # Define objective as marginal log-likelihood and auxiliaries
    #---------------------------------------------------------------------

    function objective(ā, Σa, b̄, Σb, τ)


        # calculate prior covariance

        local K = Symmetric(delayedCovariance(kernel, ones(L), τ, ρfixed, tarray) + JITTER*I)


        # calculate expectations and variances
        
        local auxE = [expE(μ, sqrt(σ²)) for (μ, σ²) in zip(ā, diag(Σa))]

        local auxV = [expV(μ, sqrt(σ²)) for (μ, σ²) in zip(ā, diag(Σa))]

        local E = Diagonal(Q*auxE)#diagm(diag(Q*diagm(auxE)*Q'))

        local V = Diagonal(Q*auxV)#diagm(diag(Q*diagm(auxV)*Q'))


        # calculate optimal posterior for latent function values

        local ȳ = (Y - Q*b̄)

        local Σf = inversion_1(K, E*𝛃*E + 𝛃*V)
        
        local μf = Σf * E * 𝛃 * ȳ

        
        # data contribution

        local term1 = logpdf(MvNormal(E*μf + Q*b̄, 𝛃⁻¹), Y) 
        
        term1 += - 0.5*tr(𝛃*Q*Σb*Q')
        
        term1 += - 0.5*tr(𝛃*E*E*Σf)

        term1 += - 0.5*tr(𝛃*V*(Σf+μf*μf'))


        # GP prior contribution

        local term2 = logpdf(MvNormal(𝟎, K), μf) - 0.5*tr(K\Σf)

        # prior scale contribution

        local term3 = logpdf(MvNormal(ma, Sa), ā) - 0.5*tr(Sa\Σa)

        # prior shift contribution

        local term4 = logpdf(MvNormal(mb, Sb), b̄) - 0.5*tr(Sb\Σb)


        # entropy contribution - constants missing

        local ℋ = 0.5*logdet(Σa) + 0.5*logdet(Σb) + 0.5*logdet(Σf)


        # return lower bound

        term1 + term2 + term3 + term4 + ℋ        

    end
    

    #-------------------------------------------------------
    # optimise elbo and get optimal variational parameters
    #-------------------------------------------------------

    helper = x -> -objective(unpack(x)...)

    opt = Optim.Options(show_trace = true, iterations = iterations, show_every = 50, f_tol=1e-6, g_tol=1e-8)
   
    paramopt = Optim.optimize(helper, 1*randn(rg, 5L-1), NelderMead(), opt).minimizer
    

    q, delays_ML = let 
        
        ā, Σa, b̄, Σb, τ = unpack(paramopt)

        qa = MvLogNormal(MvNormal(ā, Σa))

        qb = MvNormal(b̄, Σb)

        ScaleShiftFactorisedPosterior(qa, qb), τ

    end

    return q, delays_ML
end
