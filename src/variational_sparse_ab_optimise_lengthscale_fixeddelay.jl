function variational_sparse_ab(tarray, yarray, stdarray; τ = τ, JITTER = 1e-10, kernel = kernel, iterations = iterations, seed = 1, maxinducingpoints=100)

    #---------------------------------------------------------------------
    # Fix random seed, get number of filters and check dimesions
    #---------------------------------------------------------------------

    rg = MersenneTwister(seed)
    
    L = length(tarray)
    
    @assert(L == length(τ) == length(yarray) == length(tarray) == length(stdarray))


    #-----------------------------------------
    # shift times according to fixed delays
    #-----------------------------------------

    x = reduce(vcat, [tᵢ.-τᵢ for (tᵢ, τᵢ) in zip(tarray, τ)])


    #-----------------------------------------
    # Specify inducing points
    #-----------------------------------------

    dx = let
        local aux = LinRange(minimum(x), maximum(x), maxinducingpoints)
        aux[2]-aux[1]
    end
 

    z = inducingpoints(x; dx = dx)



    #---------------------------------------------------------------------
    # Auxiliary matrices
    #---------------------------------------------------------------------

    Y = reduce(vcat, yarray)                    # concatenated fluxes

    Q = Qmatrix(length.(tarray))                # matrix for replicating elements

    𝛃⁻¹ = Diagonal(reduce(vcat, stdarray).^2)

    𝛃 = inv(𝛃⁻¹) # observed noise matrix of precisions

    N = length(Y)
    

    # prior for scaling parameter before exponentiation

    @show Sa = diagm(10 * ones(L)) # this prior requires more thinking❗
    
    ma = log.(map(var, yarray))


    Sb = 100 * diagm(map(var, yarray)) # inflated prior covariance
    
    mb = map(mean, yarray)             # prior mean
    

    # Sanity checks
    
    @assert(size(Sa) == size(Sb))

    @assert(length(ma) == length(mb))


    #---------------------------------------------------------------------
    # Split parameter vector into arguments
    #---------------------------------------------------------------------
  
    makepos(x) = softplus(x)

    function unpack(param)

        @assert(length(param) == 4L+1)

        local MARK = 0

        local ā = param[MARK+1:MARK + L]; MARK += L
        
        local Σa = Diagonal(makepos.(param[MARK+1:MARK+L])); MARK += L

        local b̄ = param[MARK+1:MARK + L]; MARK += L
        
        local Σb = Diagonal(makepos.(param[MARK+1:MARK+L])); MARK += L

        local ρ = transformbetween(param[MARK+1], 0.1, 300.0); MARK += 1######################################

        @assert(MARK == length(param))

        ā, Σa, b̄, Σb, ρ

    end
 
    
    #---------------------------------------------------------------------
    # Define objective as marginal log-likelihood and auxiliaries
    #---------------------------------------------------------------------

    function objective(ā, Σa, b̄, Σb, ρ)

        # calculate prior covariance for p(u)
        
        local Km  = covariance_unit_amplitude(kernel, ρ, z) + JITTER*I

        # calculate covariance of conditional prior p(f|u)

        local Knm = covariance_unit_amplitude(kernel, ρ, x, z)

        local C = Knm / Km

        local K̃diag = Diagonal(ones(length(x)) - diag(C*Knm')) # we only need the diagonal


        # calculate expectations and variances of amplitudes
        
        local auxE = [expE(μ, sqrt(σ²)) for (μ, σ²) in zip(ā, diag(Σa))]

        local auxV = [expV(μ, sqrt(σ²)) for (μ, σ²) in zip(ā, diag(Σa))]

        local E = Diagonal(Q*auxE)

        local V = Diagonal(Q*auxV)


        # calculate optimal posterior for latent function values

        local ȳ = (Y - Q*b̄)

        # calculate optimal cov: Σu = (Km⁻¹ + C'*E*𝛃*E*C + C'*𝛃*V*C)⁻¹

        local Σu = let 

            local B = (E*𝛃*E + 𝛃*V)

            local U = C'*sqrt.(B)

            local W = cholesky(Symmetric(I + U'*Km*U)).L

            local WU = (W\U')*Km

            Km - Symmetric(WU'WU)

            # alternatives (keep for verification):

            # inv(inv(Km) +  C'*(E*𝛃*E + 𝛃*V)*C) 

            # Symmetric(Km - Km*U*((I + U'*Km*U)\U')*Km)

        end
        
        # calculate optimal mean

        local ū = Σu * C' * E * 𝛃 * ȳ

        
        # data contribution

        local term1 = logpdf(MvNormal(E*C*ū + Q*b̄, 𝛃⁻¹), Y) 

        term1 += - 0.5*tr(𝛃*(E*E + V)*K̃diag)
        
        term1 += - 0.5*tr(𝛃*Q*Σb*Q')
        
        term1 += - 0.5*tr(𝛃*E*E*C*Σu*C')

        term1 += - 0.5*tr(𝛃*V*C*(Σu+ū*ū')*C')


        # GP p(u) contribution

        local term2 = logpdf(MvNormal(zeros(length(z)), Km), ū) - 0.5*tr(Km\Σu)

        # prior scale p(a) contribution

        local term3 = logpdf(MvNormal(ma, Sa), ā) - 0.5*tr(Sa\Σa)

        # prior shift p(b) contribution

        local term4 = logpdf(MvNormal(mb, Sb), b̄) - 0.5*tr(Sb\Σb)


        # entropy contribution q(a), q(b), q(u) --- constants omitted

        local ℋ = 0.5*logabsdet(Σa)[1] + 0.5*logabsdet(Σb)[1] + 0.5*logabsdet(Σu)[1]


        # return lower bound

        term1 + term2 + term3 + term4 + ℋ        

    end
    

    #-------------------------------------------------------
    # optimise elbo and get optimal variational parameters
    #-------------------------------------------------------

    helper = x -> -objective(unpack(x)...) # convenience function for specifying minimizer with single argument

    safehelper = safewrapper(helper) # if numerical problem encountered, Inf is returned

    helperwrapper = ObjectiveWrapper(safehelper, 4L+1) # keeps track of function being optimised

    callback = getcallback(helperwrapper; howoften = 10)

    # opt = Optim.Options(show_trace = false, iterations = iterations, show_every = 1, g_tol=1e-8, callback = callback)
   
    # paramopt = optimize(helperwrapper, 3*randn(rg, 5L), NelderMead(), opt).minimizer
    

    fo = OptimizationFunction((x,_)->helperwrapper(x))
    
    prob = Optimization.OptimizationProblem(fo,  3*randn(rg, 4L+1))

    paramopt = solve(prob, NLopt.LN_SBPLX(), callback = callback, maxiters = iterations).u


    q, ρ = let 
        
        ā, Σa, b̄, Σb, ρ = unpack(paramopt)

        qa = MvLogNormal(MvNormal(ā, Σa))

        qb = MvNormal(b̄, Σb)

        ScaleShiftFactorisedPosterior(qa, qb), ρ

    end

    return q, ρ, helperwrapper.best_minimum
    
end
