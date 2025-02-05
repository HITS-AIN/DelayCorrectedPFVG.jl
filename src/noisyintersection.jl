function intersectionprobabilities(posterior, u, t)
    
    D = length(u)

    @assert(norm(u) ≈ 1.0)


    #----------------------------------------
    function unpack(x)
    #----------------------------------------

        @assert(length(x) == D + 1)

        local α = softplus.(x[1:D])

        local t = x[D+1]

        return α, t

    end

    
    #----------------------------------------
    function logp(x₀)
    #----------------------------------------

        REPEATS = 10

        objective(α, t) = only(logpdf(posterior, [α; u*x₀ - α*t]))

        opt = Optim.Options(iterations = 10_000, show_trace = false, show_every = 1)

        res = [Optim.optimize(x -> -objective(unpack(x)...), 3*randn(D+1),  NelderMead(), opt) for _ in 1:REPEATS]

        bestindex = argmin([r.minimum for r in res])

        -res[bestindex].minimum # return log likelihood of fitted line

    end


    # evaluate likelihood of implied intersections

    aux = logp.(t)

    # normalise and return as discrete probabilities

    exp.(aux .- logsumexp(aux))

end
    