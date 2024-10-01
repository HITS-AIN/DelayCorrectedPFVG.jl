function posteriors_a_b(tobs, yobs, σobs, candidatedelays; kernel = kernel, iterations = iterations, seed = 1, repeats = 3)

    @printf("\n\t => Running GPCC to find most probable delay\n\n")

    P = posteriordelay(tobs, yobs, σobs, candidatedelays; kernel = kernel, iterations = iterations)

    bestidx = argmax(P)

    delays = [0; map(i->candidatedelays[bestidx[i]], 1:length(bestidx))]

    @printf("\n\t => Most probable delay vector is\n\n")
    
    display(delays)

    tobs_shifted = [t.-d for (t,d) in zip(tobs, delays)]

    ρ = infercommonlengthscale(tobs_shifted, yobs, σobs; kernel = kernel, iterations = iterations, verbose = false)

    @printf("\n\t => Most probable lengthscale is %f\n\n", ρ)


    function getsolution(s)
    
        @printf("\n\t => Estimating posterior, attempt %d out of %d\n\n", s, repeats)

        variational_ab(tobs, yobs, σobs; τ = delays, kernel = kernel, iterations = iterations, ρfixed = ρ, seed = seed+s)

    end

    solutions = [getsolution(s) for s in 1:repeats]

    bestindex = argmin([s[1] for s in solutions])

    return -1.0 * solutions[bestindex][1], solutions[bestindex][2], delays

end