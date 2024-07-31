function warmup()

    tobs, yobs, σobs, = simulatetwolightcurves()

    candidatedelays = collect(0.0:1.0:2.0)

    posteriors_a_b(tobs, yobs, σobs, candidatedelays, kernel=rbf, iterations = 100)

    @printf("Warmup done\n")

end