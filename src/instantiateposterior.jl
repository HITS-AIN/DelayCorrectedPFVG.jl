struct Result{T<:Real}

     ā::Vector{T}
    Σa::Diagonal{T}
     b̄::Vector{T}
    Σb::Diagonal{T}
     τ::Vector{T}

end


function getposterior(r::Result)

    qa = MvLogNormal(MvNormal(r.ā, r.Σa))

    qb = MvNormal(r.b̄, r.Σb)

    ScaleShiftFactorisedPosterior(qa, qb)

end


function saveresult(filename::String, r::Result)

    JLD2.save(filename, "ā", r.ā, "Σa", r.Σa, "b̄", r.b̄, "Σb", r.Σb, "τ", r.τ)

end


function loadresult(filename::String)

    ā, Σa, b̄, Σb, τ = JLD2.load(filename, "ā", "Σa", "b̄", "Σb", "τ")
    
    Result( ā, Σa, b̄, Σb, τ)

end


getdelays(r::Result) = r.τ