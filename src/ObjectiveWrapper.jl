mutable struct ObjectiveWrapper{F1,T1,T2}

    objective::F1
    best_solution_so_far::T1
    best_minimum::T2

end


ObjectiveWrapper(f, D) = ObjectiveWrapper(f, zeros(D), Inf)


function (o::ObjectiveWrapper)(x) 
    
    aux = o.objective(x)

    if aux < o.best_minimum

        o.best_minimum = aux

        copyto!(o.best_solution_so_far, x)

    end

    return aux

end

Base.string(o::ObjectiveWrapper) = @sprintf("%f",o.best_minimum)

value(o::ObjectiveWrapper) = o.best_minimum

function getcallback(objwrapper::ObjectiveWrapper; howoften = 2)


    callbackcounter = 0

    callback(_a,_b) = callback(_a)

    function callback(_)
        
        callbackcounter += 1

        if mod(callbackcounter, howoften) == 1

            @printf("Iter %d, minimum is %.6e\r", callbackcounter, value(objwrapper))
            
        end

        false

    end

end