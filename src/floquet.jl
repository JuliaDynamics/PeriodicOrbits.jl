export calculate_floquet_multipliers, floquet_exponents

import LinearAlgebra: I

"""
    Calculates the Floquet Multipliers of an periodic orbit.

    # Arguments
    - `tds::TangentDynamicalSystem`: Tangent linear system, as defined in the `DynamicalSystems` library.
    - `ic::Vector{AbstractFloat}`: Initial condition in phase space of the periodic orbit
    - `period::AbstractFloat`: Period of the periodic orbit.

    # Returns
    - `Union{Vector{Complex}, Vector{AbstractFloat}}`: Floquet multipliers of the periodic orbit.
"""
function calculate_floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)::PeriodicOrbit
    if ismissing(po.floquet)
        ic = po.points[1]
        period = po.T
        reinit!(tds, ic, Q0=Matrix(1.0I, length(ic), length(ic)))
        step!(tds, period, true)
        M = current_state(tds.ds)[:, 2:end]
        Λ = eigvals(M)
        Λ = reverse(sort(Λ, by=abs))

        return PeriodicOrbit(po.points, po.T, po.stable, Λ)
    else
        return po
    end
end


struct Floquet_exp{T<:AbstractFloat}
    μ::Vector{T}
    ω::Vector{T}
end

"""
    Calculates the Floquet Exponents of an periodic orbit, given the Floquet Multipliers.

    # Arguments
    - `Λ::Union{Vector{Complex{AbstractFloat}}}, UPO_sol}`: Floquet multipliers of a periodic orbit.
    - `T_p::AbstractFloat`: Period of the periodic orbit.

    # Returns
    - `Floquet_exp`: `struct` containing the real and complex components o the Floquet exponents.
"""
function floquet_exponents(po::PeriodicOrbit)
    if ismissing(po.floquet)
        throw(ArugmentError("Floquet exponents have not been calculated"))
    end
    period = po.T
    Λ = po.floquet
    exps = log.(Λ) .* (1 / period)
    return Floquet_exp(real.(exps), imag.(exps))
end