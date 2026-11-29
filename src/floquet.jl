export calculate_floquet_multipliers, floquet_exponents

using LinearAlgebra: I, eigvals

"""
    calculate_floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)

Return an orbit with its Floquet multipliers sorted by decreasing magnitude
and its principal Floquet exponents in the same order.
`tds` must track a full basis of tangent vectors.
"""
function calculate_floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)::PeriodicOrbit
    ismissing(po.floquet_multipliers) || return po
    multipliers = _floquet_multipliers(tds, po.points[1], po.T)
    return PeriodicOrbit(po.points, po.T, po.stable, multipliers)
end

function _floquet_multipliers(tds::TangentDynamicalSystem, u0, period)
    n = length(u0)
    basis = Matrix{Float64}(I, n, n)
    integrate_tgls!(tds, u0, nothing, period, basis)
    multipliers = eigvals(basis)
    return sort!(multipliers; by=abs, rev=true)
end

_floquet_exponents(multipliers, T) = log.(complex.(multipliers)) ./ T

"""
    floquet_exponents(po::PeriodicOrbit)

Return a named tuple with the real (`μ`) and imaginary (`ω`) parts of the
principal Floquet exponents stored in `po.floquet_exponents`. Each exponent
is the principal complex logarithm of its multiplier divided by the period.
The orbit must already have Floquet multipliers.
"""
function floquet_exponents(po::PeriodicOrbit)
    exponents = po.floquet_exponents
    if ismissing(exponents)
        throw(ArgumentError("Floquet multipliers have not been calculated"))
    end
    return (μ=real.(exponents), ω=imag.(exponents))
end
