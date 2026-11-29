export calculate_floquet_multipliers, floquet_exponents

using LinearAlgebra: I, eigvals

"""
    calculate_floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)

Return an orbit with its Floquet multipliers sorted by decreasing magnitude.
`tds` must track a full basis of tangent vectors.
"""
function calculate_floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)::PeriodicOrbit
    ismissing(po.floquet) || return po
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

struct Floquet_exp{T<:AbstractFloat}
    μ::Vector{T}
    ω::Vector{T}
end

"""
    floquet_exponents(po::PeriodicOrbit)

Return the real (`μ`) and imaginary (`ω`) parts of the principal Floquet
exponents, computed as the complex logarithm of each multiplier divided by the
period. The orbit must already have Floquet multipliers.
"""
function floquet_exponents(po::PeriodicOrbit)
    if ismissing(po.floquet)
        throw(ArgumentError("Floquet multipliers have not been calculated"))
    end
    exps = log.(complex.(po.floquet)) ./ po.T
    return Floquet_exp(real.(exps), imag.(exps))
end
