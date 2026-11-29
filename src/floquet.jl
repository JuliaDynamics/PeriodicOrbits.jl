export calculate_floquet_multipliers

using LinearAlgebra: I, eigvals

"""
    calculate_floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)

Return an orbit with its Floquet multipliers sorted by decreasing magnitude.
Its `floquet_exponents` property gives the principal exponents in that order.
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

function Base.getproperty(po::PeriodicOrbit, name::Symbol)
    if name === :floquet_exponents
        multipliers = getfield(po, :floquet_multipliers)
        ismissing(multipliers) && return missing
        return log.(complex.(multipliers)) ./ getfield(po, :T)
    end
    return getfield(po, name)
end

Base.propertynames(po::PeriodicOrbit, private::Bool=false) =
    (fieldnames(typeof(po))..., :floquet_exponents)
