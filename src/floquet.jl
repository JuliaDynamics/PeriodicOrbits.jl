export floquet_multipliers

using LinearAlgebra: eigvals


"""
    floquet_multipliers(ds::CoupledODEs, po::PeriodicOrbit; J=nothing) → PeriodicOrbit
    floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit) → PeriodicOrbit

Compute the Floquet multipliers by evolving a full tangent basis for one orbit
period. Pass the system that generated `po`, or supply a `TangentDynamicalSystem`
if you already have one configured. For time-dependent systems, the system's
initial time must match the phase at the first point of `po`.

The returned orbit stores the computed multipliers in its field `floquet_multipliers`,
sorted by decreasing magnitude, and retains `po.stable`. The
`floquet_exponents` property gives the principal exponents in the same order.
By default, return the orbit directly if it already has multipliers. With the
`CoupledODEs` method, pass a custom Jacobian as `J` to recompute them.
"""
function floquet_multipliers(ds::CoupledODEs, po::PeriodicOrbit; J=nothing)::PeriodicOrbit
    if isnothing(J) && !ismissing(po.floquet_multipliers)
        return po
    end
    tds = TangentDynamicalSystem(ds; u0=po.points[1], J)
    return _with_floquet_multipliers(tds, po)
end

function floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)::PeriodicOrbit
    ismissing(po.floquet_multipliers) || return po
    return _with_floquet_multipliers(tds, po)
end

function _with_floquet_multipliers(tds::TangentDynamicalSystem, po::PeriodicOrbit)
    multipliers = _floquet_multipliers(tds, po.points[1], po.T)
    return PeriodicOrbit(po.points, po.T, po.stable, multipliers)
end

function _floquet_multipliers(tds::TangentDynamicalSystem, u0, period)
    isfinite(period) && period > 0 ||
        throw(ArgumentError("The orbit period must be positive and finite"))
    n = length(u0)
    size(current_deviations(tds)) == (n, n) ||
        throw(DimensionMismatch("Floquet multipliers require a full tangent basis"))
    reinit!(tds, u0)
    step!(tds, period, true)
    successful_step(tds) || error("Tangent integration failed before completing the orbit period")
    monodromy = Matrix(current_deviations(tds))
    multipliers = eigvals(monodromy)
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
