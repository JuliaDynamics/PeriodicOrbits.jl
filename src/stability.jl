export postability

using LinearAlgebra: eigvals, mul!

"""
    postability(ds::CoreDynamicalSystem, po::PeriodicOrbit [, jac]) → new_po

Determine the local stability of the periodic orbit `po` using the jacobian rule `jac`.
Return a new periodic orbit for which `po.stable` is set to `true`
if the periodic orbit is stable or `false` if it is unstable.

For discrete-time systems, the stability is determined using eigenvalues of the jacobian
of `po.T`-th iterate of the dynamical system `ds` at the point `po.points[1]`. If the
maximum absolute value of the eigenvalues is less than `1`, the periodic orbit is marked
as stable.

For continuous-time systems, the stability is determined by the Floquet multipliers of the
monodromy matrix. The multiplier closest to `+1` represents the neutral direction
along the orbit. The orbit is stable if the magnitude of every other multiplier is
less than `1`. If `po` already has Floquet multipliers, they are reused. Otherwise,
the returned orbit contains the multipliers and principal exponents computed
during the stability check.
Passing a Jacobian explicitly recomputes the multipliers with that Jacobian.

The default value of jacobian rule `jac` is obtained via automatic differentiation.
"""
function postability(ds::CoreDynamicalSystem, po::PeriodicOrbit, jac=jacobian(ds))
    u0 = po.points[1]
    T = po.T
    stability = _isstable(ds, u0, T, jac)
    return PeriodicOrbit(po.points, T, stability, po.floquet_multipliers, po.floquet_exponents)
end

function postability(ds::CoupledODEs, po::PeriodicOrbit, jac=nothing)
    multipliers = po.floquet_multipliers
    if ismissing(multipliers) || !isnothing(jac)
        u0 = po.points[1]
        tds = TangentDynamicalSystem(ds; u0, J=jac)
        multipliers = _floquet_multipliers(tds, u0, po.T)
        return PeriodicOrbit(po.points, po.T, _isstable(multipliers), multipliers)
    end
    return PeriodicOrbit(po.points, po.T, _isstable(multipliers), multipliers, po.floquet_exponents)
end

# discrete OOP
function _isstable(ds::DeterministicIteratedMap{false}, u0::AbstractArray{<:Real}, T::Integer, jac)
    T < 1 && throw(ArgumentError("Period must be a positive integer."))
    reinit!(ds, u0)
    J = jac(u0, current_parameters(ds), current_time(ds))

    for _ in 2:T
        J = jac(current_state(ds), current_parameters(ds), current_time(ds)) * J
        step!(ds)
    end

    eigs = eigvals(Array(J))
    return maximum(abs.(eigs)) < 1
end

# discrete IIP
function _isstable(ds::DeterministicIteratedMap{true}, u0::AbstractArray{<:Real}, T::Integer, jac!)
    T < 1 && throw(ArgumentError("Period must be a positive integer."))
    J0 = zeros(dimension(ds), dimension(ds))
    J1 = ones(dimension(ds), dimension(ds))
    dummyJ = copy(J0)
    reinit!(ds, u0)
    for _ in 1:T
        jac!(J0, current_state(ds), current_parameters(ds), current_time(ds))
        mul!(dummyJ, J0, J1)
        J1 .= dummyJ
        step!(ds)
    end

    eigs = eigvals(Array(J1))
    return maximum(abs.(eigs)) < 1
end

function _isstable(multipliers::AbstractVector)
    # The multiplier closest to +1 is the neutral direction along the orbit.
    neutral = argmin(abs.(multipliers .- 1))
    return all(i -> i == neutral || abs(multipliers[i]) < 1, eachindex(multipliers))
end
