"""
    integrate_tgls!(tds, initial_state, final_state, duration, basis)

Reset and advance `tds`, then overwrite the columns of `basis` with the evolved
perturbations. Pass `nothing` for `final_state` to skip copying the endpoint.
"""
function integrate_tgls!(
        tds::TangentDynamicalSystem,
        initial_state::AbstractVector,
        final_state::Union{Nothing, AbstractVector},
        duration::Real,
        basis::AbstractMatrix
    )

    size(basis) == size(current_deviations(tds)) ||
        throw(DimensionMismatch("basis must have the same dimensions as the tangent system's deviation vectors"))
    reinit!(tds, initial_state; Q0=basis)
    step!(tds, duration, true)
    if !isnothing(final_state)
        final_state .= current_state(tds)
    end
    basis .= current_deviations(tds)
    return nothing
end

# Reset and advance the ODE, then copy its endpoint into the supplied buffer.
function integrate_traj!(ds::CoupledODEs, initial_state, final_state, duration)
    reinit!(ds, initial_state)
    step!(ds, duration, true)
    final_state .= current_state(ds)
    return nothing
end
