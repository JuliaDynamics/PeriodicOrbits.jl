"""
    Integrates the tangent linear system in parallel with an initial condition.

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the DynamicalSystems library
    - `x_i::Vector{AbstractFloat}`: Initial condition to begin integration.
    - `t::Union{AbstractFloat, Nothing}=nothing`: Integration time. If `nothing`, this assumes the last element of the vector `x_i` is the time to integrate over.
    - `basis::Union{Matrix{AbstractFloat}, Nothing}=nothing`: Initial condition for the perturbations of the tangent liner system. If nothing it reverts to the identity matrix.
    - `return_x::Bool=true`: Also return the final state alongside the evolved basis.

    # Returns
    If `return_x` is `true`:
    - `Tuple{Vector{AbstractFloat}, Matrix{AbstractFloat}}`: The resulting point in space after the integration and the matrix containing the resulting perturbations of the tangent linear system resulting from the integration.

    If `return_x` is false:
    - The evolved basis matrix.
"""
function integrate_tgls(
        tds::TangentDynamicalSystem,
        x_i::Vector{T};
        t::Union{T, Nothing}=nothing,
        basis::Union{Matrix{T}, Nothing}=nothing,
        return_x::Bool=true
    ) where {T<:AbstractFloat}

    ndim = dimension(tds)
    if isnothing(t)
        t = x_i[end]
        x_i = x_i[1:ndim]
    end

    if t < 0
        m = isnothing(basis) ? Matrix{T}(I, ndim, size(current_deviations(tds), 2)) : copy(basis)
        return return_x ? (x_i, m) : m
    end

    if isnothing(basis)
        reinit!(tds, x_i)
    else
        reinit!(tds, x_i; Q0=basis)
    end
    step!(tds, t, true)
    m = copy(current_deviations(tds))
    return return_x ? (copy(current_state(tds)), m) : m
end


"""
    In place integration of the tangent linear system in parallel with an initial condition.

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the DynamicalSystems library
    - `x_i::Vector{AbstractFloat}`: Initial condition to begin integration.
    - `modified_x`: Destination for the final state, or `nothing` to skip copying it.
    - `t::Real`: Integration time.
    - `basis::AbstractMatrix`: Columns are the initial perturbations. The matrix is overwritten with the evolved perturbations.

    # Returns
    `nothing`
"""
function integrate_tgls!(
        tds::TangentDynamicalSystem,
        x_i::AbstractVector,
        modified_x::Union{Nothing, AbstractVector},
        t::Real,
        basis::AbstractMatrix
    )

    size(basis) == size(current_deviations(tds)) ||
        throw(DimensionMismatch("basis must have the same dimensions as the tangent system's deviation vectors"))
    reinit!(tds, x_i; Q0=basis)
    step!(tds, t, true)
    if !isnothing(modified_x)
        modified_x .= current_state(tds)
    end
    basis .= current_deviations(tds)
    return nothing
end

function integrate_traj!(ds::CoupledODEs, x_i, modified_x, t)
    reinit!(ds, x_i)
    step!(ds, t, true)
    modified_x .= current_state(ds)
    return nothing
end
