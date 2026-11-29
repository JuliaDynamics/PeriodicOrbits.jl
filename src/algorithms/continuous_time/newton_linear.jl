export NewtonLinear

using LinearAlgebra: svd

const NEWTON_LINEAR_DEFAULTS = (
    min_norm=1e-10,
    residual_tol=1e-6,
    error_flex=2.0,
    damping=true,
    damping_α=0.9,
    damping_c=1.0,
    damping_ρ=0.9,
    damping_max_steps=100,
    max_period=Inf64,
)

"""
    NewtonLinear(; iterations=50, print_report=false, bounds=nothing, solve_kwargs=(;))

Configure the linear Newton method. `bounds` can specify `"min"` and `"max"`
entries as collections of `(index, value)` pairs for the state followed by the period.
In `solve_kwargs`, supply any subset of `min_norm` (step norm tolerance),
`residual_tol` (orbit closure tolerance, default `1e-6`),
`error_flex` (allowed residual growth factor), `damping` (line search toggle),
`damping_α`, `damping_c`, `damping_ρ`, `damping_max_steps`, and `max_period`
(exclusive upper bound).

The returned orbit contains all Floquet multipliers in `po.floquet` and the
transverse stability in `po.stable`. If the solver fails to close the orbit
within `residual_tol`, it returns `nothing`.
"""
@kwdef struct NewtonLinear{T} <: PeriodicOrbitFinder
    iterations::Int=50
    print_report::Bool=false
    bounds::Union{Nothing, Dict}=nothing
    solve_kwargs::T = NEWTON_LINEAR_DEFAULTS
end

function periodic_orbit(tds::TangentDynamicalSystem, ds::CoupledODEs, alg::NewtonLinear, ig::InitialGuess)
    ndim = length(ig.u0)
    ic_T = SVector{ndim+1}([ig.u0; ig.T])

    x = _newton_linear(
            tds = tds,
            ds = ds,
            ic = ic_T,
            alg=alg
        )

    isnothing(x) && return nothing
    u0 = x[1:end-1]
    T = x[end]
    multipliers = _floquet_multipliers(tds, u0, T)
    stable = _isstable(multipliers)
    return PeriodicOrbit(ds, u0, T; stable, floquet=multipliers)
end




begin
    function objective_function(x::Vector{T})::T where {T<:AbstractFloat}
        return norm(x, 2)^2
    end

    function grad_obj_function(x::Vector{T})::Vector{T} where {T<:AbstractFloat}
        return 2*x
    end
end


function construct_bounds(arr, tup)
    for (ix, val) in tup
        arr[ix] = val
    end
    return arr
end

"""
    Hidden function that allocates variables that are re-used in each loop of the algorithm.

    # Fields
    - `ndim:Int`: Dimension of the dyamical system.
    
    # Returns
    `Tuple{
        
    }`
"""
function _prealocate_variables(ndim)
    s_x = zeros(ndim)
    lhs_mat = zeros(ndim+1, ndim+1)
    rhs_vec = zeros(ndim+1)
    f_x = Array{Float64}(undef, ndim)
    f_s_x = Array{Float64}(undef, ndim)
    return s_x, lhs_mat, rhs_vec, f_x, f_s_x
end

"""
    Calculates the shooting residual `F(T, x_0) - x_0`.

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the DynamicalSystems library
    - `x_i::AbstractVector`: Initial condition with the integration time stored in the last element.
    - `return_Sx::Bool=false`: Switch to determine if the function returns the position of the final point in phase space, defulats to `false`.

    # Returns
    If `return_Sx` is `true`:
    - `Tuple{Vector{AbstractFloat}, Vector{AbstractFloat}}`: The difference between the initial condition and the resutling point in phase space after integration, and the final point in phase space.
    
    If `return_Sx` is false:
    - `Vector{AbstractFloat}`: The difference between the initial condition and the resutling point in phase space after integration.
"""
function F_x(
        tds::Union{TangentDynamicalSystem, CoupledODEs},
        x_i::AbstractVector;
        return_Sx::Bool=false
    )

    reinit!(tds, x_i[1:end-1])
    step!(tds, x_i[end], true)

    s_x = current_state(tds)
    residual = s_x - x_i[1:end-1]
    return return_Sx ? (residual, s_x) : residual
end

"""
    Hidden function that generates a `TangentDynamicalSystem` that contains only one basis vector.

    # Arguments
    - `ls::CoupledODEs`: As in the `DynamicalSystems` library.
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library.
    - `Q0::Union{Nothing, AbstractMatrix}=nothing`: Determines the basis of perturbations for the tangent linear system. If `nothing`, a single random basis vector is generated.

    # Returns
    `TangentDynamicalSystem`
"""
function _construct_tds_one_vec(
    ls::CoupledODEs, 
    tds::TangentDynamicalSystem; 
    Q0::Union{Nothing, AbstractMatrix}=nothing
    )::TangentDynamicalSystem

    if isnothing(Q0)
        Q0 = rand(dimension(ls), 1)
    end
    return TangentDynamicalSystem(ls, J=tds.J, Q0=Q0)
end


"""
    Inplace function that updates the matrix `A` and the vector `g` in `A Δx = g`, the linearised UPO problem. 

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `t::AbstractFloat`: Initial guess of the period of the uPO.
    - `ndim::Int`: Dimension of the system.
    - `s_x::Vector{AbstractFloat}`: Vector of the difference between the initial guess `x_i`, and the point in the phase space after integration time of `t` from the initial point `x_i`.
    - `lhs_mat::Matrix{AbstractFloat}`: Matrix `A` that describes the linearised UPO problem. This variable is over written so any matrix of the correct dimension can be passed.
    - `rhs_vec::Vector{AbstractFloat}`: Vector `g` that describes the linearised UPO problem. This variable is over written so any vector of the correct dimension can be passed.
    - `f_x::Array{AbstractFloat}`: The tendencies evaluated at the initial point `x_i`, this variable is over written so any vector of the correct dimension can be passed.
    - `f_s_x::Array{AbstractFloat}`: The tendencies evaluated at the point in phase space defined by the initial point `x_i` integrated for time `t`, this variable is over written so any vector of the correct dimension can be passed.
    - `f::Function`: Tendencies of the model `dx/dt=f(x)`.

    # Returns
    `nothing`

"""
function construct_matrix!(;
        tds::TangentDynamicalSystem, 
        x_i::Vector{T},
        t::T,
        ndim::Int,
        s_x::Vector{T},
        lhs_mat::Matrix{T},
        rhs_vec::Vector{T},
        f_x::Array{T},
        f_s_x::Array{T},
        f::Function
    ) where {T<:AbstractFloat}
    m = Matrix{T}(I, ndim, ndim)
    integrate_tgls!(tds, x_i, s_x, t, m)

    p = current_parameters(tds)
    if isinplace(tds)
        f(f_s_x, s_x, p, current_time(tds))
        f(f_x, x_i, p, initial_time(tds))
    else
        f_s_x .= f(current_state(tds), p, current_time(tds))
        f_x .= f(SVector{ndim}(x_i), p, initial_time(tds))
    end

    lhs_mat[1:ndim, 1:ndim] .= m - I
    lhs_mat[1:ndim, end] .= f_s_x
    lhs_mat[end, 1:ndim] .= f_x

    @. rhs_vec[1:ndim] = x_i - s_x
    rhs_vec[end] = 0
    return nothing
end


"""
    Used singular value decomposition to find the solution to`A Δx = g`, the linearised UPO problem. 

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `t::AbstractFloat`: Initial guess of the period of the uPO.
    - `ndim::Int`: Dimension of the system.
    - `s_x::Vector{AbstractFloat}`: Vector of the difference between the initial guess `x_i`, and the point in the phase space after integration time of `t` from the initial point `x_i`.
    - `lhs_mat::Matrix{AbstractFloat}`: Matrix `A` that describes the linearised UPO problem. This variable is over written so any matrix of the correct dimension can be passed.
    - `rhs_vec::Vector{AbstractFloat}`: Vector `g` that describes the linearised UPO problem. This variable is over written so any vector of the correct dimension can be passed.
    - `f_x::Array{AbstractFloat}`: The tendencies evaluated at the initial point `x_i`, this variable is over written so any vector of the correct dimension can be passed.
    - `f_s_x::Array{AbstractFloat}`: The tendencies evaluated at the point in phase space defined by the initial point `x_i` integrated for time `t`, this variable is over written so any vector of the correct dimension can be passed.
    - `f::Function`: Tendencies of the model `dx/dt=f(x)`.

    # Returns
    `Tuple{
        Vector{Float64}, 
        Vector{Float64}
    }`: 
    Given `U Σ V* Δx= A Δx=g`, the inverted linear problem `V(U*g) / Σ`, with the singular values Σ

"""
function svd_problem(;
        tds::TangentDynamicalSystem, 
        x_i::Vector{T},
        t::T,
        ndim::Int,
        s_x::Vector{T},
        lhs_mat::Matrix{T},
        rhs_vec::Vector{T},
        f_x::Array{T},
        f_s_x::Array{T},
        f::Function
    ) where {T<:AbstractFloat}

    construct_matrix!(
        tds=tds, 
        x_i=x_i,
        t=t,
        ndim=ndim,
        s_x=s_x,
        lhs_mat=lhs_mat,
        rhs_vec=rhs_vec,
        f_x=f_x,
        f_s_x=f_s_x,
        f=f
    )
    
    U, Σ, V = svd(lhs_mat)
    return V * ((transpose(U) * rhs_vec) ./ Σ), Σ
end

"""
    Line search for finding the optimal step size in the Newton method.

    # Arguments
    - `ds::CoupledODEs`: As in the `DynamicalSystems` library, system of model equations. 
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `s_x::Vector{AbstractFloat}`: The point in the phase space after integration time of `t` from the initial point `x_i`.
    - `t::AbstractFloat`: Initial guess of the period of the UPO.
    - `Δx::Vector{AbstractFloat}`: Vector of the correction step.
    - `ndim::Int`: Dimension of the system.
    - `del_x::Vector{AbstractFloat}`: Vector of the difference between the initial guess `x_i`, and the point in the phase space after integration time of `t` from the initial point `x_i`.
    - `max_steps::Int`: Maximum number of iterations of the algorithm.
    - `c::AbstractFloat`: Coefficient of magnitude of initial error.
    - `α::AbstractFloat`: Coefficient of the step size.
    - `ρ::AbstractFloat`: Reduction in magnitude of `α` in each iteration.
    - `max_period::AbstractFloat`: Bound on period of UPO.
    - `obj_func::Function`: Objective function to provide a metric for the error. Defualts to the Euclidian norm.
    - `obj_func_grad::Function`: Derivative of `obj_func`.

    # Returns
    `AbstractFloat`: Coefficient of the step size to apply to the error step.
    `Int`: The number of iterations used to determine this coefficient.
"""
function line_search(;
        ds::CoupledODEs, 
        x_i::Vector{T}, 
        s_x::Vector{T},
        t::T,
        Δx::Vector{T},
        ndim::Int,
        del_x::Vector{T},
        max_steps::Integer,
        c::Real,
        α::Real,
        ρ::Real,
        max_period::Real,
        obj_func::Function,
        obj_func_grad::Function
    ) where {T<:AbstractFloat}

    integrate_traj!(ds, x_i, s_x, t)

    del_x[1:ndim] .= s_x - x_i
    del_x[end] = Δx[end]
    f_x_0 = obj_func(del_x)

    check = true
    k = 0
    r = c * dot(obj_func_grad(del_x), Δx)
    _α = copy(α)

    while check & (k < max_steps) & ((t + _α .* Δx[end]) < max_period)

        integrate_traj!(ds, x_i .+ _α .* Δx[1:end-1], s_x, max(t + _α .* Δx[end], 1e-5))

        del_x[1:end-1] .= s_x .- (x_i .+ _α .* Δx[1:end-1])
        del_x[end] = _α .* Δx[end]

        if (f_x_0 - obj_func(del_x)) >= _α * r
            check = false
        else
            k += 1
            _α = _α * ρ
        end
    end

    return _α, k
end


function _iterate_problem_linear(;
        tds::TangentDynamicalSystem,
        ds::CoupledODEs,
        x_i::Vector{T},
        ndim::Int,
        s_x::Vector{T},
        lhs_mat::Matrix{T},
        rhs_vec::Vector{T},
        f_x::Array{T},
        f_s_x::Array{T},
        f::Function,
        damping::Bool,
        damping_α::Real,
        damping_c::Real,
        damping_ρ::Real,
        damping_max_steps::Integer,
        min_b::Union{Nothing, AbstractVector{<:Real}},
        max_b::Union{Nothing, AbstractVector{<:Real}},
        max_period::Real
    ) where {T<:AbstractFloat}
    

    Δx, Σ = svd_problem(
        tds=tds, 
        x_i=x_i[1:ndim], 
        t=x_i[end], 
        ndim=ndim, 
        s_x=s_x,
        lhs_mat=lhs_mat,
        rhs_vec=rhs_vec,
        f_x=f_x,
        f_s_x=f_s_x,
        f=f)
        
    η = T(damping_α)
    k = 0

    if damping & (norm(Δx) < norm(x_i[1:ndim]) * 1e2)
        η, k = line_search(
            ds=ds, 
            x_i=x_i[1:ndim], 
            s_x=s_x,
            t=x_i[end],
            Δx=Δx, 
            ndim=ndim,
            del_x=rhs_vec,
            max_steps=damping_max_steps,
            c=damping_c,
            α=damping_α,
            ρ=damping_ρ,
            max_period=max_period,
            obj_func=objective_function,
            obj_func_grad=grad_obj_function
        )
    end

    ic_n = x_i + Δx .* η

    # Bounds on the point
    if !isnothing(min_b)
        ic_n = max.(ic_n, min_b)
    end
    if !isnothing(max_b)
        ic_n = min.(ic_n, max_b)
    end

    # Bound on the minimum period
    ic_n[end] = max(1e-10, ic_n[end])

    Δ = norm(ic_n - x_i)

    return ic_n, Δ, k
end


"""
    Hidden function that controls the Newton method UPO search.
    
    # Argument
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `ds::CoupledODEs`: As in the `DynamicalSystems` library, the ODEs that describe the system.
    - `ic::SVector`: Initial state followed by the period guess.
    - `alg::NewtonLinear`: Solver configuration.

    # Returns
    The converged state followed by its period, or `nothing` if no accepted iterate
    closes within the residual tolerance.

"""
function _newton_linear(;
        tds::TangentDynamicalSystem,
        ds::CoupledODEs,
        ic::SVector, 
        alg::NewtonLinear
    )

    options = alg.solve_kwargs
    if options isa NamedTuple
        options = merge(NEWTON_LINEAR_DEFAULTS, options)
    end
    0 < ic[end] < options.max_period || return nothing
    residual_tol = hasproperty(options, :residual_tol) ? options.residual_tol : NEWTON_LINEAR_DEFAULTS.residual_tol

    ndim = dimension(ds)
    delta_x = Array{Float64}(undef, alg.iterations)

    # Upper and lower bounds for each variable
    min_arr, max_arr = nothing, nothing
    if !isnothing(alg.bounds)
        if "min" in keys(alg.bounds)
            min_b = alg.bounds["min"]
            min_arr = ones(length(ic)) * -Inf
            min_arr = construct_bounds(min_arr, min_b)

        end
        if "max" in keys(alg.bounds)
            max_b = alg.bounds["max"]
            max_arr = ones(length(ic)) * Inf64
            max_arr = construct_bounds(max_arr, max_b)
        end
    else
        max_arr = nothing
        min_arr = nothing
    end

    xs = Array{Float64}(undef, alg.iterations+1, length(ic))

    xs[1, :] = ic
    report = Array{Any}(undef, alg.iterations, 5)

    i = 1
    prev_error = norm(F_x(ds, ic))

    # Create re-used variables
    f_rule = dynamic_rule(ds)
    s_x, lhs_mat, rhs_vec, f_x, f_s_x = _prealocate_variables(ndim)

    while i <= alg.iterations
        del_x, dx, k = _iterate_problem_linear(
            tds=tds,
            ds=ds,
            x_i=copy(xs[i, :]),
            ndim=ndim,
            s_x=s_x,
            lhs_mat=lhs_mat,
            rhs_vec=rhs_vec,
            f_x=f_x,
            f_s_x=f_s_x,
            f=f_rule,
            damping=options.damping,
            damping_α=options.damping_α,
            damping_c=options.damping_c,
            damping_ρ=options.damping_ρ,
            damping_max_steps=options.damping_max_steps,
            min_b=min_arr,
            max_b=max_arr,
            max_period=options.max_period
        )
        del_x[end] < options.max_period || break
        next_error = norm(F_x(ds, del_x))
        next_error <= prev_error * options.error_flex || break

        xs[i+1, :] .= del_x
        delta_x[i] = dx
        report[i, :] .= (i, del_x[end], dx, next_error, k)
        prev_error = next_error
        i += 1
        dx < options.min_norm && break
    end

    if alg.print_report
        println("Iteration\tPeriod\tStep Size\tError\tLine Search Steps")
        for row in eachrow(view(report, 1:(i - 1), :))
            println(join(row, '\t'))
        end
    end
    
    return prev_error <= residual_tol ? xs[i, :] : nothing
end
