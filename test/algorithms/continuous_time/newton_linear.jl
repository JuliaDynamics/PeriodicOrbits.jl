using Test, PeriodicOrbits
using LinearAlgebra: I, norm

@testset "Newton shooting for a linear flow" begin
    A = SMatrix{2, 2}(0.4, 0.0, 2.0, -0.3)
    x_i = [1.0, -2.0]
    t = 0.7
    flow = exp(t * Matrix(A))
    linear_flow(u, p, t) = p * u
    function linear_flow!(du, u, p, t)
        du .= p * u
        return nothing
    end

    @testset "$form" for (form, f) in (("out-of-place", linear_flow), ("in-place", linear_flow!))
        ds = CoupledODEs(f, x_i, A; diffeq=(abstol=1e-11, reltol=1e-11))
        tds = TangentDynamicalSystem(ds)
        s_x, f_x, f_s_x = zeros(2), zeros(2), zeros(2)
        lhs_mat, rhs_vec = zeros(3, 3), zeros(3)
        args = (; x_i, t, ndim=2, s_x, lhs_mat, rhs_vec, f_x, f_s_x, f)

        PeriodicOrbits.construct_matrix!(; tds, args...)
        @test s_x ≈ flow * x_i atol=1e-8
        @test lhs_mat[1:2, 1:2] ≈ flow - I atol=1e-8

        endpoint = zeros(2)
        for u0 in (x_i, -x_i)
            expected_endpoint = flow * u0
            error = PeriodicOrbits._shooting_error!(ds, endpoint, [u0; t])
            @test endpoint ≈ expected_endpoint atol=1e-8
            @test error ≈ norm(expected_endpoint - u0) atol=1e-8
        end

        partial_tds = TangentDynamicalSystem(ds; Q0=reshape([1.0, 0.0], 2, 1))
        @test_throws DimensionMismatch periodic_orbit(partial_tds, ds, NewtonLinear(), InitialGuess(x_i, t))
    end
end

@testset "Newton rejects collapsed periods" begin
    drift(u, p, t) = one.(u)
    u0 = SVector(0.0)
    ds = CoupledODEs(drift, u0)
    @test isnothing(periodic_orbit(ds, NewtonLinear(), InitialGuess(u0, 1.0)))
    @test isnothing(periodic_orbit(ds, NewtonLinear(iterations=0), InitialGuess(u0, 1e-10)))
end

@testset "Newton accepts a period below the default minimum when configured" begin
    rotation(u, ω, t) = ω * SVector(-u[2], u[1])
    period = 5e-11
    u0 = SVector(1.0, 0.0)
    ds = CoupledODEs(rotation, u0, 2π / period; diffeq=(abstol=1e-11, reltol=1e-11))
    alg = NewtonLinear(iterations=0, solve_kwargs=(min_period=0.0,))
    @test periodic_orbit(ds, alg, InitialGuess(u0, period)).T == period
end

@inbounds function lorenz63(u, p, t)
    σ, r, b = p
    du1 = σ * (u[2] - u[1])
    du2 = - u[1] * u[3] + r * u[1] - u[2]
    du3 = u[1] * u[2] - b * u[3]
    return SVector{3}(du1, du2, du3)
end

@inbounds function lorenz63_j(u, p, t)
    σ, r, b = p
    return SMatrix{3, 3}([
        -σ           σ     0.0
        (r - u[3])  -1.0  -u[1]
        u[2]         u[1] -b
    ])
end

@testset "Lorenz-63" begin
    x0 = SVector(1.0, 2.0, 5.0)
    p = [10.0, 28.0, 8 / 3]
    ds = CoupledODEs(lorenz63, x0, p; diffeq=(abstol=1e-11, reltol=1e-11))
    tds = TangentDynamicalSystem(ds; J=lorenz63_j)
    @test lorenz63_j(x0, p, 0.0) ≈ jacobian(ds)(x0, p, 0.0)

    @testset "Two-lobe orbit ($label)" for (label, jac) in (
            ("automatic Jacobian", nothing), ("explicit Jacobian", lorenz63_j),
        )
        # A near recurrence of the Lorenz trajectory seeds the two-lobe orbit.
        guess = InitialGuess(SVector(1.83386, 2.69745, 15.357), 1.56)
        po = periodic_orbit(ds, NewtonLinear(), guess; jac)
        @test po isa PeriodicOrbit
        @test po.T ≈ 1.55865221 atol=1e-7
        @test po.stable === false
        @test length(po.floquet_multipliers) == dimension(ds)
        @test issorted(abs.(po.floquet_multipliers); rev=true)
        @test abs(po.floquet_multipliers[1]) > 1
        @test po.floquet_multipliers[2] ≈ 1 atol=1e-6
        @test po.floquet_exponents ≈ log.(complex.(po.floquet_multipliers)) ./ po.T
        @test floquet_multipliers(tds, po) === po

        u0 = po.points[1]
        reinit!(ds, u0)
        step!(ds, po.T, true)
        @test norm(current_state(ds) - u0) <= 1e-6
    end

    @testset "Minimum period" begin
        guess = InitialGuess(SVector(1.83386, 2.69745, 15.357), 1.56)
        allowed = NewtonLinear(solve_kwargs=(min_period=1.55,))
        @test periodic_orbit(ds, allowed, guess).T ≈ 1.55865221 atol=1e-7

        limited = NewtonLinear(solve_kwargs=(min_period=1.559,))
        @test isnothing(periodic_orbit(ds, limited, guess))
        @test isnothing(periodic_orbit(ds, limited, InitialGuess(guess.u0, 1.55)))
    end

    @testset "Newton rejects convergence to a Lorenz equilibrium" begin
        guess = InitialGuess(SVector(1.83386, 2.69745, 15.357), 1.8)
        @test isnothing(periodic_orbit(ds, NewtonLinear(), guess))

        equilibrium = SVector(sqrt(72.0), sqrt(72.0), 27.0)
        near_equilibrium = equilibrium + 4.3e-7 * SVector(0.5, -0.6, 0.7)
        near_return = InitialGuess(near_equilibrium, 4.07303)
        @test isnothing(periodic_orbit(ds, NewtonLinear(iterations=0), near_return))
    end

    @testset "Batch with a supplied tangent system" begin
        guess = InitialGuess(SVector(1.83386, 2.69745, 15.357), 1.56)
        rejected = InitialGuess(x0, -1.0)
        alg = NewtonLinear()
        guesses = [guess, rejected, guess]

        first_orbit, failed, last_orbit = periodic_orbits(tds, ds, alg, guesses)
        @test failed === nothing
        @test first_orbit.T ≈ 1.55865221 atol=1e-7
        @test last_orbit.T ≈ first_orbit.T
        @test last_orbit.floquet_multipliers ≈ first_orbit.floquet_multipliers
        @test isempty(periodic_orbits(tds, ds, alg, InitialGuess[]))
    end

    @testset "Non-convergence" begin
        guess = InitialGuess(x0, 5.0)
        @test isnothing(periodic_orbit(ds, NewtonLinear(iterations=1), guess))
        @test_throws ArgumentError periodic_orbit(ds, NewtonLinear())
    end
end
