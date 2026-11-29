using Test, PeriodicOrbits
using LinearAlgebra: norm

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

    @testset "Two-lobe orbit" begin
        # A near recurrence of the Lorenz trajectory seeds the two-lobe orbit.
        guess = InitialGuess(SVector(1.83386, 2.69745, 15.357), 1.56)
        po = periodic_orbit(tds, ds, NewtonLinear(), guess)
        @test po isa PeriodicOrbit
        @test po.T ≈ 1.55865221 atol=1e-7
        @test po.stable === false

        u0 = po.points[1]
        reinit!(ds, u0)
        step!(ds, po.T, true)
        @test norm(current_state(ds) - u0) <= 1e-6
    end

    @testset "Non-convergence" begin
        guess = InitialGuess(x0, 5.0)
        @test isnothing(periodic_orbit(tds, ds, NewtonLinear(iterations=1), guess))
    end
end
