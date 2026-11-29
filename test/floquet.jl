using Test, PeriodicOrbits

@testset "Floquet multipliers and exponents" begin
    function cycle_with_transverse_rotation(u, p, t)
        x, y, z, w = u
        radial = 0.25 * (1 - x^2 - y^2)
        return SVector(radial * x - y, radial * y + x, -0.1 * z - 0.25 * w, 0.25 * z - 0.1 * w)
    end

    u0 = SVector(1.0, 0.0, 0.0, 0.0)
    period = 2π
    ds = CoupledODEs(cycle_with_transverse_rotation, u0; diffeq=(abstol=1e-11, reltol=1e-11))
    tds = TangentDynamicalSystem(ds)
    raw = PeriodicOrbit(ds, u0, period; stable=true)
    po = calculate_floquet_multipliers(tds, raw)

    @testset "Multipliers" begin
        @test po.points === raw.points
        @test po.T == raw.T
        @test po.stable === true
        @test ismissing(raw.floquet)
        @test issorted(abs.(po.floquet); rev=true)
        @test po.floquet[1] ≈ 1 atol=1e-8
        @test sort(po.floquet[2:3]; by=imag) ≈ exp(-0.1 * period) .* [-im, im] atol=1e-8
        @test po.floquet[4] ≈ exp(-0.5 * period) atol=1e-8
        @test calculate_floquet_multipliers(tds, po) === po
    end

    @testset "OptimizedShooting orbit" begin
        guess = InitialGuess(SVector(1.001, 0.0, 0.0, 0.0), 1.001 * period)
        shot = periodic_orbit(ds, OptimizedShooting(), guess)
        @test shot isa PeriodicOrbit
        @test shot.T ≈ period atol=1e-5

        characterized = calculate_floquet_multipliers(tds, shot)
        transverse = exp(-0.1 * period)
        @test characterized.floquet[1] ≈ 1.0 atol=1e-5
        @test sort(characterized.floquet[2:3]; by=imag) ≈ transverse .* [-im, im] atol=1e-5
        @test characterized.floquet[4] ≈ exp(-0.5 * period) atol=1e-5
        @test postability(ds, characterized).stable === true
    end

    @testset "Exponents" begin
        @test_throws ArgumentError floquet_exponents(raw)

        exponents = floquet_exponents(po)
        @test exponents.μ ≈ [0.0, -0.1, -0.1, -0.5] atol=1e-8
        @test sort(exponents.ω) ≈ [-0.25, 0.0, 0.0, 0.25] atol=1e-8

        # A negative real multiplier has principal argument π.
        signed = PeriodicOrbit(raw.points, period, missing, [1.0, 0.5, -0.5, -0.25])
        signed_exponents = floquet_exponents(signed)
        @test signed_exponents.μ ≈ log.(abs.(signed.floquet)) ./ period
        @test signed_exponents.ω ≈ [0.0, 0.0, π, π] ./ period
    end
end
