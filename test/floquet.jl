using Test, PeriodicOrbits
using OrdinaryDiffEq: DiscreteCallback, terminate!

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
    po = floquet_multipliers(ds, raw)

    @testset "Multipliers" begin
        @test po.points === raw.points
        @test po.T == raw.T
        @test po.stable === true
        @test ismissing(raw.floquet_multipliers)
        @test issorted(abs.(po.floquet_multipliers); rev=true)
        @test po.floquet_multipliers[1] ≈ 1 atol=1e-8
        @test sort(po.floquet_multipliers[2:3]; by=imag) ≈ exp(-0.1 * period) .* [-im, im] atol=1e-8
        @test po.floquet_multipliers[4] ≈ exp(-0.5 * period) atol=1e-8
        @test floquet_multipliers(ds, po) === po
        @test floquet_multipliers(tds, po) === po
    end

    @testset "Tangent basis" begin
        partial_tds = TangentDynamicalSystem(ds; k=1)
        @test_throws DimensionMismatch floquet_multipliers(partial_tds, raw)

        first_orbit = floquet_multipliers(tds, raw)
        second_orbit = floquet_multipliers(tds, raw)
        @test second_orbit.floquet_multipliers ≈ first_orbit.floquet_multipliers
    end

    @testset "Incomplete integration" begin
        callback = DiscreteCallback(
            (u, t, integrator) -> t >= 0.1, terminate!; save_positions=(false, false),
        )
        short_ds = CoupledODEs(cycle_with_transverse_rotation, u0; diffeq=(; callback))
        @test_throws ErrorException floquet_multipliers(short_ds, raw)
        @test_throws ErrorException postability(short_ds, raw)
    end

    @testset "Custom Jacobian" begin
        zero_jacobian(u, p, t) = zero(SMatrix{4,4,Float64,16})
        recomputed = floquet_multipliers(ds, po; J=zero_jacobian)
        @test recomputed.floquet_multipliers ≈ ones(4)
        @test recomputed.points === po.points
        @test recomputed.stable === po.stable
    end

    @testset "OptimizedShooting orbit" begin
        guess = InitialGuess(SVector(1.001, 0.0, 0.0, 0.0), 1.001 * period)
        shot = periodic_orbit(ds, OptimizedShooting(), guess)
        @test shot isa PeriodicOrbit
        @test shot.T ≈ period atol=1e-5

        characterized = floquet_multipliers(tds, shot)
        transverse = exp(-0.1 * period)
        @test characterized.floquet_multipliers[1] ≈ 1.0 atol=1e-5
        @test sort(characterized.floquet_multipliers[2:3]; by=imag) ≈ transverse .* [-im, im] atol=1e-5
        @test characterized.floquet_multipliers[4] ≈ exp(-0.5 * period) atol=1e-5
        @test postability(ds, characterized).stable === true
    end

    @testset "Exponents" begin
        @test hasproperty(raw, :floquet_exponents)
        @test ismissing(raw.floquet_exponents)

        expected = [-0.1 - 0.25im, -0.5, 0.0, -0.1 + 0.25im]
        @test sort(po.floquet_exponents; by=exponent -> (imag(exponent), real(exponent))) ≈ expected atol=1e-8

        # A negative real multiplier has principal argument π.
        signed = PeriodicOrbit(ds, u0, period; floquet_multipliers=[1.0, 0.5, -0.5, -0.25])
        @test signed.floquet_exponents ≈ [0.0, log(0.5), log(0.5) + π*im, log(0.25) + π*im] ./ period

        signed.floquet_multipliers[2] = 2.0
        @test signed.floquet_exponents[2] ≈ log(2.0) / period
    end

    @testset "Langford unstable periodic orbit" begin
        function langford(u, p, t)
            x, y, z = u
            λ = p[1]
            a = λ - 3 + z + 0.2 * (1 - z^2)
            return SVector(a * x - 0.25 * y, a * y + 0.25 * x,
                        λ * z - (x^2 + y^2 + z^2))
        end

        # Gesla et al., arXiv:2407.18230v1, §3.2, equations (28)–(30) and Table 4.
        λ = 2.005
        z = 2.5 * (1 - sqrt(0.8 * λ - 1.24))
        r = sqrt(z * (λ - z))
        u0 = SVector(r, 0.0, z)
        T = 8π

        ds = CoupledODEs(langford, u0, [λ]; diffeq=(abstol=1e-11, reltol=1e-11))
        po = floquet_multipliers(TangentDynamicalSystem(ds), PeriodicOrbit(ds, u0, T))

        # eq (30) from paper
        mu_p = 1/2 * (λ - 2 * z + sqrt(complex((λ - 2 * z)^2 - 8 * r * (r - 0.4 * r * z))))
        mu_m = 1/2 * (λ - 2 * z - sqrt(complex((λ - 2 * z)^2 - 8 * r * (r - 0.4 * r * z))))

        # Table 4 gives Im(μ) in rad/time. The multiplier exp(μ*T)
        # gives phase modulo 2π, so removing four signed turns over T = 8π
        # gives the principal rates ±(Im(μ) - 4*2π/T) = ±(Im(μ) - 1)
        expected_exponents = [mu_m + 1*im, 0.0, mu_p - 1*im]
        @test sort(po.floquet_exponents; by=imag) ≈ expected_exponents atol=3e-8 rtol=0
    end
end
