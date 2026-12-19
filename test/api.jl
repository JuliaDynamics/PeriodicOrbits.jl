using Test
using PeriodicOrbits

function logistic(x0=0.4; r = 4.0)
    return DeterministicIteratedMap(logistic_rule, SVector(x0), [r])
end
logistic_rule(x, p, n) = @inbounds SVector(p[1]*x[1]*(1 - x[1]))

function lorenz(u0=[0.0, 10.0, 0.0]; σ = 10.0, ρ = 28.0, β = 8/3)
    return CoupledODEs(lorenz_rule, u0, [σ, ρ, β])
end
@inbounds function lorenz_rule(u, p, t)
    du1 = p[1]*(u[2]-u[1])
    du2 = u[1]*(p[2]-u[3]) - u[2]
    du3 = u[1]*u[2] - p[3]*u[3]
    return SVector{3}(du1, du2, du3)
end

logistic_ = logistic()
period3window = StateSpaceSet([SVector{1}(x) for x in [0.15933615523767342, 0.5128107111364378, 0.9564784814729845]])

@testset "constructors of InitialGuess" begin
    # TODO
end

@testset "constructors of PeriodicOrbit" begin
    multipliers = Float32[0.5]
    po = PeriodicOrbit(logistic_, SVector(0.75), 1; floquet_multipliers=multipliers)
    @test po.floquet_multipliers === multipliers
end

@testset "complete orbit" begin
    r = 1+sqrt(8)
    set_parameters!(logistic_, [r])
    completed_orbit = complete_orbit(logistic_, period3window[1], 3)
    @test completed_orbit == period3window
    @test typeof(completed_orbit) <: StateSpaceSet
end

struct PresetOrbitFinder{R} <: PeriodicOrbitFinder
    results::R
end

function PeriodicOrbits.periodic_orbit(ds::DeterministicIteratedMap, alg::PresetOrbitFinder, ig::InitialGuess)
    return alg.results[Int(ig.u0[1])]
end

@testset "Multiple orbit guesses" begin
    real_orbit = PeriodicOrbit(StateSpaceSet([SVector(0.2)]), 1, false, [2.0])
    complex_orbit = PeriodicOrbit(StateSpaceSet([SVector(0.8)]), 1, false, ComplexF64[2im])
    alg = PresetOrbitFinder((real_orbit, complex_orbit, nothing))
    guesses = [InitialGuess(SVector(i), 1) for i in 1:3]

    pos = periodic_orbits(logistic_, alg, guesses[1:2])
    @test pos[1] === real_orbit
    @test pos[2] === complex_orbit
    @test uniquepos(pos) == [complex_orbit, real_orbit]

    for indices in ([1, 3, 2], [3, 2, 1])
        results = periodic_orbits(logistic_, alg, guesses[indices])
        @test Tuple(results) === map(i -> alg.results[i], Tuple(indices))
    end
    @test isempty(periodic_orbits(logistic_, alg, guesses[Int[]]))
end

@testset "unique POs" begin
    r = 1+sqrt(8)
    set_parameters!(logistic_, [r])
    po1 = PeriodicOrbit(logistic_, period3window[1], 3)
    po2 = po1
    po3 = PeriodicOrbit(logistic_, SVector{1}([(r-1)/r]), 1)

    # use Set to neglect order
    uniquepo = Set(uniquepos([po1, po2, po3]; atol=1e-4))
    reference = Set([po1, po3])
    @test uniquepo == reference
end

@testset "PO equality & distance" begin
    set_parameters!(logistic_, [3.5])
    po1 = PeriodicOrbit(logistic_, SVector(0.3), 3)
    po2 = PeriodicOrbit(logistic_, SVector(0.6), 3)

    @test poequal(po1, po1) == true
    @test poequal(po1, po2) == false

    @test podistance(po1, po1) ≈ 0.0
    @test podistance(po1, po2) > 0.0
end

@testset "PO type" begin
    r = 1.0
    po = PeriodicOrbit(logistic_, SVector{1}([(r-1)/r]), 1)
    @test isdiscretetime(po) == true

    lorenz_ = lorenz()
    po = PeriodicOrbit(lorenz_, current_state(lorenz_), 1.0)
    @test isdiscretetime(po) == false
end
