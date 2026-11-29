using Test, PeriodicOrbits
using LinearAlgebra: I

@testset "Linear flow" begin
    A = SMatrix{2, 2}(0.4, 0.0, 2.0, -0.3)
    x0 = [1.0, -2.0]
    t = 0.7
    flow = exp(t * Matrix(A))
    initial_basis = [1.0 0.5; -0.25 2.0]
    endpoint = flow * x0
    evolved_basis = flow * initial_basis

    linear_flow(u, p, t) = p * u
    function linear_flow!(du, u, p, t)
        du .= p * u
        return nothing
    end

    @testset "$form" for (form, rule) in (("out-of-place", linear_flow), ("in-place", linear_flow!))
        ds = CoupledODEs(rule, x0, A; diffeq=(abstol=1e-11, reltol=1e-11))
        tds = TangentDynamicalSystem(ds)

        @testset "integrate_tgls" begin
            state, basis = PeriodicOrbits.integrate_tgls(tds, [x0; t])
            @test state ≈ endpoint atol=1e-8
            @test basis ≈ flow atol=1e-8

            input_basis = copy(initial_basis)
            evolved = PeriodicOrbits.integrate_tgls(tds, -x0; t, basis=input_basis, return_x=false)
            @test evolved ≈ evolved_basis atol=1e-8
            @test input_basis == initial_basis
            @test state ≈ endpoint atol=1e-8
            @test basis ≈ flow atol=1e-8

            time_before = current_time(tds)
            state_before = copy(current_state(tds))
            @test PeriodicOrbits.integrate_tgls(tds, [x0; -t]) == (x0, Matrix{Float64}(I, 2, 2))
            @test PeriodicOrbits.integrate_tgls(tds, x0; t=-t, basis=input_basis, return_x=false) == initial_basis
            @test current_time(tds) == time_before
            @test current_state(tds) == state_before
        end

        @testset "integrate_tgls!" begin
            state = zeros(2)
            basis = copy(initial_basis)
            @test PeriodicOrbits.integrate_tgls!(tds, x0, state, t, basis) === nothing
            @test state ≈ endpoint atol=1e-8
            @test basis ≈ evolved_basis atol=1e-8

            one_vector = initial_basis[:, 1:1]
            @test_throws DimensionMismatch PeriodicOrbits.integrate_tgls!(tds, x0, nothing, t, one_vector)
            partial_tds = TangentDynamicalSystem(ds; Q0=copy(one_vector))
            @test PeriodicOrbits.integrate_tgls!(partial_tds, x0, nothing, t, one_vector) === nothing
            @test one_vector ≈ evolved_basis[:, 1:1] atol=1e-8
        end

        @testset "integrate_traj!" begin
            state = zeros(2)
            @test PeriodicOrbits.integrate_traj!(ds, x0, state, t) === nothing
            @test state ≈ endpoint atol=1e-8
            @test PeriodicOrbits.integrate_traj!(ds, -x0, state, t) === nothing
            @test state ≈ -endpoint atol=1e-8
        end
    end
end
