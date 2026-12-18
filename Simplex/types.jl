@enum OptimizationGoal MINIMIZE MAXIMIZE
@enum TerminationStatus PENDING SOLVING OPTIMAL UNBOUNDED INFEASIBLE MAX_ITERATIONS_REACHED
@enum ConstraintSense EQ LE GE URS
Base.@kwdef mutable struct Constraint
    name::Union{Symbol, Nothing} = nothing
    lhs::Vector{Float64} = Float64[]
    sense::ConstraintSense = LE
    rhs::Float64 = 0.0
end

Constraint(lhs::Vector{Float64}, sense::ConstraintSense, rhs::Float64) =
    Constraint(nothing, lhs, sense, rhs)

Base.@kwdef mutable struct LinearModel
    goal::OptimizationGoal = MINIMIZE
    objective::Vector{Float64} = Float64[]
    constraints::Vector{Constraint} = Constraint[]
end

Base.@kwdef mutable struct SimplexModel
    goal::OptimizationGoal = MINIMIZE
    c::Vector{Float64} = Float64[]
    A::Matrix{Float64} = Matrix{Float64}(undef, 0, 0)
    b::Vector{Float64} = Float64[]
    constraint_names::Vector{Symbol} = Symbol[]
    basic_vars::Vector{Int} = Int[]
    non_basic_vars::Vector{Int} = Int[]
    slack_vars::Vector{Int} = Int[]
    artificial_vars::Vector{Int} = Int[]
    two_phase::Bool = false
    iteration::Int = 0
    termination_status::TerminationStatus = PENDING
    solution::Vector{Float64} = Float64[]
    progress::Vector{Float64} = Float64[]
    objective_value::Float64 = 0.0
end
