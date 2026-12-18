using MathOptInterface
const MOI = MathOptInterface

# Map internal statuses and goals to MOI equivalents
const MOI_STATUS_MAP = Dict(
    PENDING                => MOI.OPTIMIZE_NOT_CALLED,
    SOLVING                => MOI.INTERRUPTED,
    OPTIMAL                => MOI.OPTIMAL,
    UNBOUNDED              => MOI.DUAL_INFEASIBLE,
    INFEASIBLE             => MOI.INFEASIBLE,
    MAX_ITERATIONS_REACHED => MOI.ITERATION_LIMIT,
)

mutable struct Optimizer <: MOI.AbstractOptimizer
    # Buffered problem data
    num_variables::Int
    has_nonneg_bound::Vector{Bool}
    objective_sense::MOI.OptimizationSense
    objective_coeffs::Dict{Int, Float64}
    objective_constant::Float64
    constraints::Vector{Tuple{Vector{Tuple{Int, Float64}}, ConstraintSense, Float64}}
    
    # Solver parameters & results
    verbose::Bool
    max_iterations::Int
    simplex_model::Union{SimplexModel, Nothing}
    invalid_reason::String

    function Optimizer(; verbose::Bool = false, max_iterations::Int = 100)
        return new(
            0,
            Bool[],
            MOI.FEASIBILITY_SENSE,
            Dict{Int, Float64}(),
            0.0,
            Tuple{Vector{Tuple{Int, Float64}}, ConstraintSense, Float64}[],
            verbose,
            max_iterations,
            nothing,
            ""
        )
    end
end

# ------------------------------------------------------------------
# Basic Optimizer & Empty Management
# ------------------------------------------------------------------

MOI.get(::Optimizer, ::MOI.SolverName) = "CustomSimplex"

function MOI.empty!(model::Optimizer)
    model.num_variables = 0
    empty!(model.has_nonneg_bound)
    model.objective_sense = MOI.FEASIBILITY_SENSE
    empty!(model.objective_coeffs)
    model.objective_constant = 0.0
    empty!(model.constraints)
    model.simplex_model = nothing
    model.invalid_reason = ""
    return
end

function MOI.is_empty(model::Optimizer)
    return model.num_variables == 0 &&
           model.objective_sense == MOI.FEASIBILITY_SENSE &&
           isempty(model.objective_coeffs) &&
           model.objective_constant == 0.0 &&
           isempty(model.constraints) &&
           isnothing(model.simplex_model)
end

# ------------------------------------------------------------------
# Supported Features & Attributes
# ------------------------------------------------------------------

MOI.supports(::Optimizer, ::MOI.ObjectiveSense) = true
MOI.supports(::Optimizer, ::MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}) = true

function MOI.supports_constraint(
    ::Optimizer,
    ::Type{MOI.ScalarAffineFunction{Float64}},
    ::Type{<:Union{MOI.LessThan{Float64}, MOI.GreaterThan{Float64}, MOI.EqualTo{Float64}}},
)
    return true
end

function MOI.supports_constraint(
    ::Optimizer,
    ::Type{MOI.VariableIndex},
    ::Type{MOI.GreaterThan{Float64}},
)
    return true
end

# Solver parameters via MOI.RawOptimizerAttribute
function MOI.supports(model::Optimizer, param::MOI.RawOptimizerAttribute)
    return param.name in ("verbose", "max_iterations")
end

function MOI.set(model::Optimizer, param::MOI.RawOptimizerAttribute, value)
    if param.name == "verbose"
        model.verbose = Bool(value)
    elseif param.name == "max_iterations"
        model.max_iterations = Int(value)
    else
        throw(MOI.UnsupportedAttribute(param))
    end
end

function MOI.get(model::Optimizer, param::MOI.RawOptimizerAttribute)
    if param.name == "verbose"
        return model.verbose
    elseif param.name == "max_iterations"
        return model.max_iterations
    else
        throw(MOI.UnsupportedAttribute(param))
    end
end

MOI.supports_incremental_interface(::Optimizer) = true

function MOI.copy_to(dest::Optimizer, src::MOI.ModelLike)
    return MOI.Utilities.default_copy_to(dest, src)
end
# ------------------------------------------------------------------
# Variables & Constraints
# ------------------------------------------------------------------

function MOI.add_variable(model::Optimizer)
    model.num_variables += 1
    push!(model.has_nonneg_bound, false)
    return MOI.VariableIndex(model.num_variables)
end

function MOI.add_constraint(
    model::Optimizer,
    func::MOI.VariableIndex,
    set::MOI.GreaterThan{Float64},
)
    idx = func.value
    if set.lower == 0.0
        model.has_nonneg_bound[idx] = true
    else
        # Convert x >= l into a standard linear constraint: 1.0 * x >= l
        push!(model.constraints, ([(idx, 1.0)], GE, set.lower))
    end
    return MOI.ConstraintIndex{MOI.VariableIndex, MOI.GreaterThan{Float64}}(idx)
end

_to_sense(::MOI.LessThan{Float64})    = LE
_to_sense(::MOI.GreaterThan{Float64}) = GE
_to_sense(::MOI.EqualTo{Float64})     = EQ

_rhs(set::MOI.LessThan{Float64})    = set.upper
_rhs(set::MOI.GreaterThan{Float64}) = set.lower
_rhs(set::MOI.EqualTo{Float64})     = set.value

function MOI.add_constraint(
    model::Optimizer,
    func::MOI.ScalarAffineFunction{Float64},
    set::S,
) where {S <: Union{MOI.LessThan{Float64}, MOI.GreaterThan{Float64}, MOI.EqualTo{Float64}}}
    terms = [(t.variable.value, t.coefficient) for t in func.terms]
    rhs = _rhs(set) - func.constant
    push!(model.constraints, (terms, _to_sense(set), rhs))
    return MOI.ConstraintIndex{MOI.ScalarAffineFunction{Float64}, S}(length(model.constraints))
end

# ------------------------------------------------------------------
# Objective
# ------------------------------------------------------------------

function MOI.set(model::Optimizer, ::MOI.ObjectiveSense, sense::MOI.OptimizationSense)
    model.objective_sense = sense
    return
end

MOI.get(model::Optimizer, ::MOI.ObjectiveSense) = model.objective_sense

function MOI.set(
    model::Optimizer,
    ::MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}},
    func::MOI.ScalarAffineFunction{Float64},
)
    empty!(model.objective_coeffs)
    for t in func.terms
        model.objective_coeffs[t.variable.value] =
            get(model.objective_coeffs, t.variable.value, 0.0) + t.coefficient
    end
    model.objective_constant = func.constant
    return
end

# ------------------------------------------------------------------
# Solve & Translation to LinearModel
# ------------------------------------------------------------------

function MOI.optimize!(model::Optimizer)
    model.simplex_model = nothing
    model.invalid_reason = ""

    # Standard simplex requires x >= 0 on all decision variables
    if !all(model.has_nonneg_bound)
        model.invalid_reason = "All variables must have a lower bound of 0.0 (x >= 0)."
        return
    end

    if model.num_variables == 0 || isempty(model.constraints)
        model.invalid_reason = "Model must contain at least one variable and one constraint."
        return
    end

    lm = LinearModel()
    lm.goal = (model.objective_sense == MOI.MAX_SENSE) ? MAXIMIZE : MINIMIZE

    # Build objective vector
    c = zeros(Float64, model.num_variables)
    if model.objective_sense != MOI.FEASIBILITY_SENSE
        for (idx, coeff) in model.objective_coeffs
            c[idx] = coeff
        end
    end
    add_objective!(lm, c)

    # Build dense constraint rows
    for (terms, sense, rhs) in model.constraints
        lhs = zeros(Float64, model.num_variables)
        for (idx, coeff) in terms
            lhs[idx] += coeff
        end
        add_constraint!(lm, Constraint(lhs, sense, rhs))
    end

    # Run existing solver
    model.simplex_model = optimize(
        lm;
        verbose = model.verbose,
        max_iterations = model.max_iterations,
    )
    return
end

# ------------------------------------------------------------------
# Querying Results
# ------------------------------------------------------------------

function MOI.get(model::Optimizer, ::MOI.TerminationStatus)
    if !isempty(model.invalid_reason)
        return MOI.INVALID_MODEL
    elseif isnothing(model.simplex_model)
        return MOI.OPTIMIZE_NOT_CALLED
    end
    return MOI_STATUS_MAP[model.simplex_model.termination_status]
end

function MOI.get(model::Optimizer, ::MOI.RawStatusString)
    if !isempty(model.invalid_reason)
        return model.invalid_reason
    elseif isnothing(model.simplex_model)
        return "OPTIMIZE_NOT_CALLED"
    end
    return string(model.simplex_model.termination_status)
end

function MOI.get(model::Optimizer, attr::MOI.PrimalStatus)
    if attr.result_index != 1 || isnothing(model.simplex_model)
        return MOI.NO_SOLUTION
    end
    if model.simplex_model.termination_status == OPTIMAL
        return MOI.FEASIBLE_POINT
    end
    return MOI.NO_SOLUTION
end

MOI.get(::Optimizer, ::MOI.DualStatus) = MOI.NO_SOLUTION

function MOI.get(model::Optimizer, ::MOI.ResultCount)
    if !isnothing(model.simplex_model) && model.simplex_model.termination_status == OPTIMAL
        return 1
    end
    return 0
end

function MOI.get(model::Optimizer, attr::MOI.ObjectiveValue)
    MOI.check_result_index_bounds(model, attr)
    if model.objective_sense == MOI.FEASIBILITY_SENSE
        return 0.0
    end
    return model.simplex_model.objective_value + model.objective_constant
end

function MOI.get(model::Optimizer, attr::MOI.VariablePrimal, vi::MOI.VariableIndex)
    MOI.check_result_index_bounds(model, attr)
    return model.simplex_model.solution[vi.value]
end