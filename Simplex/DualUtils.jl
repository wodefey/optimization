function build_dual_simplex_model(lm::LinearModel)
    primal = SimplexModel()
    primal.goal = lm.goal
    primal.c = copy(lm.objective)

    rows = [copy(con.lhs) for con ∈ lm.constraints]
    primal.A = stack(rows, dims=1)
    primal.b = [con.rhs for con ∈ lm.constraints]

    primal.constraint_names = [
        something(con.name, Symbol("con$(lpad(k, 2, '0'))"))
        for (k, con) ∈ enumerate(lm.constraints)
    ]

    dual = SimplexModel()
    dual.goal = primal.goal == MAXIMIZE ? MINIMIZE : MAXIMIZE
    dual.c = copy(primal.b)
    dual.A = deepcopy(transpose(primal.A))
    dual.b = copy(primal.c)
    
    return dual
end