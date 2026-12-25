"""Emit C++ source for sre::Model from symbolic CasADi stage and terminal expressions."""

import casadi as ca

EXPRESSIONS = {
    ca.OP_ASSIGN: "{0}", ca.OP_ADD: "{0} + {1}", ca.OP_SUB: "{0} - {1}", ca.OP_MUL: "{0} * {1}", ca.OP_DIV: "{0} / {1}",
    ca.OP_NEG: "-{0}", ca.OP_SQ: "{0} * {0}", ca.OP_TWICE: "{0} + {0}", ca.OP_INV: "Real(1) / {0}",
    ca.OP_SQRT: "sqrt({0})", ca.OP_EXP: "exp({0})", ca.OP_LOG: "log({0})", ca.OP_LOG1P: "log1p({0})",
    ca.OP_EXPM1: "expm1({0})", ca.OP_POW: "pow({0}, {1})", ca.OP_CONSTPOW: "pow({0}, {1})", ca.OP_SIN: "sin({0})",
    ca.OP_COS: "cos({0})", ca.OP_TAN: "tan({0})", ca.OP_ASIN: "asin({0})", ca.OP_ACOS: "acos({0})",
    ca.OP_ATAN: "atan({0})", ca.OP_ATAN2: "atan2({0}, {1})", ca.OP_SINH: "sinh({0})", ca.OP_COSH: "cosh({0})",
    ca.OP_TANH: "tanh({0})", ca.OP_FABS: "fabs({0})", ca.OP_SIGN: "sign({0})", ca.OP_FLOOR: "floor({0})",
    ca.OP_CEIL: "ceil({0})", ca.OP_FMIN: "fmin({0}, {1})", ca.OP_FMAX: "fmax({0}, {1})",
    ca.OP_LT: "Real({0} < {1})", ca.OP_LE: "Real({0} <= {1})", ca.OP_EQ: "Real({0} == {1})",
    ca.OP_NE: "Real({0} != {1})", ca.OP_NOT: "Real({0} == Real(0))",
    ca.OP_AND: "Real({0} != Real(0) && {1} != Real(0))", ca.OP_OR: "Real({0} != Real(0) || {1} != Real(0))",
    ca.OP_IF_ELSE_ZERO: "{0} != Real(0) ? {1} : Real(0)",
}

DECLARATION = """
namespace sre
{{
    struct Model
    {{
        static constexpr int State = {n}, Control = {m}, Parameters = {q};

        SRE_HD static void linearize(const double *x, const double *u, const double *costate, const double *p,
                                     const StageArrays<{n}, {m}> &stage);
        SRE_HD static void terminal(const double *x, const double *p, const TerminalArrays<{n}> &terminal);
        template <class Real>
        SRE_HD static void evaluate(const Real *x, const Real *u, const Real *p, Real *dynamics, Real &cost);
        template <class Real>
        SRE_HD static void terminalCost(const Real *x, const Real *p, Real &cost);
    }};
    using Problem = PointwiseProblem<Model>;
}} // namespace sre
"""

DEFINITION = """
namespace sre
{{
    void Model::linearize(const double *x, const double *u, const double *costate, const double *p,
                          const StageArrays<{n}, {m}> &stage)
    {{
        using Real = double;
{linearize}
    }}
    void Model::terminal(const double *x, const double *p, const TerminalArrays<{n}> &terminal)
    {{
        using Real = double;
{terminal}
    }}
    template <class Real>
    void Model::evaluate(const Real *x, const Real *u, const Real *p, Real *dynamics, Real &cost)
    {{
{evaluate}
    }}
    template <class Real>
    void Model::terminalCost(const Real *x, const Real *p, Real &cost)
    {{
{terminal_cost}
    }}
}} // namespace sre
"""


def statements(inputs, outputs):
    """Lower a CasADi SX graph to straight-line register assignments, transposing matrices into row-major C++ layout."""
    function = ca.Function("model", list(inputs.values()),
                           [ca.densify(ca.reshape(output.T, -1, 1)) for output in outputs.values()])
    targets = [name if name == "cost" else f"{name}[{{}}]" for name in outputs]
    names, lines, registers = list(inputs), [], set()
    for k in range(function.n_instructions()):
        operation = function.instruction_id(k)
        reads, writes = function.instruction_input(k), function.instruction_output(k)
        if operation == ca.OP_OUTPUT:
            lines.append(f"{targets[writes[0]].format(writes[1])} = w{reads[0]};")
            continue
        registers.add(writes[0])
        lines.append(f"w{writes[0]} = {expression(function, k, operation, reads, names)};")
    declaration = [f"Real {', '.join(f'w{register}' for register in sorted(registers))};"] if registers else []
    return "\n".join(f"        {line}" for line in declaration + lines)


def expression(function, k, operation, reads, names):
    if operation == ca.OP_CONST:
        return f"Real({function.instruction_constant(k)!r})"
    if operation == ca.OP_INPUT:
        return f"{names[reads[0]]}[{reads[1]}]"
    if operation not in EXPRESSIONS:
        raise NotImplementedError(f"the solver has no C++ code for CasADi operation {operation}")
    return EXPRESSIONS[operation].format(*(f"w{register}" for register in reads))


def model_source(problem):
    """Split dimension-only Model declarations from callback definitions so same-sized problems share solver kernels."""
    symbolic = problem.symbolic
    x, u, p = {"x": symbolic.x}, {"u": symbolic.u}, {"p": symbolic.p}
    sizes = {"n": problem.states, "m": problem.controls, "q": problem.parameters}
    return DECLARATION.format(**sizes), DEFINITION.format(
        **sizes,
        linearize=statements(x | u | {"costate": symbolic.costate} | p, symbolic.stage_model()),
        terminal=statements(x | p, symbolic.terminal_model()),
        evaluate=statements(x | u | p, {"dynamics": symbolic.dynamics, "cost": symbolic.running_cost}),
        terminal_cost=statements(x | p, {"cost": symbolic.terminal_cost}))
