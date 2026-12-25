"""Symbolic scalar wrapper allowing NumPy array operations to trace CasADi SX expressions."""

import operator

import casadi as ca
import numpy as np


def expression_of(value):
    return value.expression if isinstance(value, Scalar) else value


class Scalar:
    """Wrap a CasADi SX symbol so NumPy ufuncs, array indexing, and matrix products trace symbolic expressions.

    Standard arithmetic, NumPy elementary functions, and CasADi primitives operate elementwise. Conditional expressions
    that depend on states or controls must use casadi.if_else rather than Python boolean branching.
    """

    __slots__ = ("expression",)

    def __init__(self, expression):
        self.expression = expression

    def __SX__(self):
        return self.expression

    def __bool__(self):
        raise TypeError("Python boolean branching cannot evaluate symbolic states or controls (use casadi.if_else)")

    def __repr__(self):
        return repr(self.expression)


def binary(operation, swapped=False):
    def apply(self, other):
        if isinstance(other, np.ndarray):
            return NotImplemented
        operands = (self.expression, expression_of(other))
        return Scalar(operation(*(reversed(operands) if swapped else operands)))

    return apply


def unary(operation):
    return lambda self: Scalar(operation(self.expression))


for name in ("add", "sub", "mul", "truediv", "pow"):
    setattr(Scalar, f"__{name}__", binary(getattr(operator, name)))
    setattr(Scalar, f"__r{name}__", binary(getattr(operator, name), swapped=True))
for name in ("lt", "le", "gt", "ge"):
    setattr(Scalar, f"__{name}__", binary(getattr(operator, name)))
Scalar.__neg__, Scalar.__pos__, Scalar.__abs__ = unary(operator.neg), unary(lambda x: x), unary(ca.fabs)

# NumPy dispatches ufuncs on object arrays to matching method names on each element.
for name in ("sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "log1p",
             "expm1", "fabs", "floor", "ceil"):
    setattr(Scalar, name, unary(getattr(ca, name.replace("arc", "a"))))
Scalar.arctan2 = binary(ca.atan2)
