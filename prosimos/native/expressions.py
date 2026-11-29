"""Scenario expressions lowered to instructions evaluated inside the Cimba trial."""

import ast
import math
from enum import IntEnum

import cimba as cb
import numpy as np
from numba import njit

from .sampling import Law, sample


class Op(IntEnum):
    NULL = 0
    NUMBER = 1
    TEXT = 2
    LOAD = 3
    ADD = 4
    SUB = 5
    MUL = 6
    DIV = 7
    MOD = 8
    POW = 9
    FLOOR_DIV = 10
    NEG = 11
    NOT = 12
    EQ = 13
    NE = 14
    LT = 15
    LE = 16
    GT = 17
    GE = 18
    AND = 19
    OR = 20
    JUMP_FALSE = 21
    JUMP = 22
    CALL = 23
    DRAW = 24
    BOOL = 25
    COERCE = 26
    PRESENT = 27


class Program(cb.Model):
    clamp: bool = False
    markov: bool = False
    code: cb.Array[int]
    args: cb.Array[float]


OPS = {
    ast.Add: Op.ADD,
    ast.Sub: Op.SUB,
    ast.Mult: Op.MUL,
    ast.Div: Op.DIV,
    ast.Mod: Op.MOD,
    ast.Pow: Op.POW,
    ast.FloorDiv: Op.FLOOR_DIV,
    ast.USub: Op.NEG,
    ast.Not: Op.NOT,
    ast.Eq: Op.EQ,
    ast.NotEq: Op.NE,
    ast.Lt: Op.LT,
    ast.LtE: Op.LE,
    ast.Gt: Op.GT,
    ast.GtE: Op.GE,
    ast.And: Op.AND,
    ast.Or: Op.OR,
}


class Function(IntEnum):
    SQRT = 0
    EXP = 1
    LOG = 2
    LOG10 = 3
    LOG2 = 4
    SIN = 5
    COS = 6
    TAN = 7
    FABS = 8
    FLOOR = 9
    CEIL = 10
    ACOS = 11
    ASIN = 12
    ATAN = 13
    ATAN2 = 14
    SINH = 15
    COSH = 16
    TANH = 17
    DEGREES = 18
    RADIANS = 19
    TRUNC = 20
    POW = 21
    HYPOT = 22
    EXPM1 = 23
    LOG1P = 24
    GAMMA = 25
    LGAMMA = 26
    ERF = 27
    ERFC = 28
    FIX = 29
    UNIFORM = 30
    NORM = 31
    TRIANG = 32
    EXPON = 33
    LOGNORM = 34
    GAMMA_DIST = 35
    ACOSH = 36
    ASINH = 37
    ATANH = 38
    CBRT = 39
    COPYSIGN = 40
    EXP2 = 41
    FACTORIAL = 42
    FMOD = 43
    GCD = 44
    ISCLOSE = 45
    ISFINITE = 46
    ISINF = 47
    ISNAN = 48
    ISQRT = 49
    LCM = 50
    LDEXP = 51
    NEXTAFTER = 52
    PERM = 53
    COMB = 54
    REMAINDER = 55
    ULP = 56
    FREXP = 57
    MODF = 58
    FSUM = 80
    PROD = 81
    DIST = 82
    SUMPROD = 83


class Compiler:
    def __init__(self, names, strings):
        self.names = names
        self.strings = strings
        self.code = []
        self.args = []

    def emit(self, op, arg=0):
        i = len(self.code)
        self.code.append(int(op))
        self.args.append(float(arg))
        return i

    def literal(self, value):
        if value is None:
            self.emit(Op.NULL)
        elif isinstance(value, str):
            self.emit(Op.TEXT, self.strings.setdefault(value, len(self.strings)))
        elif isinstance(value, bool):
            self.emit(Op.BOOL, value)
        else:
            self.emit(Op.NUMBER, value)

    def expression(self, source):
        try:
            self.visit(ast.parse(source, mode="eval").body)
        except SyntaxError:
            self.emit(Op.NULL)

    def visit(self, node):
        if isinstance(node, ast.Constant):
            self.literal(node.value)
        elif isinstance(node, ast.Name):
            self.emit(Op.LOAD, self.names.get(node.id, -1))
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            self.visit(node.left)
            self.visit(node.right)
            self.emit(OPS[type(node.op)])
        elif isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            self.visit(node.operand)
            self.emit(OPS[type(node.op)])
        elif isinstance(node, ast.Compare) and type(node.ops[0]) in OPS:
            self.visit(node.left)
            self.visit(node.comparators[0])
            self.emit(OPS[type(node.ops[0])])
        elif isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            branches = []
            for child in node.values:
                self.visit(child)
                if not is_and:
                    self.emit(Op.NOT)
                branches.append(self.emit(Op.JUMP_FALSE))
            self.literal(is_and)
            finish = self.emit(Op.JUMP)
            for branch in branches:
                self.args[branch] = len(self.code)
            self.literal(not is_and)
            self.args[finish] = len(self.code)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "gamma":
                name = "gamma_dist"
            if name.upper() not in Function.__members__:
                self.emit(Op.NULL)
                return
            for child in node.args:
                self.visit(child)
            self.emit(Op.CALL, int(Function[name.upper()]) * 256 + len(node.args))
        else:
            self.literal(0)

    def finish(self):
        program = Program()
        program.code = cb.Array(self.code)
        program.args = cb.Array(self.args)
        return program


@njit
def truth(value):
    kind, x, string, _ = value
    return len(string) > 0 if kind == 2 else kind == 4 or (x != 0 and kind != 0)


@njit
def binary(op, a, b):
    ak, x, s, x2 = a
    bk, y, t, y2 = b
    if op in (Op.AND, Op.OR):
        yes = (truth(a) and truth(b)) if op == Op.AND else (truth(a) or truth(b))
        return (3, float(int(yes)), "", 0.0)
    if Op.EQ <= op <= Op.GE:
        if (ak == 2) != (bk == 2) or (ak == 0) != (bk == 0):
            yes = op == Op.NE
        elif ak == 4 or bk == 4:
            left, right = (x, x2), (y, y2)
            yes = (
                op == Op.NE
                if ak != bk
                else (
                    left == right
                    if op == Op.EQ
                    else left != right
                    if op == Op.NE
                    else left < right
                    if op == Op.LT
                    else left <= right
                    if op == Op.LE
                    else left > right
                    if op == Op.GT
                    else left >= right
                )
            )
        elif ak == 2:
            yes = (
                s == t
                if op == Op.EQ
                else s != t
                if op == Op.NE
                else s < t
                if op == Op.LT
                else s <= t
                if op == Op.LE
                else s > t
                if op == Op.GT
                else s >= t
            )
        else:
            yes = (
                x == y
                if op == Op.EQ
                else x != y
                if op == Op.NE
                else x < y
                if op == Op.LT
                else x <= y
                if op == Op.LE
                else x > y
                if op == Op.GT
                else x >= y
            )
        return (3, float(int(yes)), "", 0.0)
    if ak in (0, 4) or bk in (0, 4):
        return (1, 0.0, "", 0.0)
    if ak == 2 or bk == 2:
        if op == Op.ADD and ak == bk:
            return (2, 0.0, s + t, 0.0)
        if op == Op.MUL and ak != bk:
            return (2, 0.0, s * int(y) if ak == 2 else t * int(x), 0.0)
        return (1, 0.0, "", 0.0)
    if op == Op.ADD:
        z = x + y
    elif op == Op.SUB:
        z = x - y
    elif op == Op.MUL:
        z = x * y
    elif op == Op.POW:
        z = x**y
    elif y == 0:
        z = 0.0
    elif op == Op.DIV:
        z = x / y
    elif op == Op.FLOOR_DIV:
        z = x // y
    else:
        z = x % y
    return (1, z, "", 0.0)


@njit
def call_function(index, args):
    x = args[0] if len(args) else 0.0
    y = args[1] if len(args) > 1 else 0.0
    z = args[2] if len(args) > 2 else 0.0
    if index == Function.SQRT:
        return math.sqrt(x) if x >= 0 else 0.0
    if index == Function.EXP:
        return math.exp(x)
    if index == Function.LOG:
        return (
            (math.log(x) / math.log(y) if len(args) > 1 and y > 0 and y != 1 else math.log(x))
            if x > 0
            else 0.0
        )
    if index == Function.LOG10:
        return math.log10(x) if x > 0 else 0.0
    if index == Function.LOG2:
        return math.log2(x) if x > 0 else 0.0
    if index == Function.SIN:
        return math.sin(x)
    if index == Function.COS:
        return math.cos(x)
    if index == Function.TAN:
        return math.tan(x)
    if index == Function.FABS:
        return abs(x)
    if index == Function.FLOOR:
        return math.floor(x)
    if index == Function.CEIL:
        return math.ceil(x)
    if index == Function.ACOS:
        return math.acos(x) if abs(x) <= 1 else 0.0
    if index == Function.ASIN:
        return math.asin(x) if abs(x) <= 1 else 0.0
    if index == Function.ATAN:
        return math.atan(x)
    if index == Function.ATAN2:
        return math.atan2(x, y)
    if index == Function.SINH:
        return math.sinh(x)
    if index == Function.COSH:
        return math.cosh(x)
    if index == Function.TANH:
        return math.tanh(x)
    if index == Function.DEGREES:
        return math.degrees(x)
    if index == Function.RADIANS:
        return math.radians(x)
    if index == Function.TRUNC:
        return math.trunc(x)
    if index == Function.POW:
        return x**y
    if index == Function.HYPOT:
        return math.sqrt(sum([arg * arg for arg in args]))
    if index == Function.EXPM1:
        return math.expm1(x)
    if index == Function.LOG1P:
        return math.log1p(x) if x > -1 else 0.0
    if index == Function.GAMMA:
        return math.gamma(x)
    if index == Function.LGAMMA:
        return math.lgamma(x)
    if index == Function.ERF:
        return math.erf(x)
    if index == Function.ERFC:
        return math.erfc(x)
    if index == Function.ACOSH:
        return math.acosh(x) if x >= 1 else 0.0
    if index == Function.ASINH:
        return math.asinh(x)
    if index == Function.ATANH:
        return math.atanh(x) if abs(x) < 1 else 0.0
    if index == Function.CBRT:
        return np.cbrt(x)
    if index == Function.COPYSIGN:
        return math.copysign(x, y)
    if index == Function.EXP2:
        return 2.0**x
    if index == Function.FACTORIAL:
        return math.gamma(x + 1) if x >= 0 and x == int(x) else 0.0
    if index == Function.FMOD:
        return np.fmod(x, y) if y else 0.0
    if index == Function.GCD or index == Function.LCM:
        n = 0 if index == Function.GCD else 1
        for arg in args:
            v = int(arg)
            if arg != v:
                return 0.0
            gcd = math.gcd(n, v)
            n = gcd if index == Function.GCD else abs(n * v) // gcd if gcd else 0
        return float(n)
    if index == Function.ISCLOSE:
        return float(int(abs(x - y) <= 1e-9 * max(abs(x), abs(y))))
    if index == Function.ISFINITE:
        return float(int(math.isfinite(x)))
    if index == Function.ISINF:
        return float(int(math.isinf(x)))
    if index == Function.ISNAN:
        return float(int(math.isnan(x)))
    if index == Function.ISQRT:
        return math.floor(math.sqrt(x)) if x >= 0 and x == int(x) else 0.0
    if index == Function.LDEXP:
        return math.ldexp(x, np.int32(y))
    if index == Function.NEXTAFTER:
        return np.nextafter(x, y)
    if index == Function.COMB or index == Function.PERM:
        n, k = int(x), int(y) if len(args) > 1 else int(x)
        if n < 0 or k < 0 or k > n or x != n or (len(args) > 1 and k != y):
            return 0.0
        total = 1.0
        for i in range(k):
            total *= n - i
            if index == Function.COMB:
                total /= i + 1
        return total
    if index == Function.REMAINDER:
        return x - round(x / y) * y if y else 0.0
    if index == Function.ULP:
        return abs(np.spacing(x))
    low = args[2] if len(args) > 2 else 0.0
    high = args[3] if len(args) > 3 else np.inf
    if index == Function.FIX:
        return sample(Law.FIX, x, 0.0, 0.0, x, x)
    if index == Function.UNIFORM:
        return sample(Law.UNIFORM, 0.0, 0.0, 0.0, x, y)
    if index == Function.TRIANG:
        return sample(Law.TRIANG, x, 0.0, 0.0, y, z)
    if index == Function.EXPON:
        return sample(Law.EXPON, x, 0.0, 0.0, y, z if len(args) > 2 else np.inf)
    if index == Function.NORM:
        return sample(Law.NORM, x, 0.0, y, low, high)
    if index == Function.LOGNORM:
        return sample(Law.LOGNORM, x, y, 0.0, low, high)
    return sample(Law.GAMMA, x, y, 0.0, low, high)


@njit
def parse_numeric(text):
    # Numba does not implement float(unicode). Parse decimal/scientific strings
    # for Prosimos numeric gateway comparisons without returning to Python.
    text = text.strip().lower()
    sign = -1.0 if text.startswith("-") else 1.0
    if text[:1] in ("-", "+"):
        text = text[1:]
    if text in ("inf", "infinity"):
        return sign * np.inf
    exponent = 0
    if "e" in text:
        parts = text.split("e")
        if len(parts) != 2:
            return np.nan
        raw = parts[1]
        negative = raw.startswith("-")
        if raw[:1] in ("-", "+"):
            raw = raw[1:]
        if not raw:
            return np.nan
        for ch in raw:
            if not "0" <= ch <= "9":
                return np.nan
            exponent = min(10000, exponent * 10 + ord(ch) - 48)
        if negative:
            exponent = -exponent
        text = parts[0]
    fraction = False
    digits = 0
    value = 0.0
    for ch in text:
        if ch == "." and not fraction:
            fraction = True
        elif "0" <= ch <= "9":
            value = 10 * value + ord(ch) - 48
            digits += 1
            if fraction:
                exponent -= 1
        else:
            return np.nan
    return sign * value * 10.0**exponent if digits else np.nan


@njit
def evaluate(program, values, strings, distributions):
    stack = [(0, 0.0, "", 0.0) for _ in range(0)]
    pc = 0
    while pc < len(program.code):
        op, arg = program.code[pc], program.args[pc]
        pc += 1
        i = int(arg)
        if op == Op.LOAD:
            stack.append(values[i] if i >= 0 else (0, 0.0, "", 0.0))
        elif op == Op.PRESENT:
            stack.append((3, float(int(i >= 0 and values[i][0] != 0)), "", 0.0))
        elif op == Op.COERCE:
            item = stack.pop()
            if item[0] == 2:
                number = parse_numeric(item[2])
                if not math.isnan(number):
                    item = (1, number, "", 0.0)
            stack.append(item)
        elif op == Op.TEXT:
            stack.append((2, 0.0, strings[i], 0.0))
        elif op == Op.NULL or op == Op.NUMBER or op == Op.BOOL:
            stack.append((3 if op == Op.BOOL else op, arg, "", 0.0))
        elif op == Op.DRAW:
            stack.append((1, distributions[i].draw(), "", 0.0))
        elif op == Op.JUMP:
            pc = i
        elif op == Op.JUMP_FALSE:
            if not truth(stack.pop()):
                pc = i
        elif op == Op.CALL:
            n = i % 256
            args = np.zeros(n)
            second_args = np.zeros(n)
            kinds = np.zeros(n, dtype=np.int64)
            for j in range(n - 1, -1, -1):
                value = stack.pop()
                kinds[j], args[j], second_args[j] = value[0], value[1], value[3]
            func = i // 256
            if func in (Function.FREXP, Function.MODF):
                if func == Function.FREXP:
                    first, exponent = math.frexp(args[0])
                    second = float(exponent)
                else:
                    second = float(np.trunc(args[0]))
                    first = args[0] - second
                stack.append((4, first, "", second))
            elif func in (Function.FSUM, Function.PROD, Function.DIST, Function.SUMPROD):
                result = 0.0
                if n > 0 and kinds[0] == 4:
                    if func == Function.FSUM:
                        result = args[0] + second_args[0]
                    elif func == Function.PROD:
                        result = args[0] * second_args[0]
                    elif n > 1 and kinds[1] == 4:
                        if func == Function.DIST:
                            result = math.hypot(args[0] - args[1], second_args[0] - second_args[1])
                        else:
                            result = args[0] * args[1] + second_args[0] * second_args[1]
                stack.append((1, result, "", 0.0))
            else:
                kind = (
                    3 if func in (Function.ISCLOSE, Function.ISFINITE, Function.ISINF, Function.ISNAN) else 1
                )
                stack.append((kind, call_function(func, args), "", 0.0))
        elif op == Op.NEG:
            stack.append((1, -stack.pop()[1], "", 0.0))
        elif op == Op.NOT:
            stack.append((3, float(int(not truth(stack.pop()))), "", 0.0))
        else:
            b = stack.pop()
            stack.append(binary(op, stack.pop(), b))
    kind, number, text, second = stack[-1]
    if program.clamp and kind == 1:
        limit = np.finfo(np.float32)
        if number != 0 and abs(number) < limit.tiny:
            number = limit.tiny
        elif abs(number) > limit.max:
            number = math.copysign(limit.max, number)
    return kind, number, text, second
