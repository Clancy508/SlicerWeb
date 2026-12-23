"""Warp kernels, as written in Python, translated to WGSL compute shaders.

NVIDIA Warp compiles a kernel by reading the source of its Python function and writing C++ or CUDA
from it. This does the same with WGSL as the target - the shading language of WebGPU, which is the
GPU a browser has - for the part of the kernel language that needs nothing of Warp's native
library: single-precision floats, 32-bit integers, booleans, vec3, arrays of those, fixed-length
vectors used as local storage, functions (wp.func) that return one value or several, and the
control flow of Python. Anything else stops the translation with an error that names the file and
the line, rather than being translated to something that computes differently: a kernel either
runs as Warp would run it, or does not load.

What becomes of a kernel:

* its array arguments are storage buffers, one binding each, read-only unless the kernel stores to
  them. An array of vec3 keeps the 12 bytes per element it has in NumPy and in Warp (a WGSL
  ``array<vec3<f32>>`` would have 16), as an array of a three-float structure, so that arrays go
  to the GPU and come back without being repacked;
* its other arguments, the launch dimension and the lengths of the arrays whose ``shape`` it reads
  are fields of one uniform buffer;
* a function that takes arrays is written out once for each set of arrays it is called with, since
  the WGSL of every browser cannot yet pass a storage buffer to a function;
* every local variable is declared at the top of its function, zero, so that it has the scope it
  has in Python - the whole function, not the block of its first assignment;
* every operation is put in parentheses and every number is given its type, so that nothing is left
  to WGSL's own rules for the order of operations and for numbers without one.

The translation is a few milliseconds of Python for a kernel, and is done when the kernel is first
used: nothing has to be generated when the application is built.
"""

import ast
import inspect
import textwrap

F32, I32, BOOL, VEC3 = "f32", "i32", "bool", "vec3"
WORKGROUP_SIZE = 64

_WGSL_TYPES = {F32: "f32", I32: "i32", BOOL: "bool", VEC3: "vec3<f32>"}
# (alignment, size) of what a uniform buffer can hold, by the layout rules of WGSL
_UNIFORM_LAYOUT = {F32: (4, 4), I32: (4, 4), VEC3: (16, 12)}


class TranslationError(Exception):
    pass


def wgsl_type(type_):
    if isinstance(type_, tuple):
        if type_[0] == "fixed":
            return f"array<{_WGSL_TYPES[type_[1]]}, {type_[2]}>"
        if type_[0] == "struct":
            return type_[1]
        raise TranslationError(f"No WGSL type for {type_}")
    return _WGSL_TYPES[type_]


class Value:
    """An expression: its WGSL text, its type, and its value where it is a number known now."""

    def __init__(self, code, type_, literal=None, array=None):
        self.code = code
        self.type = type_
        self.literal = literal
        self.array = array  # name of the kernel's array argument, for a value that is an array


def _literal(number, type_=None):
    if isinstance(number, bool):
        return Value("true" if number else "false", BOOL)
    if type_ is None:
        type_ = I32 if isinstance(number, int) else F32
    if type_ == I32:
        code = f"{int(number)}i"
    else:
        text = repr(float(number))
        if text in ("inf", "-inf", "nan"):
            raise TranslationError(f"{text} cannot be written in WGSL")
        code = text + "f"
    if number < 0:
        code = f"({code})"
    return Value(code, type_, literal=number)


def _as_type(value, type_):
    """*value*, with a whole-number literal turned into a float where a float is asked for."""
    if value.type == I32 and type_ in (F32, VEC3) and isinstance(value.literal, int):
        return _literal(float(value.literal), F32)
    return value


class _Function:
    """The translation of one Python function: a kernel's body, or a wp.func."""

    def __init__(self, module, python_function, name):
        self.module = module
        self.python_function = python_function
        self.name = name
        self.locals = {}      # name -> type, in order of first assignment
        self.arguments = {}   # name -> Value
        self.return_type = "unset"
        self.lines = []
        self.indent = 1
        source = textwrap.dedent(inspect.getsource(python_function))
        self.tree = ast.parse(source).body[0]
        self.file = inspect.getsourcefile(python_function) or "?"
        self.first_line = python_function.__code__.co_firstlineno
        self.line = self.first_line
        self.temporaries = 0
        # Arguments that the body assigns to are copied into a variable: those of WGSL cannot be changed
        self.assigned = set()
        for node in ast.walk(self.tree):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.For)):
                targets = [node.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                        self.assigned.add(name.id)

    # ── errors and output ────────────────────────────────────────────────────

    def error(self, message, node=None):
        line = self.first_line + (getattr(node, "lineno", 1) - 1) if node is not None else self.line
        return TranslationError(f"{self.file}:{line}: {message} (in {self.python_function.__name__})")

    def emit(self, text):
        self.lines.append("    " * self.indent + text)

    # ── names ────────────────────────────────────────────────────────────────

    def lookup(self, name, node):
        if name in self.locals:
            return Value(f"l_{name}", self.locals[name])
        if name in self.arguments:
            return self.arguments[name]
        function = self.python_function
        if name in function.__code__.co_freevars and function.__closure__:
            found, value = True, function.__closure__[function.__code__.co_freevars.index(name)].cell_contents
        elif name in function.__globals__:
            found, value = True, function.__globals__[name]
        else:
            found, value = False, None
        if not found:
            raise self.error(f"'{name}' is used before it is assigned, or is not defined", node)
        if isinstance(value, (bool, int, float)):
            return _literal(value)
        return Value(None, ("python", value))

    def assign(self, name, value, node):
        if value.type not in _WGSL_TYPES and not (isinstance(value.type, tuple) and value.type[0] == "fixed"):
            raise self.error(f"'{name}' cannot hold a value of type {value.type}", node)
        if name in self.arguments and name not in self.locals:
            raise self.error(f"argument '{name}' of type {self.arguments[name].type} cannot be assigned to", node)
        known = self.locals.setdefault(name, value.type)
        if known != value.type:
            value = _as_type(value, known)
            if known != value.type:
                raise self.error(f"'{name}' is {known} and cannot be assigned a value of type {value.type}", node)
        self.emit(f"l_{name} = {value.code};")

    # ── expressions ──────────────────────────────────────────────────────────

    def expression(self, node):
        method = getattr(self, "expression_" + type(node).__name__, None)
        if method is None:
            raise self.error(f"{type(node).__name__} expressions are not translated", node)
        return method(node)

    def expression_Constant(self, node):
        if not isinstance(node.value, (bool, int, float)):
            raise self.error(f"a constant of type {type(node.value).__name__} is not translated", node)
        return _literal(node.value)

    def expression_Name(self, node):
        return self.lookup(node.id, node)

    def expression_UnaryOp(self, node):
        operand = self.expression(node.operand)
        if isinstance(node.op, ast.USub):
            if operand.literal is not None:
                return _literal(-operand.literal, operand.type)
            if operand.type in (F32, I32, VEC3):
                return Value(f"(-{operand.code})", operand.type)
        elif isinstance(node.op, ast.UAdd) and operand.type in (F32, I32, VEC3):
            return operand
        elif isinstance(node.op, ast.Not) and operand.type == BOOL:
            return Value(f"(!{operand.code})", BOOL)
        raise self.error(f"{type(node.op).__name__} of {operand.type} is not translated", node)

    def expression_BinOp(self, node):
        return self.binary(node.op, self.expression(node.left), self.expression(node.right), node)

    def binary(self, operator, left, right, node):
        if left.type != right.type:
            left, right = _as_type(left, right.type), _as_type(right, left.type)
        types = (left.type, right.type)
        name = type(operator).__name__
        symbol = {"Add": "+", "Sub": "-", "Mult": "*", "Div": "/", "BitAnd": "&", "BitOr": "|", "BitXor": "^",
                  "LShift": "<<", "RShift": ">>"}.get(name)
        result = None
        if name in ("Add", "Sub") and types in ((F32, F32), (I32, I32), (VEC3, VEC3)):
            result = left.type
        elif name == "Mult":
            if types in ((F32, F32), (I32, I32)):
                result = left.type
            elif types in ((F32, VEC3), (VEC3, F32)):
                result = VEC3
        elif name == "Div":
            # Division of whole numbers is left out: C++, which Warp writes, and WGSL agree on it, but
            # Python does not, and nothing here has needed it
            if types == (F32, F32):
                result = F32
            elif types == (VEC3, F32):
                result = VEC3
        elif name in ("BitAnd", "BitOr", "BitXor") and types == (I32, I32):
            result = I32
        elif name in ("LShift", "RShift") and types == (I32, I32):
            # WGSL shifts by an unsigned number
            amount = f"{right.literal}u" if isinstance(right.literal, int) and right.literal >= 0 else f"u32({right.code})"
            return Value(f"({left.code} {symbol} {amount})", I32)
        if result is None:
            raise self.error(f"{left.type} {symbol or name} {right.type} is not translated", node)
        # Every operation in parentheses: WGSL refuses to guess the order of mixed bit operations
        return Value(f"({left.code} {symbol} {right.code})", result)

    def expression_BoolOp(self, node):
        values = [self.expression(value) for value in node.values]
        for value, value_node in zip(values, node.values):
            if value.type != BOOL:
                raise self.error(f"'and'/'or' of a value of type {value.type}", value_node)
        symbol = " && " if isinstance(node.op, ast.And) else " || "
        return Value("(" + symbol.join(value.code for value in values) + ")", BOOL)

    def expression_Compare(self, node):
        if len(node.ops) != 1:
            raise self.error("chained comparisons are not translated", node)
        left, right = self.expression(node.left), self.expression(node.comparators[0])
        if left.type != right.type:
            left, right = _as_type(left, right.type), _as_type(right, left.type)
        symbol = {"Lt": "<", "LtE": "<=", "Gt": ">", "GtE": ">=", "Eq": "==", "NotEq": "!="}.get(type(node.ops[0]).__name__)
        if symbol is None or left.type != right.type or left.type not in (F32, I32, BOOL):
            raise self.error(f"comparison of {left.type} with {right.type} is not translated", node)
        if left.type == BOOL and symbol not in ("==", "!="):
            raise self.error("booleans can only be compared for equality", node)
        return Value(f"({left.code} {symbol} {right.code})", BOOL)

    def expression_IfExp(self, node):
        test, body, other = self.expression(node.test), self.expression(node.body), self.expression(node.orelse)
        if body.type != other.type:
            body, other = _as_type(body, other.type), _as_type(other, body.type)
        if test.type != BOOL or body.type != other.type or body.type not in _WGSL_TYPES:
            raise self.error("a conditional expression needs a boolean and two values of one type", node)
        return Value(f"select({other.code}, {body.code}, {test.code})", body.type)

    def expression_Attribute(self, node):
        raise self.error(f"attribute '{node.attr}' is not translated here", node)

    def expression_Subscript(self, node):
        # array.shape[0]
        if (isinstance(node.value, ast.Attribute) and node.value.attr == "shape"):
            array = self.expression(node.value.value)
            index = self.expression(node.slice)
            if array.array is None or index.literal != 0:
                raise self.error("only shape[0] of an array argument is translated", node)
            return Value(self.module.shape_of(array.array), I32)
        base = self.expression(node.value)
        index = self.expression(node.slice)
        if index.type != I32:
            raise self.error(f"an index of type {index.type}", node)
        if base.array is not None:
            return self.module.load(base.array, index.code)
        if base.type == VEC3:
            return Value(f"{base.code}[{index.code}]", F32)
        if isinstance(base.type, tuple) and base.type[0] == "fixed":
            return Value(f"{base.code}[{index.code}]", base.type[1])
        raise self.error(f"a value of type {base.type} cannot be indexed", node)

    def expression_Call(self, node):
        if node.keywords:
            raise self.error("keyword arguments are not translated", node)
        function = node.func
        # wp.something(...)
        if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
            owner = self.lookup(function.value.id, function)
            if isinstance(owner.type, tuple) and owner.type[0] == "python" and inspect.ismodule(owner.type[1]):
                return self.builtin(function.attr, [self.expression(argument) for argument in node.args], node)
        if not isinstance(function, ast.Name):
            raise self.error("this call is not translated", node)
        arguments = [self.expression(argument) for argument in node.args]
        if function.id in ("float", "int", "bool") and function.id not in self.locals:
            target = {"float": F32, "int": I32, "bool": BOOL}[function.id]
            if len(arguments) != 1 or arguments[0].type not in (F32, I32, BOOL):
                raise self.error(f"{function.id}() of this is not translated", node)
            return Value(f"{_WGSL_TYPES[target]}({arguments[0].code})", target)
        callee = self.lookup(function.id, function)
        python_value = callee.type[1] if isinstance(callee.type, tuple) and callee.type[0] == "python" else None
        if python_value is not None and getattr(python_value, "_wp_vector_", None):
            length, element = python_value._wp_vector_
            if arguments:
                raise self.error("a vector type is only translated when called without arguments", node)
            return Value(f"{wgsl_type(('fixed', element, length))}()", ("fixed", element, length))
        if python_value is not None and getattr(python_value, "_wp_function_", None) is not None:
            return self.module.call(python_value._wp_function_, arguments, self, node)
        raise self.error(f"'{function.id}' is not something a kernel can call", node)

    def builtin(self, name, arguments, node):
        types = tuple(argument.type for argument in arguments)

        def all_as(type_):
            return [_as_type(argument, type_) for argument in arguments]

        def call(wgsl_name, values, result):
            return Value(f"{wgsl_name}({', '.join(value.code for value in values)})", result)

        if name == "tid" and not arguments:
            if not self.module.in_kernel_body(self):
                raise self.error("wp.tid() is only translated in the kernel itself", node)
            return Value("tid", I32)
        if name == "vec3" and len(arguments) == 3:
            values = all_as(F32)
            if all(value.type == F32 for value in values):
                return call("vec3<f32>", values, VEC3)
        if name in ("min", "max") and len(arguments) == 2:
            values = all_as(F32) if F32 in types else arguments
            if values[0].type == values[1].type and values[0].type in (F32, I32, VEC3):
                return call(name, values, values[0].type)
        if name == "clamp" and len(arguments) == 3:
            values = all_as(F32) if F32 in types else arguments
            if len({value.type for value in values}) == 1 and values[0].type in (F32, I32):
                # Warp's own definition, min(max(low, x), high), which WGSL's clamp may or may not be
                return Value(f"min(max({values[1].code}, {values[0].code}), {values[2].code})", values[0].type)
        if name == "abs" and types in ((F32,), (I32,)):
            return call("abs", arguments, types[0])
        if name in ("sqrt", "sin", "cos", "exp", "log", "floor", "ceil") and len(arguments) == 1:
            values = all_as(F32)
            if values[0].type == F32:
                return call(name, values, F32)
        if name == "dot" and types == (VEC3, VEC3):
            return call("dot", arguments, F32)
        if name == "cross" and types == (VEC3, VEC3):
            return call("cross", arguments, VEC3)
        if name == "length" and types == (VEC3,):
            return call("length", arguments, F32)
        if name == "length_sq" and types == (VEC3,):
            return Value(f"dot({arguments[0].code}, {arguments[0].code})", F32)
        if name == "cw_mul" and types == (VEC3, VEC3):
            return Value(f"({arguments[0].code} * {arguments[1].code})", VEC3)
        if name == "cw_div" and types == (VEC3, VEC3):
            return Value(f"({arguments[0].code} / {arguments[1].code})", VEC3)
        raise self.error(f"wp.{name}({', '.join(str(type_) for type_ in types)}) is not translated", node)

    # ── statements ───────────────────────────────────────────────────────────

    def statements(self, nodes):
        for node in nodes:
            self.line = self.first_line + node.lineno - 1
            method = getattr(self, "statement_" + type(node).__name__, None)
            if method is None:
                raise self.error(f"{type(node).__name__} statements are not translated", node)
            method(node)

    def block(self, nodes):
        self.indent += 1
        self.statements(nodes)
        self.indent -= 1

    def statement_Pass(self, node):
        pass

    def statement_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return  # a docstring
        raise self.error("an expression whose value is not used is not translated", node)

    def statement_Assign(self, node):
        if len(node.targets) != 1:
            raise self.error("assignment to several targets is not translated", node)
        self.store(node.targets[0], self.expression(node.value), node)

    def store(self, target, value, node):
        if isinstance(target, ast.Name):
            return self.assign(target.id, value, node)
        if isinstance(target, ast.Tuple):
            if not (isinstance(value.type, tuple) and value.type[0] == "struct") or len(value.type[2]) != len(target.elts):
                raise self.error("only the several values a function returns can be assigned to several names", node)
            self.temporaries += 1
            temporary = f"t_{self.temporaries}"
            self.emit(f"let {temporary} = {value.code};")
            for position, (element, type_) in enumerate(zip(target.elts, value.type[2])):
                self.store(element, Value(f"{temporary}.v{position}", type_), node)
            return
        if isinstance(target, ast.Subscript):
            base = self.expression(target.value)
            index = self.expression(target.slice)
            if index.type != I32:
                raise self.error(f"an index of type {index.type}", node)
            if base.array is not None:
                return self.emit(self.module.store(base.array, index.code, value, self, node))
            element = None
            if base.type == VEC3:
                element = F32
            elif isinstance(base.type, tuple) and base.type[0] == "fixed":
                element = base.type[1]
            if element is not None and base.code.startswith("l_"):
                value = _as_type(value, element)
                if value.type != element:
                    raise self.error(f"an element of type {element} cannot be assigned a value of type {value.type}", node)
                return self.emit(f"{base.code}[{index.code}] = {value.code};")
        raise self.error("this assignment is not translated", node)

    def statement_AugAssign(self, node):
        load = ast.copy_location(ast.Name(id=None, ctx=ast.Load()), node.target)
        if isinstance(node.target, ast.Name):
            load.id = node.target.id
            current = self.expression(load)
        elif isinstance(node.target, ast.Subscript):
            current = self.expression(ast.copy_location(
                ast.Subscript(value=node.target.value, slice=node.target.slice, ctx=ast.Load()), node.target))
        else:
            raise self.error("this assignment is not translated", node)
        self.store(node.target, self.binary(node.op, current, self.expression(node.value), node), node)

    def condition(self, node):
        test = self.expression(node)
        if test.type != BOOL:
            raise self.error(f"a condition of type {test.type}: compare it with something", node)
        return test.code

    def statement_If(self, node):
        self.emit(f"if {self.condition(node.test)} {{")
        self.block(node.body)
        if node.orelse:
            # An elif is an if alone in this block, and is written as one
            self.emit("} else {")
            self.block(node.orelse)
        self.emit("}")

    def statement_While(self, node):
        if node.orelse:
            raise self.error("while ... else is not translated", node)
        self.emit(f"while {self.condition(node.test)} {{")
        self.block(node.body)
        self.emit("}")

    def statement_For(self, node):
        call = node.iter
        if (node.orelse or not isinstance(node.target, ast.Name) or not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name) or call.func.id != "range" or call.keywords
                or not 1 <= len(call.args) <= 2):
            raise self.error("only 'for name in range(end)' and 'range(start, end)' are translated", node)
        bounds = [self.expression(argument) for argument in call.args]
        if any(bound.type != I32 for bound in bounds):
            raise self.error("the bounds of a range must be whole numbers", node)
        start = bounds[0] if len(bounds) == 2 else _literal(0)
        # The end is computed once, as range() does, not at every turn
        self.temporaries += 1
        end = f"t_{self.temporaries}"
        self.emit(f"let {end} = {bounds[-1].code};")
        name = node.target.id
        if self.locals.setdefault(name, I32) != I32:
            raise self.error(f"'{name}' is {self.locals[name]} and cannot count a loop", node)
        variable = f"l_{name}"
        self.emit(f"for ({variable} = {start.code}; {variable} < {end}; {variable} = {variable} + 1i) {{")
        self.block(node.body)
        self.emit("}")

    def statement_Break(self, node):
        self.emit("break;")

    def statement_Continue(self, node):
        self.emit("continue;")

    def statement_Return(self, node):
        if node.value is None:
            returned = None
        elif isinstance(node.value, ast.Tuple):
            values = [self.expression(element) for element in node.value.elts]
            if any(value.type not in _WGSL_TYPES for value in values):
                raise self.error("a function can return numbers, booleans and vec3 only", node)
            if self.return_type != "unset" and isinstance(self.return_type, tuple):
                values = [_as_type(value, type_) for value, type_ in zip(values, self.return_type[2])]
            struct = self.module.return_struct(self.name, tuple(value.type for value in values))
            returned = Value(f"{struct[1]}({', '.join(value.code for value in values)})", struct)
        else:
            returned = self.expression(node.value)
            if self.return_type not in ("unset", None):
                returned = _as_type(returned, self.return_type)
            if returned.type not in _WGSL_TYPES:
                raise self.error("a function can return numbers, booleans and vec3 only", node)
        returned_type = None if returned is None else returned.type
        if self.return_type == "unset":
            self.return_type = returned_type
        elif self.return_type != returned_type:
            raise self.error(f"returns {returned_type} here and {self.return_type} elsewhere", node)
        self.emit("return;" if returned is None else f"return {returned.code};")

    # ── the whole function ───────────────────────────────────────────────────

    def translate_body(self):
        self.statements(self.tree.body)
        if self.return_type == "unset":
            self.return_type = None
        declarations = [f"    var l_{name}: {wgsl_type(type_)};" for name, type_ in self.locals.items()]
        return declarations + self.lines


class KernelProgram:
    """A kernel as a WGSL compute shader, and what its bindings and uniform buffer hold."""

    def __init__(self, name, wgsl, arrays, uniforms, uniform_size):
        self.name = name
        self.wgsl = wgsl
        #: (argument name, binding, element type, whether the kernel stores to it), for the arrays it uses
        self.arrays = arrays
        #: field name -> (offset, type); argument names, "wp_dim", "wp_row" and "shape_<array>"
        self.uniforms = uniforms
        self.uniform_size = uniform_size


class _Module:
    """One kernel being translated, with the functions it calls."""

    def __init__(self, python_function, argument_types):
        self.python_function = python_function
        self.argument_types = argument_types  # name -> type, ("array", element) for arrays
        self.used_arrays = {}     # name -> element type, in order of first use
        self.written_arrays = set()
        self.shapes = []
        self.functions = {}       # (python function, argument signature) -> (name, return type)
        self.function_texts = []
        self.structs = {}
        self.kernel = None

    def in_kernel_body(self, function):
        return function is self.kernel

    def use(self, array):
        self.used_arrays.setdefault(array, self.argument_types[array][1])
        return self.used_arrays[array]

    def shape_of(self, array):
        if array not in self.shapes:
            self.shapes.append(array)
        return f"u.shape_{array}"

    def load(self, array, index):
        element = self.use(array)
        if element == VEC3:
            return Value(f"ld_{array}({index})", VEC3)
        return Value(f"a_{array}[{index}]", element)

    def store(self, array, index, value, function, node):
        element = self.use(array)
        value = _as_type(value, element)
        if value.type != element:
            raise function.error(f"array '{array}' of {element} cannot be assigned a value of type {value.type}", node)
        self.written_arrays.add(array)
        if element == VEC3:
            return f"st_{array}({index}, {value.code});"
        return f"a_{array}[{index}] = {value.code};"

    def return_struct(self, function_name, types):
        name = f"R_{function_name}"
        self.structs[name] = types
        return ("struct", name, types)

    def call(self, python_function, arguments, caller, node):
        signature = tuple(argument.array if argument.array is not None else argument.type for argument in arguments)
        key = (python_function, signature)
        if key not in self.functions:
            parameters = list(inspect.signature(python_function).parameters)
            if len(parameters) != len(arguments):
                raise caller.error(f"{python_function.__name__} takes {len(parameters)} arguments", node)
            name = f"f_{python_function.__name__}"
            if any(existing[0] is python_function for existing in self.functions):
                name += f"_{len(self.functions)}"
            function = _Function(self, python_function, name)
            header = []
            copies = []
            for parameter, argument in zip(parameters, arguments):
                if argument.array is not None:
                    # The array is the kernel's own, a variable of the whole shader: nothing is passed
                    function.arguments[parameter] = Value(None, argument.type, array=argument.array)
                    continue
                type_ = argument.type
                if type_ == I32 and isinstance(argument.literal, int):
                    annotation = python_function.__annotations__.get(parameter)
                    if getattr(annotation, "_wp_type_", None) == F32:
                        type_ = F32
                if type_ not in _WGSL_TYPES:
                    raise caller.error(f"a value of type {type_} cannot be passed to a function", node)
                header.append(f"p_{parameter}: {wgsl_type(type_)}")
                if parameter in function.assigned:
                    function.locals[parameter] = type_
                    copies.append(f"    l_{parameter} = p_{parameter};")
                else:
                    function.arguments[parameter] = Value(f"p_{parameter}", type_)
            self.functions[key] = None  # being translated: a function that calls itself is an error below
            body = function.translate_body()
            returns = "" if function.return_type is None else f" -> {wgsl_type(function.return_type)}"
            declarations = [line for line in body if line.startswith("    var l_")]
            rest = body[len(declarations):]
            self.function_texts.append("\n".join(
                [f"fn {name}({', '.join(header)}){returns} {{"] + declarations + copies + rest + ["}"]))
            self.functions[key] = (name, function.return_type, [
                type_.split(": ")[1] for type_ in header])
        if self.functions[key] is None:
            raise caller.error(f"{python_function.__name__} calls itself, which WGSL cannot do", node)
        name, return_type, parameter_types = self.functions[key]
        passed = []
        position = 0
        for argument in arguments:
            if argument.array is not None:
                continue
            if parameter_types[position] == "f32":
                argument = _as_type(argument, F32)
            passed.append(argument.code)
            position += 1
        if return_type is None:
            raise caller.error(f"{python_function.__name__} returns nothing and cannot be used as a value", node)
        return Value(f"{name}({', '.join(passed)})", return_type)

    def translate(self):
        python_function = self.python_function
        self.kernel = kernel = _Function(self, python_function, "main")
        uniform_arguments = []
        copies = []
        for name, type_ in self.argument_types.items():
            if isinstance(type_, tuple):
                kernel.arguments[name] = Value(None, type_, array=name)
                continue
            uniform_arguments.append((name, type_))
            code = f"(u.{name} != 0i)" if type_ == BOOL else f"u.{name}"
            if name in kernel.assigned:
                kernel.locals[name] = type_
                copies.append(f"    l_{name} = {code};")
            else:
                kernel.arguments[name] = Value(code, type_)
        body = kernel.translate_body()
        if kernel.return_type is not None:
            raise kernel.error("a kernel cannot return a value")
        declarations = [line for line in body if line.startswith("    var l_")]
        rest = body[len(declarations):]

        # The uniform buffer: the launch, then the lengths of arrays, then the kernel's own arguments
        fields = [("wp_dim", I32), ("wp_row", I32)] + [(f"shape_{array}", I32) for array in self.shapes]
        fields += [(name, I32 if type_ == BOOL else type_) for name, type_ in uniform_arguments]
        uniforms = {}
        offset = 0
        for name, type_ in fields:
            alignment, size = _UNIFORM_LAYOUT[type_]
            offset = -(-offset // alignment) * alignment
            uniforms[name] = (offset, type_)
            offset += size
        uniform_size = -(-offset // 16) * 16

        text = ["struct P3 { x: f32, y: f32, z: f32 }", "struct Uniforms {"]
        text += [f"    {name}: {_WGSL_TYPES[type_]}," for name, type_ in fields]
        text += ["}", "@group(0) @binding(0) var<uniform> u: Uniforms;"]
        arrays = []
        for binding, (array, element) in enumerate(self.used_arrays.items(), start=1):
            written = array in self.written_arrays
            stored = "P3" if element == VEC3 else _WGSL_TYPES[element]
            text.append(f"@group(0) @binding({binding}) var<storage, {'read_write' if written else 'read'}> "
                        f"a_{array}: array<{stored}>;")
            arrays.append((array, binding, element, written))
            if element == VEC3:
                text.append(f"fn ld_{array}(i: i32) -> vec3<f32> {{ let p = a_{array}[i]; return vec3<f32>(p.x, p.y, p.z); }}")
                if written:
                    text.append(f"fn st_{array}(i: i32, v: vec3<f32>) {{ a_{array}[i] = P3(v.x, v.y, v.z); }}")
        for name, types in self.structs.items():
            text.append(f"struct {name} {{ " + ", ".join(
                f"v{position}: {_WGSL_TYPES[type_]}" for position, type_ in enumerate(types)) + " }")
        text += self.function_texts
        text += [f"@compute @workgroup_size({WORKGROUP_SIZE})",
                 "fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {",
                 "    let tid = i32(invocation.y) * u.wp_row + i32(invocation.x);",
                 "    if (tid >= u.wp_dim) { return; }"]
        text += declarations + copies + rest + ["}"]
        return KernelProgram(python_function.__name__, "\n".join(text) + "\n", arrays, uniforms, uniform_size)


def translate_kernel(python_function, argument_types):
    """Translate a kernel.

    :param python_function: the function the kernel was written as.
    :param argument_types: its arguments in order, name -> ``"f32"``, ``"i32"``, ``"bool"``,
        ``"vec3"`` or ``("array", element type)``.
    :return: a :class:`KernelProgram`.
    :raises TranslationError: naming the line, for anything that is not translated.
    """
    return _Module(python_function, argument_types).translate()
