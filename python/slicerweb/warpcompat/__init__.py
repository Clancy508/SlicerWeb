"""NVIDIA Warp's Python API for Slicer code running in the browser, computed with WebGPU.

Warp is a native library that compiles kernels for a CPU or for CUDA, and has no build for a
browser. A kernel, though, is a Python function, and one that needs nothing of that library - no
mesh or volume queries, only arithmetic on arrays - can as well be compiled to a WebGPU compute
shader (:mod:`slicerweb.warpcompat.translate`) and run on whatever GPU the browser has. This is what
``import warp`` finds in SlicerWeb (python/warp): ``wp.kernel``, ``wp.func``, ``wp.array``,
``wp.launch`` and the rest of what the modules built so far use, so that a module written for Warp
- SDFStent of SlicerSimVascular, whose svMorph has its deployment step as Warp kernels - runs on
the GPU here with nothing changed in it. docs/warp.md says what is covered and how to add to it.

**The GPU answers to Warp's name for one.** Code written for Warp asks whether there is a GPU by
asking for CUDA (``wp.is_cuda_available()``, ``device.is_cuda``, the alias ``"cuda:0"``), and
takes the CPU otherwise. So the WebGPU device is ``"cuda:0"`` here, with what it really is in its
name ("nvidia ampere (WebGPU)"), which is what such code logs. ``"webgpu"`` names it too.

**It is not Warp.** The ``"cpu"`` device holds arrays - host memory, as NumPy arrays - and launches
nothing: where there is no GPU, a module computes with whatever it computes with without Warp.
There is no automatic differentiation. A kernel that uses what the translation does not cover
fails to load, with an error that names the line.

**Waiting.** WebGPU answers later - a device, a compiled shader, the contents of a buffer - and
Python here is waited with (pyodide.ffi.run_sync), which needs a browser with JavaScript Promise
Integration and code that was started so that it may be suspended. A job (slicerweb.jobs) always
is; in the page, a self test and the Python console are, and code run from an event of the page is
not (slicerweb.yielding). Where it cannot wait there is no GPU device, and asking again from where
it can finds one.
"""

import struct
import sys

import numpy as np

from . import translate
from .translate import BOOL, F32, I32, VEC3, TranslationError  # noqa: F401

# The release of Warp whose API this follows and whose results the kernels were compared with:
# what a module reads to decide whether this Warp is new enough for it
__version__ = "1.20.1"


class config:
    """``wp.config``: settings a module may set, none of which changes anything here."""
    quiet = False
    mode = "release"
    verbose = False
    verify_fp = False
    verify_cuda = False
    enable_backward = False


# ── Types ────────────────────────────────────────────────────────────────────

class float32(float):
    _wp_type_ = F32


class int32(int):
    _wp_type_ = I32


class vec3:
    """Three floats: a type in a kernel's annotations, and a value among the inputs of a launch."""
    _wp_type_ = VEC3

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.value = (float(x), float(y), float(z))

    def __iter__(self):
        return iter(self.value)

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return self.value[index]

    def __repr__(self):
        return f"vec3{self.value}"


vec3f = vec3

# type -> (NumPy dtype, components)
_STORAGE = {F32: (np.float32, 1), I32: (np.int32, 1), VEC3: (np.float32, 3)}


def _type_of(annotation):
    """The translator's name for a type written in a kernel's annotations."""
    if isinstance(annotation, array):
        return ("array", _type_of(annotation.dtype))
    found = getattr(annotation, "_wp_type_", None) or {float: F32, int: I32, bool: BOOL}.get(annotation)
    if found is None:
        raise TranslationError(f"type {annotation!r} is not translated")
    return found


def constant(value):
    return value


class types:
    """``wp.types``, for ``wp.types.vector``."""

    @staticmethod
    def vector(length, dtype):
        """A vector type of *length* floats or whole numbers: storage of a kernel's own, as a stack is."""
        element = _type_of(dtype)
        if element not in (F32, I32):
            raise TranslationError("a vector type of floats or of whole numbers only")
        return type(f"vec{length}_{element}", (), {"_wp_vector_": (int(length), element)})


vec = types.vector


# ── Devices ──────────────────────────────────────────────────────────────────

class Device:
    def __init__(self, alias, name, is_gpu):
        self.alias = alias
        self.name = name
        # What code written for Warp reads to learn whether its arrays are on a GPU
        self.is_cuda = is_gpu
        self.is_cpu = not is_gpu
        self.is_webgpu = is_gpu
        self.ordinal = 0 if is_gpu else -1

    def __repr__(self):
        return f"<{self.alias}: {self.name}>"

    def __str__(self):
        return self.alias


_cpu = Device("cpu", "host memory", False)
_GPU_ALIASES = ("cuda", "cuda:0", "webgpu")
_gpu_device = None   # (Device, the binding's Gpu) once WebGPU has been asked for and was there
_no_gpu = None       # why there is no WebGPU device, once that is known for good


def _gpu():
    """The WebGPU device, asked for on first use; raises RuntimeError, with the reason, if there is none.

    That the browser has no WebGPU, or no adapter for it, is remembered. That Python cannot wait
    for it from where it runs now is not: a later call may come from where it can.
    """
    global _gpu_device, _no_gpu
    if _gpu_device is None:
        if _no_gpu is not None:
            raise RuntimeError(_no_gpu)
        try:
            if sys.platform == "emscripten":
                from . import _gpu_js as binding
            else:
                # Outside a browser the same shaders run through wgpu-py, which is how this is
                # compared with NVIDIA Warp itself (docs/warp.md)
                from . import _gpu_wgpu as binding
            gpu = binding.Gpu()
        except Exception as error:
            if not getattr(error, "may_change", False):
                _no_gpu = f"no WebGPU device: {error}"
            raise RuntimeError(f"no WebGPU device: {error}") from error
        _gpu_device = (Device("cuda:0", gpu.name, True), gpu)
    return _gpu_device[1]


def init():
    pass


def is_cuda_available():
    """Whether there is a GPU to launch kernels on: WebGPU here, under Warp's name for one."""
    try:
        _gpu()
    except RuntimeError:
        return False
    return True


is_webgpu_available = is_cuda_available


def get_device(alias=None):
    """The device of that alias; by default the GPU where there is one, as Warp's is its first CUDA device."""
    if isinstance(alias, Device):
        return alias
    if alias is None:
        return get_preferred_device()
    if alias == "cpu":
        return _cpu
    if alias in _GPU_ALIASES:
        _gpu()
        return _gpu_device[0]
    raise RuntimeError(f"Warp in the browser has the devices 'cuda:0' (the GPU, through WebGPU) and 'cpu', not {alias!r}")


def get_preferred_device():
    return _gpu_device[0] if is_cuda_available() else _cpu


def get_cuda_devices():
    return [_gpu_device[0]] if is_cuda_available() else []


def get_cuda_device_count():
    return len(get_cuda_devices())


def get_devices():
    return [_cpu] + get_cuda_devices()


def synchronize():
    pass


def synchronize_device(device=None):
    pass


class ScopedDevice:
    """``with wp.ScopedDevice(device):`` - accepted, and changes nothing: there is one device to launch on."""

    def __init__(self, device):
        self.device = get_device(device)

    def __enter__(self):
        return self.device

    def __exit__(self, *unused):
        return False


# ── Arrays ───────────────────────────────────────────────────────────────────

class array:
    """A one-dimensional array of float32, int32 or vec3: on the GPU, or in host memory ("cpu").

    Called with a dtype and no data it is a type, as in a kernel's annotations.
    """

    def __init__(self, data=None, dtype=None, shape=None, device=None, copy=True, pinned=False, length=None, **unused):
        self.dtype = dtype
        self.buffer = None
        self.host = None
        if data is None and shape is None and length is None:
            self.device = None  # an annotation
            return
        if dtype is None and data is not None:
            data = np.asarray(data)
            dtype = vec3 if data.ndim == 2 and data.shape[1] == 3 else int32 if data.dtype.kind in "iu" else float32
            self.dtype = dtype
        self.element = _type_of(dtype)
        numpy_dtype, components = _STORAGE[self.element]
        self.itemsize = 4 * components
        self.device = get_device(device)
        if data is not None:
            data = np.asarray(data)
            host = np.ascontiguousarray(data, dtype=numpy_dtype).reshape(-1, components)
            self.size = len(host)
        else:
            self.size = int(shape[0] if isinstance(shape, (tuple, list)) else shape if shape is not None else length)
            host = None
        self.shape = (self.size,)
        self.ndim = 1
        if self.device.is_cpu:
            if host is None:
                host = np.zeros((self.size, components), dtype=numpy_dtype)
            elif copy and np.shares_memory(host, data):
                host = host.copy()
            self.host = host
        else:
            gpu = _gpu()
            # Never of no bytes, which cannot be bound; and zero, as WebGPU makes every buffer
            self.buffer = gpu.create_buffer(max(self.size, 1) * self.itemsize)
            if host is not None and self.size:
                gpu.write_buffer(self.buffer, 0, host)

    def __len__(self):
        return self.size

    def numpy(self):
        """The contents as a NumPy array: host memory itself, or a copy read back from the GPU."""
        numpy_dtype, components = _STORAGE[self.element]
        if self.host is not None:
            values = self.host
        else:
            data = _gpu().read_buffer(self.buffer, 0, self.size * self.itemsize) if self.size else b""
            values = np.frombuffer(data, dtype=numpy_dtype).reshape(-1, components).copy()
        return values if components > 1 else values.reshape(-1)


def empty(shape, dtype=None, device=None, pinned=False, **unused):
    return array(shape=shape, dtype=dtype, device=device)


zeros = empty


def copy(dest, src, dest_offset=0, src_offset=0, count=0, stream=None):
    """Copy *count* elements (all of *src* if 0) between two arrays, wherever each of them is."""
    if dest.element != src.element:
        raise RuntimeError("copy between arrays of different types")
    count = count or src.size
    if src_offset + count > src.size or dest_offset + count > dest.size:
        raise RuntimeError("copy beyond the end of an array")
    if count == 0:
        return
    itemsize = src.itemsize
    if src.host is not None and dest.host is not None:
        dest.host[dest_offset:dest_offset + count] = src.host[src_offset:src_offset + count]
    elif src.host is not None:
        _gpu().write_buffer(dest.buffer, dest_offset * itemsize, src.host[src_offset:src_offset + count])
    elif dest.host is not None:
        data = _gpu().read_buffer(src.buffer, src_offset * itemsize, count * itemsize)
        dest.host[dest_offset:dest_offset + count] = np.frombuffer(data, dtype=dest.host.dtype).reshape(count, -1)
    else:
        _gpu().copy_buffer(src.buffer, src_offset * itemsize, dest.buffer, dest_offset * itemsize, count * itemsize)


# ── Kernels ──────────────────────────────────────────────────────────────────

class Function:
    """A ``wp.func``: translated into each kernel that calls it."""

    def __init__(self, python_function):
        self._wp_function_ = python_function
        self.func = python_function
        self.key = python_function.__name__
        self.__name__ = python_function.__name__
        self.__doc__ = python_function.__doc__


def func(python_function=None, **unused):
    if python_function is None:
        return lambda function: Function(function)
    return Function(python_function)


class Kernel:
    def __init__(self, python_function):
        self.func = python_function
        self.key = python_function.__name__
        self.__name__ = python_function.__name__
        self.__doc__ = python_function.__doc__
        self._program = None
        self._pipeline = None

    @property
    def program(self):
        """The kernel as a WGSL shader (translate.KernelProgram); translated when first asked for."""
        if self._program is None:
            annotations = self.func.__annotations__
            names = self.func.__code__.co_varnames[:self.func.__code__.co_argcount]
            missing = [name for name in names if name not in annotations]
            if missing:
                raise TranslationError(f"kernel {self.key}: no type given for {', '.join(missing)}")
            self._program = translate.translate_kernel(self.func, {name: _type_of(annotations[name]) for name in names})
        return self._program

    def pipeline(self):
        if self._pipeline is None:
            program = self.program
            gpu = _gpu()
            if len(program.arrays) > gpu.max_storage_buffers:
                raise RuntimeError(f"kernel {self.key} uses {len(program.arrays)} arrays, and this GPU binds "
                                   f"{gpu.max_storage_buffers} at most in one shader")
            self._pipeline = gpu.create_pipeline(program.wgsl, self.key)
        return self._pipeline


def kernel(python_function=None, **unused):
    if python_function is None:
        return lambda function: Kernel(function)
    return Kernel(python_function)


def load_module(module=None, device=None, **unused):
    """Translate and compile the kernels of *module* now, not at their first launch."""
    if module is None:
        return
    _launch_device(device)
    for value in list(vars(module).values()):
        if isinstance(value, Kernel):
            value.pipeline()


def _launch_device(device):
    device = get_device(device)
    if not device.is_cuda:
        reason = ""
        try:
            _gpu()
        except RuntimeError as error:
            reason = f" ({error})"
        raise RuntimeError("Warp in the browser runs kernels on the GPU only, through WebGPU, and not on its 'cpu' device, "
                           "which is host memory" + reason)
    return device


# A dispatch has at most 65535 workgroups in each direction; a launch larger than one row of them
# goes on in the next
_ROW_GROUPS = 32768


class Launch:
    """A kernel bound to its arrays, launched as often as wanted (``wp.launch(..., record_cmd=True)``).

    The arguments that are not arrays can be changed between launches. Its bindings are made once,
    which is most of what a launch costs on a small array: a launch is then one write of a few
    bytes, if anything changed, and one dispatch.
    """

    def __init__(self, kernel_, dim, values, device=None):
        if not isinstance(kernel_, Kernel):
            raise RuntimeError(f"{kernel_!r} is not a kernel")
        _launch_device(device)
        self.kernel = kernel_
        self.gpu = gpu = _gpu()
        self.program = program = kernel_.program
        self.pipeline = kernel_.pipeline()
        names = kernel_.func.__code__.co_varnames[:kernel_.func.__code__.co_argcount]
        if len(values) != len(names):
            raise RuntimeError(f"kernel {kernel_.key} takes {len(names)} arguments, and {len(values)} were given")
        self.names = list(names)
        self.uniform = bytearray(program.uniform_size)
        self.uniform_buffer = gpu.create_buffer(program.uniform_size, "uniform")
        self.dirty = True
        arguments = dict(zip(names, values))
        entries = [(0, self.uniform_buffer, program.uniform_size)]
        bound = {}
        for name, binding, element, written in program.arrays:
            value = arguments[name]
            if not isinstance(value, array) or value.buffer is None:
                raise RuntimeError(f"argument '{name}' of kernel {kernel_.key} must be an array on the GPU")
            if value.element != element:
                raise RuntimeError(f"argument '{name}' of kernel {kernel_.key} is an array of {element}, not of {value.element}")
            # One buffer under two names is allowed by WebGPU only while nothing is written through either
            other = bound.get(id(value))
            if other is not None and (written or other[1]):
                raise RuntimeError(f"kernel {kernel_.key} is given one array as '{other[0]}' and as '{name}', "
                                   "and writes to it: WebGPU does not allow that")
            bound[id(value)] = (name, written)
            entries.append((binding, value.buffer, max(value.size, 1) * value.itemsize))
            if f"shape_{name}" in program.uniforms:
                self._pack(f"shape_{name}", value.size)
        self.arrays = [arguments[name] for name, *_ in program.arrays]  # kept alive with the launch
        self.group = gpu.create_bind_group(self.pipeline, entries)
        for name, value in arguments.items():
            if name in program.uniforms:
                self._pack(name, value)
        self.set_dim(dim)

    def _pack(self, name, value):
        offset, type_ = self.program.uniforms[name]
        if type_ == VEC3:
            struct.pack_into("<3f", self.uniform, offset, *(float(component) for component in value))
        elif type_ == F32:
            struct.pack_into("<f", self.uniform, offset, float(value))
        else:
            struct.pack_into("<i", self.uniform, offset, int(value))
        self.dirty = True

    def set_dim(self, dim):
        if not isinstance(dim, int):
            dim = tuple(dim)
            if len(dim) != 1:
                raise RuntimeError("Warp in the browser launches kernels over one dimension only")
            dim = dim[0]
        self.dim = int(dim)
        groups = -(-self.dim // translate.WORKGROUP_SIZE)
        self.groups_x = max(1, min(groups, _ROW_GROUPS))
        self.groups_y = max(1, -(-groups // self.groups_x))
        self._pack("wp_dim", self.dim)
        self._pack("wp_row", self.groups_x * translate.WORKGROUP_SIZE)

    def set_param_by_name(self, name, value):
        if name not in self.names:
            raise ValueError(f"kernel {self.kernel.key} has no argument '{name}'")
        if name not in self.program.uniforms:
            raise RuntimeError(f"argument '{name}' of a recorded launch is an array, which cannot be replaced")
        self._pack(name, value)

    def set_param_at_index(self, index, value):
        self.set_param_by_name(self.names[index], value)

    def launch(self, stream=None):
        if self.dim <= 0:
            return
        if self.dirty:
            self.gpu.write_buffer(self.uniform_buffer, 0, self.uniform)
            self.dirty = False
        self.gpu.dispatch(self.pipeline, self.group, self.groups_x, self.groups_y)


def launch(kernel, dim, inputs=(), outputs=(), device=None, record_cmd=False, **unused):
    command = Launch(kernel, dim, list(inputs) + list(outputs), device)
    if record_cmd:
        return command
    command.launch()
    return None


# ── Utilities ────────────────────────────────────────────────────────────────

class utils:
    """``wp.utils``, for ``wp.utils.radix_sort_pairs``."""

    @staticmethod
    def radix_sort_pairs(keys, values, count):
        """Sort the first *count* keys, and their values with them.

        On the host: both arrays come back from the GPU, are sorted and sent again. A caller that
        sorts once in many steps, as svMorph does, does not feel it; one that sorts at every step
        would, and this is then what to move to the GPU.
        """
        if count <= 0:
            return
        if keys.buffer is None or values.buffer is None:
            order = np.argsort(keys.host[:count, 0], kind="stable")
            keys.host[:count] = keys.host[:count][order]
            values.host[:count] = values.host[:count][order]
            return
        gpu = _gpu()
        host_keys = np.frombuffer(gpu.read_buffer(keys.buffer, 0, count * 4), dtype=_STORAGE[keys.element][0])
        host_values = np.frombuffer(gpu.read_buffer(values.buffer, 0, count * 4), dtype=_STORAGE[values.element][0])
        order = np.argsort(host_keys, kind="stable")
        gpu.write_buffer(keys.buffer, 0, np.ascontiguousarray(host_keys[order]))
        gpu.write_buffer(values.buffer, 0, np.ascontiguousarray(host_values[order]))
