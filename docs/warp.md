# NVIDIA Warp in the browser

A Slicer module that computes with [NVIDIA Warp](https://github.com/NVIDIA/warp) runs on the GPU in
SlicerWeb, with nothing changed in it: `import warp` finds SlicerWeb's own Warp
(`python/slicerweb/warpcompat`, under the name `warp` as `qt` and `ctk` are under theirs), which
runs the module's kernels as WebGPU compute shaders. The first module it was written for is SDFStent
of SlicerSimVascular, whose svMorph has its stent deployment step as Warp kernels: a deployment that
takes 5.5 s with NumPy in a browser takes 0.5 s (23 000 points, 41 steps, an RTX 3090 in Chrome).

## What it is, and is not

Warp itself is a native library. It compiles a kernel - a Python function - to C++ for a CPU or to
CUDA for an NVIDIA GPU, and there is no build of it for a browser: no WebAssembly wheel, no WebGPU
target. What a browser does have is WebGPU, and a kernel that is only arithmetic on arrays can be
compiled to its shading language as well as to CUDA. So this is two things:

- **a translator** (`warpcompat/translate.py`) that reads the source of a kernel, as Warp does, and
  writes a WGSL compute shader;
- **the calls a module makes** (`warpcompat/__init__.py`): `wp.kernel`, `wp.func`, `wp.array`,
  `wp.launch`, `wp.copy` and the others listed below, on WebGPU buffers and dispatches.

It is not Warp's code generator with another back end - Warp writes C++ and CUDA and nothing else -
so what a kernel may use is what the translator has been taught, not what Warp has. That is the
price, and the reason for the rule the translator keeps: **a kernel runs as Warp would run it, or
does not load.** Anything not translated stops with the file and the line
(`TranslationError: .../kernels.py:73: wp.uint32(i32) is not translated (in my_kernel)`), and never
becomes a shader that computes something else.

Translating is a few milliseconds of Python for a kernel and is done when the kernel is first
launched. Nothing is generated when the application or an extension is built, so a kernel that
changes needs no build step and no tool: the next page that loads the module translates the new
source.

## The GPU is `cuda:0`

Code written for Warp asks whether there is a GPU by asking for CUDA - `wp.is_cuda_available()`,
`device.is_cuda`, the alias `"cuda:0"` - and takes the CPU otherwise. For such code to find the GPU
with nothing changed, the WebGPU device answers to those names here, and says what it really is in
its own name, which is what a module logs:

    Stent deployment backend: Warp on cuda:0 (nvidia ampere (WebGPU))

`"webgpu"` names the same device. The `"cpu"` device holds arrays - host memory, NumPy arrays - and
launches nothing. NVIDIA Warp runs kernels on the CPU too; here a module without a GPU computes with
whatever it computes with without Warp (SDFStent: NumPy), which is what it does anyway when
`wp.is_cuda_available()` is false. A launch on `"cpu"` raises and says so.

## Where it runs

WebGPU answers later - a device, a compiled shader, the contents of a buffer - and Python has to
wait for it in the middle of a function (`pyodide.ffi.run_sync`). That needs:

- **a browser with WebGPU and JavaScript Promise Integration.** Chrome and Edge have both. Tested in
  Chrome 159 on Windows with an NVIDIA GPU; not tested in Firefox or Safari;
- **Python started so that it may be suspended.** A job (`slicerweb.jobs`, where SDFStent and
  every long computation runs) always is. In the page, a self test and the Python console are, and
  code run from an event of the page is not (`slicerweb/yielding.py`);
- **a GPU that the browser gives to WebGPU.** A software adapter is not taken for one: it computes
  on one thread of the CPU.

Where any of these is missing, `wp.is_cuda_available()` is false and the module falls back as it
does on a desktop without CUDA. That Python cannot wait from where it runs now is not remembered,
so a later call from a job finds the GPU.

## What is covered

Types: `wp.float32`, `wp.int32`, `bool`, `wp.vec3`; one-dimensional arrays of `float32`, `int32`
and `vec3`; `wp.types.vector(length, dtype)` of floats or whole numbers as storage of a kernel's own
(a stack); `wp.constant`.

In a kernel or a `wp.func`: arithmetic and comparisons; `and`, `or`, `not`; `&`, `|`, `^`, `<<`,
`>>`; `if`/`elif`/`else`, conditional expressions; `for ... in range(end)` and `range(start, end)`;
`while`, `break`, `continue`; `float()`, `int()`, `bool()`; `array.shape[0]`; functions that return
one value or several, that return early, and that read and write the kernel's arrays.

Built-in functions: `tid`, `vec3`, `min`, `max`, `clamp`, `abs`, `sqrt`, `sin`, `cos`, `exp`, `log`,
`floor`, `ceil`, `dot`, `cross`, `length`, `length_sq`, `cw_mul`, `cw_div`.

Outside kernels: `wp.array`, `wp.empty`, `wp.zeros`, `array.numpy()`, `wp.copy`, `wp.launch` (with
`record_cmd=True` too: `set_param_by_name`, `set_param_at_index`, `set_dim`, `launch`),
`wp.load_module`, `wp.get_device`, `wp.get_preferred_device`, `wp.is_cuda_available`,
`wp.get_cuda_devices`, `wp.synchronize`, `wp.synchronize_device`, `wp.ScopedDevice`, `wp.config`,
`wp.utils.radix_sort_pairs` (on the host: the arrays come back, are sorted and sent again).

## What is not, and what adding it takes

| | |
|---|---|
| more functions of numbers and vectors (`pow`, `atan2`, `normalize`, ...), `vec2`, `vec4`, division and remainder of whole numbers, unsigned numbers, `range` with a step | a line or a few each in `translate.py`, where WGSL has the same |
| arrays and launches of two and three dimensions, `mat33`, quaternions, `wp.struct` | hours each: WGSL has the types, the translator needs their layout in a buffer |
| `wp.atomic_add` on floats, Warp's random numbers with Warp's results, sorting on the GPU | days each: WGSL has atomics for whole numbers only |
| mesh and BVH queries, volumes, hash grids; automatic differentiation (`wp.Tape`); `warp.sim`, `warp.fem` | each a project of its own: these are Warp's native library, or a second code generator |
| double precision | not possible: WGSL has no 64 bit floats |

Other limits: a kernel binds 16 arrays at most (fewer on a GPU that offers fewer); a kernel's
source must be in a file, as for Warp; a function cannot call itself; results agree with NVIDIA
Warp to single-precision rounding, not bit for bit.

**Adding to it.** A module that needs something not covered fails to load its kernels with the
line that needs it. Add it to `translate.py` (`builtin` for a function, the `expression_` and
`statement_` methods for syntax) or to `warpcompat/__init__.py` for a call outside kernels, add a
kernel that uses it to `web/tests/warp-webgpu.mjs` with the same arithmetic in NumPy beside it, and
keep the rule: where WGSL does not compute what Warp computes, leave it untranslated.

## How a kernel becomes a shader

- **Arrays are storage buffers**, one binding each, read-only unless the kernel stores to them. An
  array of `vec3` keeps the 12 bytes per element it has in NumPy and in Warp, as an array of a
  three-float structure: WGSL's own `array<vec3<f32>>` has 16, and every array would have to be
  repacked on its way to the GPU and back.
- **The other arguments are one uniform buffer**, with the launch dimension and the lengths of the
  arrays whose `shape` the kernel reads. A recorded launch keeps its buffer and its bindings, so
  launching it again is one write of a few bytes, if an argument changed, and one dispatch.
- **A function that takes arrays is written out for each set of arrays it is called with**, since
  the WGSL of every browser cannot yet pass a storage buffer to a function.
- **Local variables are declared at the top of their function**, so that each has the scope it has
  in Python - the whole function - and not that of the block of its first assignment.
- **Every operation is in parentheses and every number has its type**, so that nothing is left to
  WGSL's rules for the order of bit operations and for numbers without a type.
- `wp.clamp` is written as Warp defines it, `min(max(low, x), high)`, which WGSL's own `clamp` may
  or may not be.

## Tests

- `web/tests/warp-webgpu.mjs` - kernels that use each part of what is covered, launched in a job
  and compared with NumPy; that an untranslated kernel is refused by its line; that the `cpu`
  device launches nothing.
- `web/tests/sdfstent-warp.mjs` - SDFStent deploys the same stent with NumPy and with Warp, and the
  two vessel walls are compared (they are within 0.0001 mm). Needs the SimVascular extension.
- `web/tests/warp-against-nvidia.py` - on a desktop, not in a browser: svMorph's kernel module
  loaded twice, once with NVIDIA Warp on CUDA and once with this through
  [wgpu-py](https://github.com/pygfx/wgpu-py), which runs the same shaders. The stent SDF, single
  steps and whole deployments are compared (`pip install numpy scipy warp-lang wgpu`, and a GPU).
  This is the test that says the translation computes what Warp computes; the browser tests can
  only compare with NumPy.

The browser tests need a GPU, so they do not start Chrome with software rendering as the others do.
Without one they say so and check the fallback instead: Warp reports no GPU, and SDFStent computes
with NumPy.

## Known gaps

- **There are no CPU kernels, so SDFStent's "Warp (CPU)" fails here** and says that kernels run on
  the GPU only. Selecting "NumPy" computes on the CPU. An SDFStent from before its backend list
  named the device (SimVascular/SlicerSimVascular#23) has a "Force CPU" check box instead, which
  with "Automatic" computes on the GPU all the same: it keeps the automatic choice off the GPU by
  choosing JAX, which a browser does not have, so the choice stays svMorph's, and svMorph finds a
  GPU.
- **A package that declares `warp-lang` as a requirement** is not satisfied by this: `micropip`
  looks for a wheel of that name. svMorph has Warp as an optional extra, so it is not affected.
