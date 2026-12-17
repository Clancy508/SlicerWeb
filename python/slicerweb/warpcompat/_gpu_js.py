"""WebGPU of the browser, from Python in Pyodide: the buffers, shaders and dispatches of slicerweb.warpcompat.

Everything WebGPU answers later - the adapter, the device, a compiled pipeline, a buffer mapped for
reading - is waited for with pyodide.ffi.run_sync, which needs a browser with JavaScript Promise
Integration and Python started in a way that can be suspended (a job always is; in the page,
slicerweb.yielding says when). Without either there is no device here, and the caller computes
with something else.
"""

import js
from pyodide.ffi import can_run_sync, create_proxy, run_sync, to_js

# GPUBufferUsage and GPUMapMode
_MAP_READ, _COPY_SRC, _COPY_DST, _UNIFORM, _STORAGE = 0x0001, 0x0004, 0x0008, 0x0040, 0x0080


class CannotWait(RuntimeError):
    """Python cannot wait for WebGPU from where it runs now; from elsewhere it may (warpcompat._gpu)."""
    may_change = True


def _object(**entries):
    return to_js(entries, dict_converter=js.Object.fromEntries)


class Gpu:
    def __init__(self):
        gpu = getattr(js.navigator, "gpu", None)
        if not gpu:
            raise RuntimeError("this browser has no WebGPU")
        if not can_run_sync():
            raise CannotWait("Python cannot wait for WebGPU here: the browser has no JavaScript Promise "
                             "Integration, or this code was not started so that it may be suspended")
        adapter = run_sync(gpu.requestAdapter(_object(powerPreference="high-performance")))
        if not adapter:
            raise RuntimeError("WebGPU has no adapter for the GPU of this computer")
        info = adapter.info
        self.name = " ".join(str(part) for part in (info.vendor, info.architecture, info.description) if part)
        self.name = f"{self.name or 'unknown GPU'} (WebGPU)"
        # A software adapter computes on the CPU, in one thread of it: slower than what a module
        # falls back to without a GPU, so it is not one
        if getattr(info, "isFallbackAdapter", False) or getattr(adapter, "isFallbackAdapter", False):
            raise RuntimeError(f"WebGPU has only a software adapter here ({self.name})")
        limits = adapter.limits
        # 8 storage buffers in a shader is all a device has unless more are asked for, and a kernel
        # with nine arrays is not unusual
        self.max_storage_buffers = min(16, int(limits.maxStorageBuffersPerShaderStage))
        self.device = run_sync(adapter.requestDevice(_object(requiredLimits=_object(
            maxStorageBuffersPerShaderStage=self.max_storage_buffers,
            maxStorageBufferBindingSize=limits.maxStorageBufferBindingSize,
            maxBufferSize=limits.maxBufferSize))))
        self.queue = self.device.queue
        self.errors = []
        self._on_error = create_proxy(lambda event: self.errors.append(str(event.error.message)))
        self.device.addEventListener("uncapturederror", self._on_error)
        self._staging = None
        self._staging_size = 0

    def check(self):
        """Raise what WebGPU has complained about since the last check: its errors arrive later, not where they are made."""
        if self.errors:
            errors, self.errors = self.errors, []
            raise RuntimeError("WebGPU: " + " | ".join(errors[:3]))

    def create_buffer(self, size, kind="storage"):
        usage = _COPY_DST | _COPY_SRC | (_UNIFORM if kind == "uniform" else _STORAGE)
        return self.device.createBuffer(_object(size=size, usage=usage))

    def write_buffer(self, buffer, offset, data):
        self.queue.writeBuffer(buffer, offset, to_js(memoryview(data).cast("B")))

    def read_buffer(self, buffer, offset, size):
        # Through a buffer that can be mapped, kept from one read to the next and grown when needed
        if self._staging_size < size:
            if self._staging is not None:
                self._staging.destroy()
            self._staging_size = max(size, 2 * self._staging_size)
            self._staging = self.device.createBuffer(_object(size=self._staging_size, usage=_MAP_READ | _COPY_DST))
        encoder = self.device.createCommandEncoder()
        encoder.copyBufferToBuffer(buffer, offset, self._staging, 0, size)
        self.queue.submit(to_js([encoder.finish()]))
        run_sync(self._staging.mapAsync(_MAP_READ, 0, size))
        data = bytes(js.Uint8Array.new(self._staging.getMappedRange(0, size)).to_py())
        self._staging.unmap()
        self.check()
        return data

    def copy_buffer(self, source, source_offset, destination, destination_offset, size):
        encoder = self.device.createCommandEncoder()
        encoder.copyBufferToBuffer(source, source_offset, destination, destination_offset, size)
        self.queue.submit(to_js([encoder.finish()]))

    def create_pipeline(self, wgsl, label):
        self.device.pushErrorScope("validation")
        module = self.device.createShaderModule(_object(code=wgsl, label=label))
        try:
            pipeline = run_sync(self.device.createComputePipelineAsync(_object(
                layout="auto", label=label, compute=_object(module=module, entryPoint="main"))))
        except Exception as error:
            run_sync(self.device.popErrorScope())
            raise RuntimeError(f"WebGPU refused the shader of kernel {label}: {error}") from error
        error = run_sync(self.device.popErrorScope())
        if error:
            raise RuntimeError(f"WebGPU refused the shader of kernel {label}: {error.message}")
        return pipeline

    def create_bind_group(self, pipeline, entries):
        return self.device.createBindGroup(_object(layout=pipeline.getBindGroupLayout(0), entries=to_js([
            _object(binding=binding, resource=_object(buffer=buffer, offset=0, size=size))
            for binding, buffer, size in entries])))

    def dispatch(self, pipeline, group, x, y):
        encoder = self.device.createCommandEncoder()
        compute_pass = encoder.beginComputePass()
        compute_pass.setPipeline(pipeline)
        compute_pass.setBindGroup(0, group)
        compute_pass.dispatchWorkgroups(x, y, 1)
        compute_pass.end()
        self.queue.submit(to_js([encoder.finish()]))
