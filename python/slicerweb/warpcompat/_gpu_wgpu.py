"""WebGPU outside a browser, through wgpu-py (``pip install wgpu``): the same shaders on the GPU of a desktop.

Nothing in the application uses this. It is there so that a kernel's translation can be compared
with NVIDIA Warp itself, which a browser cannot run: both in one Python on one computer, on the
same arrays (docs/warp.md, web/tests/warp-against-nvidia.py).
"""

import wgpu

_LIMITS = ("max-storage-buffers-per-shader-stage", "max-storage-buffer-binding-size", "max-buffer-size")


class Gpu:
    def __init__(self):
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            raise RuntimeError("WebGPU has no adapter for the GPU of this computer")
        info = adapter.info
        self.name = f"{info.get('device') or info.get('vendor')} (WebGPU, {info.get('backend_type')})"
        if info.get("adapter_type") == "CPU":
            raise RuntimeError(f"WebGPU has only a software adapter here ({self.name})")
        limits = {name: adapter.limits[name] for name in _LIMITS}
        limits["max-storage-buffers-per-shader-stage"] = min(16, limits["max-storage-buffers-per-shader-stage"])
        self.max_storage_buffers = limits["max-storage-buffers-per-shader-stage"]
        self.device = adapter.request_device_sync(required_limits=limits)
        self.queue = self.device.queue

    def create_buffer(self, size, kind="storage"):
        usage = wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
        usage |= wgpu.BufferUsage.UNIFORM if kind == "uniform" else wgpu.BufferUsage.STORAGE
        return self.device.create_buffer(size=size, usage=usage)

    def write_buffer(self, buffer, offset, data):
        self.queue.write_buffer(buffer, offset, data)

    def read_buffer(self, buffer, offset, size):
        return bytes(self.queue.read_buffer(buffer, offset, size))

    def copy_buffer(self, source, source_offset, destination, destination_offset, size):
        encoder = self.device.create_command_encoder()
        encoder.copy_buffer_to_buffer(source, source_offset, destination, destination_offset, size)
        self.queue.submit([encoder.finish()])

    def create_pipeline(self, wgsl, label):
        module = self.device.create_shader_module(code=wgsl, label=label)
        return self.device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})

    def create_bind_group(self, pipeline, entries):
        return self.device.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=[
            {"binding": binding, "resource": {"buffer": buffer, "offset": 0, "size": size}}
            for binding, buffer, size in entries])

    def dispatch(self, pipeline, group, x, y):
        encoder = self.device.create_command_encoder()
        compute_pass = encoder.begin_compute_pass()
        compute_pass.set_pipeline(pipeline)
        compute_pass.set_bind_group(0, group)
        compute_pass.dispatch_workgroups(x, y, 1)
        compute_pass.end()
        self.queue.submit([encoder.finish()])
