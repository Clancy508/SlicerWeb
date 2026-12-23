"""Warp in the browser against NVIDIA Warp: svMorph's stent deployment kernels computed by both, and compared.

slicerweb.warpcompat translates Warp kernels to WebGPU compute shaders (docs/warp.md). Whether a
translation computes what Warp computes cannot be seen in a browser, which has no Warp to compare
with - but the same shaders run on a desktop through wgpu-py, beside NVIDIA Warp itself. This loads
svMorph's kernel module (svmorph/core/sdf_warp.py) twice, once with each, and runs the stent SDF, a
deployment step and whole deployments on the same synthetic vessel with both.

Usage: python web/tests/warp-against-nvidia.py <svMorph checkout> [Warp device, default cuda:0 or cpu]
Needs numpy, warp-lang and wgpu (pip install numpy scipy warp-lang wgpu), and a GPU.
"""
import importlib.util
import os
import sys
import time

import numpy as np

if len(sys.argv) < 2:
    sys.exit(__doc__)
sys.path.insert(0, os.path.abspath(sys.argv[1]))
# svMorph's reference implementation is imported by its kernel module and not used here: NumPy
# does for it, and JAX need not be installed
os.environ.setdefault("SVMORPH_BACKEND", "numpy")

import warp  # NVIDIA Warp, before SlicerWeb's python folder - which has a "warp" of its own - is on the path
import svmorph.core.sdf_warp as real

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
import slicerweb.warpcompat as stand_in

# The same file again, finding the stand-in where it imports warp
sys.modules["warp"] = stand_in
try:
    spec = importlib.util.spec_from_file_location("sdf_warp_webgpu", real.__file__)
    web = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = web
    spec.loader.exec_module(web)
finally:
    sys.modules["warp"] = warp

warp.config.quiet = True
real_device = sys.argv[2] if len(sys.argv) > 2 else ("cuda:0" if warp.is_cuda_available() else "cpu")
print(f"NVIDIA Warp {warp.__version__} on {real_device} | Warp of SlicerWeb on {stand_in.get_device('cuda:0').name}")

rng = np.random.default_rng(7)


def vessel(n_along, n_around, radius=6.0, length=80.0):
    z, a = np.meshgrid(np.linspace(0, length, n_along), np.linspace(0, 2 * np.pi, n_around, endpoint=False), indexing="ij")
    r = radius * (1 + 0.08 * np.sin(z / 9.0) * np.cos(2 * a)) + 0.02 * rng.standard_normal(z.shape)
    bend = 4.0 * np.sin(z / 40.0)
    surface = np.stack([r * np.cos(a) + bend, r * np.sin(a), z], axis=-1).reshape(-1, 3).astype(np.float32)
    zc = np.linspace(0, length, 161)
    centerline = np.stack([4.0 * np.sin(zc / 40.0), np.zeros_like(zc), zc], axis=-1).astype(np.float32)
    return surface, centerline


def stent_axis(vertices=12, start=20.0, end=62.0):
    z = np.linspace(start, end, vertices)
    return np.stack([4.0 * np.sin(z / 40.0), 0.15 * np.sin(z / 7.0), z], axis=-1).astype(np.float32)


failures = 0


def check(what, a, b, tolerance):
    global failures
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    difference = float(np.max(np.abs(a - b))) if a.size else 0.0
    scale = float(np.max(np.abs(a))) if a.size else 0.0
    ok = a.shape == b.shape and np.all(np.isfinite(b)) and difference <= tolerance
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'} {what}: max difference {difference:.3g} (largest value {scale:.3g}, tolerance {tolerance:g})")


surface, centerline = vessel(300, 200)
axis = stent_axis()
print(f"{len(surface)} surface points, {len(centerline)} centerline points, {len(axis)} stent axis vertices")

# 1. The stent SDF alone
for label, radius, cap in (("uniform", 5.0, 1.0), ("flattened caps", 5.0, 0.4),
                           ("radius profile", np.linspace(4.0, 7.0, len(axis)).astype(np.float32), 0.6)):
    d1, n1 = real.capsule_chain_sdf(surface, axis, radius, cap, smoothing=0.5, device=real_device)
    d2, n2 = web.capsule_chain_sdf(surface, axis, radius, cap, smoothing=0.5)
    check(f"SDF distance, {label}", d1, d2, 2e-5)
    check(f"SDF direction, {label}", n1, n2, 2e-5)

# 2. One step at a time, the mesh sent and the displacements read back at each (the drop-in step)
parameters = dict(box_padding=12.0, smoothing=0.5, contact_distance=0.05, influence_radius=4.0)
for label, radius, cap in (("before contact", 3.0, 1.0), ("uniform, in contact", 6.2, 1.0), ("uniform, deep", 8.0, 1.0),
                           ("flattened caps", 6.5, 0.4),
                           ("flared", np.concatenate([np.full(4, 7.5), np.full(4, 6.2), np.full(4, 8.0)]).astype(np.float32), 0.7)):
    scale = 0.05 * float(np.max(radius))
    s1, c1 = real.sdf_contact_displacements(surface, centerline, axis, radius, cap_height_fraction=cap,
                                            magnitude_scale=scale, device=real_device, **parameters)
    s2, c2 = web.sdf_contact_displacements(surface, centerline, axis, radius, cap_height_fraction=cap,
                                           magnitude_scale=scale, **parameters)
    moved = int(np.count_nonzero(np.linalg.norm(s1, axis=1) > 0))
    check(f"step, {label}: surface displacements ({moved} points move)", s1, s2, 5e-5)
    check(f"step, {label}: centerline displacements", c1, c2, 5e-5)

# 3. A whole deployment with the mesh kept on the device
def deploy(module, device, steps, flared):
    s, c = surface.copy(), centerline.copy()
    deployment = module.DeviceDeployment(s, c, device=device)
    started = time.perf_counter()
    for step in range(steps):
        radius = 3.0 + 6.0 * (step + 1) / steps
        if flared:
            radius = (radius * np.concatenate([np.full(3, 1.15), np.ones(6), np.full(3, 1.1)])).astype(np.float32)
        deployment.step(axis, radius, cap_height_fraction=0.5 if flared else 1.0, magnitude_scale=0.02 * 9.0, **parameters)
    deployment.sync()
    return s, c, time.perf_counter() - started


for flared in (False, True):
    label = "flared" if flared else "uniform"
    deploy(real, real_device, 2, flared), deploy(web, None, 2, flared)   # kernels compiled, buffers warm
    s1, c1, t1 = deploy(real, real_device, 61, flared)
    s2, c2, t2 = deploy(web, None, 61, flared)
    print(f"  61 steps, {label}: NVIDIA Warp {t1 * 1000:.0f} ms, WebGPU {t2 * 1000:.0f} ms; "
          f"largest movement {np.max(np.linalg.norm(s1 - surface, axis=1)):.2f}")
    check(f"deployment, {label}: surface points after 61 steps", s1, s2, 2e-3)
    check(f"deployment, {label}: centerline points after 61 steps", c1, c2, 2e-3)

print("ALL PASSED" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
