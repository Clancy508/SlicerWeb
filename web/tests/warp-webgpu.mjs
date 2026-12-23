// Warp in the browser (slicerweb.warpcompat, docs/warp.md): kernels written for NVIDIA Warp, translated
// to WebGPU compute shaders and run on the GPU of this computer, in a job - where a module computes.
// The kernels here use each part of the kernel language that is translated, and what they compute is
// compared with the same arithmetic in NumPy.
// Needs a GPU that Chrome gives to WebGPU: without one the test says so and checks only that Warp
// then reports no GPU, which is what a module falls back on.
// Usage: node tests/warp-webgpu.mjs [url]
import { chromium } from "playwright-core";

const base = process.argv[2] ?? "http://localhost:5173/";
// No software rendering here, unlike the other tests: it would leave WebGPU without an adapter
const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await (await browser.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
page.on("pageerror", (e) => console.log(`[pageerror] ${e}`));
await page.goto(base + "?sample=");
await page.waitForFunction(() => window.slicerWeb?.bridge && document.querySelector("canvas"), null, { timeout: 300000 });
await page.waitForTimeout(2000);
const value = (expr) => page.evaluate((c) => window.slicerWeb.bridge.evalPython(c, "eval"), expr);
let failures = 0;
const check = (ok, what) => { console.log((ok ? "PASS " : "FAIL ") + what); if (!ok) failures++; };

const adapter = await page.evaluate(async () => {
  const a = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  return a ? `${a.info.vendor} ${a.info.architecture}`.trim() : null;
});
console.log("WebGPU adapter of the page:", adapter ?? "none");

// A module of kernels, as a Slicer module has them: Warp reads a kernel's source from its file
const kernels = `
import warp as wp

SCALE = wp.constant(2.5)
STEPS = wp.constant(6)
_Stack = wp.types.vector(length=16, dtype=wp.int32)


@wp.func
def polar(point: wp.vec3, center: wp.vec3):
    """Several values back from a function, and a branch that leaves early."""
    offset = point - center
    distance = wp.length(offset)
    if distance < 1.0e-6:
        return 0.0, wp.vec3(0.0, 0.0, 1.0)
    return distance, offset / distance


@wp.func
def weighted_sum(index: wp.int32, weights: wp.array(dtype=wp.float32), values: wp.array(dtype=wp.vec3)):
    """A function that reads arrays, and a loop whose length is that of an array."""
    total = wp.vec3(0.0, 0.0, 0.0)
    for i in range(weights.shape[0]):
        total = total + weights[i] * values[index]
    return total


@wp.kernel
def shape_kernel(points: wp.array(dtype=wp.vec3), center: wp.vec3, radius: wp.float32,
                 distance: wp.array(dtype=wp.float32), direction: wp.array(dtype=wp.vec3),
                 inside: wp.array(dtype=wp.int32)):
    tid = wp.tid()
    d, n = polar(points[tid], center)
    distance[tid] = wp.clamp(d - radius, -SCALE, SCALE)
    direction[tid] = n
    count = int(0)
    if d < radius:
        count = 1
    elif d < 2.0 * radius:
        count = 2
    else:
        count = 3
    inside[tid] = count


@wp.kernel
def stack_kernel(values: wp.array(dtype=wp.int32), result: wp.array(dtype=wp.int32)):
    """A vector as local storage, a while loop, and whole-number bit arithmetic."""
    tid = wp.tid()
    stack = _Stack()
    count = int(0)
    value = values[tid]
    while value > 0 and count < 16:
        stack[count] = value & 3
        value = value >> 2
        count += 1
    total = int(0)
    for i in range(count):
        total = (total << 1) ^ (stack[i] | 4)
    result[tid] = total + STEPS


@wp.kernel
def smooth_kernel(weights: wp.array(dtype=wp.float32), values: wp.array(dtype=wp.vec3), gain: wp.float32,
                  smoothed: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    smoothed[tid] = gain * weighted_sum(tid, weights, values) + wp.cw_mul(values[tid], wp.vec3(1.0, 0.5, 0.25))


@wp.kernel
def untranslated_kernel(values: wp.array(dtype=wp.float32)):
    tid = wp.tid()
    values[tid] = wp.noise(wp.uint32(tid), 0.5)
`;

const job = `
import json, sys, time
import numpy as np
sys.path.insert(0, "/work")
import warp as wp
result = {"gpu": bool(wp.is_cuda_available()), "version": wp.__version__}
if result["gpu"]:
    import warp_test_kernels as k
    device = wp.get_device("cuda:0")
    result["device"] = "%s: %s" % (device.alias, device.name)
    rng = np.random.default_rng(3)
    n = 100000
    points = rng.uniform(-3.0, 3.0, (n, 3)).astype(np.float32)
    points[7] = (0.5, -0.25, 1.0)   # the center itself: the branch that leaves early
    center, radius = np.array([0.5, -0.25, 1.0], dtype=np.float32), np.float32(1.5)

    # 1. several values from a function, branches, a constant, clamp
    started = time.perf_counter()
    d_points = wp.array(points, dtype=wp.vec3, device=device)
    distance = wp.empty(n, dtype=wp.float32, device=device)
    direction = wp.empty(n, dtype=wp.vec3, device=device)
    inside = wp.empty(n, dtype=wp.int32, device=device)
    wp.launch(k.shape_kernel, dim=n, inputs=[d_points, wp.vec3(*center), float(radius)],
              outputs=[distance, direction, inside], device=device)
    got = distance.numpy(), direction.numpy(), inside.numpy()
    result["first launch, with its shader compiled (s)"] = round(time.perf_counter() - started, 3)
    offset = points - center
    d = np.linalg.norm(offset, axis=1).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_expected = np.where(d[:, None] < 1e-6, np.array([0, 0, 1], dtype=np.float32), offset / d[:, None])
    d = np.where(d < 1e-6, np.float32(0), d)
    result["distance"] = float(np.max(np.abs(got[0] - np.clip(d - radius, -2.5, 2.5))))
    result["direction"] = float(np.max(np.abs(got[1] - n_expected)))
    result["inside"] = int(np.count_nonzero(got[2] != np.where(d < radius, 1, np.where(d < 2 * radius, 2, 3))))

    # 2. a recorded launch whose argument changes between launches
    command = wp.launch(k.shape_kernel, dim=n, inputs=[d_points, wp.vec3(*center), float(radius)],
                        outputs=[distance, direction, inside], device=device, record_cmd=True)
    command.set_param_by_name("radius", 0.5)
    command.launch()
    result["recorded"] = float(np.max(np.abs(distance.numpy() - np.clip(d - np.float32(0.5), -2.5, 2.5))))

    # 3. local storage, a while loop, bit arithmetic
    values = rng.integers(0, 2 ** 30, n).astype(np.int32)
    d_result = wp.empty(n, dtype=wp.int32, device=device)
    wp.launch(k.stack_kernel, dim=n, inputs=[wp.array(values, dtype=wp.int32, device=device)], outputs=[d_result], device=device)
    def stacked(value):
        stack = []
        while value > 0 and len(stack) < 16:
            stack.append(value & 3); value >>= 2
        total = 0
        for item in stack:
            total = ((total << 1) ^ (item | 4)) & 0xFFFFFFFF
        total += 6
        return total - (1 << 32) if total >= 1 << 31 else total
    sample = rng.integers(0, n, 2000)
    result["stack"] = int(np.count_nonzero(d_result.numpy()[sample] != np.array([stacked(int(values[i])) for i in sample])))

    # 4. a function that reads arrays
    weights = np.array([0.5, 0.25, 0.125], dtype=np.float32)
    smoothed = wp.empty(n, dtype=wp.vec3, device=device)
    wp.launch(k.smooth_kernel, dim=n, inputs=[wp.array(weights, dtype=wp.float32, device=device), d_points, 2.0],
              outputs=[smoothed], device=device)
    expected = 2.0 * np.float32(weights.sum()) * points + points * np.array([1.0, 0.5, 0.25], dtype=np.float32)
    result["function with arrays"] = float(np.max(np.abs(smoothed.numpy() - expected)))

    # 5. sorting pairs, and copies to and from the GPU
    keys = rng.integers(0, 1000, 5000).astype(np.int32)
    d_keys = wp.empty(10000, dtype=wp.int32, device=device)
    d_order = wp.empty(10000, dtype=wp.int32, device=device)
    wp.copy(d_keys, wp.array(keys, dtype=wp.int32, device="cpu"), 0, 0, 5000)
    wp.copy(d_order, wp.array(np.arange(5000, dtype=np.int32), dtype=wp.int32, device="cpu"), 0, 0, 5000)
    wp.utils.radix_sort_pairs(d_keys, d_order, 5000)
    result["sort"] = bool(np.array_equal(d_keys.numpy()[:5000], np.sort(keys))
                          and np.array_equal(d_order.numpy()[:5000], np.argsort(keys, kind="stable")))

    # 6. what is not translated is refused, by the line it is on
    try:
        wp.launch(k.untranslated_kernel, dim=4, inputs=[wp.empty(4, dtype=wp.float32, device=device)], device=device)
        result["refused"] = "it was launched"
    except Exception as error:
        result["refused"] = "%s: %s" % (type(error).__name__, error)

    # 7. the "cpu" device holds arrays and launches nothing
    try:
        wp.launch(k.stack_kernel, dim=4, inputs=[wp.array(values[:4], dtype=wp.int32, device="cpu")],
                  outputs=[wp.empty(4, dtype=wp.int32, device="cpu")], device="cpu")
        result["cpu"] = "it was launched"
    except Exception as error:
        result["cpu"] = "%s: %s" % (type(error).__name__, error)
result = json.dumps(result)
`;

await page.evaluate(([kernels, job]) => window.slicerWeb.bridge.evalPython(`
import builtins
from slicerweb import jobs
builtins._warp_test = {"state": "running", "result": None}
def _done(result, files): builtins._warp_test.update(state="done", result=result)
def _failed(message): builtins._warp_test.update(state="failed", result=str(message))
jobs.run(${JSON.stringify(job)}, files={"/work/warp_test_kernels.py": ${JSON.stringify(kernels)}.encode()}, onDone=_done, onFailed=_failed)
`), [kernels, job]);
for (let waited = 0; waited < 600 && /running/.test(String(await value(`__import__("builtins")._warp_test["state"]`))); waited++) await page.waitForTimeout(500);
const state = String(await value(`__import__("builtins")._warp_test["state"]`)).replace(/'/g, "");
const text = Buffer.from(String(await value(
  `__import__("base64").b64encode(str(__import__("builtins")._warp_test["result"]).encode()).decode()`)).replace(/^['"]|['"]$/g, ""), "base64").toString("utf8");
check(state === "done", `the job finished (${state}${state === "done" ? "" : ": " + text.slice(-1500)})`);
if (state === "done") {
  const r = JSON.parse(text);
  console.log(`Warp ${r.version}, device ${r.device ?? "none"}`);
  if (!r.gpu) {
    check(adapter === null, "Warp reports no GPU, and the page has no WebGPU adapter either: nothing to compute with here");
  } else {
    console.log(`  first launch, with its shader compiled: ${r["first launch, with its shader compiled (s)"]} s for 100000 points`);
    check(r.distance < 1e-5 && r.direction < 1e-5 && r.inside === 0, `a function with several values, branches and clamp agree with NumPy (${r.distance.toExponential(1)}, ${r.direction.toExponential(1)}, ${r.inside} points differ)`);
    check(r.recorded < 1e-5, `a recorded launch computes with the argument set since (${r.recorded.toExponential(1)})`);
    check(r.stack === 0, `local storage, a while loop and bit arithmetic agree with Python (${r.stack} of 2000 differ)`);
    check(r["function with arrays"] < 1e-4, `a function that reads arrays agrees with NumPy (${r["function with arrays"].toExponential(1)})`);
    check(r.sort === true, "radix_sort_pairs sorts the keys and their values, and copies reach the GPU and come back");
    check(/TranslationError/.test(r.refused) && /warp_test_kernels\.py:\d+/.test(r.refused) && /noise|uint32/.test(r.refused), `a kernel that is not translated is refused, with its line: ${r.refused}`);
    check(/RuntimeError/.test(r.cpu) && /GPU only/.test(r.cpu), `the cpu device launches nothing: ${r.cpu}`);
  }
}
console.log(failures ? `${failures} FAILED` : "ALL PASSED");
await browser.close();
process.exit(failures ? 1 : 0);
