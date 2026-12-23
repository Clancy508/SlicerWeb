// SDFStent (SlicerSimVascular) deploying a stent on the GPU in the browser. svMorph has its deployment
// step as NVIDIA Warp kernels, and "import warp" finds SlicerWeb's Warp here (slicerweb.warpcompat,
// docs/warp.md), which runs them as WebGPU compute shaders - with nothing changed in the module or in
// svMorph. The same stent is deployed with NumPy and with Warp, and the two vessel walls compared.
// Needs a GPU that Chrome gives to WebGPU: without one, Automatic computes with NumPy and Warp by name
// fails, and the test checks that instead.
// Usage: node tests/sdfstent-warp.mjs [url]
import { chromium } from "playwright-core";

const base = process.argv[2] ?? "http://localhost:5173/";
// No software rendering here, unlike the other tests: it would leave WebGPU without an adapter
const browser = await chromium.launch({ channel: "chrome", headless: true, args: process.argv.slice(3) });
const page = await (await browser.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
page.on("pageerror", (e) => console.log("[pageerror] " + e));
let failures = 0;
const check = (ok, what) => { console.log((ok ? "PASS " : "FAIL ") + what); if (!ok) failures++; };

const index = await (await fetch(new URL("extensions/index.json", base))).json();
const entry = index.extensions.find((e) => e.name === "SimVascular");
await page.goto(base + "?sample=");
await page.evaluate((w) => localStorage.setItem("slicerweb.extensions", JSON.stringify(w)),
  [new URL("extensions/" + entry.wheel, base).href]);
await page.reload();
await page.waitForFunction(() => window.slicerWeb?.bridge && document.querySelector("canvas"), null, { timeout: 300000 });
await page.waitForFunction(() => (window.slicerWeb?.store?.modules ?? []).some((m) => m.name === "SDFStent"), null, { timeout: 180000 });
const run = (code) => page.evaluate((c) => window.slicerWeb.bridge.evalPython(c), code);
const value = (expr) => page.evaluate((c) => window.slicerWeb.bridge.evalPython(c, "eval"), expr);
const jsonValue = async (expr) => JSON.parse(Buffer.from(
  String(await value(`__import__("base64").b64encode((${expr}).encode()).decode()`)).replace(/^['"]|['"]$/g, ""), "base64").toString("utf8"));
const adapter = await page.evaluate(async () => {
  const a = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  return a ? `${a.info.vendor} ${a.info.architecture}`.trim() : null;
});
console.log(`SimVascular ${entry.revision}; WebGPU adapter of the page: ${adapter ?? "none"}`);

// a straight vessel: a tube around a line, as a segmentation, with its centerline as a curve
await run(`
import slicer, vtk, json, time, numpy as np
from vtk.util.numpy_support import vtk_to_numpy
line = vtk.vtkLineSource()
line.SetPoint1(0.0, 0.0, -40.0); line.SetPoint2(0.0, 0.0, 40.0); line.SetResolution(240)
tube = vtk.vtkTubeFilter()
tube.SetInputConnection(line.GetOutputPort()); tube.SetRadius(4.0); tube.SetNumberOfSides(96); tube.CappingOn()
triangles = vtk.vtkTriangleFilter(); triangles.SetInputConnection(tube.GetOutputPort()); triangles.Update()
vessel = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Vessel")
vessel.CreateDefaultDisplayNodes()
segmentId = vessel.AddSegmentFromClosedSurfaceRepresentation(triangles.GetOutput(), "Vessel wall")
centerline = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "Centerline")
for z in np.linspace(-40.0, 40.0, 9):
    centerline.AddControlPoint(0.0, 0.0, float(z))
centerPoint = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "CenterPoint")
centerPoint.AddControlPointWorld(0.0, 0.0, 0.0)

import SDFStent
logic = SDFStent.SDFStentLogic()
p = logic.getParameterNode()
p.inputVesselSegmentation = vessel
p.inputVesselSegmentId = segmentId
p.inputCenterlineCurve = centerline
p.centerPointMarkup = centerPoint
p.startRadius = 3.0
p.stentLength = 30.0
runs = {}

def deploy(name, backend, radius):
    state = runs[name] = {"started": time.time(), "finished": None, "error": None, "lines": [], "points": None}
    p.computeBackend = backend
    p.targetRadius = radius
    def onMessage(message, isError=False):
        state["lines"].append(str(message))
    def onFinished(error):
        state["error"] = None if error is None else "%s: %s" % (type(error).__name__, error)
        if error is None and nodes[0].GetPolyData():
            state["points"] = vtk_to_numpy(nodes[0].GetPolyData().GetPoints().GetData()).copy()
        state["finished"] = time.time()
    try:
        nodes = logic.process(processMessageCallback=onMessage, onFinished=onFinished)
    except Exception as error:
        state["error"] = "%s: %s" % (type(error).__name__, error)
        state["finished"] = time.time()

def report(name):
    state = runs[name]
    computing = [line for line in state["lines"] if "Computing with" in line]
    return json.dumps({
        "seconds": state["finished"] - state["started"], "error": state["error"],
        "computing": computing[-1] if computing else "", "steps": sum(1 for line in state["lines"] if line.startswith("Step ")),
        "points": 0 if state["points"] is None else len(state["points"]),
        "widest": -1.0 if state["points"] is None else float(np.max(np.linalg.norm(state["points"][:, :2], axis=1))),
        "tail": " | ".join(state["lines"][-4:])[-900:]})

def difference(a, b):
    return float(np.max(np.linalg.norm(runs[a]["points"] - runs[b]["points"], axis=1)))
`);
console.log(await value(`"SDFStent runs as a job: %s" % (SDFStent.SDFStentLogic.runsAsJob(),)`));

const deploy = async (name, backend, radius) => {
  await run(`deploy(${JSON.stringify(name)}, ${JSON.stringify(backend)}, ${radius})`);
  for (let waited = 0; waited < 12000 && !/True/.test(String(await value(`runs[${JSON.stringify(name)}]["finished"] is not None`))); waited++)
    await page.waitForTimeout(50);
  const r = await jsonValue(`report(${JSON.stringify(name)})`);
  console.log(`  ${name}: ${r.seconds.toFixed(2)} s, ${r.steps} steps, ${r.points} points, wall out to ${r.widest.toFixed(2)} mm | ${r.computing}${r.error ? " | " + r.error : ""}`);
  return r;
};

const numpy6 = await deploy("numpy6", "NumPy", 6.0);
const auto6 = await deploy("auto6", "Automatic", 6.0);
const warp6 = await deploy("warp6", "Warp", 6.0);
check(!numpy6.error && /NumPy/.test(numpy6.computing) && numpy6.widest > 5.5, "the stent is deployed with NumPy");
if (adapter === null) {
  check(!auto6.error && /NumPy/.test(auto6.computing), `without a GPU, Automatic computes with NumPy (${auto6.computing})`);
  check(Boolean(warp6.error), `without a GPU, Warp by name fails and says why (${warp6.error ?? warp6.tail})`);
} else {
  check(!auto6.error && /Warp \(cuda:0\)/.test(auto6.computing), `Automatic computes with Warp on the GPU (${auto6.computing})`);
  check(!warp6.error && /Warp \(cuda:0\)/.test(warp6.computing), `Warp by name computes on the GPU (${warp6.computing})`);
  check(/True/.test(String(await value(`any("(WebGPU)" in line for line in runs["auto6"]["lines"])`))),
    "the log says that the GPU is reached through WebGPU");
  if (!auto6.error && !warp6.error) {
    const d = Number(await value(`difference("numpy6", "auto6")`));
    check(auto6.steps === numpy6.steps && d < 0.01, `the wall is where NumPy puts it: ${d.toExponential(2)} mm apart at most, in ${auto6.steps} steps both`);
    // timed once everything is loaded and compiled, on another radius so that nothing is reused
    const warp7 = await deploy("warp7", "Warp", 7.0);
    const numpy7 = await deploy("numpy7", "NumPy", 7.0);
    const d7 = Number(await value(`difference("numpy7", "warp7")`));
    check(!warp7.error && !numpy7.error && d7 < 0.01, `and again at 7 mm: ${d7.toExponential(2)} mm apart at most`);
    console.log(`a deployment of ${warp7.points} points in ${warp7.steps} steps: Warp on the GPU ${warp7.seconds.toFixed(2)} s, NumPy ${numpy7.seconds.toFixed(2)} s`);
    check(warp7.seconds < numpy7.seconds, "Warp on the GPU is the faster of the two");
  }
}
console.log(failures ? `${failures} FAILED` : "ALL PASSED");
await browser.close();
process.exit(failures ? 1 : 0);
