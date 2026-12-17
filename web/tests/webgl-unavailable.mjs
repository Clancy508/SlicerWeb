// In a browser that gives the page no WebGL 2 (turned off, or taken away after crashes of the GPU
// process), the application says so instead of starting, which would end in a fatal error of Pyodide.
// With WebGL 2 it starts.
// Usage: node tests/webgl-unavailable.mjs [url]   (CHANNEL=msedge for another browser than Chrome)
import { chromium } from "playwright-core";

const base = process.argv[2] ?? "http://localhost:5173/";
const channel = process.env.CHANNEL ?? "chrome";
let failures = 0;
const check = (what, ok, got = "") => {
  if (!ok) failures++;
  console.log(`${ok ? "ok  " : "FAIL"} ${what}${got === "" ? "" : `: ${got}`}`);
};

async function open(args) {
  const browser = await chromium.launch({ channel, headless: true, args });
  const page = await (await browser.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
  const messages = [], requests = [];
  page.on("console", (m) => messages.push(m.text()));
  page.on("pageerror", (e) => messages.push(String(e)));
  page.on("request", (r) => requests.push(r.url()));
  await page.goto(base + "?sample=");
  await page.waitForFunction(() => ["ready", "error"].includes(window.slicerWeb?.store?.status), null, { timeout: 300000 });
  return { browser, page, messages, requests };
}

const without = await open(["--disable-3d-apis"]);
await without.page.waitForTimeout(3000);
check("without WebGL the start fails", await without.page.evaluate(() => window.slicerWeb.store.status) === "error");
check("the page says why", /WebGL 2\) is not available/.test(await without.page.evaluate(() => document.body.innerText)));
check("Pyodide is not loaded", !without.requests.some((url) => /pyodide\.asm/.test(url)));
check("and has no fatal error", !without.messages.some((text) => /fatal/i.test(text)));
if (process.env.SCREENSHOT) await without.page.screenshot({ path: process.env.SCREENSHOT });
await without.browser.close();

const withWebGL = await open(["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]);
check("with WebGL the application starts", await withWebGL.page.evaluate(() => window.slicerWeb.store.status) === "ready",
  await withWebGL.page.evaluate(() => window.slicerWeb.store.error ?? ""));
await withWebGL.browser.close();

console.log(failures ? `${failures} check(s) failed` : "all checks passed");
process.exit(failures ? 1 : 0);
