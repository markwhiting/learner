// Offline diagnostic (predictor-first plan, decision 0036; not part of the product): where does the close-up head's
// output come from on fresh worlds? For saved weights, runs the fresh-world set (decision 0030) and reports the sizes
// of the state, of the predictor trunk's two inputs (from the state, from the action), and of the close-up head's
// output split into what it would be with the average state (same action) and the part that depends on the state.
// Sizes are root-mean-square; the copy-last size is printed for scale.
//   [X_OVERLAY=1] npx tsx tools/probe/06c1/trunk-stats.ts params.json
import { readFileSync } from "node:fs"
import { createCanvas } from "@napi-rs/canvas"
import { CPU_WIDTHS, actionOneHot, createModel, obsToInputs, targetsFromObs } from "@blanktab/learner"
import { composite, createCpuBackend, noGrad, tensor } from "@blanktab/tensor"
import { buildFreshSet } from "@blanktab/harness/fresh"

const file = process.argv[2]
if (!file) throw new Error("usage: trunk-stats.ts params.json")
const params = (JSON.parse(readFileSync(file, "utf8")) as number[][]).map(a => Float32Array.from(a))
const n = params.length, o = process.env.X_OVERLAY ? 1 : 0
const [Wh, bh, Wa, ba] = [params[n - 8 - o]!, params[n - 7 - o]!, params[n - 6 - o]!, params[n - 5 - o]!]
const [Wf, bf] = [params[n - 2]!, params[n - 1]!]
const ENC = bh.length, HID = Wh.length / ENC, ACT = Wa.length / ENC, F = bf.length
if (ba.length !== ENC || Wf.length !== ENC * F) throw new Error("unexpected parameter layout")
const be = createCpuBackend()
const m = createModel(be, 0, CPU_WIDTHS, params, { foveaSurround: true })
const segments = buildFreshSet(() => createCanvas(320, 200))
type Row = { part: string; ev: string; h: Float32Array; a: number; copy: number }
const rows: Row[] = []
const acts: Float32Array[] = []
for (const seg of segments) {
  let h = m.zeroState()
  for (let i = 0; i < seg.set.actions.length; i++) {
    const inp = obsToInputs(seg.set.obs[i]!), base = targetsFromObs(seg.set.obs[i]!, true), y = targetsFromObs(seg.set.obs[i + 1]!)
    const its = [tensor(inp.periphery, [3, 50, 80], { backend: be }), tensor(inp.fovea, [3, 32, 32], { backend: be }), tensor(inp.proprio, [1, 3], { backend: be })]
    const hPrev = h
    h = noGrad(() => composite(() => m.core({ periphery: its[0]!, fovea: its[1]!, proprio: its[2]! }, hPrev)))
    const oh = actionOneHot(seg.set.actions[i]!)
    let copy = 0; for (let k = 0; k < F; k++) copy += (base.fovea[k]! - y.fovea[k]!) ** 2
    // The action vector is several one-hots side by side; keep it whole.
    rows.push({ part: seg.part, ev: seg.events[i]!, h: Float32Array.from(await h.read()), a: rows.length, copy: copy / F })
    acts.push(oh)
    for (const x of [...its, hPrev]) x.dispose()
  }
  h.dispose()
}
const rms = (v: ArrayLike<number>) => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i]! ** 2; return Math.sqrt(s / v.length) }
const fromH = (h: Float32Array) => { const u = new Float32Array(ENC); for (let i = 0; i < HID; i++) { const x = h[i]!; if (x !== 0) for (let j = 0; j < ENC; j++) u[j]! += x * Wh[i * ENC + j]! } for (let j = 0; j < ENC; j++) u[j]! += bh[j]!; return u }
const fromA = (a: Float32Array) => { const u = new Float32Array(ENC); for (let i = 0; i < ACT; i++) { const x = a[i]!; if (x !== 0) for (let j = 0; j < ENC; j++) u[j]! += x * Wa[i * ENC + j]! } for (let j = 0; j < ENC; j++) u[j]! += ba[j]!; return u }
const head = (z: Float32Array) => { const u = Float32Array.from(bf); for (let i = 0; i < ENC; i++) { const x = z[i]!; if (x !== 0) for (let j = 0; j < F; j++) u[j]! += x * Wf[i * F + j]! } return u }
const lrelu = (u: Float32Array) => u.map(x => (x > 0 ? x : 0.01 * x))
const plus = (a: Float32Array, b: Float32Array) => a.map((x, i) => x + b[i]!)
for (const part of ["random", "probe"]) {
  const rs = rows.filter(r => r.part === part)
  const meanH = new Float32Array(HID); for (const r of rs) for (let i = 0; i < HID; i++) meanH[i]! += r.h[i]! / rs.length
  const acc = { h: 0, hVar: 0, uh: 0, ua: 0, z: 0, out: 0, outMeanState: 0, outDiff: 0, sat: 0, copy: 0 }
  for (const r of rs) {
    const a = acts[r.a]!, uh = fromH(r.h), ua = fromA(a)
    const pre = head(lrelu(plus(uh, ua))), out = pre.map(Math.tanh)
    const outMean = head(lrelu(plus(fromH(meanH), ua))).map(Math.tanh) // same action, the average state
    acc.h += rms(r.h) ** 2; acc.hVar += rms(r.h.map((x, i) => x - meanH[i]!)) ** 2; acc.uh += rms(uh) ** 2; acc.ua += rms(ua) ** 2
    acc.z += rms(lrelu(plus(uh, ua))) ** 2; acc.out += rms(out) ** 2; acc.outMeanState += rms(outMean) ** 2
    acc.outDiff += rms(out.map((x, i) => x - outMean[i]!)) ** 2; acc.sat += pre.filter(x => Math.abs(x) > 1).length / F; acc.copy += r.copy
  }
  const f = (x: number) => Math.sqrt(x / rs.length).toFixed(4)
  console.log(`${part}: state ${f(acc.h)} (varying part ${f(acc.hVar)}) | trunk input from state ${f(acc.uh)} from action ${f(acc.ua)} | z ${f(acc.z)} | head output ${f(acc.out)} = with the average state ${f(acc.outMeanState)} + state-dependent ${f(acc.outDiff)} | copy-last size ${f(acc.copy)} | saturated ${(acc.sat / rs.length).toFixed(4)}`)
}
m.dispose()
