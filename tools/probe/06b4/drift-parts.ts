// Offline diagnostic (Plan 06b4): in a life that drifted, which part of the predictor is responsible? Its saved weights scored on the
// fresh-world set as they are and with parts removed, beside the life that shares its first 25,000 steps but had falling learning rates.
//   npx tsx tools/probe/06b4/drift-parts.ts SEED saved,twin,off,closeoff,bias,zero
import { readFileSync } from "node:fs"
import { createCanvas } from "@napi-rs/canvas"
import { CPU_WIDTHS, actionOneHot, createModel, obsToInputs, targetsFromObs } from "@blanktab/learner"
import { composite, createCpuBackend, noGrad, tensor, type Tensor } from "@blanktab/tensor"
import { buildFreshSet } from "@blanktab/harness/fresh"

const [seedArg, which] = process.argv.slice(2)
const load = (f: string) => (JSON.parse(readFileSync(f, "utf8")) as number[][]).map(a => Float32Array.from(a))
const A = load(`.local/06b4d/A2-ema-params-s${seedArg}.json`), B = load(`.local/06b4d/B-lrfall-params-s${seedArg}.json`)
const n = A.length
const heads = [n - 4, n - 3, n - 2, n - 1]
const mix = (idx: number[], from: Float32Array[] | null) => A.map((p, i) => (idx.includes(i) ? (from ? from[i]! : new Float32Array(p.length)) : p))
const all: Record<string, [string, Float32Array[], boolean][]> = {
  saved: [["failed life as saved", A, false]],
  twin: [["healthy twin as saved", B, false]],
  off: [["failed, both heads off", mix(heads, null), false]],
  closeoff: [["failed, close-up head off", mix([n - 2, n - 1], null), false]],
  bias: [["failed, close-up head weights off, bias kept", mix([n - 2], null), false]],
  zero: [["failed, recurrent state zeroed", A, true]],
}
const variants = which!.split(",").flatMap(k => all[k]!)
if (which === "saved") console.log("sizes", A.map((p, i) => `${i}:${p.length}`).join(" "))
if (which === "saved") { const nrm = (p: Float32Array) => Math.sqrt(p.reduce((s, x) => s + x * x, 0)); console.log("norm failed/twin", A.map((p, i) => `${i}:${nrm(p).toFixed(2)}/${nrm(B[i]!).toFixed(2)}`).join(" ")) }
const be = createCpuBackend()
const T = (d: Float32Array, sh: number[]) => tensor(d, sh, { backend: be })
const sq = (a: Float32Array, b: Float32Array) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i]! - b[i]!) ** 2; return s / a.length }
const segments = buildFreshSet(() => createCanvas(320, 200))
const rnd = (x: number) => (Number.isFinite(x) ? x.toFixed(3) : "  -  ")
for (const [name, ps, zeroState] of variants) {
  const m = createModel(be, 0, CPU_WIDTHS, ps, { foveaSurround: true, staysPut: true })
  const acc: Record<string, number[]> = {}
  const addTo = (k: string, v: number[]) => { const a = (acc[k] ??= [0, 0, 0, 0]); v.forEach((x, i) => { a[i]! += x }) }
  for (const seg of segments) {
    let h = m.zeroState()
    for (let i = 0; i < seg.set.actions.length; i++) {
      const inp = obsToInputs(seg.set.obs[i]!), base = targetsFromObs(seg.set.obs[i]!, { surround: true, under: true }), y = targetsFromObs(seg.set.obs[i + 1]!)
      const its = [T(inp.periphery, [3, 50, 80]), T(inp.fovea, [3, 32, 32]), T(inp.proprio, [1, 3]), T(base.periphery, [1, base.periphery.length]), T(base.fovea, [1, base.fovea.length]), T(actionOneHot(seg.set.actions[i]!), [1, 76]), T(base.surround!, [1, base.surround!.length]), T(base.under!, [1, 768])] as Tensor[]
      const hPrev = h
      const hNext = noGrad(() => composite(() => m.core({ periphery: its[0]!, fovea: its[1]!, proprio: its[2]! }, hPrev)))
      const hUse = zeroState ? m.zeroState() : hNext
      const pr = noGrad(() => m.predict(hUse, its[5]!, { periphery: its[3]!, fovea: its[4]!, surround: its[6]!, under: its[7]! }))
      const [vp, vf] = await Promise.all([pr.periphery.read(), pr.fovea.read()])
      const v = [sq(vp, y.periphery), sq(base.periphery, y.periphery), sq(vf, y.fovea), sq(base.fovea, y.fovea)]
      addTo(seg.part, v); addTo(seg.part + ":" + seg.events[i], v)
      for (const x of [...its, pr.periphery, pr.fovea, hPrev]) x.dispose()
      if (zeroState) hUse.dispose()
      h = hNext
    }
    h.dispose()
  }
  m.dispose()
  const line = (k: string) => { const a = acc[k]; return a ? `${k}: all ${rnd((3000 * a[0]! + 768 * a[2]!) / (3000 * a[1]! + 768 * a[3]!))} wide ${rnd(a[0]! / a[1]!)} close ${rnd(a[2]! / a[3]!)}` : `${k}: none` }
  console.log(`== ${name}\n  ${line("random")}\n  ${line("probe")}\n  ${line("random:move")} | ${line("probe:move")}\n  ${line("probe:respond")} | ${line("probe:scroll")} | ${line("probe:switch")}`)
}
