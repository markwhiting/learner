// Offline diagnostic (predictor-first plan, decision 0036; not part of the product): which part of the landed predictor
// is responsible when a life predicts fresh worlds badly? Scores saved weights on the fresh-world set (decision 0030)
// as they are, and with parts removed: the wide head zeroed, the close-up head zeroed, both (the shift alone), and the
// recurrent state replaced by zeros for the predictor (what the state contributes).
//   npx tsx tools/probe/06c1/fresh-ablate.ts params.json
import { readFileSync } from "node:fs"
import { createCanvas } from "@napi-rs/canvas"
import { CPU_WIDTHS, actionOneHot, createModel, obsToInputs, targetsFromObs } from "@blanktab/learner"
import { composite, createCpuBackend, noGrad, tensor, type Tensor } from "@blanktab/tensor"
import { buildFreshSet } from "@blanktab/harness/fresh"

const file = process.argv[2]
if (!file) throw new Error("usage: fresh-ablate.ts params.json")
const params = (JSON.parse(readFileSync(file, "utf8")) as number[][]).map(a => Float32Array.from(a))
const n = params.length
const zeroed = (idx: number[]) => params.map((p, i) => (idx.includes(i) ? new Float32Array(p.length) : p))
const variants: [string, Float32Array[], boolean][] = [
  ["as saved", params, false],
  ["wide head zeroed", zeroed([n - 4, n - 3]), false],
  ["close-up head zeroed", zeroed([n - 2, n - 1]), false],
  ["shift alone", zeroed([n - 4, n - 3, n - 2, n - 1]), false],
  ["state zeroed for the predictor", params, true],
]
const be = createCpuBackend()
const T = (d: Float32Array, sh: number[]) => tensor(d, sh, { backend: be })
const sq = (a: Float32Array, b: Float32Array) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i]! - b[i]!) ** 2; return s / a.length }
const segments = buildFreshSet(() => createCanvas(320, 200))
const rnd = (x: number) => (Number.isFinite(x) ? x.toFixed(3) : "  -  ")
for (const [name, ps, zeroState] of variants) {
  const m = createModel(be, 0, CPU_WIDTHS, ps, { foveaSurround: true })
  const acc: Record<string, number[]> = {}
  const addTo = (k: string, v: number[]) => { const a = (acc[k] ??= [0, 0, 0, 0]); v.forEach((x, i) => { a[i]! += x }) }
  for (const seg of segments) {
    let h = m.zeroState()
    for (let i = 0; i < seg.set.actions.length; i++) {
      const inp = obsToInputs(seg.set.obs[i]!), base = targetsFromObs(seg.set.obs[i]!, true), y = targetsFromObs(seg.set.obs[i + 1]!)
      const its = [T(inp.periphery, [3, 50, 80]), T(inp.fovea, [3, 32, 32]), T(inp.proprio, [1, 3]), T(base.periphery, [1, base.periphery.length]), T(base.fovea, [1, base.fovea.length]), T(actionOneHot(seg.set.actions[i]!), [1, 76]), T(base.surround!, [1, base.surround!.length])] as Tensor[]
      const hPrev = h
      const hNext = noGrad(() => composite(() => m.core({ periphery: its[0]!, fovea: its[1]!, proprio: its[2]! }, hPrev)))
      const hUse = zeroState ? m.zeroState() : hNext
      const pr = noGrad(() => m.predict(hUse, its[5]!, { periphery: its[3]!, fovea: its[4]!, surround: its[6]! }))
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
