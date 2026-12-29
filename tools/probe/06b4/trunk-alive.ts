// Offline diagnostic (Plan 06b4): does a life's recurrent state still depend on what it sees? Runs saved weights over part of the
// fresh-world set and reports, for h: the spread over frames, the share of units that vary at all, and the share saturated.
//   npx tsx tools/probe/06b4/trunk-alive.ts LABEL=params.json|newborn:SEED ...
import { readFileSync } from "node:fs"
import { createCanvas } from "@napi-rs/canvas"
import { CPU_WIDTHS, createModel, obsToInputs } from "@blanktab/learner"
import { composite, createCpuBackend, noGrad, tensor } from "@blanktab/tensor"
import { buildFreshSet } from "@blanktab/harness/fresh"
const be = createCpuBackend()
const segs = buildFreshSet(() => createCanvas(320, 200)).filter((_, i) => i % 4 === 0)
for (const arg of process.argv.slice(2)) {
  const [label, file] = arg.split("=") as [string, string]
  const seed = file.startsWith("newborn:") ? Number(file.slice(8)) : 0
  const ps = file.startsWith("newborn:") ? undefined : (JSON.parse(readFileSync(file, "utf8")) as number[][]).map(a => Float32Array.from(a))
  const stays = !ps || ps.length === 39
  const m = createModel(be, seed, CPU_WIDTHS, ps, { foveaSurround: true, staysPut: stays })
  const hs: Float32Array[] = []
  for (const seg of segs) {
    let h = m.zeroState()
    for (let i = 0; i < seg.set.actions.length; i++) {
      const o = obsToInputs(seg.set.obs[i]!)
      const x = { periphery: tensor(o.periphery, [3, 50, 80], { backend: be }), fovea: tensor(o.fovea, [3, 32, 32], { backend: be }), proprio: tensor(o.proprio, [1, 3], { backend: be }) }
      const n = noGrad(() => composite(() => m.core(x, h)))
      for (const t of [x.periphery, x.fovea, x.proprio, h]) t.dispose()
      h = n
      if (i >= 5) hs.push(Float32Array.from(await h.read()))
    }
    h.dispose()
  }
  const D = hs[0]!.length, sd: number[] = []
  let sat = 0
  for (let d = 0; d < D; d++) { let a = 0, b = 0; for (const h of hs) { a += h[d]!; b += h[d]! ** 2; if (Math.abs(h[d]!) > 0.99) sat++ } a /= hs.length; sd.push(Math.sqrt(Math.max(0, b / hs.length - a * a))) }
  console.log(label.padEnd(12), "frames", hs.length, "mean sd", (sd.reduce((x, y) => x + y, 0) / D).toExponential(2), "max sd", Math.max(...sd).toExponential(2), "units varying (sd>0.01)", sd.filter(x => x > 0.01).length + "/" + D, "saturated", (sat / hs.length / D).toFixed(3))
  m.dispose()
}
