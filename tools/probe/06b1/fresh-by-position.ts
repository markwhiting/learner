// Offline diagnostic (Plan 06b1, not part of the product): where in a fresh-world trajectory does a life's prediction
// error sit? The fresh-world test (decision 0030) scores each 40-transition trajectory from the zero recurrent state,
// which an old learner never meets in its own life. This scores saved weights on the same set by position in the
// trajectory, with the state reset per trajectory (as the test does) and carried across trajectories (never reset).
//   X_LOCAL=16 X_LOCAL_CENTRE=1 npx tsx tools/probe/06b1/fresh-by-position.ts params.json
import { readFileSync } from "node:fs"
import { createCanvas } from "@napi-rs/canvas"
import { CPU_WIDTHS, actionOneHot, createModel, obsToInputs, targetsFromObs } from "@blanktab/learner"
import { composite, createCpuBackend, noGrad, tensor, type Tensor } from "@blanktab/tensor"
import { buildFreshSet } from "@blanktab/harness/fresh"

const file = process.argv[2]
if (!file) throw new Error("usage: fresh-by-position.ts params.json")
const params = (JSON.parse(readFileSync(file, "utf8")) as number[][]).map(a => Float32Array.from(a))
const be = createCpuBackend()
const m = createModel(be, 0, CPU_WIDTHS, params, { foveaSurround: true })
const T = (d: Float32Array, sh: number[]) => tensor(d, sh, { backend: be })
const sq = (a: Float32Array, b: Float32Array) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i]! - b[i]!) ** 2; return s / a.length }
const segments = buildFreshSet(() => createCanvas(320, 200))
const N = 40
for (const mode of ["reset", "carried"] as const) {
  // [position][part] -> sums: lossP, baseP, lossF, baseF, |h| mean, n
  const acc = Array.from({ length: N }, () => ({ random: [0, 0, 0, 0, 0, 0], probe: [0, 0, 0, 0, 0, 0] }))
  let h = m.zeroState()
  for (const seg of segments) {
    if (mode === "reset") { h.dispose(); h = m.zeroState() }
    for (let i = 0; i < seg.set.actions.length; i++) {
      const inp = obsToInputs(seg.set.obs[i]!), base = targetsFromObs(seg.set.obs[i]!, true), y = targetsFromObs(seg.set.obs[i + 1]!)
      const its = [T(inp.periphery, [3, 50, 80]), T(inp.fovea, [3, 32, 32]), T(inp.proprio, [1, 3]), T(base.periphery, [1, base.periphery.length]), T(base.fovea, [1, base.fovea.length]), T(actionOneHot(seg.set.actions[i]!), [1, 76]), T(base.surround!, [1, base.surround!.length])] as Tensor[]
      const hPrev = h
      const hNext = noGrad(() => composite(() => m.core({ periphery: its[0]!, fovea: its[1]!, proprio: its[2]! }, hPrev)))
      const pr = noGrad(() => m.predict(hNext, its[5]!, { periphery: its[3]!, fovea: its[4]!, surround: its[6]! }))
      const [vp, vf, hv] = await Promise.all([pr.periphery.read(), pr.fovea.read(), hNext.read()])
      const a = acc[i]![seg.part]
      a[0]! += sq(vp, y.periphery); a[1]! += sq(base.periphery, y.periphery); a[2]! += sq(vf, y.fovea); a[3]! += sq(base.fovea, y.fovea)
      a[4]! += hv.reduce((s, v) => s + Math.abs(v), 0) / hv.length; a[5]! += 1
      for (const x of [...its, pr.periphery, pr.fovea, hPrev]) x.dispose()
      h = hNext
    }
  }
  h.dispose()
  console.log(`== ${mode}`)
  for (const part of ["random", "probe"] as const) {
    const tot = [0, 0, 0, 0]
    const bands = [[0, 1], [1, 2], [2, 5], [5, 10], [10, 20], [20, 40]] as const
    const out: string[] = []
    for (const [lo, hi] of bands) {
      const s = [0, 0, 0, 0, 0, 0]
      for (let i = lo; i < hi; i++) acc[i]![part].forEach((v, k) => { s[k]! += v })
      s.slice(0, 4).forEach((v, k) => { tot[k]! += v })
      out.push(`pos ${lo + 1}-${hi}: wide ${(s[0]! / s[1]!).toFixed(2)} close ${(s[2]! / s[3]!).toFixed(2)} |h| ${(s[4]! / s[5]!).toFixed(2)}`)
    }
    console.log(part, `ALL wide ${(tot[0]! / tot[1]!).toFixed(3)} close ${(tot[2]! / tot[3]!).toFixed(3)} overall ${((3000 * tot[0]! + 768 * tot[2]!) / (3000 * tot[1]! + 768 * tot[3]!)).toFixed(3)}`)
    for (const o of out) console.log("   ", o)
  }
}
m.dispose()
