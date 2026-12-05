// What in-place change looks like on the fresh set: for respond/widget transitions by room, the close-up error left
// after an oracle shift, and how much of that a "recolour the region under the cursor" oracle would remove.
import { createCanvas } from "@napi-rs/canvas"
import { FOVEA, PERIPHERY, WORLD, type Observation } from "@blanktab/interface"
import { buildFreshSet } from "@blanktab/harness/fresh"
const segs = buildFreshSet(() => createCanvas(320, 200) as never)
const FW = FOVEA.width, FH = FOVEA.height
const down = (img: Float32Array) => { const out = new Float32Array(768)
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let c = 0; c < 3; c++) { const at = (yy: number, xx: number) => img[(yy * FW + xx) * 3 + c]!
    out[(y * 16 + x) * 3 + c] = (at(2 * y, 2 * x) + at(2 * y, 2 * x + 1) + at(2 * y + 1, 2 * x) + at(2 * y + 1, 2 * x + 1)) / (4 * 255) }
  return out }
const mse = (a: Float32Array, b: Float32Array) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i]! - b[i]!) ** 2; return s / a.length }
const px = (o: Observation) => ({ x: Math.round(o.cursor.x * WORLD.width), y: Math.round(o.cursor.y * WORLD.height) })
const inArrow = (x: number, y: number) => { const pts = [[16, 16], [16, 26], [19, 23], [22, 23]] as const; let inside = false; const X = x + 0.5, Y = y + 0.5
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) { const [xi, yi] = pts[i]!, [xj, yj] = pts[j]!
    if ((yi > Y) !== (yj > Y) && X < ((xj - xi) * (Y - yi)) / (yj - yi) + xi) inside = !inside }
  return inside }
const nearArrow = (x: number, y: number) => { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) if (inArrow(x + a, y + b)) return true; return false }
function shift(o: Observation, dx: number, dy: number): Float32Array { // oracle shift, periphery fill, arrow redrawn black
  const c = px(o), out = new Float32Array(FW * FH * 3)
  for (let fy = 0; fy < FH; fy++) for (let fx = 0; fx < FW; fx++) { const ox = fx + dx, oy = fy + dy, wx = c.x + dx - FW / 2 + fx, wy = c.y + dy - FH / 2 + fy, o3 = (fy * FW + fx) * 3
    if (inArrow(fx, fy)) continue
    if (ox >= 0 && ox < FW && oy >= 0 && oy < FH && !nearArrow(ox, oy)) for (let k = 0; k < 3; k++) out[o3 + k] = o.fovea[(oy * FW + ox) * 3 + k]!
    else if (wx >= 0 && wx < WORLD.width && wy >= 0 && wy < WORLD.height) { const p = (Math.floor(wy / 4) * PERIPHERY.width + Math.floor(wx / 4)) * 3; for (let k = 0; k < 3; k++) out[o3 + k] = o.periphery[p + k]! } }
  return out }
type G = { n: number; copy: number; sh: number; rec: number; inv: number; flood: number; changed: number; inRegion: number; held: number; moved: number }
const groups: Record<string, G> = {}
for (const s of segs) for (let i = 0; i < s.events.length; i++) {
  const e = s.events[i]!
  if (e !== "respond" && e !== "widget") continue
  const a = s.set.obs[i]!, b = s.set.obs[i + 1]!, ca = px(a), cb = px(b), dx = cb.x - ca.x, dy = cb.y - ca.y
  const y32 = Float32Array.from(b.fovea), sh = shift(a, dx, dy)
  // the colour under the cursor after the shift: the pixel up-left of the arrow tip
  const ref = [0, 1, 2].map(k => sh[(15 * FW + 15) * 3 + k]!)
  const same = (img: Float32Array, p: number) => Math.abs(img[p * 3]! - ref[0]!) + Math.abs(img[p * 3 + 1]! - ref[1]!) + Math.abs(img[p * 3 + 2]! - ref[2]!) < 6
  // region A: every pixel of that colour; region B: flood fill from the cursor through that colour
  const regA = new Uint8Array(FW * FH), regB = new Uint8Array(FW * FH)
  for (let p = 0; p < FW * FH; p++) if (!inArrow(p % FW, (p / FW) | 0) && same(sh, p)) regA[p] = 1
  const stack = [15 * FW + 15]
  while (stack.length) { const p = stack.pop()!; if (regB[p] || !(regA[p] || nearArrow(p % FW, (p / FW) | 0))) continue; regB[p] = 1
    const x = p % FW, yy = (p / FW) | 0; if (x > 0) stack.push(p - 1); if (x < FW - 1) stack.push(p + 1); if (yy > 0) stack.push(p - FW); if (yy < FH - 1) stack.push(p + FW) }
  const recolour = (reg: Uint8Array, to?: number[]) => { const out = Float32Array.from(sh); const m = [0, 0, 0]; let n = 0
    for (let p = 0; p < FW * FH; p++) if (reg[p] && regA[p]) { n++; for (let k = 0; k < 3; k++) m[k]! += y32[p * 3 + k]! }
    for (let p = 0; p < FW * FH; p++) if (reg[p] && regA[p]) for (let k = 0; k < 3; k++) out[p * 3 + k] = to ? to[k]! : m[k]! / Math.max(1, n)
    return out }
  let changed = 0, inRegion = 0
  for (let p = 0; p < FW * FH; p++) { let d = 0; for (let k = 0; k < 3; k++) d += Math.abs(sh[p * 3 + k]! - y32[p * 3 + k]!); if (d > 6) { changed++; if (regA[p]) inRegion++ } }
  const yd = down(y32)
  const v = { copy: mse(down(Float32Array.from(a.fovea)), yd), sh: mse(down(sh), yd), rec: mse(down(recolour(regA)), yd), flood: mse(down(recolour(regB)), yd), inv: mse(down(recolour(regA, ref.map(x => 255 - x))), yd) }
  for (const k of [`${e}:${s.room}`, `${e}:all`]) { const g = (groups[k] ??= { n: 0, copy: 0, sh: 0, rec: 0, inv: 0, flood: 0, changed: 0, inRegion: 0, held: 0, moved: 0 })
    g.n++; g.copy += v.copy; g.sh += v.sh; g.rec += v.rec; g.inv += v.inv; g.flood += v.flood; g.changed += changed; g.inRegion += inRegion; g.moved += dx || dy ? 1 : 0; g.held += s.set.actions[i]!.button === 1 ? 1 : 0 }
}
console.log("group              n  copy(mean)  shift  +recolourSameColour  +recolourFlood  +invert   px changed/1024  of them in region  moved  press")
for (const k of Object.keys(groups).sort()) { const g = groups[k]!
  console.log(k.padEnd(18), String(g.n).padStart(4), (g.copy / g.n).toExponential(2), (g.sh / g.copy).toFixed(3).padStart(7), (g.rec / g.copy).toFixed(3).padStart(12), (g.flood / g.copy).toFixed(3).padStart(14), (g.inv / g.copy).toFixed(3).padStart(12),
    (g.changed / g.n).toFixed(0).padStart(10), (g.inRegion / Math.max(1, g.changed)).toFixed(2).padStart(12), (g.moved / g.n).toFixed(2).padStart(8), (g.held / g.n).toFixed(2).padStart(6)) }
