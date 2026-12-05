// Exports close-up transitions for an offline fitting rig (analysis only): for each transition the copy-last close-up,
// the close-up after an oracle shift (true cursor displacement, periphery fill, arrow redrawn), the target, the action
// and privileged labels. Train: prober-driven worlds of the rig's own seeds. Test: the fresh-world set.
import { createCanvas } from "@napi-rs/canvas"
import { writeFileSync } from "node:fs"
import { FOVEA, PERIPHERY, WORLD, type Action, type Observation } from "@blanktab/interface"
import { buildFreshSet, createProber, freshEventOf, FRESH_EVENTS } from "@blanktab/harness/fresh"
import { createRng } from "@blanktab/tensor"
import { ROOM_KINDS, createWorld, hashSeed } from "@blanktab/world"
const FW = FOVEA.width, FH = FOVEA.height
const down = (img: Float32Array | Uint8Array) => { const out = new Float32Array(768)
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let c = 0; c < 3; c++) { const at = (yy: number, xx: number) => img[(yy * FW + xx) * 3 + c]!
    out[(y * 16 + x) * 3 + c] = (at(2 * y, 2 * x) + at(2 * y, 2 * x + 1) + at(2 * y + 1, 2 * x) + at(2 * y + 1, 2 * x + 1)) / (4 * 255) }
  return out }
const px = (o: Observation) => ({ x: Math.round(o.cursor.x * WORLD.width), y: Math.round(o.cursor.y * WORLD.height) })
const inArrow = (x: number, y: number) => { const pts = [[16, 16], [16, 26], [19, 23], [22, 23]] as const; let inside = false; const X = x + 0.5, Y = y + 0.5
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) { const [xi, yi] = pts[i]!, [xj, yj] = pts[j]!
    if ((yi > Y) !== (yj > Y) && X < ((xj - xi) * (Y - yi)) / (yj - yi) + xi) inside = !inside }
  return inside }
const nearArrow = (x: number, y: number) => { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) if (inArrow(x + a, y + b)) return true; return false }
function shift(o: Observation, dx: number, dy: number): Float32Array {
  const c = px(o), out = new Float32Array(FW * FH * 3)
  for (let fy = 0; fy < FH; fy++) for (let fx = 0; fx < FW; fx++) { const ox = fx + dx, oy = fy + dy, wx = c.x + dx - FW / 2 + fx, wy = c.y + dy - FH / 2 + fy, o3 = (fy * FW + fx) * 3
    if (inArrow(fx, fy)) continue
    if (ox >= 0 && ox < FW && oy >= 0 && oy < FH && !nearArrow(ox, oy)) for (let k = 0; k < 3; k++) out[o3 + k] = o.fovea[(oy * FW + ox) * 3 + k]!
    else if (wx >= 0 && wx < WORLD.width && wy >= 0 && wy < WORLD.height) { const p = (Math.floor(wy / 4) * PERIPHERY.width + Math.floor(wx / 4)) * 3; for (let k = 0; k < 3; k++) out[o3 + k] = o.periphery[p + k]! } }
  return out }
type Row = { a: Observation; b: Observation; act: Action; event: string; room: string }
function write(name: string, rows: Row[]) {
  const n = rows.length, X = new Float32Array(n * 768 * 3), M = new Float32Array(n * 8)
  rows.forEach((r, i) => { const ca = px(r.a), cb = px(r.b), dx = cb.x - ca.x, dy = cb.y - ca.y
    X.set(down(r.a.fovea), i * 2304); X.set(down(shift(r.a, dx, dy)), i * 2304 + 768); X.set(down(r.b.fovea), i * 2304 + 1536)
    M.set([r.act.button, r.a.buttonHeld ? 1 : 0, r.b.buttonHeld ? 1 : 0, FRESH_EVENTS.indexOf(r.event as never), ROOM_KINDS.indexOf(r.room as never), dx, dy, r.act.move], i * 8) })
  writeFileSync(`.local/06b3/rig-${name}-x.f32`, Buffer.from(X.buffer)); writeFileSync(`.local/06b3/rig-${name}-m.f32`, Buffer.from(M.buffer))
  console.log(name, n, "rows")
}
// test: the fresh set (the room is the one in front at the start of the trajectory)
const test: Row[] = []
for (const s of buildFreshSet(() => createCanvas(320, 200) as never)) for (let i = 0; i < s.events.length; i++) test.push({ a: s.set.obs[i]!, b: s.set.obs[i + 1]!, act: s.set.actions[i]!, event: s.events[i]!, room: s.room })
write("test", test)
// train: 640 prober trajectories of 40 steps in worlds of the rig's own seeds
const train: Row[] = []
for (let k = 0; k < 640; k++) {
  const seed = hashSeed(0, `rig/train/${k}`), world = createWorld({ seed, canvas: createCanvas(320, 200) as never })
  const room = ROOM_KINDS.filter(r => world.rooms().includes(r))[k % world.rooms().length]!
  world.bringToFront(room, "harness"); world.drainTrace()
  const rnd = createRng(hashSeed(seed, "actions")), prober = createProber(world, rnd)
  let before = world.observe()
  for (let i = 0; i < 40; i++) { const act = prober.next(before.buttonHeld); world.act(act); const after = world.observe()
    const e = freshEventOf(world.drainTrace(), before, after); prober.sawEvent(e); train.push({ a: before, b: after, act, event: e, room }); before = after }
}
write("train", train)
console.log("events", FRESH_EVENTS.join(","), "rooms", ROOM_KINDS.join(","))
