import { FOVEA, PERIPHERY, PRED_FOVEA, PRED_PERIPHERY } from "@blanktab/interface"
import { add, conv2d, gatherRows, matmul, mul, scale, sigmoid, sub, createRng, gruCell, leakyRelu, linear, relu, reshape, tanh, tensor, zeros } from "@blanktab/tensor"
import type { Backend, GruParams, Tensor } from "@blanktab/tensor"
import { ACTION_DIM, SURROUND, SURROUND_CELLS, SURROUND_MARGIN, X_OVERLAY } from "./encode"
import { SHIFT_TAPS, createFoveaShift } from "./shift"

export { SHIFT_TAPS }

export interface Widths { conv1: number; conv2: number; enc: number; hidden: number }
/** WebGPU widths (spec §5.5). */
export const GPU_WIDTHS: Widths = { conv1: 16, conv2: 32, enc: 128, hidden: 256 }
/** CPU fallback: half width. */
export const CPU_WIDTHS: Widths = { conv1: 8, conv2: 16, enc: 64, hidden: 128 }
/**
 * Optional mechanisms of the predictor (Plan 06a1). Each is off unless asked for; a model with none of them is exactly
 * the model from before. Neither adds a parameter, so the parameter list (the checkpoint format) is the same with them.
 */
export interface ModelOptions {
  /** The fovea shift draws on the fovea's surround: predict's base must carry `surround`. */
  foveaSurround?: boolean
  /** The gain on the fovea shift's learned kernel logits; absent or 1: none (createFoveaShift). */
  shiftGain?: number
}

/**
 * Indices in Model.params of the first layer's filters (spec §5.1, the harness's meta.filters): periphery conv1 w
 * [conv1, 75] and b [conv1, 1], then fovea conv1 w [conv1, 27] and b [conv1, 1]. 104·conv1 values in all.
 */
export const FIRST_LAYER_PARAMS: readonly number[] = Object.freeze([0, 1, 6, 7])

/**
 * The learner's network. `core`, `heads` and `predict` build autograd graph nodes (every parameter
 * requires grad), so a training step frees them with `disposeGraph`; acting/inference must run inside
 * `noGrad(() => composite(...))` (or dispose every result), per packages/tensor/README.md.
 */
export interface Model {
  /**
   * Every trainable tensor, in creation order. This order is the checkpoint format: a saved state is
   * these tensors' data in this order, so never reorder, insert or remove parameters without a format bump.
   */
  readonly params: readonly Tensor[]
  /** The predictor's zero-initialised residual output layers (headP w/b, headF w/b): the last four of `params`. */
  readonly outputParams: readonly Tensor[]
  /** EXPERIMENT (06b1): extra parameters trained at the output layers' rate. */
  readonly xSlowParams?: readonly Tensor[]
  /**
   * Every parameter that starts at zero and expresses deviation from copy-last: the shift gate, then outputParams.
   * The learner's residualDecay pulls these back toward zero.
   */
  readonly residualParams: readonly Tensor[]
  readonly paramCount: number
  readonly widths: Widths
  /**
   * Encode the observation and advance the GRU: returns h' [1,hidden].
   * Inputs: periphery [3,50,80] and fovea [3,32,32] (CHW, 0..1, see obsToInputs), proprio [1,3]; h [1,hidden].
   */
  core(inp: { periphery: Tensor; fovea: Tensor; proprio: Tensor }, h: Tensor): Tensor
  /** Policy logits [1,76] (the four action factors concatenated, see ACTION_DIM) and value [1,1]. */
  heads(h: Tensor): { logits: Tensor; value: Tensor }
  /**
   * Residual next-frame prediction conditioned on the chosen action one-hot [1,76]: for each output,
   * base + tanh(linear(z)) with z = leakyRelu(linear(h) + linear(action)), where `base` is the current frame's
   * targets (targetsFromObs of the observation the core just saw): periphery [1,3000], fovea [1,768] (HWC, 0..1). The fovea also gets an action-conditioned
   * translation of its base: + g(a)·(shift(base; kx(a) ⊗ ky(a)) − base), see ./shift.ts. The output layers and the gate
   * g start at zero, so a fresh model predicts exactly copy-last (no change) and learns only the change.
   * With options.foveaSurround, `base.surround` [1, SURROUND] (the fovea's surround, encode.ts) is required and the
   * translation draws on it.
   */
  predict(h: Tensor, action: Tensor, base: { periphery: Tensor; fovea: Tensor; surround?: Tensor }): { periphery: Tensor; fovea: Tensor }
  /** [1,hidden] zeros, caller-owned. */
  zeroState(): Tensor
  /** Frees every parameter (and any gradient on it). The model must not be used afterwards. */
  dispose(): void
}

const PROPRIO = 3
const outDim = (n: number, k: number, s: number, p: number) => Math.floor((n + 2 * p - k) / s) + 1
const PRED_P = PRED_PERIPHERY.width * PRED_PERIPHERY.height * PRED_PERIPHERY.channels
const PRED_F = PRED_FOVEA.width * PRED_FOVEA.height * PRED_FOVEA.channels

/**
 * Builds the model with every weight drawn from `seed`, or, given `initial` (a checkpoint's parameter values in
 * Model.params order), with copies of those values. A checkpoint that does not fit these widths throws RangeError
 * and leaks nothing.
 */
export function createModel(backend: Backend, seed: number, widths: Widths, initial?: readonly Float32Array[], options: ModelOptions = {}): Model {
  const params: Tensor[] = []
  let model: Model | undefined
  try {
    model = buildModel(backend, seed, widths, initial, params, options)
    if (initial && initial.length !== params.length) throw new RangeError(`createModel: ${initial.length} saved parameters, the model has ${params.length}`)
    return model
  } catch (e) {
    // A built model owns constants as well as params: dispose it whole. A partial build owns only params so far.
    if (model) model.dispose()
    else for (const t of params) t.dispose()
    throw e
  }
}

function buildModel(backend: Backend, seed: number, widths: Widths, initial: readonly Float32Array[] | undefined, params: Tensor[], options: ModelOptions): Model {
  const { conv1, conv2, enc, hidden } = widths
  const rng = createRng(seed)
  /** The saved values for the next parameter (a copy is uploaded), or null when drawing fresh weights. */
  const saved = (shape: number[]): Float32Array | null => {
    if (!initial) return null
    const i = params.length
    const n = shape.reduce((a, d) => a * d, 1)
    const v = initial[i]
    if (!v || v.length !== n) throw new RangeError(`createModel: saved parameter ${i} has ${v?.length ?? "no"} values, shape [${shape.join(",")}] needs ${n}`)
    return v
  }
  /** Trainable, uniform in ±1/sqrt(fanIn), drawn in creation order. */
  const p = (shape: number[], fanIn: number): Tensor => {
    const lim = 1 / Math.sqrt(fanIn)
    const n = shape.reduce((a, d) => a * d, 1)
    const data = saved(shape) ?? Float32Array.from({ length: n }, () => (2 * rng() - 1) * lim)
    const t = tensor(data, shape, { requiresGrad: true, backend })
    params.push(t)
    return t
  }
  /** Trainable, all zeros; draws nothing from the rng. */
  const p0 = (shape: number[]): Tensor => {
    const v = saved(shape)
    const t = v ? tensor(v, shape, { requiresGrad: true, backend }) : zeros(shape, { requiresGrad: true, backend })
    params.push(t)
    return t
  }
  const dense = (i: number, o: number) => ({ w: p([i, o], i), b: p([o], i) })
  const conv = (ci: number, co: number, k: number) => ({ w: p([co, ci * k * k], ci * k * k), b: p([co, 1], ci * k * k) })

  // Periphery: 50x80 -> 25x40 -> 13x20. Fovea: 32x32 -> 16x16 -> 8x8.
  const pH = outDim(outDim(PERIPHERY.height, 5, 2, 2), 3, 2, 1)
  const pW = outDim(outDim(PERIPHERY.width, 5, 2, 2), 3, 2, 1)
  const fH = outDim(outDim(FOVEA.height, 3, 2, 1), 3, 2, 1)
  const fW = outDim(outDim(FOVEA.width, 3, 2, 1), 3, 2, 1)
  const pc1 = conv(3, conv1, 5)
  const pc2 = conv(conv1, conv2, 3)
  const pLin = dense(conv2 * pH * pW, enc)
  const fc1 = conv(3, conv1, 3)
  const fc2 = conv(conv1, conv2, 3)
  const fLin = dense(conv2 * fH * fW, enc)
  const proprioLin = dense(PROPRIO, enc)
  const g = (i: number, o: number) => ({ w: p([i, o], o), u: p([o, o], o), b: p([o], o) })
  const [gz, gr, gh] = [g(enc, hidden), g(enc, hidden), g(enc, hidden)]
  const gru: GruParams = { wz: gz.w, uz: gz.u, bz: gz.b, wr: gr.w, ur: gr.u, br: gr.b, wh: gh.w, uh: gh.u, bh: gh.b }
  const headPolicy = dense(hidden, ACTION_DIM)
  const headValue = dense(hidden, 1)
  // The fovea-shift prior (./shift.ts): action -> kernel logits per axis and gate, all zero-initialised.
  const shiftX = p0([ACTION_DIM, SHIFT_TAPS])
  const shiftY = p0([ACTION_DIM, SHIFT_TAPS])
  const shiftGate = p0([ACTION_DIM, 1])
  const predH = dense(hidden, enc)
  const predA = dense(ACTION_DIM, enc)
  const LOCAL = typeof process !== "undefined" ? Number(process.env.X_LOCAL ?? 0) : 0
  const FH = PRED_FOVEA.height, FW = PRED_FOVEA.width
  const local = LOCAL > 0 ? {
    c1: conv(3, LOCAL, 3), pos: p0([LOCAL, FH * FW]), z1: { w: p([enc, LOCAL], enc) },
    c2: conv(LOCAL, LOCAL, 3), z2: { w: p([enc, LOCAL], enc) },
    out: { w: p0([3, LOCAL]), b: p0([3, 1]) },
  } : null
  // EXPERIMENT (diag/06b1-experiments): X_LOCAL_CENTRE=1 also gives the local head the colour under the cursor (the
  // close-up cell just up-left of the arrow's tip, after the shift) as part of the first layer's per-channel bias, so
  // a unit can compare each cell with what the cursor is on.
  const CENTRE = local !== null && typeof process !== "undefined" && Number(process.env.X_LOCAL_CENTRE ?? 0) > 0
  // EXPERIMENT (06b1 round 3, stability): X_LOCAL_CENTRE_INIT0 starts those weights at zero; X_LOCAL_SLOW=out|all trains
  // the local head's last layer, or all of it, at the output layers' slower rate; X_LOCAL_ZSCALE=c feeds it c*z.
  const xenv = (k: string): string => (typeof process !== "undefined" ? process.env[k] ?? "" : "")
  const centreW = CENTRE ? (xenv("X_LOCAL_CENTRE_INIT0") ? p0([3, LOCAL]) : p([3, LOCAL], 3)) : null
  const ZSCALE = xenv("X_LOCAL_ZSCALE") ? Number(xenv("X_LOCAL_ZSCALE")) : 1
  const localSlow: Tensor[] = !local ? [] : xenv("X_LOCAL_SLOW") === "out" ? [local.out.w, local.out.b]
    : xenv("X_LOCAL_SLOW") === "all" ? [local.c1.w, local.c1.b, local.pos, local.z1.w, local.c2.w, local.c2.b, local.z2.w, local.out.w, local.out.b, ...(centreW ? [centreW] : [])] : []
  const centreIdx = Int32Array.from([0, 1, 2], k => ((FH / 2 - 1) * FW + (FW / 2 - 1)) * 3 + k)
  // EXPERIMENT (06c1, X_OVERLAY=1): a learned mask over the close-up's cells for what stays put when the view shifts
  // (the cursor's arrow sits at the same place in every close-up). Where the mask is on, the shift's source takes the
  // wide view's content instead of the close-up's (so the arrow is not dragged along), and the prediction keeps the
  // close-up's own cell (so the arrow stays). The mask starts near zero (sigmoid(-4)): the predictor starts at the shift.
  const overlayM = X_OVERLAY ? (() => { const t = tensor(saved([FH * FW, 1]) ?? new Float32Array(FH * FW).fill(-4), [FH * FW, 1], { requiresGrad: true, backend }); params.push(t); return t })() : null
  const cellOf = Int32Array.from({ length: PRED_F }, (_, i) => Math.floor(i / 3))
  const idxMain = Int32Array.from({ length: SURROUND_CELLS }, (_, i) => i)
  const idxUnder = Int32Array.from({ length: PRED_F }, (_, i) => SURROUND_CELLS + i)
  // Residual output layers, zero-initialised (weights and biases): the predictor starts at copy-last.
  const headP = { w: p0([enc, PRED_P]), b: p0([PRED_P]) }
  const headF = { w: p0([enc, PRED_F]), b: p0([PRED_F]) }

  // EXPERIMENT (diag/06b-experiments): X_LOCAL=C adds a local output head for the close-up. Two 3x3 convolutions of C
  // channels over the close-up as the shift left it, then a 1x1 convolution to a residual (zero-initialised, so a newborn
  // still predicts copy-last). What the hands did and the state reach it as each layer's per-channel bias (from z); a
  // learned per-position bias on the first layer lets it tell the centre, where the cursor is, from the rim.
  // HWC [1,768] <-> CHW [3,16,16] as row gathers.
  const toChw = new Int32Array(PRED_F), toHwc = new Int32Array(PRED_F)
  for (let y = 0; y < FH; y++) for (let x = 0; x < FW; x++) for (let c = 0; c < 3; c++) {
    const hwc = (y * FW + x) * 3 + c, chw = c * FH * FW + y * FW + x
    toChw[chw] = hwc
    toHwc[hwc] = chw
  }
  const localTerm = (z0: Tensor, shifted: Tensor): Tensor => {
    const L = local!
    const z = ZSCALE === 1 ? z0 : scale(z0, ZSCALE)
    const img = reshape(gatherRows(reshape(shifted, [PRED_F, 1]), toChw), [3, FH, FW])
    const b1z = add(reshape(matmul(z, L.z1.w), [LOCAL, 1]), L.c1.b)
    const b1 = centreW ? add(b1z, reshape(matmul(reshape(gatherRows(reshape(shifted, [PRED_F, 1]), centreIdx), [1, 3]), centreW), [LOCAL, 1])) : b1z
    const a1 = relu(add(conv2d(img, L.c1.w, b1, { kh: 3, kw: 3, stride: 1, pad: 1 }), reshape(L.pos, [LOCAL, FH, FW])))
    const b2 = add(reshape(matmul(z, L.z2.w), [LOCAL, 1]), L.c2.b)
    const a2 = relu(conv2d(a1, L.c2.w, b2, { kh: 3, kw: 3, stride: 1, pad: 1 }))
    const o = add(matmul(L.out.w, reshape(a2, [LOCAL, FH * FW])), L.out.b) // [3, H*W], CHW order
    return tanh(reshape(gatherRows(reshape(o, [PRED_F, 1]), toHwc), [1, PRED_F]))
  }

  // The fovea-shift operator's constants (caller-owned): freed in dispose, or by createModel if this build fails later.
  const shift = createFoveaShift(backend, { surround: options.foveaSurround === true, gain: options.shiftGain ?? 1 })
  const shiftParams = { x: shiftX, y: shiftY, gate: shiftGate }

  return {
    params,
    outputParams: [headP.w, headP.b, headF.w, headF.b],
    xSlowParams: localSlow,
    residualParams: [shiftGate, headP.w, headP.b, headF.w, headF.b],
    paramCount: params.reduce((a, t) => a + t.size, 0),
    widths,

    core(inp, h) {
      const ep1 = relu(conv2d(inp.periphery, pc1.w, pc1.b, { kh: 5, kw: 5, stride: 2, pad: 2 }))
      const ep2 = relu(conv2d(ep1, pc2.w, pc2.b, { kh: 3, kw: 3, stride: 2, pad: 1 }))
      const ep = linear(reshape(ep2, [1, -1]), pLin.w, pLin.b)
      const ef1 = relu(conv2d(inp.fovea, fc1.w, fc1.b, { kh: 3, kw: 3, stride: 2, pad: 1 }))
      const ef2 = relu(conv2d(ef1, fc2.w, fc2.b, { kh: 3, kw: 3, stride: 2, pad: 1 }))
      const ef = linear(reshape(ef2, [1, -1]), fLin.w, fLin.b)
      const coreIn = add(add(ep, ef), linear(inp.proprio, proprioLin.w, proprioLin.b))
      return gruCell(coreIn, h, gru)
    },

    heads(h) {
      return { logits: linear(h, headPolicy.w, headPolicy.b), value: linear(h, headValue.w, headValue.b) }
    },

    predict(h, action, base) {
      // Leaky (decision 0015 §2): with plain ReLU every z unit died once there was nothing for it to learn, and the
      // gradient into the output layers stayed exactly 0 for the rest of the life.
      const z = leakyRelu(add(linear(h, predH.w, predH.b), linear(action, predA.w, predA.b)))
      if (options.foveaSurround && !base.surround) throw new Error("model: predict needs base.surround (options.foveaSurround)")
      // Without the option the shift gets no context: its term is then exactly the one from before Plan 06a1.
      const ctx = options.foveaSurround ? { surround: base.surround! } : undefined
      let shifted: Tensor
      if (overlayM) {
        const sAll = reshape(base.surround!, [SURROUND_CELLS + PRED_F, 1])
        const sur = reshape(gatherRows(sAll, idxMain), [1, SURROUND_CELLS]), under = reshape(gatherRows(sAll, idxUnder), [1, PRED_F])
        const M = reshape(gatherRows(sigmoid(overlayM), cellOf), [1, PRED_F])
        const src = add(base.fovea, mul(M, sub(under, base.fovea)))
        // The shift is linear in its source: translating the surround with src in its middle is translating the surround
        // as it is, plus translating (src - base) with zero fill.
        const moved = add(src, add(shift.term(action, base.fovea, shiftParams, { surround: sur }), shift.term(action, sub(src, base.fovea), shiftParams)))
        shifted = add(moved, mul(M, sub(base.fovea, moved)))
      } else shifted = add(base.fovea, shift.term(action, base.fovea, shiftParams, ctx))
      const fovea = add(shifted, tanh(linear(z, headF.w, headF.b)))
      return {
        periphery: add(base.periphery, tanh(linear(z, headP.w, headP.b))),
        fovea: local ? add(fovea, localTerm(z, shifted)) : fovea,
      }
    },

    zeroState() {
      return zeros([1, hidden], { backend })
    },

    dispose() {
      shift.dispose()
      for (const t of params) {
        t.grad?.dispose()
        t.grad = null
        t.dispose()
      }
    },
  }
}
