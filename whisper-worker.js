// Transcrição local e gratuita com Whisper (transformers.js). Roda no próprio computador.
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

env.allowLocalModels = false;
const MODELS = ['onnx-community/whisper-base', 'Xenova/whisper-base'];
const SR = 16000;
// Frases que o Whisper costuma "inventar" em trechos sem fala.
const JUNK = /(legendas? pela comunidade|amara\.org|obrigad[oa] por assistir|inscreva-se no canal|^\W*$|^\W*\w{0,2}\W*$)/i;
let asr = null;

async function load() {
  if (asr) return asr;
  let lastErr;
  for (const id of MODELS) {
    try {
      asr = await pipeline('automatic-speech-recognition', id, {
        dtype: 'q8', device: 'wasm',
        progress_callback: p => { if (p.status === 'progress') self.postMessage({ type: 'load', file: p.file, progress: p.progress }); }
      });
      return asr;
    } catch (e) { lastErr = e; }
  }
  throw lastErr;
}

// Acha os trechos com fala (pelo volume), para transcrever cada um separado e não perder nada.
function speechSegments(a) {
  const F = Math.round(SR * 0.03), n = Math.floor(a.length / F), rms = new Float32Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (let j = i * F; j < (i + 1) * F; j++) s += a[j] * a[j]; rms[i] = Math.sqrt(s / F); }
  const sorted = Array.from(rms).sort((x, y) => x - y);
  const floor = sorted[Math.floor(n * 0.2)] || 0;
  const thr = Math.max(0.006, floor * 3);
  const segs = []; let st = -1, lastOn = -1;
  const gap = Math.round(1.5 / 0.03);
  for (let i = 0; i < n; i++) {
    if (rms[i] > thr) { if (st < 0) st = i; lastOn = i; }
    else if (st >= 0 && i - lastOn > gap) { segs.push([st, lastOn]); st = -1; }
  }
  if (st >= 0) segs.push([st, lastOn]);
  const pad = Math.round(0.3 / 0.03), MAX = Math.round(25 / 0.03), out = [];
  for (let [s, e] of segs) {
    s = Math.max(0, s - pad); e = Math.min(n - 1, e + pad);
    if (e - s < Math.round(0.4 / 0.03)) continue;
    for (let k = s; k <= e; k += MAX) out.push([k * F, Math.min((Math.min(k + MAX, e + 1)) * F, a.length)]);
  }
  return out;
}

self.onmessage = async (e) => {
  const audio = e.data.audio;
  try {
    const model = await load();
    self.postMessage({ type: 'ready' });
    const parts = speechSegments(audio);
    const n = Math.max(1, parts.length);
    if (!parts.length) self.postMessage({ type: 'chunk', i: 0, n: 1, segs: [] });
    for (let i = 0; i < parts.length; i++) {
      const [a, b] = parts[i];
      const out = await model(audio.subarray(a, b), { language: 'portuguese', task: 'transcribe' });
      const text = (out.text || '').trim();
      const segs = text && !JUNK.test(text) ? [{ t: a / SR, text }] : [];
      self.postMessage({ type: 'chunk', i, n, segs });
    }
    self.postMessage({ type: 'done', parts: parts.length });
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};
