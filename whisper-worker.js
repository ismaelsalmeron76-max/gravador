// Transcrição local e gratuita com Whisper (transformers.js). Roda no próprio computador.
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

env.allowLocalModels = false;
const MODELS = ['onnx-community/whisper-base', 'Xenova/whisper-base'];
const SR = 16000, WIN = 30;
// Frases que o Whisper costuma "inventar" em trechos sem fala.
const JUNK = /(legendas? pela comunidade|amara\.org|obrigad[oa] por assistir|inscreva-se no canal|^\W*$)/i;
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

function loud(a) { let s = 0; for (let i = 0; i < a.length; i += 8) s += a[i] * a[i]; return Math.sqrt(s / (a.length / 8)); }

self.onmessage = async (e) => {
  const audio = e.data.audio;
  try {
    const model = await load();
    self.postMessage({ type: 'ready' });
    const W = WIN * SR, n = Math.max(1, Math.ceil(audio.length / W));
    for (let i = 0; i < n; i++) {
      const part = audio.subarray(i * W, Math.min(audio.length, (i + 1) * W));
      let segs = [];
      if (part.length > SR / 2 && loud(part) > 0.004) {
        const out = await model(part, { language: 'portuguese', task: 'transcribe', return_timestamps: true });
        const chunks = out.chunks && out.chunks.length ? out.chunks : [{ timestamp: [0, null], text: out.text }];
        segs = chunks.map(c => ({ t: i * WIN + (c.timestamp?.[0] || 0), text: (c.text || '').trim() }))
                     .filter(s => s.text && !JUNK.test(s.text));
      }
      self.postMessage({ type: 'chunk', i, n, segs });
    }
    self.postMessage({ type: 'done' });
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};
