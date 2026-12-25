let wasm = null;
const fenEl = document.getElementById('fen');
const depthEl = document.getElementById('depth');
const outEl = document.getElementById('out');
const goEl = document.getElementById('go');
const DEFAULT_DEPTH = 4;
const MIN_DEPTH = 1;
const MAX_DEPTH = 8;

function clampDepth(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_DEPTH;
  return Math.min(MAX_DEPTH, Math.max(MIN_DEPTH, n));
}

function saveDepth() {
  const depth = clampDepth(depthEl.value);
  depthEl.value = String(depth);
  chrome.storage.local.set({ arrowDepth: depth });
  return depth;
}

function decode(bytes) {
  return new TextDecoder().decode(bytes);
}

function formatScore(score) {
  const n = Number(score);
  if (Math.abs(n) >= 29000) {
    const plies = Math.max(1, 30000 - Math.abs(n));
    const moves = Math.ceil(plies / 2);
    return (n > 0 ? '+M' : '-M') + moves;
  }
  return (n > 0 ? '+' : '') + n + ' cp';
}

async function loadWasm() {
  const response = await fetch('lume.wasm');
  const bytes = await response.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports;
  outEl.textContent = 'Ready.';
}

function analyze() {
  if (!wasm) return;
  const fen = new TextEncoder().encode(fenEl.value.trim());
  const inputPtr = wasm.lume_input_ptr();
  new Uint8Array(wasm.memory.buffer, inputPtr, fen.length).set(fen);
  const searchDepth = saveDepth();
  const outLen = wasm.lume_search(fen.length, searchDepth);
  const ptr = wasm.lume_output_ptr();
  const text = decode(new Uint8Array(wasm.memory.buffer, ptr, outLen || wasm.lume_output_len()));
  const parts = text.split('|');
  if (parts[0] === 'error') {
    outEl.textContent = 'Error: ' + parts.slice(1).join('|');
    return;
  }
  const [best, score, depth, pv] = parts;
  outEl.textContent =
    (best === 'none' ? 'No legal moves' : 'bestmove ' + best) +
    '\nscore ' + formatScore(score) +
    '  depth ' + depth +
    (pv ? '\npv ' + pv : '');
}

goEl.addEventListener('click', analyze);
depthEl.addEventListener('change', saveDepth);
chrome.storage.local.get({ arrowDepth: DEFAULT_DEPTH }, (items) => {
  depthEl.value = String(clampDepth(items.arrowDepth));
});
loadWasm().catch((err) => {
  outEl.textContent = 'WASM load error: ' + err;
});
