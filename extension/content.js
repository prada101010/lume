(() => {
  const DEFAULT_DEPTH = 4;
  const MIN_DEPTH = 1;
  const MAX_DEPTH = 8;
  const NS = 'http://www.w3.org/2000/svg';
  let depth = DEFAULT_DEPTH;
  let wasm = null;
  let enabled = true;
  let lastFen = '';
  let lastResult = null;
  let arrowGroup = null;
  let panel = null;
  let panelText = null;

  function clampDepth(value) {
    const n = Math.round(Number(value));
    if (!Number.isFinite(n)) return DEFAULT_DEPTH;
    return Math.min(MAX_DEPTH, Math.max(MIN_DEPTH, n));
  }

  function loadDepth() {
    return new Promise((resolve) => {
      try {
        chrome.storage.local.get({ arrowDepth: DEFAULT_DEPTH }, (items) => {
          resolve(clampDepth(items.arrowDepth));
        });
      } catch (_) {
        resolve(DEFAULT_DEPTH);
      }
    });
  }

  function getVisibleBoard() {
    const boards = Array.from(document.querySelectorAll('wc-chess-board, chess-board, #board, .board'));
    return boards.find((el) => el.offsetParent !== null && el.querySelectorAll('.piece').length >= 2)
      || boards.find((el) => el.querySelectorAll('.piece').length >= 2)
      || null;
  }

  function readBoard() {
    const boardEl = getVisibleBoard();
    if (!boardEl) return null;
    const pieces = new Map();
    for (const el of boardEl.querySelectorAll('.piece')) {
      let piece = null;
      let square = null;
      for (const cls of el.classList) {
        if (cls.length === 2 && (cls[0] === 'w' || cls[0] === 'b') && 'pnbrqk'.includes(cls[1])) piece = cls;
        if (/^square-\d{2}$/.test(cls)) square = cls;
      }
      if (!piece || !square) continue;
      const file = Number(square[7]);
      const rank = Number(square[8]);
      if (file >= 1 && file <= 8 && rank >= 1 && rank <= 8) pieces.set(`${file}${rank}`, piece);
    }
    if (pieces.size < 2) return null;
    const rows = [];
    for (let rank = 8; rank >= 1; rank--) {
      let row = '';
      let empty = 0;
      for (let file = 1; file <= 8; file++) {
        const piece = pieces.get(`${file}${rank}`);
        if (!piece) {
          empty++;
          continue;
        }
        if (empty) {
          row += empty;
          empty = 0;
        }
        const kind = piece[1];
        row += piece[0] === 'w' ? kind.toUpperCase() : kind;
      }
      if (empty) row += empty;
      rows.push(row);
    }
    const moveNodes = document.querySelectorAll('.node').length;
    const turn = moveNodes % 2 === 0 ? 'w' : 'b';
    let castling = '';
    if (pieces.get('51') === 'wk') {
      if (pieces.get('81') === 'wr') castling += 'K';
      if (pieces.get('11') === 'wr') castling += 'Q';
    }
    if (pieces.get('58') === 'bk') {
      if (pieces.get('88') === 'br') castling += 'k';
      if (pieces.get('18') === 'br') castling += 'q';
    }
    const fen = `${rows.join('/')} ${turn} ${castling || '-'} - 0 1`;
    const flipped = boardEl.classList.contains('flipped');
    return { boardEl, fen, flipped };
  }

  function ensurePanel() {
    if (panel && panel.isConnected) return panel;
    panel = document.createElement('div');
    panel.id = 'lume-overlay-panel';
    Object.assign(panel.style, {
      position: 'fixed',
      right: '10px',
      bottom: '10px',
      zIndex: '2147483647',
      padding: '6px 10px',
      borderRadius: '6px',
      background: 'rgba(20, 20, 20, 0.88)',
      color: '#d8ffe8',
      font: '12px/1.4 system-ui, sans-serif',
      cursor: 'pointer',
      userSelect: 'none',
      boxShadow: '0 2px 8px rgba(0,0,0,0.35)',
    });
    panelText = document.createElement('span');
    panel.appendChild(panelText);
    panel.addEventListener('click', () => {
      enabled = !enabled;
      if (!enabled) clearArrow();
      setPanel();
    });
    document.documentElement.appendChild(panel);
    return panel;
  }

  function setPanel(extra) {
    ensurePanel();
    if (!enabled) {
      panelText.textContent = 'Lume OFF (click)';
      return;
    }
    if (extra) {
      panelText.textContent = extra;
      return;
    }
    if (lastResult) {
      panelText.textContent = `Lume d${lastResult.depth} ${lastResult.best} ${formatScore(lastResult.score)}`;
    } else {
      panelText.textContent = wasm ? 'Lume ON' : 'Lume loading...';
    }
  }

  function formatScore(score) {
    const n = Number(score);
    if (Math.abs(n) >= 29000) {
      const plies = Math.max(1, 30000 - Math.abs(n));
      return `${n > 0 ? '+M' : '-M'}${Math.ceil(plies / 2)}`;
    }
    return `${n > 0 ? '+' : ''}${n} cp`;
  }

  function ensureArrowLayer() {
    let svg = document.getElementById('lume-arrow-layer');
    if (svg) return svg;
    svg = document.createElementNS(NS, 'svg');
    svg.id = 'lume-arrow-layer';
    Object.assign(svg.style, {
      position: 'fixed',
      left: '0',
      top: '0',
      width: '100vw',
      height: '100vh',
      pointerEvents: 'none',
      zIndex: '2147483647',
      overflow: 'visible',
    });
    document.documentElement.appendChild(svg);
    return svg;
  }

  function clearArrow() {
    if (arrowGroup) {
      arrowGroup.remove();
      arrowGroup = null;
    }
  }

  function squareCenter(square, rect, flipped) {
    const file = square.charCodeAt(0) - 97;
    const rank = Number(square[1]) - 1;
    const col = flipped ? 7 - file : file;
    const row = flipped ? rank : 7 - rank;
    const size = rect.width / 8;
    return {
      x: rect.left + (col + 0.5) * size,
      y: rect.top + (row + 0.5) * size,
      size,
    };
  }

  function drawArrow(boardEl, flipped, move) {
    clearArrow();
    if (!move || move.length < 4) return;
    const rect = boardEl.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 40) return;
    if (rect.right < 0 || rect.bottom < 0 || rect.left > window.innerWidth || rect.top > window.innerHeight) return;
    const from = squareCenter(move.slice(0, 2), rect, flipped);
    const to = squareCenter(move.slice(2, 4), rect, flipped);
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const len = Math.hypot(dx, dy);
    if (len < 1) return;
    const ux = dx / len;
    const uy = dy / len;
    const px = -uy;
    const py = ux;
    const headLen = Math.max(10, from.size * 0.46);
    const headWidth = headLen * 0.62;
    const lineEndX = to.x - ux * headLen * 0.72;
    const lineEndY = to.y - uy * headLen * 0.72;
    const baseX = to.x - ux * headLen;
    const baseY = to.y - uy * headLen;
    const svg = ensureArrowLayer();
    const g = document.createElementNS(NS, 'g');
    g.setAttribute('opacity', '0.88');
    const line = document.createElementNS(NS, 'line');
    line.setAttribute('x1', String(from.x));
    line.setAttribute('y1', String(from.y));
    line.setAttribute('x2', String(lineEndX));
    line.setAttribute('y2', String(lineEndY));
    line.setAttribute('stroke', '#2bff88');
    line.setAttribute('stroke-width', String(Math.max(4, from.size * 0.13)));
    line.setAttribute('stroke-linecap', 'round');
    const head = document.createElementNS(NS, 'polygon');
    const p1 = `${to.x},${to.y}`;
    const p2 = `${baseX + px * headWidth * 0.5},${baseY + py * headWidth * 0.5}`;
    const p3 = `${baseX - px * headWidth * 0.5},${baseY - py * headWidth * 0.5}`;
    head.setAttribute('points', `${p1} ${p2} ${p3}`);
    head.setAttribute('fill', '#2bff88');
    g.appendChild(line);
    g.appendChild(head);
    svg.appendChild(g);
    arrowGroup = g;
  }

  function runSearch(fen) {
    const bytes = new TextEncoder().encode(fen);
    const inputPtr = wasm.lume_input_ptr();
    new Uint8Array(wasm.memory.buffer, inputPtr, bytes.length).set(bytes);
    const outLen = wasm.lume_search(bytes.length, depth);
    const outPtr = wasm.lume_output_ptr();
    return new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, outPtr, outLen));
  }

  function tick() {
    const state = readBoard();
    if (!state) {
      lastFen = '';
      lastResult = null;
      clearArrow();
      setPanel('Lume: waiting for board');
      return;
    }
    if (!wasm) {
      setPanel('Lume loading...');
      return;
    }
    if (state.fen !== lastFen) {
      lastFen = state.fen;
      const text = runSearch(state.fen);
      const parts = text.split('|');
      if (parts[0] === 'error' || parts[0] === 'none') {
        lastResult = null;
      } else {
        lastResult = { best: parts[0], score: parts[1], depth: parts[2], pv: parts[3] || '' };
      }
      setPanel();
    }
    if (enabled && lastResult) {
      drawArrow(state.boardEl, state.flipped, lastResult.best);
      setPanel();
    } else {
      clearArrow();
      setPanel();
    }
  }

  async function init() {
    setPanel('Lume loading...');
    depth = await loadDepth();
    if (chrome.storage && chrome.storage.onChanged) {
      chrome.storage.onChanged.addListener((changes, area) => {
        if (area !== 'local' || !changes.arrowDepth) return;
        depth = clampDepth(changes.arrowDepth.newValue);
        lastFen = '';
        lastResult = null;
        clearArrow();
        setPanel();
        tick();
      });
    }
    try {
      const response = await fetch(chrome.runtime.getURL('lume.wasm'));
      const bytes = await response.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      wasm = instance.exports;
      tick();
    } catch (err) {
      setPanel(`Lume WASM error: ${err}`);
    }
  }

  setInterval(tick, 400);
  window.addEventListener('resize', tick);
  window.addEventListener('scroll', tick, true);
  init();
})();
