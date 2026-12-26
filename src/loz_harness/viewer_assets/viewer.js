/*
 * viewer.js — The Learning of Zelda replay viewer.
 * Streams lossless palette-XOR-zlib 60 FPS NES frames from the Python harness server and
 * synchronizes frame-exact Cortex decisions/thoughts, Hippocampus memory writes, and
 * Intent overlays alongside the live NES controller HUD.
 */
(function () {
  'use strict';
  const W = 256, H = 240, PIXELS = W * H;
  let FPS = 60.0988;
  const $ = (id) => document.getElementById(id);
  const ui = {
    pick: $('pick'), file: $('file'), title: $('title'), badge: $('badge'), canvas: $('game'), drop: $('drop'),
    stage: $('stage'), restart: $('restart'), back: $('back'), play: $('play'), frame: $('frame'), decision: $('decision'),
    speed: $('speed'), mute: $('mute'), volume: $('volume'), clock: $('clock'), keys: $('keys'), seek: $('seek'),
    pos: $('pos'), state: $('state'), note: $('note'), meta: $('meta'),
    toggleTrace: $('toggle-trace'), overlayWrap: $('overlay-wrap'), intentOverlay: $('intent-overlay'),
    tracePane: $('trace-pane'), traceFeed: $('trace-feed'), traceCount: $('trace-count'),
    traceFilters: $('trace-filters'), activeIntent: $('active-intent'),
    nodeCortex: $('node-cortex'), nodeHip: $('node-hip'), nodeCereb: $('node-cereb'),
    subCortex: $('sub-cortex'), subHip: $('sub-hip'), subCereb: $('sub-cereb'),
  };
  const ctx = ui.canvas.getContext('2d');
  const offCanvas = document.createElement('canvas');
  offCanvas.width = W;
  offCanvas.height = H;
  const offCtx = offCanvas.getContext('2d');
  const imgData = offCtx.createImageData(W, H);
  const imgU32 = new Uint32Array(imgData.data.buffer);

  // NES controller bitmasks (matching loz_harness.constants)
  const BTN_SPECS = [
    [0x10, '↑', 'UP'], [0x40, '←', 'LEFT'], [0x20, '↓', 'DOWN'], [0x80, '→', 'RIGHT'],
    [0x02, 'B', 'B'], [0x01, 'A', 'A'], [0x08, 'ST', 'START'],
  ];
  ui.keys.innerHTML = BTN_SPECS.map(([bit, txt, name], i) =>
    `${i === 4 ? '<i></i>' : ''}<kbd data-bit="${bit}" title="${name}">${txt}</kbd>`
  ).join('');
  const keyEls = [...ui.keys.querySelectorAll('kbd')].map((el) => [Number(el.dataset.bit), el]);

  const KIND_NAMES = ['init', 'play', 'menu', 'skip'];

  let catalog = [];
  let T = null;              // transcript JSON
  let framesIdx = null;      // Uint8Array(numFrames * 256 * 240)
  let paletteU32 = null;     // Uint32Array(K) ABGR little-endian
  let framesMeta = [];       // array of 16-element int arrays
  let numFrames = 0;
  let curFrame = 0;
  let playing = false;
  let speed = 1;
  let acc = 0, lastTs = null;

  // ---- WebAudio NES APU playback state ----
  let audioCtx = null;
  let gainNode = null;
  let audioWavBytes = null;  // ArrayBuffer fetched from /api/playback/<pid>/audio.wav
  let audioBuffer = null;    // decoded AudioBuffer
  let audioSource = null;    // active AudioBufferSourceNode while playing
  let muted = false;
  let volume = 0.6;

  function ensureAudioContext() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      audioCtx = new AC();
      gainNode = audioCtx.createGain();
      gainNode.gain.value = muted ? 0 : volume;
      gainNode.connect(audioCtx.destination);
    }
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    return audioCtx;
  }

  function stopAudio() {
    if (audioSource) {
      try { audioSource.onended = null; audioSource.stop(); audioSource.disconnect(); } catch (_) {}
      audioSource = null;
    }
  }

  async function startAudioAt(frame) {
    stopAudio();
    if (!playing || muted || !audioWavBytes) return;
    const ctxAudio = ensureAudioContext();
    if (!ctxAudio) return;
    if (!audioBuffer) {
      try {
        audioBuffer = await ctxAudio.decodeAudioData(audioWavBytes.slice(0));
      } catch (_) {
        return;
      }
      if (!playing || muted) return;
    }
    const offset = Math.max(0, Math.min(audioBuffer.duration - 0.005, frame / FPS));
    if (offset >= audioBuffer.duration - 0.01) return;
    const src = ctxAudio.createBufferSource();
    src.buffer = audioBuffer;
    src.playbackRate.value = speed;
    src.connect(gainNode);
    src.start(0, offset);
    audioSource = src;
  }

  function updateAudioUi() {
    const hasAudio = !!audioWavBytes;
    ui.mute.disabled = !hasAudio;
    ui.volume.disabled = !hasAudio;
    ui.mute.textContent = muted ? '🔇' : '🔊';
    ui.mute.classList.toggle('muted', muted);
    if (gainNode && audioCtx) {
      gainNode.gain.setValueAtTime(muted ? 0 : volume, audioCtx.currentTime);
    }
  }

  // ---- Telemetry state (Cortex + Hippocampus observability stream) ----
  let traceEvents = [];
  let traceFilter = 'all';
  let traceOpen = true;
  let renderedIdx = 0;
  let lastSyncFrame = -1;
  let autoScroll = true;
  let curIntent = null;
  let lastCortexFrame = -999;
  let lastHipFrame = -999;
  let lastCortexTrigger = 'idle';
  let lastHipSummary = 'OW (7,7)';

  function note(text, kind) { ui.note.textContent = text || ''; ui.note.className = kind || ''; }
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  const fmt = (frames) => {
    const s = frames / FPS, m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(2).padStart(5, '0')}`;
  };
  const fmtLoc = (lvl, room) => {
    const tag = lvl === 0 ? 'OW' : `L${lvl}`;
    if (Array.isArray(room)) return `${tag} (${room[0]},${room[1]})`;
    return tag;
  };
  const frameSkip = () => (T && T.frame_skip) || 4;

  // ---- Decompress lossless palette-XOR-zlib stream ----
  async function decodeFramesZlib(buf, count) {
    const ds = new DecompressionStream('deflate');
    const writer = ds.writable.getWriter();
    writer.write(new Uint8Array(buf));
    writer.close();
    const outBuf = await new Response(ds.readable).arrayBuffer();
    const data = new Uint8Array(outBuf);
    if (data.length !== count * PIXELS) {
      throw new Error(`Frame buffer size mismatch: expected ${count * PIXELS}, got ${data.length}`);
    }
    for (let f = 1; f < count; f++) {
      const base = f * PIXELS;
      const prev = base - PIXELS;
      for (let i = 0; i < PIXELS; i++) {
        data[base + i] ^= data[prev + i];
      }
    }
    return data;
  }

  function buildPaletteU32(flatRgb) {
    const n = Math.floor(flatRgb.length / 3);
    const out = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      const r = flatRgb[3 * i], g = flatRgb[3 * i + 1], b = flatRgb[3 * i + 2];
      out[i] = (0xFF << 24) | (b << 16) | (g << 8) | r;
    }
    return out;
  }

  // ---- Telemetry rendering ----
  function setTracePaneVisible(show) {
    const has = traceEvents.length > 0;
    ui.toggleTrace.hidden = !has;
    ui.overlayWrap.hidden = !has;
    const open = has && show;
    ui.tracePane.hidden = !open;
    ui.toggleTrace.classList.toggle('on', open);
    fit();
  }

  function buildEventCard(ev) {
    const card = el('div', `ev ${ev.source || ''}`);
    const evFrame = ev.frame ?? ((ev.decision ?? 0) * frameSkip());
    card.dataset.frame = String(evFrame);
    card.title = `Jump to frame ${evFrame} (${fmt(evFrame)})`;

    const head = el('div', 'ev-head');
    const isCortex = ev.source === 'cortex';
    head.appendChild(el('span', 'ev-tag', isCortex ? 'CORTEX' : 'MEM'));
    if (isCortex && ev.trigger) head.appendChild(el('span', 'ev-trigger mono', ev.trigger));
    else if (!isCortex && ev.op) head.appendChild(el('span', 'ev-trigger mono', ev.op));
    if (ev.level !== undefined) head.appendChild(el('span', 'mono', fmtLoc(ev.level, ev.room)));
    head.appendChild(el('span', 'ev-time mono', fmt(evFrame)));
    card.appendChild(head);

    if (isCortex) {
      const it = ev.intent || {};
      const mode = it.mode || 'COMBAT';
      const cmd = el('div', 'ev-cmd mono');
      cmd.appendChild(el('span', `mode-${mode}`, mode));
      if (it.label) cmd.appendChild(document.createTextNode(` · ${it.label}`));
      else if (it.direction) cmd.appendChild(document.createTextNode(` · ${it.direction}`));
      card.appendChild(cmd);
      if (it.reason) card.appendChild(el('div', 'ev-reason', it.reason));
      if (ev.thinking) card.appendChild(el('div', 'ev-thought', ev.thinking));
      if (ev.notes) card.appendChild(el('div', 'ev-notes', `Notes: ${ev.notes}`));
      if (ev.raw || ev.llm) {
        const det = document.createElement('details');
        det.className = 'ev-raw';
        det.addEventListener('click', (e) => e.stopPropagation());
        const parts = [];
        if (ev.llm && ev.llm.model) parts.push(ev.llm.model);
        if (ev.llm && ev.llm.latency_ms !== undefined) parts.push(`${ev.llm.latency_ms} ms`);
        if (ev.llm && ev.llm.completion_tokens) parts.push(`${ev.llm.completion_tokens} tok`);
        if (ev.llm && ev.llm.fallback) parts.push('FALLBACK');
        det.appendChild(el('summary', 'mono', `Raw output${parts.length ? ` (${parts.join(' · ')})` : ''}`));
        det.appendChild(el('pre', 'mono', ev.raw || JSON.stringify(ev.llm, null, 2)));
        card.appendChild(det);
      }
    } else {
      card.appendChild(el('div', 'ev-cmd', ev.summary || ev.op || 'memory write'));
      if (ev.data && ev.data.notes) card.appendChild(el('div', 'ev-notes', ev.data.notes));
    }

    card.addEventListener('click', () => {
      if (!numFrames) return;
      playing = false;
      seek(Number(card.dataset.frame));
    });
    return card;
  }

  function resetTraceDisplay() {
    renderedIdx = 0;
    lastSyncFrame = -1;
    curIntent = null;
    lastCortexFrame = -999;
    lastHipFrame = -999;
    lastCortexTrigger = 'idle';
    lastHipSummary = 'OW (7,7)';
    ui.traceFeed.innerHTML = '';
    autoScroll = true;
  }

  function syncTrace(frame) {
    if (!traceEvents.length) return;
    if (frame < lastSyncFrame) resetTraceDisplay();
    lastSyncFrame = frame;

    const frag = document.createDocumentFragment();
    let appended = 0;
    while (renderedIdx < traceEvents.length) {
      const ev = traceEvents[renderedIdx];
      const evFrame = ev.frame ?? ((ev.decision ?? 0) * frameSkip());
      if (evFrame > frame) break;
      renderedIdx++;
      if (ev.source === 'cortex') {
        lastCortexFrame = evFrame;
        lastCortexTrigger = ev.trigger || 'plan';
        if (ev.intent) curIntent = ev.intent;
      } else if (ev.source === 'hippocampus') {
        lastHipFrame = evFrame;
        if (ev.level !== undefined) lastHipSummary = fmtLoc(ev.level, ev.room);
      }
      if (traceFilter === 'all' || ev.source === traceFilter) {
        frag.appendChild(buildEventCard(ev));
        appended++;
      }
    }
    if (appended > 0) {
      ui.traceFeed.appendChild(frag);
      if (autoScroll) ui.traceFeed.scrollTop = ui.traceFeed.scrollHeight;
    }

    const fskip = frameSkip();
    const cortexActive = frame - lastCortexFrame >= 0 && frame - lastCortexFrame < 28;
    const hipActive = frame - lastHipFrame >= 0 && frame - lastHipFrame < 20;
    const cerebPulse = numFrames > 0 && frame < numFrames - 1 && (frame % fskip < Math.max(2, Math.ceil(fskip / 2)));

    ui.nodeCortex.classList.toggle('active', cortexActive);
    ui.nodeHip.classList.toggle('active', hipActive);
    ui.nodeCereb.classList.toggle('active', cerebPulse);

    ui.subCortex.textContent = lastCortexTrigger;
    ui.subHip.textContent = lastHipSummary;
    const mode = curIntent ? curIntent.mode : 'COMBAT';
    const shortMode = { GOTO_POINT: 'GOTO', BOMB_POINT: 'BOMB', EXIT_EDGE: 'EXIT', PUSH_BLOCK: 'PUSH' }[mode] || mode;
    ui.subCereb.textContent = shortMode;

    if (curIntent) {
      const parts = [curIntent.mode];
      if (curIntent.label) parts.push(curIntent.label);
      else if (curIntent.direction) parts.push(curIntent.direction);
      if (curIntent.reason) parts.push(curIntent.reason);
      ui.activeIntent.textContent = parts.join(' · ');
    } else {
      ui.activeIntent.textContent = 'COMBAT · reactive control';
    }
    ui.traceCount.textContent = `${renderedIdx} / ${traceEvents.length}`;
  }

  function drawIntentOverlay(meta) {
    if (!curIntent || !traceEvents.length || !ui.intentOverlay.checked || !meta) return;
    const mode = curIntent.mode;
    if (mode === 'COMBAT') return;

    const sc = ui.canvas.width / W;
    const lx = (meta[4] + 8) * sc;
    const ly = (meta[5] + 8) * sc;
    const colors = { GOTO_POINT: '#f2c14e', BOMB_POINT: '#ff7b6b', EXIT_EDGE: '#c59bff', PUSH_BLOCK: '#ff9f43' };
    const col = colors[mode] || '#f2c14e';

    ctx.save();
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.globalAlpha = 0.8;
    ctx.lineWidth = Math.max(1.5, 2 * sc);

    if (mode === 'EXIT_EDGE' && curIntent.direction) {
      const d = curIntent.direction;
      const span = Array.isArray(curIntent.span) ? curIntent.span : null;
      let x0 = 0, y0 = 64, x1 = 256, y1 = 240;
      if (d === 'N') { y0 = 64; y1 = 72; x0 = span ? span[0] * 8 : 0; x1 = span ? (span[1] + 1) * 8 : 256; }
      else if (d === 'S') { y0 = 232; y1 = 240; x0 = span ? span[0] * 8 : 0; x1 = span ? (span[1] + 1) * 8 : 256; }
      else if (d === 'W') { x0 = 0; x1 = 8; y0 = span ? 56 + span[0] * 8 : 64; y1 = span ? 56 + (span[1] + 1) * 8 : 240; }
      else if (d === 'E') { x0 = 248; x1 = 256; y0 = span ? 56 + span[0] * 8 : 64; y1 = span ? 56 + (span[1] + 1) * 8 : 240; }
      ctx.globalAlpha = 0.35;
      ctx.fillRect(x0 * sc, y0 * sc, (x1 - x0) * sc, (y1 - y0) * sc);
      ctx.globalAlpha = 0.85;
      const tx = 0.5 * (x0 + x1) * sc, ty = 0.5 * (y0 + y1) * sc;
      ctx.setLineDash([5 * sc, 4 * sc]);
      ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(tx, ty); ctx.stroke();
    } else if (typeof curIntent.tx === 'number' && typeof curIntent.ty === 'number') {
      const tx = (curIntent.tx + 4) * sc, ty = (curIntent.ty + 4) * sc;
      ctx.setLineDash([5 * sc, 4 * sc]);
      ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(tx, ty); ctx.stroke();
      ctx.setLineDash([]);
      const r = (9 + 2 * Math.sin(curFrame * 0.25)) * sc;
      ctx.beginPath(); ctx.arc(tx, ty, r, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.arc(tx, ty, 2.5 * sc, 0, Math.PI * 2); ctx.fill();
      if (curIntent.label) {
        ctx.font = `600 ${Math.max(10, Math.round(9 * sc))}px ui-monospace, monospace`;
        ctx.textAlign = 'center';
        ctx.fillText(curIntent.label, tx, ty - r - 4 * sc);
      }
    }
    ctx.restore();
  }

  // ---- Drawing ----
  function fit() {
    const pad = 16;
    const s = Math.max(0.5, Math.min((ui.stage.clientWidth - pad) / W, (ui.stage.clientHeight - pad) / H));
    const dpr = window.devicePixelRatio || 1;
    ui.canvas.style.width = Math.floor(W * s) + 'px';
    ui.canvas.style.height = Math.floor(H * s) + 'px';
    ui.canvas.width = Math.round(W * s * dpr);
    ui.canvas.height = Math.round(H * s * dpr);
    render();
  }

  function render() {
    ctx.imageSmoothingEnabled = false;
    if (!framesIdx || !paletteU32 || numFrames === 0) {
      ctx.fillStyle = '#0d0b0a';
      ctx.fillRect(0, 0, ui.canvas.width, ui.canvas.height);
      return;
    }
    const base = curFrame * PIXELS;
    for (let i = 0; i < PIXELS; i++) {
      imgU32[i] = paletteU32[framesIdx[base + i]];
    }
    offCtx.putImageData(imgData, 0, 0);
    ctx.drawImage(offCanvas, 0, 0, ui.canvas.width, ui.canvas.height);
    drawIntentOverlay(framesMeta[curFrame]);
  }

  function updateUi() {
    const has = numFrames > 0;
    for (const b of [ui.restart, ui.back, ui.play, ui.frame, ui.decision, ui.seek]) b.disabled = !has;
    if (!has) return;
    ui.play.textContent = playing ? '⏸' : '▶';
    if (document.activeElement !== ui.seek) ui.seek.value = String(curFrame);
    ui.clock.textContent = `${fmt(curFrame)} / ${fmt(numFrames - 1)}`;

    const m = framesMeta[curFrame];
    if (m) {
      const [frame, dec, buttons, kindId, lx, ly, hp, maxHp, lvl, roomId, inCave, bombs, keys, rupees, sword, tri] = m;
      const roomHex = '0x' + roomId.toString(16).padStart(2, '0');
      const locStr = `${lvl === 0 ? 'OW' : 'L' + lvl}:${roomHex}${inCave ? ':cave' : ''}`;
      ui.pos.textContent = `frame ${frame} / ${numFrames - 1} · dec ${dec} · ${KIND_NAMES[kindId] || 'play'}`;
      ui.state.textContent = `${locStr} · Link (${lx},${ly}) · HP ${(hp / 2).toFixed(1)}/${(maxHp / 2).toFixed(1)} · B:${bombs} K:${keys} R:${rupees} S:${sword} Tri:${tri}`;
      for (const [bit, kEl] of keyEls) kEl.classList.toggle('on', (buttons & bit) !== 0);
    }
    syncTrace(curFrame);
  }

  function seek(frame) {
    if (!numFrames) return;
    stopAudio();
    curFrame = Math.max(0, Math.min(numFrames - 1, Math.round(frame)));
    render();
    updateUi();
  }

  function togglePlay() {
    if (!numFrames) return;
    if (!playing && curFrame >= numFrames - 1) curFrame = 0;
    playing = !playing;
    acc = 0;
    if (playing) {
      startAudioAt(curFrame);
    } else {
      stopAudio();
    }
  }

  // ---- Loading ----
  async function applyPlayback(payload, displayName) {
    stopAudio();
    audioWavBytes = null;
    audioBuffer = null;
    updateAudioUi();

    note('Decoding NES frames & audio…', '');
    const fetches = [fetch(`/api/playback/${payload.playback_id}/frames.zlib`)];
    if (payload.has_audio) fetches.push(fetch(`/api/playback/${payload.playback_id}/audio.wav`));
    const [framesRes, audioRes] = await Promise.all(fetches);
    if (!framesRes.ok) throw new Error(`Failed to fetch frames: ${framesRes.status}`);
    const rawBuf = await framesRes.arrayBuffer();
    if (audioRes && audioRes.ok) {
      audioWavBytes = await audioRes.arrayBuffer();
      if (audioCtx) {
        try { audioBuffer = await audioCtx.decodeAudioData(audioWavBytes.slice(0)); } catch (_) {}
      }
    }

    if (typeof payload.nes_fps === 'number' && payload.nes_fps > 0) FPS = payload.nes_fps;
    framesIdx = await decodeFramesZlib(rawBuf, payload.num_frames);
    paletteU32 = buildPaletteU32(payload.palette);
    framesMeta = payload.frames_meta;
    numFrames = payload.num_frames;
    T = payload.transcript;
    curFrame = 0;
    playing = false;
    updateAudioUi();

    ui.drop.hidden = true;
    ui.seek.max = String(Math.max(0, numFrames - 1));
    const sc = T.scenario || {}, r = T.result || {};
    ui.title.textContent = `${displayName} · ${sc.name || '?'} · seed ${T.seed ?? '?'} · ${r.reason || '?'} (${r.decisions ?? '?'} dec)`;

    const v = payload.verdict || {};
    ui.badge.hidden = false;
    ui.badge.textContent = v.ok ? '✓ deterministic replay verified' : '✗ replay mismatch';
    ui.badge.className = 'badge ' + (v.ok ? 'ok' : 'bad');
    ui.badge.title = `recorded ${v.expected || '-'}\nreplayed ${v.signature || '-'}`;

    const tel = T.telemetry && Array.isArray(T.telemetry.events) ? T.telemetry : null;
    traceEvents = tel ? tel.events.slice().sort((a, b) => (a.frame ?? 0) - (b.frame ?? 0)) : [];
    resetTraceDisplay();
    setTracePaneVisible(traceOpen);

    ui.meta.textContent = JSON.stringify({
      harness: T.harness, version: T.version, obs_version: T.obs_version,
      policy: T.policy, seed: T.seed, scenario: T.scenario, result: T.result,
      verdict: v, num_frames: numFrames,
      telemetry: tel ? { cortex: tel.cortex, cerebellum: tel.cerebellum, events: traceEvents.length } : null,
    }, null, 2);

    note('', '');
    render();
    updateUi();
  }

  async function fetchInfo() {
    try {
      const res = await fetch('/api/info');
      const data = await res.json();
      catalog = data.transcripts || [];
    } catch (_) { return; }
    const keep = ui.pick.value;
    ui.pick.length = 1;
    for (const item of catalog) {
      const o = document.createElement('option');
      o.value = item.id;
      o.textContent = `${item.name} — ${item.scenario}, ${item.reason}, ${item.decisions} dec${item.hasTelemetry ? ' · trace' : ''}`;
      ui.pick.appendChild(o);
    }
    ui.pick.value = keep;
  }

  async function loadById(id) {
    try {
      note('Replaying in ZCore…', '');
      const res = await fetch(`/api/transcripts/${id}/playback`);
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || `${res.status}`);
      const entry = catalog.find((x) => x.id === id);
      ui.pick.value = id;
      history.replaceState(null, '', `#t=${id}`);
      await applyPlayback(payload, entry ? entry.name : id);
    } catch (err) {
      note(`Load failed: ${err.message}`, 'bad');
    }
  }

  async function loadLocalFile(file) {
    try {
      note(`Replaying ${file.name}…`, '');
      const text = await file.text();
      const res = await fetch('/api/playback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: text,
      });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || `${res.status}`);
      ui.pick.value = '';
      await applyPlayback(payload, file.name);
    } catch (err) {
      note(`Load failed: ${err.message}`, 'bad');
    }
  }

  // ---- Animation loop ----
  function tick(ts) {
    const dt = lastTs === null ? 0 : Math.min(0.1, (ts - lastTs) / 1000);
    lastTs = ts;
    if (playing && numFrames > 0) {
      acc += dt * speed * FPS;
      const step = Math.floor(acc);
      if (step > 0) {
        acc -= step;
        curFrame = Math.min(numFrames - 1, curFrame + step);
        if (curFrame >= numFrames - 1) {
          playing = false;
          stopAudio();
        }
        render();
        updateUi();
      }
    }
    requestAnimationFrame(tick);
  }

  // ---- Controls ----
  ui.pick.addEventListener('change', () => { if (ui.pick.value) loadById(ui.pick.value); });
  setInterval(() => { if (document.activeElement !== ui.pick) fetchInfo(); }, 5000);
  ui.file.addEventListener('change', () => { if (ui.file.files[0]) loadLocalFile(ui.file.files[0]); ui.file.value = ''; });
  ui.restart.addEventListener('click', () => { playing = false; seek(0); });
  ui.back.addEventListener('click', () => { playing = false; seek(curFrame - frameSkip()); });
  ui.play.addEventListener('click', togglePlay);
  ui.frame.addEventListener('click', () => { playing = false; seek(curFrame + 1); });
  ui.decision.addEventListener('click', () => { playing = false; seek(curFrame + frameSkip()); });
  ui.speed.addEventListener('change', () => {
    speed = Number(ui.speed.value);
    if (playing) startAudioAt(curFrame);
  });
  ui.mute.addEventListener('click', () => {
    muted = !muted;
    updateAudioUi();
    if (playing && !muted) startAudioAt(curFrame);
    else if (muted) stopAudio();
  });
  ui.volume.addEventListener('input', () => {
    volume = Number(ui.volume.value);
    if (muted && volume > 0) muted = false;
    updateAudioUi();
    if (playing && !muted && !audioSource) startAudioAt(curFrame);
  });
  ui.seek.addEventListener('input', () => { playing = false; seek(Number(ui.seek.value)); });
  ui.toggleTrace.addEventListener('click', () => { traceOpen = !traceOpen; setTracePaneVisible(traceOpen); });
  ui.intentOverlay.addEventListener('change', () => render());
  ui.traceFeed.addEventListener('scroll', () => {
    const gap = ui.traceFeed.scrollHeight - ui.traceFeed.scrollTop - ui.traceFeed.clientHeight;
    autoScroll = gap < 36;
  });
  ui.traceFilters.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-filter]');
    if (!btn) return;
    traceFilter = btn.dataset.filter;
    for (const p of ui.traceFilters.querySelectorAll('.pill')) p.classList.toggle('active', p === btn);
    resetTraceDisplay();
    syncTrace(curFrame);
  });

  const speeds = [...ui.speed.options].map((o) => o.value);
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLSelectElement || (e.target instanceof HTMLInputElement && e.target.type !== 'range')) return;
    if (!numFrames) return;
    const k = e.key;
    if (k === ' ') togglePlay();
    else if (k === 'ArrowRight') { playing = false; seek(curFrame + (e.shiftKey ? frameSkip() : 1)); }
    else if (k === 'ArrowLeft') { playing = false; seek(curFrame - (e.shiftKey ? frameSkip() : 1)); }
    else if (k === 'Home') { playing = false; seek(0); }
    else if (k === 'End') { playing = false; seek(numFrames - 1); }
    else if (k === 'm' || k === 'M') {
      muted = !muted;
      updateAudioUi();
      if (playing && !muted) startAudioAt(curFrame);
      else if (muted) stopAudio();
    } else if (k === '[' || k === ']') {
      const i = Math.max(0, Math.min(speeds.length - 1, speeds.indexOf(ui.speed.value) + (k === ']' ? 1 : -1)));
      ui.speed.value = speeds[i]; speed = Number(speeds[i]);
      if (playing) startAudioAt(curFrame);
    } else return;
    e.preventDefault();
  });
  window.addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('dragging'); });
  window.addEventListener('dragleave', () => document.body.classList.remove('dragging'));
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    document.body.classList.remove('dragging');
    if (e.dataTransfer.files[0]) loadLocalFile(e.dataTransfer.files[0]);
  });
  new ResizeObserver(fit).observe(ui.stage);

  (async () => {
    await fetchInfo();
    const hash = location.hash.slice(1);
    if (hash.startsWith('t=')) await loadById(hash.slice(2));
    else if (catalog.length === 1) await loadById(catalog[0].id);
    fit();
    requestAnimationFrame(tick);
  })();
})();
