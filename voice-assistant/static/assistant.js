const API = "";  // same origin as the server that serves this page
const N_BARS = 9;
const HAS_STT = !!(window.SpeechRecognition || window.webkitSpeechRecognition);

// ── Auth ──
// The server checks the password and returns a signed, short-lived token (1 h) plus the time
// after which to renew it. While the user is active, the token is renewed in the background
// (POST /auth/refresh), up to the server's session limit (12 h after sign-in).
// Every API call sends it; a 401 sends the user back to the login screen.
const TOKEN_KEY = 'yodha_token', TOKEN_EXP_KEY = 'yodha_token_exp', TOKEN_REFRESH_KEY = 'yodha_token_refresh';

function getToken() {
  try {
    const t = localStorage.getItem(TOKEN_KEY);
    const exp = +localStorage.getItem(TOKEN_EXP_KEY);
    if (t && exp * 1000 > Date.now()) return t;
  } catch(e) {}
  return null;
}

function saveSession(d) {
  try {
    localStorage.setItem(TOKEN_KEY, d.token);
    localStorage.setItem(TOKEN_EXP_KEY, String(d.expires_at));
    localStorage.setItem(TOKEN_REFRESH_KEY, String(d.refresh_after || 0));
  } catch(e) {}
}

function clearToken() {
  try {
    for (const k of [TOKEN_KEY, TOKEN_EXP_KEY, TOKEN_REFRESH_KEY, 'yodha_auth']) localStorage.removeItem(k);
  } catch(e) {}
}

// Renews the token once it is past its refresh time. Concurrent callers share one request.
// A 401 means the session ended (signed out elsewhere, past its limit, user removed).
// Any other failure keeps the current token, which is still valid until it expires.
let refreshing = null;
function maybeRefresh() {
  const t = getToken();
  let due = 0;
  try { due = +localStorage.getItem(TOKEN_REFRESH_KEY); } catch(e) {}
  if (!t || !due || due * 1000 > Date.now()) return Promise.resolve();
  if (!refreshing) {
    refreshing = (async () => {
      try {
        const r = await fetch(`${API}/auth/refresh`, {
          method: 'POST', headers: { 'Authorization': `Bearer ${t}` }, signal: AbortSignal.timeout(10000)
        });
        if (r.ok) saveSession(await r.json());
        else if (r.status === 401) logout('Your session has ended. Please sign in again.');
      } catch(e) {
      } finally { refreshing = null; }
    })();
  }
  return refreshing;
}

function logout(message) {
  clearToken();
  if (document.getElementById('call').classList.contains('active')) endCall();
  document.getElementById('loginError').textContent = message || '';
  showScreen('login');
}

async function apiFetch(path, opts = {}) {
  await maybeRefresh();
  const headers = { ...(opts.headers || {}) };
  const t = getToken();
  if (t) headers['Authorization'] = `Bearer ${t}`;
  const r = await fetch(`${API}${path}`, { ...opts, headers });
  if (r.status === 401) {
    logout('Your session has expired. Please sign in again.');
    throw new Error('Not authenticated');
  }
  return r;
}

let loginPending = false;
async function doLogin() {
  if (loginPending) return;
  const email = document.getElementById('loginEmail').value.trim().toLowerCase();
  const pass  = document.getElementById('loginPassword').value;
  const err   = document.getElementById('loginError');
  const btn   = document.querySelector('.login-btn');
  if (!email || !pass) { err.textContent = 'Enter your email and password.'; return; }
  loginPending = true; btn.disabled = true; btn.textContent = 'Signing in…'; err.textContent = '';
  unlockAudio();  // must run inside the user gesture (iOS)
  try {
    const r = await fetch(`${API}/auth/login`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password: pass }), signal: AbortSignal.timeout(15000)
    });
    if (r.ok) {
      saveSession(await r.json());
      document.getElementById('loginPassword').value = '';
      showScreen('home');
      warmup();
    } else if (r.status === 429 || r.status === 503) {
      let detail = '';
      try { detail = (await r.json()).detail; } catch(e) {}
      err.textContent = (typeof detail === 'string' && detail) ||
        (r.status === 429 ? 'Too many attempts. Please wait and try again.' : 'Sign-in is busy. Try again in a moment.');
    } else {
      err.textContent = 'Incorrect email or password.';
      document.getElementById('loginPassword').value = '';
    }
  } catch(e) {
    err.textContent = 'Cannot reach the server. Check your connection.';
  } finally {
    loginPending = false; btn.disabled = false; btn.textContent = 'Sign In';
  }
}
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && document.getElementById('login').classList.contains('active')) doLogin();
});

// Signs this session out on the server too, so the token stops working everywhere it was
// copied. Best effort: the local sign-out happens even if the server cannot be reached.
async function signOut() {
  const t = getToken();
  logout('');
  if (!t) return;
  try {
    await fetch(`${API}/auth/logout`, {
      method: 'POST', headers: { 'Authorization': `Bearer ${t}` }, signal: AbortSignal.timeout(5000)
    });
  } catch(e) {}
}

// ── Init ──
(function init() {
  const ok = !!getToken();
  if (!ok) clearToken();
  showScreen(ok ? 'home' : 'login');
  if (ok) warmup();
  setGreeting();
  buildStars();
  buildWaveBars();
})();

// ── Greeting / Stars / Bars ──
function setGreeting() {
  const h = new Date().getHours();
  document.getElementById('greeting').textContent =
    h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : h < 21 ? 'Good evening' : 'Good night';
}

function buildStars() {
  const c = document.getElementById('stars');
  for (let i = 1; i <= 5; i++) {
    const b = document.createElement('button');
    b.className = 'star'; b.dataset.val = i;
    b.innerHTML = `<svg viewBox="0 0 24 24"><path class="sp" d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"/></svg>`;
    b.setAttribute('aria-label', `${i} star${i > 1 ? 's' : ''}`);
    b.onclick = () => {
      document.querySelectorAll('.star').forEach(s => s.classList.toggle('filled', +s.dataset.val <= i));
      sendFeedback(i);
    };
    c.appendChild(b);
  }
}

function sendFeedback(rating) {
  apiFetch('/feedback', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ rating, call_seconds: lastCall.seconds, turns: lastCall.turns }),
    signal: AbortSignal.timeout(10000)
  }).then(r => {
    document.querySelector('.rating-q').textContent = r.ok ? 'Thanks for your feedback!' : 'How was your conversation?';
  }).catch(() => {});
}

function resetRating() {
  document.querySelectorAll('.star').forEach(s => s.classList.remove('filled'));
  document.querySelector('.rating-q').textContent = 'How was your conversation?';
}

function buildWaveBars() {
  const c = document.getElementById('waveBars');
  for (let i = 0; i < N_BARS; i++) {
    const d = document.createElement('div');
    d.className = 'wave-bar';
    d.style.height = '4px';
    c.appendChild(d);
  }
}

// ── Audio unlock (iOS) ──
function unlockAudio() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const b = ctx.createBuffer(1, 1, 22050);
    const s = ctx.createBufferSource();
    s.buffer = b; s.connect(ctx.destination); s.start(0);
    setTimeout(() => ctx.close(), 500);
  } catch(e) {}
}

// ── State ──
let muted = false, userStopped = false;
// The conversation so far, as the server last returned it, and the server's signature over it.
// Both are sent back each turn; the server ignores a history it did not sign for this session.
let history = [], historySig = null;
let recognition = null;
let rec = null, chunks = [];
let audioCtx = null, analyser = null;
let silenceTimer = null, noSpeechTimer = null, monitorRAF = null;
let hasSpoken = false, endedByTimeout = false;
let waveRAF = null, wavePhase = 0;
let timerInterval = null, callSeconds = 0;
let sharedAudio = new Audio();
sharedAudio.playsInline = true;
let isPlayingAI = false;
let currentState = 'idle';
let turnId = 0;               // bumped on interrupt/end; stale async playback checks it and bails
let pendingPlayResolve = null; // resolves the in-flight playAudioB64 promise when interrupted
let lastCall = { seconds: 0, turns: 0 };

// ── Navigation ──
function showScreen(id) {
  document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
  document.getElementById(id).classList.add('active');
}

// ── Warmup ──
async function warmup() {
  try {
    const r = await apiFetch(`/healthz`, { signal: AbortSignal.timeout(12000) });
    if (r.ok) {
      document.getElementById('warmupDot').classList.add('ready');
      document.getElementById('warmupLabel').textContent = 'Ready';
    }
  } catch { document.getElementById('warmupLabel').textContent = 'Tap to connect'; }
}

// ── Test Sound ──
async function testSound() {
  const btn = document.getElementById('testSoundBtn');
  btn.classList.add('testing'); btn.textContent = 'Loading…';
  try {
    unlockAudio();
    const r = await apiFetch(`/speak`, { signal: AbortSignal.timeout(30000) });
    if (!r.ok) throw new Error(r.status);
    const d = await r.json();
    await playAudioB64(d.audio_base64, d.content_type || 'audio/mpeg');
    btn.textContent = '✓ Sound works!';
    setTimeout(() => { btn.classList.remove('testing'); btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="15" height="15"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 010 7.07M19.07 4.93a10 10 0 010 14.14"/></svg> Test Sound`; }, 2500);
  } catch(e) {
    btn.textContent = `Error: ${e.message}`;
    btn.classList.remove('testing');
    setTimeout(() => { btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="15" height="15"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 010 7.07M19.07 4.93a10 10 0 010 14.14"/></svg> Test Sound`; }, 3000);
  }
}

// ── Call lifecycle ──
function startCall() {
  userStopped = false; history = []; historySig = null;
  document.getElementById('convWrap').innerHTML = '';
  unlockAudio();
  showScreen('call');
  callSeconds = 0; updateTimer();
  timerInterval = setInterval(() => { callSeconds++; updateTimer(); }, 1000);
  setState('idle');
  greetUser();
}

async function greetUser() {
  const h = new Date().getHours();
  let greeting = "నమస్కారం! నేను యోధను. చెప్పండి, మీకు ఎలా సహాయం చేయగలను?";
  if (h < 12) greeting = "శుభోదయం! నేను యోధను. మీకు ఎలా సహాయం చేయగలను?";
  else if (h < 17) greeting = "శుభ మధ్యాహ్నం! నేను యోధను. చెప్పండి.";
  else if (h < 21) greeting = "శుభ సాయంత్రం! నేను యోధను. మీకు ఎలా సహాయం చేయగలను?";

  addMessage('ai', greeting);
  setState('speaking');
  const myTurn = turnId;
  let greetingPlayed = false;
  try {
    const r = await apiFetch(`/tts`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({text: greeting}), signal: AbortSignal.timeout(30000)
    });
    if (r.ok) { const d = await r.json(); await playAudioB64(d.audio_base64, d.content_type || 'audio/mpeg'); greetingPlayed = true; }
  } catch(e) { console.warn('greeting tts error:', e); }
  if (myTurn !== turnId) return;  // user interrupted; interruptAI already started listening
  if (!greetingPlayed && !userStopped) await speakWithBrowser(greeting);
  if (myTurn !== turnId) return;
  if (!userStopped) startListening();
}

function endCall() {
  lastCall = { seconds: callSeconds, turns: history.filter(m => m.role === 'user').length };
  userStopped = true;
  turnId++;
  if (pendingPlayResolve) { pendingPlayResolve(false); pendingPlayResolve = null; }
  clearInterval(timerInterval);
  sharedAudio.pause(); sharedAudio.currentTime = 0;
  isPlayingAI = false;
  try { if (window.speechSynthesis) window.speechSynthesis.cancel(); } catch(e) {}
  if (recognition) { try { recognition.abort(); } catch(e) {} recognition = null; }
  if (rec?.state === 'recording') rec.stop();
  cleanupMonitor();
  cancelAnimationFrame(waveRAF);
  history = []; historySig = null;
  setState('idle');
  resetRating();
  showScreen('postcall');
}

function startNewCall() { showScreen('home'); }

function toggleMute() {
  muted = !muted;
  document.getElementById('muteBtn').classList.toggle('muted', muted);
  document.getElementById('muteLbl').textContent = muted ? 'Unmute' : 'Mute';
  document.getElementById('muteIcon').innerHTML = muted
    ? `<line x1="1" y1="1" x2="23" y2="23"/><path d="M9 9v3a3 3 0 005.12 2.12M15 9.34V4a3 3 0 00-5.94-.6"/><path d="M17 16.95A7 7 0 015 12v-2m14 0v2a7 7 0 01-.11 1.23M12 19v4M8 23h8"/>`
    : `<path d="M12 1a3 3 0 00-3 3v8a3 3 0 006 0V4a3 3 0 00-3-3z"/><path d="M19 10v2a7 7 0 01-14 0v-2M12 19v4M8 23h8"/>`;
  if (muted) stopAI();  // also releases the turn that is waiting on the audio
}

function updateTimer() {
  const m = Math.floor(callSeconds/60).toString().padStart(2,'0');
  const s = (callSeconds%60).toString().padStart(2,'0');
  document.getElementById('callTimer').textContent = `${m}:${s}`;
}

// ── UI state ──
function setState(state) {
  const dot = document.getElementById('stateDot');
  currentState = state;
  dot.className = 'state-dot' + (state !== 'idle' ? ' ' + state : '');
  const canInterrupt = state === 'speaking';
  document.getElementById('statusRow').classList.toggle('can-interrupt', canInterrupt);
  document.getElementById('waveBars').classList.toggle('can-interrupt', canInterrupt);
  if (state !== 'listening') {
    document.getElementById('stateLabel').textContent =
      {thinking:'Thinking…', speaking:'Speaking… tap to interrupt', idle:'Ready to talk'}[state] || 'Ready to talk';
  } else {
    document.getElementById('stateLabel').textContent = 'Listening…';
  }
  animateBars(state);
}

// ── Conversation bubbles ──
function addMessage(role, text) {
  const wrap = document.getElementById('convWrap');
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.textContent = text;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
  return div;
}

// ── Waveform animation ──
const bars = () => document.querySelectorAll('.wave-bar');

function animateBars(state) {
  cancelAnimationFrame(waveRAF);
  const speeds  = {speaking: 0.18, listening: 0.12, thinking: 0.06, idle: 0.02};
  const colors  = {speaking: '#60a8e0', listening: '#88c060', thinking: '#f0b840', idle: '#2a3c28'};
  function frame() {
    waveRAF = requestAnimationFrame(frame);
    wavePhase += speeds[state] || 0.02;
    bars().forEach((b, i) => {
      let h;
      if (state === 'speaking') {
        h = 8 + 22 * Math.abs(Math.sin(wavePhase + i * 0.7)) + 10 * Math.abs(Math.sin(wavePhase * 1.7 + i * 0.4));
      } else if (state === 'listening') {
        h = 6 + 18 * Math.abs(Math.sin(wavePhase + i * 0.65)) + 6 * Math.abs(Math.sin(wavePhase * 1.3 + i * 0.4));
      } else if (state === 'thinking') {
        h = 4 + 8 * Math.abs(Math.sin(wavePhase + i * 0.5));
      } else {
        h = 4 + 2 * Math.abs(Math.sin(wavePhase + i * 0.3));
      }
      b.style.height = Math.max(4, h) + 'px';
      b.style.background = colors[state] || '#2a3c28';
    });
  }
  frame();
}

// ── Listening — dispatches to STT or audio fallback ──
async function startListening() {
  if (userStopped) return;
  setState('listening');
  if (HAS_STT) {
    startSTT();
  } else {
    startAudioRecording();
  }
}

// ── Web Speech API STT (primary path) ──
const SPEECH_END_MS = 800;   // silence after the last recognised word that ends the question

function startSTT() {
  if (userStopped) return;
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  recognition = new SR();
  recognition.lang = 'te-IN';
  recognition.continuous = false;
  recognition.interimResults = true;
  recognition.maxAlternatives = 1;

  let finalText = '';
  let lastHeard = '';
  let sttError = null;
  let endTimer = null;

  recognition.onresult = (event) => {
    finalText = '';
    let interim = '';
    for (let i = 0; i < event.results.length; i++) {
      if (event.results[i].isFinal) finalText += event.results[i][0].transcript;
      else interim += event.results[i][0].transcript;
    }
    // Show live interim text in the status label
    const display = finalText || interim;
    if (display) {
      lastHeard = (finalText + ' ' + interim).trim();
      const lbl = document.getElementById('stateLabel');
      lbl.textContent = display.length > 55 ? '…' + display.slice(-54) : display;
      // The browser's own end-of-speech wait is often 1–2 s for Telugu. Stop as soon as the
      // words have not changed for SPEECH_END_MS, so the question is sent that much sooner.
      clearTimeout(endTimer);
      endTimer = setTimeout(() => { try { recognition && recognition.stop(); } catch(e) {} }, SPEECH_END_MS);
    }
  };

  recognition.onerror = (e) => { sttError = e.error; };

  recognition.onend = () => {
    clearTimeout(endTimer);
    recognition = null;
    if (userStopped) return;
    if (sttError === 'not-allowed') {
      setState('idle');
      addMessage('ai', 'Microphone access required. Please allow mic and refresh.');
      return;
    }
    // Stopping early can end before the browser marks the last words final: use what was heard.
    const heard = finalText.trim() || lastHeard;
    if (heard) {
      processText(heard);
    } else {
      // no-speech or empty — restart
      setState('listening');
      setTimeout(() => { if (!userStopped) startSTT(); }, 300);
    }
  };

  try { recognition.start(); } catch(e) {
    recognition = null;
    setTimeout(() => { if (!userStopped) startSTT(); }, 500);
  }
}

// ── Text pipeline — LLM + TTS only, no STT ──
async function processText(text) {
  if (!text.trim() || userStopped) { if (!userStopped) startListening(); return; }
  addMessage('user', text);
  setState('thinking');
  const myTurn = turnId;

  try {
    const resp = await apiFetch(`/converse_text_stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, history, history_sig: historySig }),
      signal: AbortSignal.timeout(45000)
    });
    if (!resp.ok) return turnRejected(resp, myTurn);
    await readSSE(resp, true);
  } catch(e) {
    console.error('processText error:', e);
    if (myTurn !== turnId) return;
    addMessage('ai', '⚠ Connection error. Trying again…');
    setState('idle');
    if (!userStopped) setTimeout(() => startListening(), 2000);
  }
}

// A conversation request the server refused before answering. The daily limit (429) stops
// the listening loop instead of retrying every turn; "busy" (503) retries after a pause.
async function turnRejected(resp, myTurn) {
  let detail = '';
  try { detail = (await resp.json()).detail; } catch(e) {}
  if (myTurn !== turnId) return;
  const said = typeof detail === 'string' ? detail : '';
  setState('idle');
  if (resp.status === 429) {
    addMessage('ai', `⚠ ${said || 'Limit reached. Please try again later.'}`);
    return;
  }
  if (resp.status === 503) addMessage('ai', `⚠ ${said || 'Yodha is busy right now.'} Trying again…`);
  else if (resp.status === 422) addMessage('ai', '⚠ That recording could not be used. Please speak again.');
  else addMessage('ai', '⚠ Connection error. Trying again…');
  if (!userStopped) setTimeout(() => startListening(), resp.status === 503 ? 5000 : 2000);
}

// ── Audio fallback (browsers without Web Speech API) ──
async function startAudioRecording() {
  if (userStopped) return;
  chunks = []; hasSpoken = false; endedByTimeout = false;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const preferred = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'];
    const mt = preferred.find(t => window.MediaRecorder && MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(t));
    rec = mt ? new MediaRecorder(stream, { mimeType: mt }) : new MediaRecorder(stream);
    rec.ondataavailable = e => e.data.size > 0 && chunks.push(e.data);
    rec.onstop = () => {
      stream.getTracks().forEach(t => t.stop());
      cleanupMonitor();
      if (endedByTimeout || userStopped) { setState('idle'); return; }
      processAudio();
    };
    rec.start(100);

    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(stream);
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    src.connect(analyser);
    const fd = new Uint8Array(analyser.frequencyBinCount);

    noSpeechTimer = setTimeout(() => {
      if (!hasSpoken) { endedByTimeout = true; if (rec?.state === 'recording') rec.stop(); }
    }, 9000);

    function monitor() {
      if (!analyser) return;
      analyser.getByteFrequencyData(fd);
      const avg = fd.reduce((a, v) => a + v, 0) / fd.length;
      if (avg > 12) {
        if (!hasSpoken) { hasSpoken = true; clearTimeout(noSpeechTimer); }
        clearTimeout(silenceTimer);
        silenceTimer = setTimeout(() => { if (rec?.state === 'recording') rec.stop(); }, 1100);
      }
      monitorRAF = requestAnimationFrame(monitor);
    }
    monitor();
  } catch(e) {
    setState('idle');
    addMessage('ai', 'Microphone access required. Please allow mic and refresh.');
  }
}

async function processAudio() {
  if (!chunks.length) { setState('idle'); if (!userStopped) startListening(); return; }
  setState('thinking');
  const myTurn = turnId;
  const mimeType = (rec && rec.mimeType) || 'audio/webm';  // Safari records audio/mp4
  const blob = new Blob(chunks, { type: mimeType });
  const b64 = await new Promise(res => {
    const r = new FileReader();
    r.onloadend = () => res(r.result.split(',')[1]);
    r.readAsDataURL(blob);
  });
  try {
    const resp = await apiFetch(`/converse_stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ audio_base64: b64, mime_type: mimeType.split(';')[0], history, history_sig: historySig }),
      signal: AbortSignal.timeout(45000)
    });
    if (!resp.ok) return turnRejected(resp, myTurn);
    await readSSE(resp, false);
  } catch(e) {
    console.error('processAudio error:', e);
    if (myTurn !== turnId) return;
    addMessage('ai', '⚠ Connection error. Trying again…');
    setState('idle');
    if (!userStopped) setTimeout(() => startListening(), 2000);
  }
}

// ── SSE reader (shared by both pipelines) ──
let reqSeq = 0;  // only the newest request may update history

async function readSSE(resp, textMode) {
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  const sseState = { turn: turnId, seq: ++reqSeq, bubble: null, chunked: false, player: Promise.resolve() };
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split('\n');
    buf = lines.pop() || '';
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      let ev;
      try { ev = JSON.parse(line.slice(6)); } catch(e) { continue; }
      await handleSSE(ev, textMode, sseState);
    }
  }
}

// Speech queue: audio for each sentence is requested as soon as its text arrives (in
// parallel), and the sentences are played one after another in order.
function enqueueSpeech(sseState, text) {
  if (muted || userStopped || sseState.turn !== turnId) return;
  const audio = apiFetch(`/tts`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text}),
    signal: AbortSignal.timeout(30000)
  }).then(r => r.ok ? r.json() : null).catch(() => null);
  sseState.player = sseState.player.then(async () => {
    const live = () => !muted && !userStopped && sseState.turn === turnId;
    const d = await audio;
    if (!live()) return;
    const played = d ? await playAudioB64(d.audio_base64, d.content_type || 'audio/mpeg') : false;
    if (!played && live()) await speakWithBrowser(text);
  });
}

async function handleSSE(ev, textMode, sseState) {
  const live = sseState.turn === turnId;  // false once the user interrupted or ended the call
  switch (ev.type) {
    case 'transcript':
      if (!live) break;
      if (!textMode) addMessage('user', ev.text);
      setState('thinking');
      break;
    case 'chunk':  // one sentence of the answer, sent while the rest is still being written
      if (!live) break;
      sseState.chunked = true;
      if (sseState.bubble) {
        sseState.bubble.textContent += ' ' + ev.text;
        const wrap = document.getElementById('convWrap');
        wrap.scrollTop = wrap.scrollHeight;
      } else {
        sseState.bubble = addMessage('ai', ev.text);
        setState('speaking');
      }
      enqueueSpeech(sseState, ev.text);
      break;
    case 'response':  // the full answer, with its line breaks
      if (!live) break;
      if (sseState.bubble) sseState.bubble.textContent = ev.text;
      else { sseState.bubble = addMessage('ai', ev.text); setState('speaking'); }
      if (!sseState.chunked) enqueueSpeech(sseState, ev.text);
      break;
    case 'done':
      if (ev.history && sseState.seq === reqSeq) { history = ev.history; historySig = ev.history_sig || null; }
      await sseState.player;
      if (sseState.turn !== turnId) break;  // interruptAI already switched to listening
      setState('idle');
      if (!userStopped) setTimeout(() => startListening(), 200);
      break;
    case 'error':
      if (!live) break;
      addMessage('ai', `⚠ ${ev.msg || 'Something went wrong'}`);
      setState('idle');
      if (!userStopped) setTimeout(() => startListening(), ev.code === 'busy' ? 5000 : 2000);
      break;
  }
}

// ── Interrupt (tap while Yodha is speaking) ──
// Voice-activated barge-in was never wired up: with speakers on, the mic hears Yodha's own
// voice and interrupts itself, and on iOS opening the mic moves audio to the earpiece.
// Tapping is reliable on every device.
function interruptAI() {
  if (currentState !== 'speaking' || userStopped) return;
  turnId++;
  stopAI();
  startListening();
}

function stopAI() {
  sharedAudio.pause();
  sharedAudio.currentTime = 0;
  isPlayingAI = false;
  if (pendingPlayResolve) { pendingPlayResolve(true); pendingPlayResolve = null; }
  try { if (window.speechSynthesis) window.speechSynthesis.cancel(); } catch(e) {}
}

function cleanupMonitor() {
  cancelAnimationFrame(monitorRAF);
  clearTimeout(silenceTimer); clearTimeout(noSpeechTimer);
  if (audioCtx) { try { audioCtx.close(); } catch(e) {} audioCtx = null; }
  analyser = null;
}

// ── Audio playback ──
function playAudioB64(b64, contentType = 'audio/mpeg') {
  return new Promise(resolve => {
    const res = v => { if (pendingPlayResolve === resolve) pendingPlayResolve = null; resolve(v); };
    pendingPlayResolve = resolve;
    try {
      const bytes = atob(b64);
      const buf = new Uint8Array(bytes.length);
      for (let i = 0; i < bytes.length; i++) buf[i] = bytes.charCodeAt(i);
      const url = URL.createObjectURL(new Blob([buf], { type: contentType }));
      sharedAudio.src = url;
      sharedAudio.onended = () => { URL.revokeObjectURL(url); res(true); };
      sharedAudio.onerror = () => { URL.revokeObjectURL(url); res(false); };
      sharedAudio.play().catch(() => { URL.revokeObjectURL(url); res(false); });
    } catch(e) { res(false); }
  });
}

// ── Browser TTS fallback (when Gemini TTS unavailable) ──
function speakWithBrowser(text) {
  return new Promise(res => {
    try {
      if (!window.speechSynthesis || !text) { res(); return; }
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = 'te-IN';
      utter.rate = 0.92;
      const voices = window.speechSynthesis.getVoices();
      const v = voices.find(v => v.lang.startsWith('te'))
             || voices.find(v => v.lang === 'hi-IN')
             || voices.find(v => v.lang.startsWith('en-IN'))
             || null;
      if (v) utter.voice = v;
      utter.onend = res;
      utter.onerror = res;
      window.speechSynthesis.speak(utter);
      // Chrome pauses synthesis after 15s — keep it alive
      const keepAlive = setInterval(() => {
        if (!window.speechSynthesis.speaking) { clearInterval(keepAlive); return; }
        window.speechSynthesis.pause();
        window.speechSynthesis.resume();
      }, 10000);
      utter.onend = () => { clearInterval(keepAlive); res(); };
      utter.onerror = () => { clearInterval(keepAlive); res(); };
    } catch(e) { res(); }
  });
}

// ── Buttons ──
// The page has no inline handlers (the Content-Security-Policy forbids inline code): each
// clickable element names its function in data-action, and one listener dispatches.
const ACTIONS = { doLogin, signOut, startCall, testSound, interruptAI, toggleMute, endCall, startNewCall };
document.addEventListener('click', e => {
  const el = e.target.closest('[data-action]');
  const action = el && ACTIONS[el.dataset.action];
  if (action) action();
});
