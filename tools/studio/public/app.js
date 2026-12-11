(() => {
  // --- Theme Toggle (Shadcn Space) ---
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("studio-theme") || "dark";
  root.setAttribute("data-theme", savedTheme);
  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("studio-theme", next);
  });

  // --- Sidebar Navigation ---
  const navItems = document.querySelectorAll(".nav-item");
  const crumbCurrent = document.getElementById("crumb-current");
  const panels = {
    live: document.getElementById("panel-live"),
    offline: document.getElementById("panel-offline"),
  };
  navItems.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      navItems.forEach((t) => {
        t.classList.toggle("active", t === btn);
        t.setAttribute("aria-selected", String(t === btn));
      });
      Object.entries(panels).forEach(([k, el]) => el.classList.toggle("active", k === target));
      if (crumbCurrent) {
        crumbCurrent.textContent = target === "live" ? "Live Mic Studio" : "Offline & Samples";
      }
    });
  });

  // --- Spectrogram & Waveform Drawing ---
  function colorMap(v) {
    const t = v / 255;
    if (t < 0.25) {
      const k = t / 0.25;
      return [5 + k * 8, 7 + k * 25, 11 + k * 45];
    }
    if (t < 0.6) {
      const k = (t - 0.25) / 0.35;
      return [13 + k * 35, 32 + k * 145, 56 + k * 170];
    }
    if (t < 0.85) {
      const k = (t - 0.6) / 0.25;
      return [48 + k * 80, 177 + k * 60, 226 - k * 40];
    }
    const k = (t - 0.85) / 0.15;
    return [128 + k * 127, 237 + k * 18, 186 + k * 69];
  }

  function drawWaveform(canvas, pairs, strokeColor) {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 600;
    const h = canvas.height;
    if (canvas.width !== w * dpr) canvas.width = w * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    if (!pairs || pairs.length === 0) return;
    ctx.fillStyle = strokeColor;
    const barW = Math.max(1, w / pairs.length);
    const mid = h / 2;
    for (let i = 0; i < pairs.length; i++) {
      const [mn, mx] = pairs[i];
      const y1 = mid - mx * mid * 0.92;
      const y2 = mid - mn * mid * 0.92;
      ctx.fillRect((i / pairs.length) * w, y1, barW, Math.max(1.5, y2 - y1));
    }
  }

  function drawSpectrogram(canvas, matrix) {
    if (!canvas) return;
    const w = canvas.clientWidth || 600;
    const h = canvas.height;
    if (canvas.width !== w) canvas.width = w;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (!matrix || matrix.length === 0 || !matrix[0] || matrix[0].length === 0) return;

    const freqs = matrix.length;
    const times = matrix[0].length;
    const off = document.createElement("canvas");
    off.width = times;
    off.height = freqs;
    const octx = off.getContext("2d");
    const img = octx.createImageData(times, freqs);
    const data = img.data;

    for (let f = 0; f < freqs; f++) {
      const row = matrix[freqs - 1 - f];
      for (let t = 0; t < times; t++) {
        const [r, g, b] = colorMap(row[t] || 0);
        const idx = (f * times + t) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, w, h);
  }

  // Render offline spectrograms after HTMX swaps
  document.body.addEventListener("htmx:afterSwap", (ev) => {
    const grid = ev.target.querySelector?.("[data-offline-plots]");
    if (!grid) return;
    try {
      const plots = JSON.parse(grid.dataset.offlinePlots || "{}");
      grid.querySelectorAll("canvas[data-plot-key]").forEach((canvas) => {
        const key = canvas.dataset.plotKey;
        if (plots[key]?.spectrogram) {
          drawSpectrogram(canvas, plots[key].spectrogram);
        }
      });
    } catch (e) {
      console.error("Failed to render offline plots:", e);
    }
  });

  // --- Offline Drag & Drop ---
  const fileInput = document.getElementById("file-input");
  const uploadForm = document.getElementById("offline-form");
  const btnBrowse = document.getElementById("btn-browse");
  const btnIsolate = document.getElementById("btn-isolate");
  const selectedFileEl = document.getElementById("selected-file");

  function setSelectedFile(file) {
    if (!file) {
      selectedFileEl.classList.add("hidden");
      btnIsolate.disabled = true;
      return;
    }
    selectedFileEl.textContent = `${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
    selectedFileEl.classList.remove("hidden");
    btnIsolate.disabled = false;
  }

  btnBrowse?.addEventListener("click", () => fileInput.click());
  fileInput?.addEventListener("change", () => setSelectedFile(fileInput.files?.[0]));

  uploadForm?.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadForm.classList.add("dragover");
  });
  uploadForm?.addEventListener("dragleave", () => uploadForm.classList.remove("dragover"));
  uploadForm?.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadForm.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.files = dt.files;
      setSelectedFile(file);
    }
  });

  // --- Live MacBook Microphone Streaming + Millisecond RAM Blob Replay ---
  const micSelect = document.getElementById("mic-select");
  const btnRecord = document.getElementById("btn-record");
  const btnListen = document.getElementById("btn-listen");
  const btnStop = document.getElementById("btn-stop");
  const liveStatus = document.getElementById("live-status");
  const liveIndicator = document.getElementById("live-indicator");
  const liveError = document.getElementById("live-error");
  const metricTime = document.getElementById("metric-time");
  const metricRtf = document.getElementById("metric-rtf");
  const metricRate = document.getElementById("metric-rate");
  const metricReplay = document.getElementById("metric-replay");
  const vizWindowIn = document.getElementById("viz-window-in");
  const vizWindowOut = document.getElementById("viz-window-out");
  const canvasInWave = document.getElementById("canvas-in-wave");
  const canvasInSpec = document.getElementById("canvas-in-spec");
  const canvasOutWave = document.getElementById("canvas-out-wave");
  const canvasOutSpec = document.getElementById("canvas-out-spec");
  const liveResults = document.getElementById("live-results");
  const liveResultPills = document.getElementById("live-result-pills");
  const liveAudioIn = document.getElementById("live-audio-in");
  const liveAudioVoice = document.getElementById("live-audio-voice");
  const liveAudioBg = document.getElementById("live-audio-bg");
  const liveDlIn = document.getElementById("live-dl-in");
  const liveDlVoice = document.getElementById("live-dl-voice");
  const liveDlBg = document.getElementById("live-dl-bg");
  const segBtns = document.querySelectorAll(".seg-btn");
  const enrollBar = document.getElementById("enroll-bar");
  const enrollBadge = document.getElementById("enroll-badge");
  const enrollDesc = document.getElementById("enroll-desc");
  const btnEnroll = document.getElementById("btn-enroll");
  const btnEnrollClear = document.getElementById("btn-enroll-clear");

  let selectedEngine = "inworld";
  segBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (live.active) return;
      selectedEngine = btn.dataset.engine || "inworld";
      segBtns.forEach((b) => b.classList.toggle("active", b === btn));
      enrollBar.classList.toggle("hidden", selectedEngine !== "voxlock");
      metricRate.textContent = selectedEngine === "voxlock" ? "16.0 kHz" : "48.0 kHz";
    });
  });

  function updateEnrollUi(enrolled, seconds) {
    if (enrolled) {
      enrollBadge.textContent = `Locked (${seconds}s sample)`;
      enrollDesc.textContent = "Your voice is enrolled — other speakers will be suppressed from 0s.";
      btnEnrollClear.classList.remove("hidden");
    } else {
      enrollBadge.textContent = "Auto-lock (first 3s)";
      enrollDesc.textContent = "Speak first, or enroll 4s of your voice so other talkers are muted from 0s.";
      btnEnrollClear.classList.add("hidden");
    }
  }

  function encodeWav16(samples, sampleRate) {
    const buf = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buf);
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      view.setInt16(44 + i * 2, samples[i], true);
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  btnEnroll?.addEventListener("click", async () => {
    if (live.active) return;
    showError("");
    btnEnroll.disabled = true;
    btnEnroll.textContent = "Recording 4s… Speak now!";
    try {
      const audioConstraints = {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      };
      if (micSelect.value) audioConstraints.deviceId = { exact: micSelect.value };
      const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      const ctx = new AudioContext({ sampleRate: 48000 });
      await ctx.audioWorklet.addModule("/worklet.js");
      const source = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, "mic-stream-processor");
      const gain = ctx.createGain();
      gain.gain.value = 0;
      const chunks = [];
      let total = 0;
      const target = ctx.sampleRate * 4.2;

      await new Promise((resolve) => {
        node.port.onmessage = (e) => {
          const arr = new Int16Array(e.data);
          chunks.push(arr);
          total += arr.length;
          if (total >= target) resolve();
        };
        source.connect(node);
        node.connect(gain);
        gain.connect(ctx.destination);
      });

      node.disconnect();
      source.disconnect();
      gain.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      await ctx.close();

      const merged = new Int16Array(total);
      let off = 0;
      for (const c of chunks) { merged.set(c, off); off += c.length; }
      const wavBlob = encodeWav16(merged, ctx.sampleRate);
      const fd = new FormData();
      fd.append("file", wavBlob, "enroll.wav");
      btnEnroll.textContent = "Enrolling…";
      const res = await fetch("/api/enroll", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Enrollment failed");
      updateEnrollUi(data.enrolled, data.enrolled_seconds);
    } catch (err) {
      showError(err?.message || "Voice enrollment failed");
    } finally {
      btnEnroll.disabled = false;
      btnEnroll.textContent = "Enroll My Voice (4s)";
    }
  });

  btnEnrollClear?.addEventListener("click", async () => {
    await fetch("/api/enroll", { method: "DELETE" });
    updateEnrollUi(false, 0);
  });

  let blobUrls = [];
  function revokeBlobs() {
    blobUrls.forEach((u) => URL.revokeObjectURL(u));
    blobUrls = [];
  }

  async function fetchBlobUrl(url) {
    const res = await fetch(url);
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    blobUrls.push(objUrl);
    return objUrl;
  }

  const live = {
    active: false,
    listenAfter: false,
    ws: null,
    ctx: null,
    stream: null,
    source: null,
    node: null,
    gain: null,
  };

  async function refreshMics() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter((d) => d.kind === "audioinput");
      const current = micSelect.value;
      micSelect.innerHTML = `<option value="">Default Microphone</option>`;
      inputs.forEach((d, idx) => {
        const opt = document.createElement("option");
        opt.value = d.deviceId;
        opt.textContent = d.label || `Microphone ${idx + 1}`;
        micSelect.appendChild(opt);
      });
      if (current) micSelect.value = current;
    } catch {}
  }
  refreshMics();

  function showError(msg) {
    if (!msg) {
      liveError.classList.add("hidden");
      liveError.textContent = "";
    } else {
      liveError.textContent = msg;
      liveError.classList.remove("hidden");
    }
  }

  function setControls(recording) {
    live.active = recording;
    btnRecord.disabled = recording;
    btnRecord.classList.toggle("recording", recording);
    btnRecord.innerHTML = recording
      ? `<span class="rec-dot"></span> Recording…`
      : `<span class="rec-dot"></span> Start Recording`;
    btnListen.disabled = !recording;
    btnStop.disabled = !recording;
    micSelect.disabled = recording;
    liveIndicator.classList.toggle("live", recording);
  }

  function cleanupAudio() {
    try { live.node?.disconnect(); } catch {}
    try { live.source?.disconnect(); } catch {}
    try { live.gain?.disconnect(); } catch {}
    live.stream?.getTracks().forEach((t) => t.stop());
    if (live.ctx && live.ctx.state !== "closed") {
      live.ctx.close().catch(() => {});
    }
    live.node = null;
    live.source = null;
    live.gain = null;
    live.stream = null;
    live.ctx = null;
  }

  function renderViz(v) {
    if (!v) return;
    const win = `${v.start_seconds.toFixed(1)}s – ${v.end_seconds.toFixed(1)}s`;
    vizWindowIn.textContent = win;
    vizWindowOut.textContent = win;
    drawWaveform(canvasInWave, v.input?.waveform, "#38bdf8");
    drawSpectrogram(canvasInSpec, v.input?.spectrogram);
    drawWaveform(canvasOutWave, v.output?.waveform, "#22c55e");
    drawSpectrogram(canvasOutSpec, v.output?.spectrogram);
  }

  function pauseAllAudio() {
    document.querySelectorAll("audio").forEach((a) => a.pause());
  }

  async function startRecording() {
    if (live.active) return;
    showError("");
    pauseAllAudio();
    revokeBlobs();
    liveResults.classList.add("hidden");
    liveStatus.textContent = "Requesting microphone…";

    try {
      const audioConstraints = {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      };
      if (micSelect.value) {
        audioConstraints.deviceId = { exact: micSelect.value };
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      refreshMics();

      const ctx = new AudioContext({ sampleRate: 48000 });
      const sampleRate = ctx.sampleRate;
      metricRate.textContent = `${(sampleRate / 1000).toFixed(1)} kHz`;

      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
      ws.binaryType = "arraybuffer";

      live.stream = stream;
      live.ctx = ctx;
      live.ws = ws;
      live.listenAfter = false;

      await new Promise((resolve, reject) => {
        ws.onopen = resolve;
        ws.onerror = () => reject(new Error("WebSocket connection failed"));
      });

      ws.onmessage = async (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "started") {
          liveStatus.textContent = "Streaming live to 48 kHz voice isolator…";
        } else if (msg.type === "update") {
          metricTime.textContent = `${msg.input_seconds.toFixed(1)}s`;
          if (msg.output_seconds > 0.2) {
            const rtf = msg.processing_seconds / msg.output_seconds;
            metricRtf.textContent = `${rtf.toFixed(2)}×`;
          }
          renderViz(msg.visualization);
        } else if (msg.type === "finished") {
          const t0 = performance.now();
          cleanupAudio();
          setControls(false);

          // Preload all 3 WAVs into RAM Blob URLs in parallel for 1ms seek & replay
          const [inBlob, voiceBlob, bgBlob] = await Promise.all([
            fetchBlobUrl(msg.input_url),
            fetchBlobUrl(msg.voice_url),
            fetchBlobUrl(msg.background_url),
          ]);
          const loadMs = Math.round(performance.now() - t0);
          metricReplay.textContent = `${loadMs} ms`;

          liveStatus.textContent = msg.limit_reached
            ? "60s limit reached — cached in RAM"
            : `Take ready · loaded in ${loadMs} ms`;

          liveResultPills.innerHTML = `
            <span class="pill pill-accent">${msg.speedup}× faster than real-time</span>
            <span class="pill">${msg.rtf}× RTF</span>
            <span class="pill">${msg.duration}s take</span>
            <span class="pill">${msg.device}</span>
          `;

          liveAudioIn.src = inBlob;
          liveAudioVoice.src = voiceBlob;
          liveAudioBg.src = bgBlob;
          liveDlIn.href = inBlob;
          liveDlVoice.href = voiceBlob;
          liveDlBg.href = bgBlob;
          liveResults.classList.remove("hidden");

          if (live.listenAfter) {
            liveAudioVoice.currentTime = 0;
            liveAudioVoice.play().catch(() => {});
          }
          ws.close();
        } else if (msg.type === "error") {
          showError(msg.message || "Streaming error");
          cleanupAudio();
          setControls(false);
          ws.close();
        }
      };

      ws.onclose = () => {
        if (live.active) {
          cleanupAudio();
          setControls(false);
        }
      };

      ws.send(JSON.stringify({ type: "start", sample_rate: sampleRate, max_seconds: 60, engine: selectedEngine }));

      await ctx.audioWorklet.addModule("/worklet.js");
      const source = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, "mic-stream-processor");
      const gain = ctx.createGain();
      // Mute monitor path to prevent feedback
      gain.gain.value = 0;

      node.port.onmessage = (e) => {
        if (ws.readyState === WebSocket.OPEN && live.active) {
          ws.send(e.data);
        }
      };

      source.connect(node);
      node.connect(gain);
      gain.connect(ctx.destination);

      live.source = source;
      live.node = node;
      live.gain = gain;
      setControls(true);
    } catch (err) {
      cleanupAudio();
      setControls(false);
      showError(err?.message || "Could not access microphone.");
      liveStatus.textContent = "Microphone unavailable";
    }
  }

  function finishRecording(listenAfter) {
    if (!live.active) return;
    live.listenAfter = listenAfter;
    liveStatus.textContent = "Flushing final frames…";
    cleanupAudio();
    if (live.ws && live.ws.readyState === WebSocket.OPEN) {
      live.ws.send(JSON.stringify({ type: "finish" }));
    } else {
      setControls(false);
    }
  }

  btnRecord.addEventListener("click", startRecording);
  btnListen.addEventListener("click", () => finishRecording(true));
  btnStop.addEventListener("click", () => finishRecording(false));

  // Spacebar shortcut on Live Mic tab
  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space") return;
    if (["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(document.activeElement?.tagName)) return;
    if (!panels.live.classList.contains("active")) return;
    e.preventDefault();
    if (live.active) finishRecording(true);
    else startRecording();
  });
})();
