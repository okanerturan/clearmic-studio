import path from "node:path";

const PORT = Number(process.env.PORT ?? 3000);
const BACKEND_HTTP = process.env.BACKEND_HTTP ?? "http://127.0.0.1:18765";
const BACKEND_WS = process.env.BACKEND_WS ?? "ws://127.0.0.1:18765";
const PUBLIC_DIR = path.join(import.meta.dir, "public");

function esc(str: string): string {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderStatusHtml(data: any): string {
  if (!data?.ready) {
    return `<span class="badge badge-warn"><span class="dot"></span>Warming up models…</span>`;
  }
  const kind = esc(data.device_kind || "cpu");
  return `
    <div class="badge-group">
      <span class="badge badge-${kind}">
        <span class="dot"></span>
        <strong>${esc(data.device)}</strong>
        <span class="sep">·</span>
        <span>${esc(data.realtime_model)} (20 ms look-ahead)</span>
      </span>
      <span class="badge badge-subtle">48 kHz Full-Band</span>
    </div>
  `;
}

function renderSamplesHtml(samples: any[]): string {
  if (!Array.isArray(samples) || samples.length === 0) {
    return `<p class="muted">No sample clips found.</p>`;
  }
  return samples
    .map(
      (s) => `
      <button
        type="button"
        class="sample-chip"
        hx-post="/api/isolate"
        hx-vals='${esc(JSON.stringify({ sample: s.id }))}'
        hx-target="#offline-results"
        hx-swap="innerHTML"
        hx-indicator="#offline-loading"
      >
        <span class="sample-name">${esc(s.label)}</span>
        <span class="sample-dur">${esc(String(s.duration))}s</span>
      </button>`
    )
    .join("");
}

function renderOfflineResultHtml(data: any): string {
  const plotsJson = esc(JSON.stringify(data.plots || {}));
  return `
    <div class="result-meta">
      <div class="meta-pills">
        <span class="pill pill-accent">${esc(String(data.speedup))}× faster than real-time</span>
        <span class="pill">${esc(String(data.rtf))}× RTF</span>
        <span class="pill">${esc(String(data.duration))}s audio in ${esc(String(data.elapsed))}s</span>
        <span class="pill">${esc(data.device)}</span>
      </div>
      <span class="source-name">${esc(data.source_name)}</span>
    </div>
    <div class="deck-grid" data-offline-plots="${plotsJson}">
      <div class="deck-card">
        <div class="deck-head">
          <span class="deck-title">Original Input</span>
          <a class="btn-ghost btn-xs" href="${esc(data.input_url)}" download="${esc(data.clip_id)}-input.wav">WAV</a>
        </div>
        <canvas class="spec-canvas" data-plot-key="input" height="110"></canvas>
        <audio controls preload="metadata" src="${esc(data.input_url)}"></audio>
      </div>
      <div class="deck-card deck-card-primary">
        <div class="deck-head">
          <span class="deck-title">Isolated Voice</span>
          <a class="btn-ghost btn-xs" href="${esc(data.voice_url)}" download="${esc(data.clip_id)}-voice.wav">WAV</a>
        </div>
        <canvas class="spec-canvas" data-plot-key="voice" height="110"></canvas>
        <audio controls preload="metadata" src="${esc(data.voice_url)}"></audio>
      </div>
      <div class="deck-card">
        <div class="deck-head">
          <span class="deck-title">Removed Background</span>
          <a class="btn-ghost btn-xs" href="${esc(data.background_url)}" download="${esc(data.clip_id)}-background.wav">WAV</a>
        </div>
        <canvas class="spec-canvas" data-plot-key="background" height="110"></canvas>
        <audio controls preload="metadata" src="${esc(data.background_url)}"></audio>
      </div>
    </div>
  `;
}

type WsData = {
  upstream: WebSocket | null;
  queue: (string | ArrayBuffer | Uint8Array)[];
};

const server = Bun.serve<WsData>({
  port: PORT,
  hostname: "127.0.0.1",
  async fetch(req, server) {
    const url = new URL(req.url);

    // WebSocket proxy for /ws/live
    if (url.pathname === "/ws/live") {
      const upgraded = server.upgrade(req, {
        data: { upstream: null, queue: [] },
      });
      if (upgraded) return undefined;
      return new Response("WebSocket upgrade failed", { status: 400 });
    }

    // HTMX Partials
    if (url.pathname === "/partials/status") {
      try {
        const res = await fetch(`${BACKEND_HTTP}/health`);
        const data = await res.json();
        return new Response(renderStatusHtml(data), {
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      } catch {
        return new Response(renderStatusHtml({ ready: false }), {
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      }
    }

    if (url.pathname === "/partials/samples") {
      try {
        const res = await fetch(`${BACKEND_HTTP}/examples`);
        const data = await res.json();
        return new Response(renderSamplesHtml(data), {
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      } catch {
        return new Response(`<p class="muted">Loading samples…</p>`, {
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      }
    }

    // Voice enrollment endpoints for VoxLock target-speaker extraction
    if (url.pathname === "/api/enroll") {
      if (req.method === "POST") {
        const formData = await req.formData();
        const res = await fetch(`${BACKEND_HTTP}/enroll`, { method: "POST", body: formData });
        const body = await res.text();
        return new Response(body, {
          status: res.status,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (req.method === "DELETE") {
        const res = await fetch(`${BACKEND_HTTP}/enroll`, { method: "DELETE" });
        const body = await res.text();
        return new Response(body, {
          status: res.status,
          headers: { "Content-Type": "application/json" },
        });
      }
    }

    // HTMX Offline Isolation Endpoint
    if (url.pathname === "/api/isolate" && req.method === "POST") {
      try {
        const formData = await req.formData();
        const res = await fetch(`${BACKEND_HTTP}/isolate`, {
          method: "POST",
          body: formData,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          return new Response(
            `<div class="alert-error">${esc(err.detail || "Isolation failed")}</div>`,
            { headers: { "Content-Type": "text/html; charset=utf-8" } }
          );
        }
        const data = await res.json();
        return new Response(renderOfflineResultHtml(data), {
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      } catch (e: any) {
        return new Response(
          `<div class="alert-error">Backend error: ${esc(e?.message || "unknown")}</div>`,
          { headers: { "Content-Type": "text/html; charset=utf-8" } }
        );
      }
    }

    // Proxy audio & example assets with full HTTP Range support for 1ms seek/replay
    if (url.pathname.startsWith("/api/audio/") || url.pathname.startsWith("/api/examples/")) {
      const target = `${BACKEND_HTTP}${url.pathname.replace(/^\/api/, "")}`;
      const fwdHeaders: Record<string, string> = {};
      const range = req.headers.get("range");
      if (range) fwdHeaders["Range"] = range;
      const res = await fetch(target, { headers: fwdHeaders });
      const outHeaders = new Headers();
      for (const h of [
        "Content-Type",
        "Content-Length",
        "Content-Range",
        "Accept-Ranges",
        "Content-Disposition",
        "Cache-Control",
      ]) {
        const val = res.headers.get(h);
        if (val) outHeaders.set(h, val);
      }
      return new Response(res.body, {
        status: res.status,
        headers: outHeaders,
      });
    }

    // Static files
    let relPath = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
    const filePath = path.join(PUBLIC_DIR, relPath);
    if (!filePath.startsWith(PUBLIC_DIR)) {
      return new Response("Forbidden", { status: 403 });
    }
    const file = Bun.file(filePath);
    if (await file.exists()) {
      return new Response(file);
    }
    return new Response("Not Found", { status: 404 });
  },

  websocket: {
    open(ws) {
      const upstream = new WebSocket(`${BACKEND_WS}/ws/live`);
      upstream.binaryType = "arraybuffer";
      ws.data.upstream = upstream;

      upstream.onopen = () => {
        for (const item of ws.data.queue) {
          upstream.send(item);
        }
        ws.data.queue = [];
      };

      upstream.onmessage = (event) => {
        if (ws.readyState === 1) {
          ws.send(event.data);
        }
      };

      upstream.onclose = () => {
        if (ws.readyState === 1) ws.close();
      };

      upstream.onerror = () => {
        if (ws.readyState === 1) {
          ws.send(JSON.stringify({ type: "error", message: "Backend WebSocket error" }));
          ws.close();
        }
      };
    },

    message(ws, message) {
      const upstream = ws.data.upstream;
      if (!upstream) return;
      if (upstream.readyState === WebSocket.OPEN) {
        upstream.send(message);
      } else if (upstream.readyState === WebSocket.CONNECTING) {
        ws.data.queue.push(message);
      }
    },

    close(ws) {
      const upstream = ws.data.upstream;
      if (upstream && upstream.readyState <= WebSocket.OPEN) {
        upstream.close();
      }
      ws.data.upstream = null;
      ws.data.queue = [];
    },
  },
});

console.log(`[bun] Voice Isolator Studio listening on http://127.0.0.1:${server.port}`);
