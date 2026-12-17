#!/usr/bin/env python3
"""Read-only HTTP status server reporting live 1-second metrics for an active swap.py render."""

import argparse
import http.server
import json
import os
import re
import socketserver
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

FRAME_RE = re.compile(r"Processed\s+(\d+)\s+frames\s+\((\d+)/(\d+)\)\s+\|\s+([\d.]+)\s+fps\s+\|\s+ETA\s+(\d+)s")

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Motion Face Swap — Live 1s Monitor</title>
<style>
  :root { color-scheme: dark; --bg:#0b0f17; --card:#131a26; --border:#233044; --txt:#e6edf7; --muted:#8fa3bf; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; }
  * { box-sizing:border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin:0; padding:14px; background:var(--bg); color:var(--txt); }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px; max-width:680px; margin:0 auto 12px; }
  .row { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .badge { font-size:12px; padding:3px 9px; border-radius:999px; background:#0f293a; color:var(--acc); border:1px solid #1e4b66; }
  .badge.done { background:#0d2d22; color:var(--ok); border-color:#1c5e47; }
  h1 { font-size:16px; margin:0; }
  .bar-wrap { width:100%; height:12px; background:#0a0e14; border-radius:999px; overflow:hidden; border:1px solid var(--border); margin:10px 0 6px; }
  .bar { height:100%; background:linear-gradient(90deg, #38bdf8, #34d399); width:0%; transition:width 0.4s ease; }
  .grid { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:8px; margin-top:10px; }
  .stat { background:#0d131d; border:1px solid var(--border); border-radius:10px; padding:9px; }
  .lbl { font-size:11px; color:var(--muted); }
  .val { font-size:16px; font-weight:700; margin-top:2px; font-variant-numeric: tabular-nums; }
  .log { font-family: ui-monospace, monospace; font-size:11.5px; background:#080c12; border:1px solid var(--border); border-radius:10px; padding:10px; max-height:170px; overflow:auto; white-space:pre-wrap; color:#cbd5e1; margin-top:10px; }
  .pulse { display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--ok); margin-right:6px; animation:p 1s infinite; }
  @keyframes p { 0%,100%{opacity:1} 50%{opacity:.25} }
</style>
</head>
<body>
<div class="card">
  <div class="row">
    <h1><span class="pulse" id="dot"></span>Live Render Monitor (1s) · credit-Arpit09</h1>
    <span class="badge" id="state">CONNECTING</span>
  </div>
  <div class="bar-wrap"><div class="bar" id="bar"></div></div>
  <div class="row" style="font-size:12px;color:var(--muted)">
    <span id="pct">0.0%</span>
    <span id="clock">Tick: --:--:--</span>
  </div>
  <div class="grid">
    <div class="stat"><div class="lbl">Frames Done</div><div class="val" id="frames">- / -</div></div>
    <div class="stat"><div class="lbl">Current Frame Sec</div><div class="val" id="cursec">0s</div></div>
    <div class="stat"><div class="lbl">ETA Remaining</div><div class="val" id="eta">-</div></div>
    <div class="stat"><div class="lbl">Speed</div><div class="val" id="fps">-</div></div>
    <div class="stat"><div class="lbl">Python CPU / RSS</div><div class="val" id="cpu">-</div></div>
    <div class="stat"><div class="lbl">System Free RAM</div><div class="val" id="ram">-</div></div>
  </div>
  <div class="log" id="log">Waiting for live data...</div>
</div>
<script>
const URL = location.protocol.startsWith('http') ? '/status.json' : 'http://127.0.0.1:18765/status.json';
function fmtTime(s){ if(s==null||s<0) return '-'; const m=Math.floor(s/60), r=Math.floor(s%60); return m>0 ? `${m}m ${r}s` : `${r}s`; }
async function tick(){
  try{
    const res = await fetch(URL + '?_=' + Date.now(), {cache:'no-store'});
    const d = await res.json();
    const pct = d.total_output_frames ? Math.min(100, (d.written_frames / d.total_output_frames) * 100) : 0;
    document.getElementById('bar').style.width = pct.toFixed(1) + '%';
    document.getElementById('pct').textContent = `${pct.toFixed(1)}% (${d.written_frames}/${d.total_output_frames} frames, src ${d.source_frame}/${d.total_source_frames})`;
    document.getElementById('clock').textContent = 'Live: ' + d.timestamp + ' | Elapsed ' + fmtTime(d.elapsed_sec);
    const st = document.getElementById('state');
    st.textContent = d.status.toUpperCase();
    st.className = 'badge' + (d.status === 'done' ? ' done' : '');
    document.getElementById('frames').textContent = `${d.written_frames} / ${d.total_output_frames}`;
    document.getElementById('cursec').textContent = d.status === 'running' ? `${d.seconds_since_last_log}s (in batch)` : 'Done';
    document.getElementById('eta').textContent = fmtTime(d.live_eta_sec);
    document.getElementById('fps').textContent = `${d.fps.toFixed(3)} fps`;
    document.getElementById('cpu').textContent = `${d.proc_cpu_pct}% / ${d.proc_rss_mb} MB`;
    document.getElementById('ram').textContent = `${d.mem_avail_mb} MB free`;
    document.getElementById('log').textContent = d.tail.join('\\n');
  } catch(e){
    document.getElementById('state').textContent = 'OFFLINE / BLOCKED';
    document.getElementById('log').textContent = 'Could not reach local monitor at ' + URL + ' (' + e.message + ')';
  }
}
tick();
setInterval(tick, 1000);
</script>
</body>
</html>
"""


def read_proc_stats(pid: Optional[int]) -> Dict[str, Any]:
    if not pid:
        return {"alive": False, "cpu_pct": 0.0, "rss_mb": 0}
    try:
        out = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "pcpu=,rss="], text=True, timeout=2
        ).strip()
        if not out:
            return {"alive": False, "cpu_pct": 0.0, "rss_mb": 0}
        parts = out.split()
        return {
            "alive": True,
            "cpu_pct": float(parts[0]),
            "rss_mb": int(parts[1]) // 1024,
        }
    except Exception:
        return {"alive": False, "cpu_pct": 0.0, "rss_mb": 0}


def read_mem_avail_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0


def collect_status(
    log_path: Path, pid: Optional[int], total_out: int, start_ts: float, status_file: Optional[Path] = None
) -> Dict[str, Any]:
    if status_file is not None and status_file.exists():
        try:
            st = json.loads(status_file.read_text(errors="replace"))
            live_pid = st.get("pid") or pid
            pinfo = read_proc_stats(live_pid)
            sec_since = max(0, int(time.time() - float(st.get("updated_at", time.time()))))
            eta_raw = int(st.get("eta_sec", -1))
            done = st.get("status") == "done"
            live_eta = max(0, eta_raw - sec_since) if (eta_raw >= 0 and not done) else (0 if done else -1)
            lines = log_path.read_text(errors="replace").splitlines() if log_path.exists() else []
            return {
                "credit": "credit-Arpit09",
                "timestamp": time.strftime("%H:%M:%S"),
                "status": "done" if done else ("running" if pinfo["alive"] else "stopped"),
                "stage": st.get("stage", "working"),
                "written_frames": int(st.get("written_frames", 0)),
                "total_output_frames": int(st.get("total_output_frames", total_out)),
                "source_frame": int(st.get("source_frame", 0)),
                "total_source_frames": int(st.get("total_source_frames", 313)),
                "fps": float(st.get("fps", 0.0)),
                "logged_eta_sec": eta_raw,
                "live_eta_sec": live_eta,
                "seconds_since_last_log": sec_since,
                "elapsed_sec": int(st.get("elapsed_sec", int(time.time() - start_ts))),
                "proc_cpu_pct": pinfo["cpu_pct"],
                "proc_rss_mb": pinfo["rss_mb"],
                "mem_avail_mb": read_mem_avail_mb(),
                "tail": lines[-10:],
            }
        except Exception:
            pass

    lines = []
    if log_path.exists():
        lines = log_path.read_text(errors="replace").splitlines()

    written = 0
    src_frame = 0
    total_src = 313
    fps = 0.0
    eta = -1
    done = False
    for ln in lines:
        m = FRAME_RE.search(ln)
        if m:
            written = int(m.group(1))
            src_frame = int(m.group(2))
            total_src = int(m.group(3))
            fps = float(m.group(4))
            eta = int(m.group(5))
        if ln.startswith("Done in "):
            done = True
            written = total_out
            eta = 0

    mtime = log_path.stat().st_mtime if log_path.exists() else time.time()
    sec_since_log = max(0, int(time.time() - mtime))
    live_eta = max(0, eta - sec_since_log) if (eta >= 0 and not done) else (0 if done else -1)
    pinfo = read_proc_stats(pid)
    status = "done" if done else ("running" if pinfo["alive"] else "stopped")

    return {
        "credit": "credit-Arpit09",
        "timestamp": time.strftime("%H:%M:%S"),
        "status": status,
        "written_frames": written,
        "total_output_frames": total_out,
        "source_frame": src_frame,
        "total_source_frames": total_src,
        "fps": fps,
        "logged_eta_sec": eta,
        "live_eta_sec": live_eta,
        "seconds_since_last_log": sec_since_log,
        "elapsed_sec": int(time.time() - start_ts),
        "proc_cpu_pct": pinfo["cpu_pct"],
        "proc_rss_mb": pinfo["rss_mb"],
        "mem_avail_mb": read_mem_avail_mb(),
        "tail": lines[-10:],
    }


def make_handler(
    log_path: Path, pid: Optional[int], total_out: int, start_ts: float, status_file: Optional[Path] = None
):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/status.json":
                payload = json.dumps(collect_status(log_path, pid, total_out, start_ts, status_file)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            body = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--pid", type=int, default=0)
    parser.add_argument("--total-frames", type=int, default=157)
    parser.add_argument("--status-file", type=Path, default=None)
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()

    start_ts = args.log.stat().st_ctime if args.log.exists() else time.time()
    socketserver.TCPServer.allow_reuse_address = True
    handler = make_handler(args.log, args.pid or None, args.total_frames, start_ts, args.status_file)
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"Live monitor listening on http://127.0.0.1:{args.port}/", flush=True)
        httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
