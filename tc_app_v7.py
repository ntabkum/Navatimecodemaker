import datetime
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from flask import Flask, jsonify, render_template_string, request
import numpy as np
import ntplib
import requests

try:
    import psutil  # optional: gives adapter names; falls back to sockets if missing
except ImportError:
    psutil = None

try:
    import sounddevice as sd
except OSError as _e:
    sd = None
    print(f"WARNING: server audio library unavailable ({_e}). Browser audio still works.")

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

app = Flask(__name__)

state = {
    "running": False,
    "time_source": "pc",
    "ntp_server": "pool.ntp.org",
    "time_server_url": "",
    "fps": 29.97,
    "timezone": "local",
    "drop_frame": True,
    "manual_start": "00:00:00:00",
    "audio_device": "browser",
    "sample_rate": 48000,
    "offset_seconds": 0.0,
    "current_timecode": "00:00:00:00",
    "clock_offset": 0.0,
}

audio_thread = None
_ltc_level = 1.0
AMPLITUDE = 0.5


def get_tz(name):
    if not name or name == "local":
        return None
    hours = int(name)
    if not -12 <= hours <= 12:
        raise ValueError("Time zone offset must be between UTC-12 and UTC+12")
    return datetime.timezone(datetime.timedelta(hours=hours))


TZ_OPTIONS = '<option value="local">Local (Server PC\'s time zone)</option>' + "".join(
    f'<option value="{h}">{"UTC" if h == 0 else f"UTC{h:+d}"}</option>'
    for h in range(12, -13, -1)
)


def real_fps(fps):
    if abs(fps - 23.976) < 0.01:
        return 24000.0 / 1001.0
    if abs(fps - 29.97) < 0.01:
        return 30000.0 / 1001.0
    return float(fps)


def frame_to_timecode(n, nominal, drop):
    if drop:
        frames_per_day = 2589408
        n %= frames_per_day
        d, mm = divmod(n, 17982)
        n += 18 * d + (2 * ((mm - 2) // 1798) if mm >= 2 else 0)
    else:
        n %= nominal * 86400
    f = n % nominal
    s = (n // nominal) % 60
    m = (n // (nominal * 60)) % 60
    h = (n // (nominal * 3600)) % 24
    return h, m, s, f


def timecode_to_frame(text, nominal, drop):
    parts = text.replace(";", ":").replace(".", ":").strip().split(":")
    if len(parts) != 4:
        raise ValueError("Start time must look like HH:MM:SS:FF")
    h, m, s, f = (int(p) for p in parts)
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60 and 0 <= f < nominal):
        raise ValueError(f"Start time out of range for {nominal} frames/sec")
    if drop:
        if s == 0 and f < 2 and m % 10 != 0:
            raise ValueError(
                "Frames 00 and 01 do not exist at the start of this minute in drop-frame"
            )
        total_minutes = 60 * h + m
        return (h * 3600 + m * 60 + s) * 30 + f - 2 * (total_minutes - total_minutes // 10)
    return (h * 3600 + m * 60 + s) * nominal + f


def encode_smpte_frame(h, m, s, f, fps=30.0, sample_rate=48000,
                       drop_frame=False, samples_per_frame=None):
    global _ltc_level
    nominal = int(round(fps))
    if samples_per_frame is None:
        samples_per_frame = int(round(sample_rate / real_fps(fps)))

    bits = [0] * 80

    def put(start, count, value):
        for i in range(count):
            bits[start + i] = (value >> i) & 1

    put(0, 4, f % 10)
    put(8, 2, f // 10)
    bits[10] = 1 if drop_frame else 0
    put(16, 4, s % 10)
    put(24, 3, s // 10)
    put(32, 4, m % 10)
    put(40, 3, m // 10)
    put(48, 4, h % 10)
    put(56, 2, h // 10)
    bits[64:80] = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1]

    parity_pos = 59 if nominal == 25 else 27
    if bits.count(0) % 2 == 1:
        bits[parity_pos] = 1

    edges = (np.arange(81) * samples_per_frame) // 80
    out = np.empty(samples_per_frame, dtype=np.float32)
    level = _ltc_level
    for i, bit in enumerate(bits):
        start, end = int(edges[i]), int(edges[i + 1])
        n = end - start
        level = -level
        seg = np.full(n, level, dtype=np.float32)
        if bit == 1:
            seg[n // 2:] = -level
            level = -level
        out[start:end] = seg
    _ltc_level = level
    return out * AMPLITUDE


def sync_external_clock():
    if state["time_source"] == "ntp":
        try:
            ntp_client = ntplib.NTPClient()
            response = ntp_client.request(state["ntp_server"], version=3, timeout=1.5)
            state["clock_offset"] = response.tx_time - time.time()
        except Exception:
            pass
    elif state["time_source"] == "server" and state["time_server_url"]:
        try:
            resp = requests.get(state["time_server_url"], timeout=1.0)
            data = resp.json()
            server_time = float(data.get("time", data.get("timestamp", time.time())))
            state["clock_offset"] = server_time - time.time()
        except Exception:
            pass
    else:
        state["clock_offset"] = 0.0


def audio_generator_worker():
    try:
        sample_rate = state["sample_rate"]
        fps = state["fps"]
        rfps = real_fps(fps)
        nominal = int(round(fps))
        drop = bool(state["drop_frame"]) and nominal == 30 and rfps != 30.0
        sample_acc = 0.0

        tz = get_tz(state["timezone"]) if state["time_source"] == "ntp" else None

        manual_start_sod = 0.0
        manual_t0 = time.time()
        if state["time_source"] == "manual":
            start_frame = timecode_to_frame(state["manual_start"], nominal, drop)
            manual_start_sod = start_frame / rfps

        device_val = state["audio_device"]
        device = None if device_val in ("", "default", None) else int(device_val)

        stream = sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32", device=device
        )
        stream.start()

        last_sync = 0.0
        while state["running"] and state["audio_device"] != "browser":
            now = time.time()
            if state["time_source"] in ("ntp", "server") and now - last_sync > 15:
                sync_external_clock()
                last_sync = now

            current_time = time.time() + state["clock_offset"] + state["offset_seconds"] + stream.latency

            if state["time_source"] == "manual":
                seconds_of_day = (
                    manual_start_sod
                    + (time.time() - manual_t0)
                    + state["offset_seconds"]
                    + stream.latency
                ) % 86400.0
            else:
                dt = datetime.datetime.fromtimestamp(current_time, tz=tz)
                seconds_of_day = (
                    dt.hour * 3600 + dt.minute * 60 + dt.second
                    + dt.microsecond / 1_000_000.0
                )
            frame_no = int(seconds_of_day * rfps)
            h, m, s, f = frame_to_timecode(frame_no, nominal, drop)

            sep = ";" if drop else ":"
            state["current_timecode"] = f"{h:02d}:{m:02d}:{s:02d}{sep}{f:02d}"

            sample_acc += sample_rate / rfps
            spf = int(sample_acc)
            sample_acc -= spf

            frame_audio = encode_smpte_frame(
                h, m, s, f, fps=fps, sample_rate=sample_rate,
                drop_frame=drop, samples_per_frame=spf,
            )
            stream.write(frame_audio)

        stream.stop()
        stream.close()
    except Exception as e:
        print(f"Audio Stream Error: {e}")
        state["running"] = False


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="theme-color" content="#0f172a">
    <title>Nava Timecode Maker</title>
    <style>
        /* Theme colours are CSS variables. These are the Midnight defaults; the
           script in <head> overwrites them from the saved theme before first paint. */
        :root {
            --bg: #0f172a; --card: #1e293b; --card-border: transparent; --text: #f8fafc; --muted: #cbd5e1;
            --accent: #38bdf8; --input-bg: #0f172a; --border: #475569;
            --disp-bg: #020617; --disp-border: #334155; --disp-text: #4ade80;
            --go: #22c55e; --go-hover: #16a34a; --stop: #ef4444; --stop-hover: #dc2626;
            --btn-text: #ffffff; --shadow: rgba(0,0,0,0.5);
        }

        /* Everything is sized in rem. fitToWindow() sets the root size so the whole
           interface fits the window; this value is only the starting point. */
        html { -webkit-text-size-adjust: 100%; font-size: 16px; }
        *, *::before, *::after { box-sizing: border-box; }
        [hidden] { display: none !important; }
        :focus-visible { outline: 0.15rem solid var(--accent); outline-offset: 0.1rem; }
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0;
               padding: max(0.6rem, env(safe-area-inset-top)) max(0.6rem, env(safe-area-inset-right)) max(0.6rem, env(safe-area-inset-bottom)) max(0.6rem, env(safe-area-inset-left));
               display: flex; min-height: 100vh; min-height: 100dvh; }
        /* margin:auto centres the card, and still allows scrolling if the window is tiny */
        .container { width: 100%; max-width: 44rem; margin: auto; background: var(--card); border: 1px solid var(--card-border); padding: 1.25rem; border-radius: 0.75rem; box-shadow: 0 0.6rem 1.6rem var(--shadow); }
        .stage { container-type: inline-size; min-width: 0; }
        .controls { min-width: 0; }
        /* Wide windows: timecode on the left, controls on the right */
        .container.wide-layout { max-width: 76rem; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 1.5rem; align-items: center; }
        .wide-layout .tc-display { margin-bottom: 0; }
        h1 { font-size: 1.6rem; margin: 0 0 1.2rem; color: var(--accent); text-align: center; }
        .tc-display { background: var(--disp-bg); border: 0.12rem solid var(--disp-border); font-family: ui-monospace, Menlo, Consolas, monospace;
                      font-size: 2.4rem; white-space: nowrap; overflow: hidden; text-align: center; padding: 0.4em 0.2em;
                      border-radius: 0.5rem; color: var(--disp-text); letter-spacing: 0.02em; margin-bottom: 1.5rem; box-shadow: inset 0 0.12rem 0.4rem rgba(0,0,0,0.8); }
        /* Timecode fills the card width and grows/shrinks with it */
        @supports (font-size: 1cqw) {
            .tc-display { font-size: 12.5cqw; }
        }
        .status-badge { display: inline-block; padding: 0.3rem 0.7rem; border-radius: 0.3rem; font-size: 0.85rem; font-weight: bold; text-transform: uppercase; margin-bottom: 1.2rem; color: var(--btn-text); }
        .stopped { background: var(--stop); }
        .running { background: var(--go); }

        /* Tabs */
        .tabs { display: flex; gap: 0.25rem; margin-bottom: 1.25rem; border-bottom: 1px solid var(--border); }
        label { display: block; font-size: 0.9rem; margin-bottom: 0.35rem; color: var(--muted); }
        select, input { width: 100%; min-width: 0; min-height: 2.75rem; padding: 0.6rem 0.75rem; font-size: 1rem; background: var(--input-bg); border: 1px solid var(--border); color: var(--text); border-radius: 0.4rem; -webkit-appearance: none; appearance: none; }
        /* Phones/tablets zoom into inputs smaller than 16px */
        @media (pointer: coarse) { select, input { font-size: max(16px, 1rem); } }
        select { text-overflow: ellipsis; background-image: linear-gradient(45deg, transparent 50%, var(--muted) 50%), linear-gradient(135deg, var(--muted) 50%, transparent 50%); background-position: calc(100% - 1.1rem) 50%, calc(100% - 0.8rem) 50%; background-size: 0.3rem 0.3rem, 0.3rem 0.3rem; background-repeat: no-repeat; padding-right: 2.2rem; }
        button { touch-action: manipulation; -webkit-tap-highlight-color: transparent; }
        button { flex: 1; min-height: 3rem; padding: 0.75rem; font-size: 1rem; font-weight: bold; border: none; border-radius: 0.4rem; cursor: pointer; transition: background 0.2s, color 0.2s; }
        .tab { min-height: 2.6rem; padding: 0.5rem 0.75rem; background: transparent; color: var(--muted); border-bottom: 0.2rem solid transparent; border-radius: 0.4rem 0.4rem 0 0; font-weight: 600; margin-bottom: -1px; }
        .tab:hover { color: var(--text); }
        .tab[aria-selected="true"] { color: var(--accent); border-bottom-color: var(--accent); }

        /* Generator form: fields flow into as many columns as fit */
        #configForm, .settings-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr)); gap: 1rem 1.25rem; align-items: start; }
        .form-group { margin: 0; min-width: 0; }
        .form-group.wide { grid-column: 1 / -1; }
        .actions { grid-column: 1 / -1; display: flex; gap: 0.75rem; margin-top: 0.75rem; }
        #startBtn { background: var(--go); color: var(--btn-text); }
        #startBtn:hover { background: var(--go-hover); }
        #stopBtn { background: var(--stop); color: var(--btn-text); }
        #stopBtn:hover { background: var(--stop-hover); }
        .conditional { display: none; }

        /* Settings panel */
        #panelSettings { display: grid; gap: 1.6rem; }
        .seg { display: flex; gap: 0.5rem; }
        .seg-btn { min-height: 2.75rem; background: var(--input-bg); color: var(--text); border: 1px solid var(--border); font-weight: 600; }
        .seg-btn:hover { border-color: var(--accent); }
        .seg-btn[aria-pressed="true"] { background: var(--accent); color: var(--bg); border-color: var(--accent); }
        .theme-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8rem), 1fr)); gap: 0.75rem; }
        .theme-card { display: flex; flex-direction: column; align-items: flex-start; gap: 0.6rem; min-height: 4.5rem; padding: 0.75rem; border: 1px solid rgba(128,128,128,0.55); text-align: left; font-weight: 600; }
        .theme-card .chips { display: flex; gap: 0.3rem; }
        .theme-card .chips i { display: block; width: 1rem; height: 1rem; border-radius: 50%; border: 1px solid rgba(128,128,128,0.55); }
        .theme-card[aria-pressed="true"] { outline: 0.18rem solid var(--accent); outline-offset: 0.15rem; }
        .theme-card .chips { width: 100%; align-items: center; }
        .theme-card[aria-pressed="true"] .chips::after { content: "✓"; margin-left: auto; font-size: 0.95rem; }
        .settings-footer { display: flex; flex-wrap: wrap; gap: 0.75rem; justify-content: space-between; }
        .settings-stack { display: grid; gap: 1.2rem; }
        #panelSettings h2 { font-size: 1rem; margin: 0 0 0.9rem; padding-bottom: 0.4rem; color: var(--accent); border-bottom: 1px solid var(--border); }
        .primary-btn { flex: 1 1 12rem; background: var(--accent); color: var(--bg); }
        .primary-btn:hover { filter: brightness(1.12); }
        .summary { grid-column: 1 / -1; text-align: center; font-size: 0.95rem; color: var(--muted); }
        .note { grid-column: 1 / -1; padding: 0.6rem 0.8rem; border: 1px solid var(--accent); border-radius: 0.4rem; font-size: 0.9rem; color: var(--text); }
        .ghost-btn { flex: none; min-height: 2.5rem; background: transparent; color: var(--text); border: 1px solid var(--border); font-weight: 600; }
        .ghost-btn:hover { border-color: var(--accent); }

    </style>
    <script>
        // Interface settings (size + theme). Applied here, before first paint, to avoid a flash.
        const THEMES = {
            midnight: { name: 'Midnight', scheme: 'dark', vars: {
                'bg': '#0f172a', 'card': '#1e293b', 'card-border': 'transparent', 'text': '#f8fafc', 'muted': '#cbd5e1',
                'accent': '#38bdf8', 'input-bg': '#0f172a', 'border': '#475569',
                'disp-bg': '#020617', 'disp-border': '#334155', 'disp-text': '#4ade80',
                'go': '#22c55e', 'go-hover': '#16a34a', 'stop': '#ef4444', 'stop-hover': '#dc2626',
                'btn-text': '#ffffff', 'shadow': 'rgba(0,0,0,0.5)' } },
            daylight: { name: 'Daylight', scheme: 'light', vars: {
                'bg': '#e2e8f0', 'card': '#ffffff', 'card-border': '#cbd5e1', 'text': '#0f172a', 'muted': '#475569',
                'accent': '#0369a1', 'input-bg': '#f8fafc', 'border': '#94a3b8',
                'disp-bg': '#0f172a', 'disp-border': '#475569', 'disp-text': '#4ade80',
                'go': '#15803d', 'go-hover': '#166534', 'stop': '#dc2626', 'stop-hover': '#b91c1c',
                'btn-text': '#ffffff', 'shadow': 'rgba(15,23,42,0.18)' } },
            ocean: { name: 'Ocean', scheme: 'dark', vars: {
                'bg': '#082f49', 'card': '#0c4a6e', 'card-border': 'transparent', 'text': '#f0f9ff', 'muted': '#bae6fd',
                'accent': '#67e8f9', 'input-bg': '#082f49', 'border': '#2b7ba8',
                'disp-bg': '#04202f', 'disp-border': '#0e7490', 'disp-text': '#67e8f9',
                'go': '#0d9488', 'go-hover': '#0f766e', 'stop': '#e11d48', 'stop-hover': '#be123c',
                'btn-text': '#ffffff', 'shadow': 'rgba(0,0,0,0.45)' } },
            ember: { name: 'Ember', scheme: 'dark', vars: {
                'bg': '#1c1008', 'card': '#2b1a0e', 'card-border': 'transparent', 'text': '#fff7ed', 'muted': '#fed7aa',
                'accent': '#fb923c', 'input-bg': '#1c1008', 'border': '#7c4a24',
                'disp-bg': '#0f0802', 'disp-border': '#7c2d12', 'disp-text': '#fbbf24',
                'go': '#16a34a', 'go-hover': '#15803d', 'stop': '#dc2626', 'stop-hover': '#b91c1c',
                'btn-text': '#ffffff', 'shadow': 'rgba(0,0,0,0.55)' } },
            contrast: { name: 'High Contrast', scheme: 'dark', vars: {
                'bg': '#000000', 'card': '#000000', 'card-border': '#ffffff', 'text': '#ffffff', 'muted': '#e5e5e5',
                'accent': '#ffff00', 'input-bg': '#000000', 'border': '#ffffff',
                'disp-bg': '#000000', 'disp-border': '#ffffff', 'disp-text': '#00ff00',
                'go': '#15803d', 'go-hover': '#166534', 'stop': '#b91c1c', 'stop-hover': '#991b1b',
                'btn-text': '#ffffff', 'shadow': 'rgba(0,0,0,0)' } }
        };
        const SIZES = ['100', '75', '50'];
        const SETTINGS_KEY = 'nava_tc_settings';
        const DEFAULT_SETTINGS = { size: '100', theme: 'midnight' };
        let uiSettings = Object.assign({}, DEFAULT_SETTINGS);
        try {
            const raw = localStorage.getItem(SETTINGS_KEY);
            if (raw) Object.assign(uiSettings, JSON.parse(raw));
        } catch (e) {}
        uiSettings.size = String(uiSettings.size);
        if (!SIZES.includes(uiSettings.size)) uiSettings.size = DEFAULT_SETTINGS.size;
        if (!THEMES[uiSettings.theme]) uiSettings.theme = DEFAULT_SETTINGS.theme;

        function applySettings() {
            const root = document.documentElement;
            const theme = THEMES[uiSettings.theme];
            for (const key in theme.vars) root.style.setProperty('--' + key, theme.vars[key]);
            root.style.colorScheme = theme.scheme;
            root.setAttribute('data-size', uiSettings.size);
            const meta = document.querySelector('meta[name="theme-color"]');
            if (meta) meta.setAttribute('content', theme.vars['bg']);
        }

        function saveSettings() {
            try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(uiSettings)); } catch (e) {}
        }

        applySettings();
    </script>
</head>
<body>
    <div class="container">
        <div class="stage">
        <h1>Nava Timecode Maker</h1>
        
        <div style="text-align: center;">
            <span id="statusBadge" class="status-badge stopped">Stopped</span>
        </div>
        
        <div class="tc-display" id="tcDisplay">00:00:00:00</div>
        </div>

        <div class="controls">

        <div class="tabs" role="tablist">
            <button type="button" class="tab" id="tabGenBtn" role="tab" aria-selected="true" aria-controls="configForm" onclick="showTab('gen')">Generator</button>
            <button type="button" class="tab" id="tabSetBtn" role="tab" aria-selected="false" aria-controls="panelSettings" onclick="showTab('settings')">Settings</button>
        </div>

        <form id="configForm" role="tabpanel" aria-labelledby="tabGenBtn">
            <div class="summary" id="summaryLine"></div>
            <div class="note" id="applyNote" role="status" hidden></div>

            <div class="form-group wide">
                <label>Audio Output Device</label>
                <select id="audio_device" name="audio_device">
                    <option value="browser">This Device / Browser Audio</option>
                    <option value="default">Host Server Default Audio</option>
                </select>
            </div>

            <div class="form-group">
                <label>Time Offset (Seconds)</label>
                <input type="number" step="0.1" id="offset_seconds" name="offset_seconds" value="0">
            </div>

            <div class="actions">
                <button type="button" id="startBtn" onclick="startGenerator()">Start Generator</button>
                <button type="button" id="stopBtn" onclick="stopGenerator()">Stop</button>
            </div>
        </form>

        <div id="panelSettings" role="tabpanel" aria-labelledby="tabSetBtn" hidden>
            <section>
                <h2>Timecode</h2>
                <div class="settings-grid">
            <div class="form-group">
                <label>Time Source</label>
                <select id="time_source" name="time_source" onchange="toggleSourceFields()">
                    <option value="pc">Clock (Synced)</option>
                    <option value="ntp">NTP Server</option>
                    <option value="server">Custom Time Server (REST JSON)</option>
                    <option value="manual">Manual Start Time</option>
                </select>
            </div>

            <div class="form-group conditional" id="manualField">
                <label>Start Time (HH:MM:SS:FF)</label>
                <input type="text" id="manual_start" name="manual_start" value="00:00:00:00" placeholder="01:00:00:00" maxlength="11">
            </div>

            <div class="form-group conditional" id="ntpField">
                <label>NTP Server Address</label>
                <input type="text" id="ntp_server" name="ntp_server" value="pool.ntp.org">
            </div>

            <div class="form-group conditional" id="tzField">
                <label>Time Zone</label>
                <select id="timezone" name="timezone">
                    {{ tz_options|safe }}
                </select>
            </div>

            <div class="form-group conditional wide" id="serverField">
                <label>Time Server URL</label>
                <input type="text" id="time_server_url" name="time_server_url" placeholder="http://your-server/time">
            </div>

            <div class="form-group">
                <label>Frame Rate (FPS)</label>
                <select id="fps" name="fps" onchange="toggleSourceFields()">
                    <option value="23.976">23.976 FPS</option>
                    <option value="24">24 FPS</option>
                    <option value="25">25 FPS (PAL)</option>
                    <option value="29.97" selected>29.97 FPS</option>
                    <option value="30">30 FPS</option>
                </select>
            </div>

            <div class="form-group conditional" id="dfField">
                <label>29.97 Counting Mode</label>
                <select id="drop_frame" name="drop_frame">
                    <option value="true" selected>DF (Drop Frame)</option>
                    <option value="false">NDF (Non-Drop Frame)</option>
                </select>
            </div>

                </div>
            </section>

            <section>
                <h2>Interface</h2>
                <div class="settings-stack">
                    <div>
                        <label id="sizeLabel">Interface Size</label>
                        <div class="seg" id="sizeSeg" role="group" aria-labelledby="sizeLabel">
                            <button type="button" class="seg-btn" data-size="100" aria-pressed="true">100%</button>
                            <button type="button" class="seg-btn" data-size="75" aria-pressed="false">75%</button>
                            <button type="button" class="seg-btn" data-size="50" aria-pressed="false">50%</button>
                        </div>
                    </div>
                    <div>
                        <label id="themeLabel">Theme</label>
                        <div class="theme-grid" id="themeGrid" role="group" aria-labelledby="themeLabel"></div>
                    </div>
                </div>
            </section>

            <div class="settings-footer">
                <button type="button" class="ghost-btn" id="resetSettingsBtn">Reset to defaults</button>
                <button type="button" class="primary-btn" id="saveApplyBtn">Save and Apply</button>
            </div>
        </div>
        </div>
    </div>

    <script>
        const isRemoteClient = !['localhost', '127.0.0.1', '::1'].includes(window.location.hostname);

        let audioCtx = null;
        let scriptNode = null;
        let browserRunning = false;
        let serverClockDelta = 0;

        let ltcLevel = 1.0;
        let sampleAcc = 0.0;
        let frameBuffer = new Float32Array(0);
        let frameReadPos = 0;
        let manualStartSod = 0;
        let manualT0 = 0;

        // ---- Fit to window ----
        // Tries a stacked and a side-by-side layout, finds the largest root font size
        // at which each one fits the window, and keeps whichever comes out bigger.
        const LAYOUTS = [
            { wide: false, minWidthRem: 23 },
            { wide: true,  minWidthRem: 46 }
        ];
        const MAX_FONT = 48;
        let fitQueued = false;
        let lastWidth = 0;

        function fitToWindow() {
            fitQueued = false;
            const root = document.documentElement;
            const box = document.querySelector('.container');
            const width = root.clientWidth;
            const height = window.innerHeight;
            // Below this size text is unreadable, so the page scrolls instead
            const minFont = window.matchMedia('(pointer: coarse)').matches ? 12 : 8;
            lastWidth = width;

            const fits = (px) => {
                root.style.fontSize = px + 'px';
                const style = getComputedStyle(document.body);
                const needed = box.offsetHeight + parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
                return needed <= height && root.scrollWidth <= width;
            };

            let best = null;
            LAYOUTS.forEach(layout => {
                const limit = Math.min(MAX_FONT, width / layout.minWidthRem);
                if (layout.wide && limit < minFont) return;
                box.classList.toggle('wide-layout', layout.wide);
                let lo = minFont;
                let hi = Math.max(minFont, limit);
                if (fits(hi)) {
                    lo = hi;
                } else {
                    for (let i = 0; i < 9; i++) {
                        const mid = (lo + hi) / 2;
                        if (fits(mid)) lo = mid; else hi = mid;
                    }
                }
                const ok = fits(lo);
                if (!best || (ok && !best.ok) || (ok === best.ok && lo > best.size + 0.25)) {
                    best = { wide: layout.wide, size: lo, ok: ok };
                }
            });

            box.classList.toggle('wide-layout', best.wide);
            // Interface Size is a fraction of the best fit
            const scaled = best.size * (Number(uiSettings.size) / 100);
            root.style.fontSize = Math.max(minFont, scaled) + 'px';
        }

        function scheduleFit() {
            if (fitQueued) return;
            fitQueued = true;
            requestAnimationFrame(fitToWindow);
        }

        window.addEventListener('resize', () => {
            // An on-screen keyboard only changes the height: don't shrink while typing
            const typing = document.activeElement && document.activeElement.tagName === 'INPUT';
            if (typing && window.matchMedia('(pointer: coarse)').matches &&
                document.documentElement.clientWidth === lastWidth) return;
            scheduleFit();
        });

        function toggleSourceFields() {
            const src = document.getElementById('time_source').value;
            document.getElementById('ntpField').style.display = (src === 'ntp') ? 'block' : 'none';
            document.getElementById('serverField').style.display = (src === 'server') ? 'block' : 'none';
            document.getElementById('tzField').style.display = (src === 'ntp') ? 'block' : 'none';
            document.getElementById('manualField').style.display = (src === 'manual') ? 'block' : 'none';
            const fps = parseFloat(document.getElementById('fps').value);
            document.getElementById('dfField').style.display = (fps === 29.97) ? 'block' : 'none';
            scheduleFit();
        }

        async function loadDevices() {
            const res = await fetch('/api/devices');
            const devices = await res.json();
            const select = document.getElementById('audio_device');

            select.innerHTML = `
                <option value="browser">This Device / Browser Audio (Recommended for Remote)</option>
                <option value="default">Host Server Default Audio (Server PC Out)</option>
            `;

            devices.forEach(d => {
                const opt = document.createElement('option');
                opt.value = d.id;
                opt.textContent = `Host Server: ${d.name} (${d.hostapi})`;
                select.appendChild(opt);
            });

            select.value = 'browser';
        }

        function realFps(fps) {
            if (Math.abs(fps - 23.976) < 0.01) return 24000.0 / 1001.0;
            if (Math.abs(fps - 29.97) < 0.01) return 30000.0 / 1001.0;
            return fps;
        }

        function frameToTimecode(n, nominal, drop) {
            if (drop) {
                n = ((n % 2589408) + 2589408) % 2589408;
                const d = Math.floor(n / 17982);
                const mm = n % 17982;
                n += 18 * d + (mm >= 2 ? 2 * Math.floor((mm - 2) / 1798) : 0);
            } else {
                const dayFrames = nominal * 86400;
                n = ((n % dayFrames) + dayFrames) % dayFrames;
            }
            const f = n % nominal;
            const s = Math.floor(n / nominal) % 60;
            const m = Math.floor(n / (nominal * 60)) % 60;
            const h = Math.floor(n / (nominal * 3600)) % 24;
            return [h, m, s, f];
        }

        function timecodeToFrame(text, nominal, drop) {
            const parts = text.replace(/;/g, ':').replace(/[.]/g, ':').trim().split(':');
            if (parts.length !== 4) throw new Error('Start time must look like HH:MM:SS:FF');
            const [h, m, s, f] = parts.map(Number);
            if ([h, m, s, f].some(isNaN) || h < 0 || h >= 24 || m < 0 || m >= 60 || s < 0 || s >= 60 || f < 0 || f >= nominal) {
                throw new Error(`Start time out of range for ${nominal} frames/sec`);
            }
            if (drop) {
                if (s === 0 && f < 2 && m % 10 !== 0) {
                    throw new Error('Frames 00 and 01 do not exist at the start of this minute in drop-frame');
                }
                const totalMinutes = 60 * h + m;
                return (h * 3600 + m * 60 + s) * 30 + f - 2 * (totalMinutes - Math.floor(totalMinutes / 10));
            }
            return (h * 3600 + m * 60 + s) * nominal + f;
        }

        function encodeSmpteFrame(h, m, s, f, nominal, drop, spf) {
            const bits = new Array(80).fill(0);
            const put = (start, count, val) => {
                for (let i = 0; i < count; i++) bits[start + i] = (val >> i) & 1;
            };
            put(0, 4, f % 10);
            put(8, 2, Math.floor(f / 10));
            bits[10] = drop ? 1 : 0;
            put(16, 4, s % 10);
            put(24, 3, Math.floor(s / 10));
            put(32, 4, m % 10);
            put(40, 3, Math.floor(m / 10));
            put(48, 4, h % 10);
            put(56, 2, Math.floor(h / 10));

            const sync = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1];
            for (let i = 0; i < 16; i++) bits[64 + i] = sync[i];

            const parityPos = (nominal === 25) ? 59 : 27;
            const zeros = bits.filter(b => b === 0).length;
            if (zeros % 2 === 1) bits[parityPos] = 1;

            const out = new Float32Array(spf);
            let level = ltcLevel;
            for (let i = 0; i < 80; i++) {
                const start = Math.floor((i * spf) / 80);
                const end = Math.floor(((i + 1) * spf) / 80);
                const mid = start + Math.floor((end - start) / 2);
                level = -level;
                if (bits[i] === 1) {
                    for (let j = start; j < mid; j++) out[j] = level * 0.5;
                    level = -level;
                    for (let j = mid; j < end; j++) out[j] = level * 0.5;
                } else {
                    for (let j = start; j < end; j++) out[j] = level * 0.5;
                }
            }
            ltcLevel = level;
            return out;
        }

        function startBrowserAudio(config, serverClockOffset) {
            stopBrowserAudio();
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            audioCtx = new AudioContextClass({ sampleRate: 48000 });
            if (audioCtx.state === 'suspended') audioCtx.resume();

            const sampleRate = audioCtx.sampleRate;
            const fps = config.fps;
            const rfps = realFps(fps);
            const nominal = Math.round(fps);
            const drop = Boolean(config.drop_frame) && nominal === 30 && rfps !== 30.0;

            ltcLevel = 1.0;
            sampleAcc = 0.0;
            frameBuffer = new Float32Array(0);
            frameReadPos = 0;

            if (config.time_source === 'manual') {
                const startFrame = timecodeToFrame(config.manual_start, nominal, drop);
                manualStartSod = startFrame / rfps;
                manualT0 = Date.now() / 1000.0;
            }

            scriptNode = audioCtx.createScriptProcessor(2048, 0, 1);
            scriptNode.onaudioprocess = (e) => {
                if (!browserRunning) return;
                const out = e.outputBuffer.getChannelData(0);
                const latency = audioCtx.outputLatency || (2048 / sampleRate);
                const offsetSec = config.offset_seconds || 0;

                for (let i = 0; i < out.length; i++) {
                    if (frameReadPos >= frameBuffer.length) {
                        const nowSec = (Date.now() / 1000.0) + serverClockDelta + serverClockOffset + offsetSec + latency;
                        let sod;
                        if (config.time_source === 'manual') {
                            sod = (manualStartSod + ((Date.now() / 1000.0) - manualT0) + offsetSec + latency) % 86400.0;
                        } else if (config.time_source === 'ntp' && config.timezone !== 'local') {
                            const tzHours = parseInt(config.timezone, 10) || 0;
                            const shifted = nowSec + tzHours * 3600;
                            sod = ((shifted % 86400) + 86400) % 86400;
                        } else {
                            const d = new Date(nowSec * 1000);
                            sod = d.getHours() * 3600 + d.getMinutes() * 60 + d.getSeconds() + d.getMilliseconds() / 1000.0;
                        }

                        const frameNo = Math.floor(sod * rfps);
                        const [h, m, s, f] = frameToTimecode(frameNo, nominal, drop);

                        const sep = drop ? ';' : ':';
                        const pad = (n) => String(n).padStart(2, '0');
                        document.getElementById('tcDisplay').textContent = `${pad(h)}:${pad(m)}:${pad(s)}${sep}${pad(f)}`;

                        sampleAcc += sampleRate / rfps;
                        const spf = Math.floor(sampleAcc);
                        sampleAcc -= spf;

                        frameBuffer = encodeSmpteFrame(h, m, s, f, nominal, drop, spf);
                        frameReadPos = 0;
                    }
                    out[i] = frameBuffer[frameReadPos++];
                }
            };

            scriptNode.connect(audioCtx.destination);
            browserRunning = true;
        }

        function stopBrowserAudio() {
            browserRunning = false;
            if (scriptNode) {
                scriptNode.disconnect();
                scriptNode = null;
            }
            if (audioCtx) {
                audioCtx.close();
                audioCtx = null;
            }
        }

        async function startGenerator() {
            const data = {
                time_source: document.getElementById('time_source').value,
                ntp_server: document.getElementById('ntp_server').value,
                time_server_url: document.getElementById('time_server_url').value,
                fps: parseFloat(document.getElementById('fps').value),
                drop_frame: document.getElementById('drop_frame').value === 'true',
                manual_start: document.getElementById('manual_start').value,
                timezone: document.getElementById('timezone').value,
                audio_device: document.getElementById('audio_device').value,
                offset_seconds: parseFloat(document.getElementById('offset_seconds').value) || 0
            };

            const t0 = Date.now() / 1000.0;
            const res = await fetch('/api/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });
            const t1 = Date.now() / 1000.0;
            const result = await res.json();

            if (!res.ok) {
                alert(result.error || 'Could not start the generator');
                return;
            }

            if (result.server_time) {
                serverClockDelta = result.server_time - ((t0 + t1) / 2.0);
            }

            if (data.audio_device === 'browser') {
                try {
                    startBrowserAudio(data, result.clock_offset || 0);
                } catch (err) {
                    alert(err.message);
                    await stopGenerator();
                    return;
                }
            } else {
                stopBrowserAudio();
            }

            updateStateUI(result);
        }

        async function stopGenerator() {
            stopBrowserAudio();
            const res = await fetch('/api/stop', { method: 'POST' });
            const result = await res.json();
            updateStateUI(result);
        }

        // Automatically turn off generator and close socket/streams when browser/tab exits
        window.addEventListener('pagehide', () => {
            stopBrowserAudio();
            navigator.sendBeacon('/api/stop');
            // Local window closed: ask the server to quit (it waits a few seconds
            // so a page reload, which polls /api/status again, cancels the shutdown).
            if (!isRemoteClient) navigator.sendBeacon('/api/shutdown');
        });

        let lastBadge = 'Stopped';

        function updateStateUI(st) {
            const badge = document.getElementById('statusBadge');
            const active = st.running || browserRunning;
            if (active) {
                badge.className = 'status-badge running';
                badge.textContent = browserRunning ? 'Running (This Device Audio)' : 'Running (Server Audio)';
            } else {
                badge.className = 'status-badge stopped';
                badge.textContent = 'Stopped';
            }
            if (badge.textContent !== lastBadge) {
                lastBadge = badge.textContent;
                scheduleFit();
            }
        }

        async function pollStatus() {
            try {
                const res = await fetch('/api/status');
                const st = await res.json();
                updateStateUI(st);
                if (!browserRunning) {
                    document.getElementById('tcDisplay').textContent = st.current_timecode;
                }
            } catch (e) {}
        }

        // ---- Timecode settings (source, frame rate, DF/NDF): saved with "Save and Apply" ----
        const GEN_KEY = 'nava_tc_generator';
        const GEN_FIELDS = ['time_source', 'manual_start', 'ntp_server', 'timezone', 'time_server_url', 'fps', 'drop_frame'];
        const GEN_DEFAULTS = { time_source: 'pc', manual_start: '00:00:00:00', ntp_server: 'pool.ntp.org',
                               timezone: 'local', time_server_url: '', fps: '29.97', drop_frame: 'true' };
        let savedGen = Object.assign({}, GEN_DEFAULTS);
        let noteTimer = null;

        function readGenFields() {
            const v = {};
            GEN_FIELDS.forEach(f => { v[f] = document.getElementById(f).value; });
            return v;
        }

        function writeGenFields(v) {
            GEN_FIELDS.forEach(f => {
                const el = document.getElementById(f);
                el.value = v[f];
                if (el.tagName === 'SELECT' && el.selectedIndex < 0) el.value = GEN_DEFAULTS[f];
            });
            toggleSourceFields();
        }

        function loadGenSettings() {
            try {
                const raw = localStorage.getItem(GEN_KEY);
                if (raw) Object.assign(savedGen, JSON.parse(raw));
            } catch (e) {}
            writeGenFields(savedGen);
        }

        function updateSummary() {
            const src = document.getElementById('time_source');
            const fps = document.getElementById('fps').value;
            let text = src.options[src.selectedIndex].text + '  ·  ' + fps + ' fps';
            if (parseFloat(fps) === 29.97) {
                text += document.getElementById('drop_frame').value === 'true' ? ' DF' : ' NDF';
            }
            document.getElementById('summaryLine').textContent = text;
        }

        function showNote(msg) {
            const note = document.getElementById('applyNote');
            note.textContent = msg;
            note.hidden = false;
            scheduleFit();
            clearTimeout(noteTimer);
            noteTimer = setTimeout(() => { note.hidden = true; scheduleFit(); }, 5000);
        }

        function saveAndApply() {
            const v = readGenFields();
            if (v.time_source === 'manual' && !/^\\d{1,2}[:;.]\\d{2}[:;.]\\d{2}[:;.]\\d{2}$/.test(v.manual_start.trim())) {
                alert('Start time must look like HH:MM:SS:FF');
                return;
            }
            savedGen = v;
            try { localStorage.setItem(GEN_KEY, JSON.stringify(savedGen)); } catch (e) {}
            saveSettings();
            showTab('gen');
            const running = browserRunning || document.getElementById('statusBadge').classList.contains('running');
            showNote(running ? 'Settings saved. Press Stop, then Start to use the new timecode settings.' : 'Settings saved and applied.');
        }

        function showTab(name) {
            const gen = (name === 'gen');
            if (gen) {
                // Leaving Settings: drop any timecode edits that were not saved
                writeGenFields(savedGen);
                updateSummary();
            }
            document.getElementById('configForm').hidden = !gen;
            document.getElementById('panelSettings').hidden = gen;
            document.getElementById('tabGenBtn').setAttribute('aria-selected', gen ? 'true' : 'false');
            document.getElementById('tabSetBtn').setAttribute('aria-selected', gen ? 'false' : 'true');
            scheduleFit();
        }

        function refreshSettingsUI() {
            document.querySelectorAll('#sizeSeg .seg-btn').forEach(b => {
                b.setAttribute('aria-pressed', b.dataset.size === uiSettings.size ? 'true' : 'false');
            });
            document.querySelectorAll('#themeGrid .theme-card').forEach(b => {
                b.setAttribute('aria-pressed', b.dataset.theme === uiSettings.theme ? 'true' : 'false');
            });
        }

        function changeSettings(patch) {
            Object.assign(uiSettings, patch);
            applySettings();
            saveSettings();
            refreshSettingsUI();
            scheduleFit();
        }

        function initSettingsUI() {
            document.querySelectorAll('#sizeSeg .seg-btn').forEach(b => {
                b.addEventListener('click', () => changeSettings({ size: b.dataset.size }));
            });

            const grid = document.getElementById('themeGrid');
            Object.keys(THEMES).forEach(key => {
                const t = THEMES[key];
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'theme-card';
                btn.dataset.theme = key;
                btn.style.background = t.vars['bg'];
                btn.style.color = t.vars['text'];

                const chips = document.createElement('span');
                chips.className = 'chips';
                ['card', 'accent', 'disp-text', 'go'].forEach(c => {
                    const dot = document.createElement('i');
                    dot.style.background = t.vars[c];
                    chips.appendChild(dot);
                });
                const label = document.createElement('span');
                label.className = 'tname';
                label.textContent = t.name;

                btn.appendChild(chips);
                btn.appendChild(label);
                btn.addEventListener('click', () => changeSettings({ theme: key }));
                grid.appendChild(btn);
            });

            document.getElementById('resetSettingsBtn').addEventListener('click', () => {
                writeGenFields(GEN_DEFAULTS);          // takes effect once Save and Apply is pressed
                changeSettings(DEFAULT_SETTINGS);      // size and theme preview and save immediately
            });
            document.getElementById('saveApplyBtn').addEventListener('click', saveAndApply);
            refreshSettingsUI();
        }

        loadGenSettings();
        updateSummary();
        initSettingsUI();
        fitToWindow();
        loadDevices();
        setInterval(pollStatus, 250);
    </script>
</body>
</html>
"""


SHUTDOWN_GRACE = 3.0  # seconds to wait for a reload before quitting
_shutdown_timer = None
_shutdown_lock = threading.Lock()


def is_local_request():
    return request.remote_addr in ("127.0.0.1", "::1", "::ffff:127.0.0.1")


def cancel_shutdown():
    global _shutdown_timer
    with _shutdown_lock:
        if _shutdown_timer is not None:
            _shutdown_timer.cancel()
            _shutdown_timer = None


def hard_exit():
    """Stop audio, then terminate the whole process (closes every socket and thread)."""
    state["running"] = False
    time.sleep(0.3)  # let the audio thread close its stream
    print("UI window closed. Shutting down.")
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(0)


@app.route("/")
def index():
    if is_local_request():
        cancel_shutdown()
    return render_template_string(HTML_TEMPLATE, tz_options=TZ_OPTIONS)


@app.route("/api/shutdown", methods=["POST"])
def shutdown_server():
    global _shutdown_timer
    if not is_local_request():
        return jsonify({"error": "Shutdown is only allowed from the server PC"}), 403
    with _shutdown_lock:
        if _shutdown_timer is not None:
            _shutdown_timer.cancel()
        _shutdown_timer = threading.Timer(SHUTDOWN_GRACE, hard_exit)
        _shutdown_timer.daemon = True
        _shutdown_timer.start()
    return jsonify({"ok": True})


@app.route("/api/devices")
def get_devices():
    if sd is None:
        return jsonify([])
    devices = sd.query_devices()
    output_devices = []
    for i, dev in enumerate(devices):
        if dev["max_output_channels"] > 0:
            output_devices.append({
                "id": i,
                "name": dev["name"],
                "hostapi": sd.query_hostapis(dev["hostapi"])["name"],
            })
    return jsonify(output_devices)


@app.route("/api/status")
def get_status():
    if is_local_request():
        cancel_shutdown()  # a live local page (or a reload) keeps the server running
    return jsonify(state)


@app.route("/api/start", methods=["POST"])
def start_generator():
    global audio_thread
    req_data = request.json or {}
    audio_device = req_data.get("audio_device", "default")

    if state["running"] and audio_device != "browser":
        return jsonify({**state, "server_time": time.time()})

    if audio_device != "browser" and sd is None:
        return jsonify({
            "error": "Audio library (PortAudio) is not available on this server. Select 'This Device / Browser Audio' instead."
        }), 500

    state["time_source"] = req_data.get("time_source", "pc")
    state["ntp_server"] = req_data.get("ntp_server", "pool.ntp.org")
    state["time_server_url"] = req_data.get("time_server_url", "")
    state["fps"] = float(req_data.get("fps", 30.0))
    state["drop_frame"] = bool(req_data.get("drop_frame", False))
    state["manual_start"] = str(req_data.get("manual_start", "00:00:00:00"))
    state["timezone"] = str(req_data.get("timezone", "local"))
    state["audio_device"] = audio_device
    state["offset_seconds"] = float(req_data.get("offset_seconds", 0.0))

    if state["time_source"] == "ntp":
        try:
            get_tz(state["timezone"])
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    if state["time_source"] == "manual":
        nominal = int(round(state["fps"]))
        drop = state["drop_frame"] and abs(state["fps"] - 29.97) < 0.01
        try:
            timecode_to_frame(state["manual_start"], nominal, drop)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    sync_external_clock()
    state["running"] = True

    if audio_device != "browser":
        audio_thread = threading.Thread(target=audio_generator_worker, daemon=True)
        audio_thread.start()

    return jsonify({**state, "server_time": time.time()})


@app.route("/api/stop", methods=["POST"])
def stop_generator():
    state["running"] = False
    return jsonify(state)


def port_is_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(host, preferred, tries=20):
    for port in range(preferred, preferred + tries):
        if port_is_free(host, port):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def get_lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            return sock.getsockname()[0]
    except OSError:
        return None


def get_bind_addresses(host):
    """Returns [(interface_name, ipv4_address), ...] the server is reachable on.

    A specific host binds only that address. '0.0.0.0' binds every IPv4
    interface on this computer, so all of them are listed.
    """
    if host not in ("0.0.0.0", ""):
        return [("", host)]

    found = []

    def add(name, ip):
        if ip and not any(ip == existing for _, existing in found):
            found.append((name, ip))

    if psutil is not None:
        try:
            for name, addrs in psutil.net_if_addrs().items():
                for a in addrs:
                    if a.family == socket.AF_INET:
                        add(name, a.address)
        except Exception:
            pass

    if not found:  # fallback without psutil: no adapter names
        try:
            for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
                add("", ip)
        except OSError:
            pass
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                add("", info[4][0])
        except OSError:
            pass
        add("", get_lan_ip())
        add("Loopback", "127.0.0.1")

    # Loopback last, everything else in discovery order
    found.sort(key=lambda item: item[1].startswith("127."))
    return found


def find_app_mode_browser():
    """Returns the path of a Chromium-based browser that supports --app=, or None."""
    names = ["chrome", "google-chrome", "google-chrome-stable", "chromium",
             "chromium-browser", "msedge", "microsoft-edge", "brave", "brave-browser"]
    for name in names:
        path = shutil.which(name)
        if path:
            return path

    candidates = []
    if sys.platform == "win32":
        roots = [os.environ.get(k) for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        for root in filter(None, roots):
            candidates += [
                os.path.join(root, "Google", "Chrome", "Application", "chrome.exe"),
                os.path.join(root, "Microsoft", "Edge", "Application", "msedge.exe"),
                os.path.join(root, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
            ]
    elif sys.platform == "darwin":
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def open_browser_when_ready(port, url, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.2)

    # App mode: a standalone window with no tabs or address bar.
    # Falls back to the default browser if no Chromium-based browser is found.
    browser = find_app_mode_browser()
    if browser:
        try:
            subprocess.Popen(
                [browser, f"--app={url}", "--window-size=720,900"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


if __name__ == "__main__":
    host = os.environ.get("NAVA_HOST", "0.0.0.0")
    try:
        preferred_port = int(os.environ.get("NAVA_PORT", "5050"))
    except ValueError:
        preferred_port = 5050

    port = find_free_port(host, preferred_port)
    url = f"http://127.0.0.1:{port}"

    print("=" * 56)
    print(" Nava Timecode Maker")
    if port != preferred_port:
        print(f" Port {preferred_port} is in use, using port {port} instead.")
    addresses = get_bind_addresses(host)
    if host in ("0.0.0.0", ""):
        print(f" Listening on ALL network interfaces, port {port}:")
    else:
        print(f" Listening on {host}, port {port}:")
    width = max((len(name) for name, _ in addresses), default=0)
    for name, ip in addresses:
        label = f"{name:<{width}}  " if width else ""
        print(f"   {label}http://{ip}:{port}")
    if host in ("0.0.0.0", ""):
        print(" Other devices on the same network can use any non-127 address above.")
    print(" Close this window (or press Ctrl+C) to quit.")
    print("=" * 56)

    if os.environ.get("NAVA_NO_BROWSER") != "1":
        threading.Thread(
            target=open_browser_when_ready, args=(port, url), daemon=True
        ).start()

    try:
        from waitress import serve
    except ImportError:
        print("Waitress is not installed; using Flask's development server.")
        app.run(host=host, port=port, debug=False)
    else:
        serve(app, host=host, port=port, threads=4)