#!/usr/bin/env python3
"""Local dashboard for a PYNQ-Z2's UART stream and gesture inference.

Every finished capture is also logged as one JSON line in
results/live/<start time>.jsonl (expected gesture, predictions, timings);
pc/live_summary.py turns the logs into the live-test numbers.
"""

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import csv
from dataclasses import dataclass, field
from datetime import datetime
import io
import json
import math
from pathlib import Path
import queue
import struct
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
import uvicorn

from imu_tool import (
    Board, BoardError, Stream, COLUMNS, CMD_STREAM_START, CMD_STREAM_STOP,
    DEFAULT_BAUD, DFX_TIMING, IMU_LIVE_STATE, IMU_RESULT, LIVE_STATE,
    LIVE_PHASES, LIVE_TRIGGER_GYRO, MODELS, MODEL_MASKS, STATUS_NAMES, decode_result,
    filter_model,
)
from imu_path import REST, MOVE, cumtrapz, motion_bounds, position, smooth, world_acceleration

WEB = Path(__file__).with_name("live")
LOG_DIR = Path(__file__).resolve().parents[1] / "results" / "live"
CLASS_NAMES = ["Circle", "Square", "Stroke", "Triangle", "Idle"]
# What the user says they are doing; the last two have no model class
EXPECTED = ["none", "circle", "square", "stroke", "triangle", "idle", "incomplete", "unknown"]
CLOCK_SAMPLES = 400     # recent (PC time - board time) offsets kept for the clock estimate
HISTORY = 1600
BEFORE = 30
AFTER = 35
RESULT_TIMEOUT = 7


@dataclass
class Capture:
    first: int
    end: int
    trigger: int
    source: str
    mask: int
    ident: int | None = None
    phase: str = "capturing"
    error: str = ""
    deadline: float = 0.0
    rows: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    dfx: dict = field(default_factory=dict)
    path: dict | None = None
    accepting_rows: bool = True
    expected: str = "none"          # gesture the user announced before this capture
    arrived: dict = field(default_factory=dict)   # model -> PC time (monotonic) the result arrived
    logged: bool = False

    def append(self, rows):
        lower = self.rows[-1][0] + 1 if self.rows else self.first - BEFORE
        if self.accepting_rows:
            self.rows.extend(row for row in rows if lower <= row[0] < self.end + AFTER)

    def window(self):
        return [row for row in self.rows if self.first <= row[0] < self.end]

    def display(self):
        count = len(self.window())
        return {
            "first": self.first, "end": self.end, "trigger": self.trigger,
            "source": self.source, "phase": self.phase, "error": self.error,
            "count": count, "size": self.end - self.first,
            "results": self.results.copy(), "dfx": self.dfx.copy(), "path": self.path,
            "exportable": self.phase == "done" and count == self.end - self.first,
        }


def estimate_path(capture, imu):
    """Approximate live path, with endpoint correction when we see rest."""
    data = np.asarray(capture.rows)
    if len(data) < 3 or np.any(np.diff(data[:, 0]) != 1):
        return None
    t = data[:, 1] * 1e-6
    if np.any(np.diff(t) <= 0):
        return None
    first, end = data[:, 0].searchsorted([capture.first, capture.end])
    if end - first < 3:
        return None
    f_g = data[:, 8:11] * (imu["accel_mg_per_lsb"] * 1e-3)
    w_dps = data[:, 11:14] * (imu["gyro_mdps_per_lsb"] * 1e-3)
    rest = slice(max(0, first - 20), max(1, first))
    w_dps -= np.median(w_dps[rest], axis=0)
    g_rest = np.median(np.linalg.norm(f_g[rest], axis=1))
    if g_rest < 0.2:
        return None
    w_rad = np.deg2rad(w_dps)
    a, b = first, end - 1
    corrected = False
    if capture.phase == "done":
        fs = 1 / np.median(np.diff(t))
        score = smooth(np.linalg.norm(w_dps, axis=1)
                       + 100 * np.abs(np.linalg.norm(f_g, axis=1) - g_rest), int(fs * 0.15))
        if np.any(score[first:end] > MOVE):
            start, stop = motion_bounds(score, first, end - 1, fs)
            if score[start] <= REST and score[stop] <= REST and stop - start >= 2:
                a, b, corrected = start, stop, True
    if np.linalg.norm(f_g[max(0, a - 10):a + 1].mean(axis=0)) < 0.2:
        return None
    acc, tt = world_acceleration(t, f_g, w_rad, a, b)

    def points(p):
        return np.round(p * 100, 2).tolist()

    if corrected:
        return {"points": points(position(acc, tt, False)),
                "closed": points(position(acc, tt, True)), "corrected": True}
    return {"points": points(cumtrapz(cumtrapz(acc, tt), tt)), "closed": None, "corrected": False}


class LiveMonitor:
    """A single worker owns COM3 while browser clients read snapshots."""

    def __init__(self, port, baud, log_dir=LOG_DIR):
        self.port = port
        self.baud = baud
        self.log_path = Path(log_dir) / (datetime.now().strftime("%Y-%m-%d_%H%M%S") + ".jsonl")
        self.logged = 0
        self.expected = "none"
        # min over recent (PC monotonic - board t_us) is the board clock seen with the least UART delay
        self.clock = deque(maxlen=CLOCK_SAMPLES)
        self.imu = filter_model.load()["imu"]
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name="imu-uart", daemon=True)
        self.requests = queue.Queue(maxsize=8)
        self.history = deque(maxlen=HISTORY)
        self.epoch = 0
        self.info = {}
        self.connected = False
        self.error = ""
        self.capture = None
        self.settings = {"model": "cnn", "high": 40, "low": 20, "pre": 50}   # gyro trigger: 40/20 deg/s, 50 samples (about 0.5 s) before
        self.lost = 0

    def snapshot(self, after, epoch, inspect=False):
        with self.lock:
            if epoch != self.epoch:
                after = -1
            return {
                "epoch": self.epoch, "samples": [row for row in self.history if row[0] > after],
                "info": self.info.copy(), "connected": self.connected, "error": self.error,
                "capture": self.capture.display() if self.capture else None,
                "window_rows": self.capture.rows.copy() if inspect and self.capture else [],
                "settings": self.settings.copy(), "lost": self.lost, "port": self.port,
                "imu": self.imu, "classes": CLASS_NAMES[:self.info.get("n_classes", 4)],
                "expected": self.expected, "expected_options": EXPECTED,
                "log": {"path": str(self.log_path), "entries": self.logged},
            }

    def board_time_to_pc(self, t_us):
        """PC monotonic time of a board timestamp (estimate, resolution about 20 ms)."""
        return t_us / 1e6 + min(self.clock) if self.clock else None

    def log_capture(self, capture):
        """Write a finished capture as one JSON line (called without the lock held)."""
        rows = {row[0]: row for row in capture.rows}
        last = rows.get(capture.end - 1)
        first = rows.get(capture.first)
        end_pc = self.board_time_to_pc(last[1]) if last else None
        models = [MODELS[bit] for bit in (1, 2) if capture.mask & bit]
        record = {
            "time": datetime.now().isoformat(timespec="milliseconds"),
            "filter": self.info.get("filter"), "source": capture.source, "expected": capture.expected,
            "models": models, "first": capture.first, "end": capture.end, "trigger": capture.trigger,
            "window_samples": capture.end - capture.first,
            "window_ms": (last[1] - first[1]) / 1000 if first and last else None,
            "phase": capture.phase, "error": capture.error, "lost_total": self.lost,
            "results": {}, "dfx_us": capture.dfx,
        }
        for model, result in capture.results.items():
            entry = {key: result.get(key) for key in ("status", "class_id", "scores", "infer_us", "prep_us")}
            entry["class_name"] = CLASS_NAMES[result["class_id"]].lower() if result.get("class_id") is not None else None
            # last window sample -> result at the PC: PS wait, copy, DFX, inference, UART
            arrived = capture.arrived.get(model)
            entry["end_to_end_ms"] = (arrived - end_pc) * 1000 if arrived and end_pc else None
            record["results"][model] = entry
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")
        self.logged += 1

    def log_finished(self):
        """Log the current capture once it is done (all results in) or failed."""
        with self.lock:
            capture = self.capture
            if capture is None or capture.logged:
                return
            expected = sum(1 for bit in (1, 2) if capture.mask & bit)
            if not (capture.phase == "error" or (capture.phase == "done" and len(capture.results) >= expected)):
                return
            capture.logged = True
        self.log_capture(capture)

    def window_csv(self):
        with self.lock:
            capture = self.capture
            if capture is None or capture.phase != "done":
                return None
            rows = capture.window()
            if len(rows) != capture.end - capture.first:
                return None
        out = io.StringIO(newline="")
        writer = csv.writer(out)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
        return out.getvalue()

    def ingest(self, rows, lost):
        with self.lock:
            for row in rows:
                if self.history and row[0] <= self.history[-1][0]:
                    self.history.clear()
                    self.epoch += 1
                    if self.capture:
                        self.capture.accepting_rows = False
                        if self.capture.phase == "capturing":
                            self.capture.phase = "error"
                            self.capture.error = "The sample counter was reset."
                self.history.append(row)
            self.lost = lost
            if self.capture:
                self.capture.append(rows)

    def read_live_events(self, board):
        while True:
            try:
                kind, ident, body = board.live_events.get_nowait()
            except queue.Empty:
                return
            with self.lock:
                if kind == IMU_LIVE_STATE:
                    state, status, mask, trigger_mode, first, end, trigger = LIVE_STATE.unpack(body)
                    phase = LIVE_PHASES[state]
                    self.info["sw1"] = int(phase != "off")
                    if phase in ("off", "ready") or trigger_mode != LIVE_TRIGGER_GYRO:
                        continue
                    if self.capture is None or self.capture.ident != ident:
                        self.capture = Capture(first, end, trigger, "gyro", mask, ident, expected=self.expected)
                        self.capture.append(self.history)
                        self.error = ""
                    self.capture.phase = phase
                    self.capture.error = STATUS_NAMES.get(status, str(status)) if status else ""
                elif self.capture is not None and ident == self.capture.ident:
                    if kind == IMU_RESULT:
                        model, result = decode_result(body)
                        self.capture.results[model] = result
                        self.capture.arrived[model] = time.monotonic()
                    elif kind == DFX_TIMING:
                        model, duration = struct.unpack("<BI", body)
                        self.capture.dfx[MODELS[model]] = duration

    def settings_on_board(self, board, settings):
        high, low = (round(settings[key] * 1000 / self.imu["gyro_mdps_per_lsb"])
                     for key in ("high", "low"))
        pre = settings["pre"]
        if not (0 < low < high <= 32767 and 0 <= pre <= self.info["n_samples"] - 3):
            raise ValueError("Choose two gyro thresholds with low < high, and fewer samples before the trigger.")
        if self.info["app_version"] >= 2:
            board.configure_live(MODEL_MASKS[settings["model"]], high, low, pre)

    def handle_request(self, board, request):
        if request["action"] == "start":
            info = board.info()
            if info["sw1"]:
                raise BoardError("Set SW1 low to start from the PC.")
            if not info["imu_ok"]:
                raise BoardError("Check the IMU connection.")
            with self.lock:
                if self.capture and self.capture.phase in ("capturing", "running"):
                    return
                first, size = info["count"], info["n_samples"]
                deadline = time.monotonic() + 2 * size / max(1, info["odr_hz"]) + 3
                self.info = info
                self.capture = Capture(first, first + size, first, "pc",
                                       MODEL_MASKS[self.settings["model"]], deadline=deadline,
                                       expected=self.expected)
                self.capture.append(self.history)
                self.error = ""
        elif request["action"] == "settings":
            settings = {key: request[key] for key in self.settings}
            if (not isinstance(settings["model"], str) or settings["model"] not in MODEL_MASKS
                    or not all(isinstance(settings[key], (float, int)) and math.isfinite(settings[key])
                               for key in ("high", "low", "pre"))
                    or not isinstance(settings["pre"], int)):
                raise ValueError("Invalid trigger settings.")
            self.settings_on_board(board, settings)
            with self.lock:
                self.settings = settings
                self.error = ""
        elif request["action"] == "expected":
            if request.get("expected") not in EXPECTED:
                raise ValueError("Unknown expected gesture.")
            with self.lock:
                self.expected = request["expected"]

    def infer_from_pc(self, board):
        with self.lock:
            capture = self.capture
            if capture is None or capture.source != "pc" or capture.phase != "capturing":
                return
            if not self.history or self.history[-1][0] < capture.end - 1:
                if time.monotonic() >= capture.deadline:
                    capture.phase, capture.error = "error", "Timed out while capturing."
                return
            rows = capture.window()
            if len(rows) != capture.end - capture.first:
                capture.phase, capture.error = "error", "The window is missing UART samples. Try again."
                return
            capture.phase = "running"
            n_classes = self.info["n_classes"]
        try:
            results, dfx = board.infer(np.asarray([row[8:14] for row in rows], dtype=np.int16),
                                       capture.mask, n_classes, timeout=RESULT_TIMEOUT)
            arrived = time.monotonic()   # both results; includes sending the window back over UART
            with self.lock:
                capture.results, capture.dfx = results, dfx
                capture.arrived = {model: arrived for model in results}
                capture.phase = "error" if any(r["status"] for r in results.values()) else "done"
                if capture.phase == "error":
                    capture.error = "A model returned an error."
        except BoardError as exc:
            with self.lock:
                capture.phase, capture.error = "error", str(exc)

    def run(self):
        board = None
        try:
            board = Board(self.port, self.baud)
            info = board.info()
            with self.lock:
                self.info = info
            if info["app_version"] >= 2 and info["imu_ready"]:
                self.settings_on_board(board, self.settings)
            board.command(CMD_STREAM_START, 0)
            stream = Stream(board)
            with self.lock:
                self.connected = True
            next_info = next_path = 0.0
            path_version = None
            while not self.stop.is_set():
                previous = len(stream.rows)
                stream.pump(0.02)
                if len(stream.rows) > previous:
                    # newest sample's board time vs now: the minimum over recent pumps is the clock offset
                    self.clock.append(time.monotonic() - stream.rows[-1][1] / 1e6)
                self.ingest(stream.rows[previous:], stream.lost)
                del stream.rows[:-1]
                stream.gaps.clear()
                self.read_live_events(board)
                try:
                    request = self.requests.get_nowait()
                    self.handle_request(board, request)
                except queue.Empty:
                    pass
                except (BoardError, ValueError, KeyError) as exc:
                    with self.lock:
                        self.error = str(exc)
                self.infer_from_pc(board)
                self.log_finished()
                now = time.monotonic()
                if now >= next_info:
                    info = board.info()
                    with self.lock:
                        self.info = info
                    next_info = now + 1
                capture = self.capture
                if capture and now >= next_path:
                    version = (self.epoch, capture.first, capture.source, capture.ident, capture.phase, len(capture.rows))
                    if version != path_version:
                        path = estimate_path(capture, self.imu)
                        with self.lock:
                            capture.path = path
                        path_version = version
                    next_path = now + 0.12
        except (BoardError, OSError, struct.error) as exc:
            with self.lock:
                self.error = str(exc)
        finally:
            if board is not None:
                try:
                    board.command(CMD_STREAM_STOP, timeout=0.5)
                except (BoardError, OSError):
                    pass
                finally:
                    board.close()
            with self.lock:
                self.connected = False


def create_app(monitor, http_port):
    @asynccontextmanager
    async def lifespan(app):
        monitor.thread.start()
        try:
            yield
        finally:
            monitor.stop.set()
            await asyncio.to_thread(monitor.thread.join, RESULT_TIMEOUT * 2 + 3)

    app = FastAPI(lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/window.csv")
    def window_csv():
        data = monitor.window_csv()
        if data is None:
            return Response("There is no complete window yet.", status_code=409)
        return Response(data, media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="live_window.csv"'})

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        origin = ws.headers.get("origin")
        if origin is not None and origin not in (f"http://127.0.0.1:{http_port}", f"http://localhost:{http_port}"):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while True:
                request = await ws.receive_json()
                if not isinstance(request, dict):
                    await ws.close(code=1003)
                    return
                action = request.get("action")
                if action in ("start", "settings", "expected"):
                    try:
                        monitor.requests.put_nowait(request)
                    except queue.Full:
                        pass
                await ws.send_json(monitor.snapshot(
                    int(request.get("after", -1)), int(request.get("epoch", -1)), request.get("inspect") is True
                ))
        except (WebSocketDisconnect, ValueError, TypeError):
            return

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--http-port", type=int, default=8000)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR, help="folder for the session log (JSON lines)")
    args = parser.parse_args()
    monitor = LiveMonitor(args.port, args.baud, args.log_dir)
    print(f"Logging finished captures to {monitor.log_path}")
    uvicorn.run(create_app(monitor, args.http_port), host="127.0.0.1", port=args.http_port)


if __name__ == "__main__":
    main()
