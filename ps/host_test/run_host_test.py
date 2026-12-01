#!/usr/bin/env python3
"""Build the PS IMU application on the PC with stub drivers and drive it with
pc/imu_tool.py, without a board (Linux or WSL, gcc, Python with numpy, scipy
and pyserial).

    python ps/host_test/run_host_test.py [fir|iir]

The real ps_imu_main.c, ps_imu.c, ps_accel.c and ps_uart.c run against
mock.c (UART on a pseudo-terminal, fake accelerator, DFX that always works)
and pl_sim.py (the capture BRAM). Checked: info, streaming with the filter
check, labelled recording, window snapshot, debug and live inference with
both models, SW1 refusing PC inference, malformed requests.
"""

import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import serial
from pl_sim import CTRL_SW1, CTRL_GYRO, GYRO_OVERRIDE

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PS = REPO / "ps"
BUILD = HERE / "build"
TOOL = [sys.executable, str(REPO / "pc" / "imu_tool.py")]
N = json.loads((REPO / "filters" / "filters.json").read_text())["n_samples"]   # window length
RATE = 97.64    # real sample rate of the PL stand-in (the board's sensor); the header says 104 Hz
CFLAGS = ["-std=gnu11", "-O1", "-Wall", "-Wextra", "-Werror", "-DSDT", "-no-pie", "-fno-pie",
          f"-DIMU_MODEL_WINDOW_SAMPLES={N}", f"-I{HERE / 'stubs'}", f"-I{PS}"]

sys.path.insert(0, str(REPO / "pc"))
from imu_tool import (Board, IMU_LIVE_STATE, IMU_RESULT, LIVE_STATE,
                      LIVE_PHASES, LIVE_ID_BIT, decode_result)

failures = []


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def tool(port, *args, ok=True, keys=None):
    """Run imu_tool.py. keys: the key presses for record, one per line (empty line = Enter)."""
    r = subprocess.run(TOOL + ["--port", port, *args], capture_output=True, text=True, timeout=60,
                       input=keys if keys is not None else "")
    out = r.stdout + r.stderr
    if ok and r.returncode != 0:
        print(out)
    return r.returncode, out


def build():
    BUILD.mkdir(exist_ok=True)
    common = [str(PS / "ps_uart.c"), str(PS / "ps_accel.c"), str(HERE / "mock.c")]
    subprocess.run(["gcc", *CFLAGS, "-o", str(BUILD / "ps_imu_host"), str(PS / "ps_imu_main.c"),
                    str(PS / "ps_imu.c"), *common], check=True)
    print("built ps_imu_host with -Wall -Wextra -Werror")


def live_capture(board, timeout):
    results = {}
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            kind, ident, body = board.live_events.get(timeout=max(0.0, deadline - time.monotonic()))
            if kind == IMU_RESULT:
                model, result = decode_result(body)
                results[model] = result
            elif kind == IMU_LIVE_STATE:
                state = LIVE_STATE.unpack(body)
                if LIVE_PHASES[state[0]] in ("done", "error"):
                    return ident, state, results
    except queue.Empty:
        pass
    return 0, None, results


def test_live(port, ctrl, ref):
    board = Board(port)
    try:
        classes = board.info()["n_classes"]
        board.configure_live(3, 3429, 1714, 20)
        ctrl[CTRL_GYRO] = GYRO_OVERRIDE | 5000
        ctrl[CTRL_SW1] = 1
        time.sleep(0.15)
        while not board.live_events.empty():
            kind, _, body = board.live_events.get_nowait()
            if kind == IMU_LIVE_STATE:
                check(LIVE_PHASES[LIVE_STATE.unpack(body)[0]] != "capturing",
                      "gyro: waits for rest before arming")
        ctrl[CTRL_GYRO] = GYRO_OVERRIDE
        time.sleep(0.25)
        ctrl[CTRL_GYRO] = GYRO_OVERRIDE | 5000
        ident, state, results = live_capture(board, N / RATE + 3)
        check(ident & LIVE_ID_BIT and state is not None and LIVE_PHASES[state[0]] == "done" and
              state[5] - state[4] == N and state[6] - state[4] == 20 and set(results) == {"cnn", "snn"},
              "gyro: one fixed window including 20 pre-trigger samples goes to both models")
        ctrl[CTRL_SW1] = 0
        time.sleep(0.05)
        if state and set(results) == {"cnn", "snn"}:
            first, end, _ = state[4:]
            replay, _ = board.infer(ref[first:end], 3, classes)
            check(all(results[m].get("window_end") == end and results[m]["status"] == 0 and
                      results[m]["scores"] == replay[m]["scores"] and
                      results[m]["class_id"] == replay[m]["class_id"] for m in results),
                  "gyro: replaying the captured window gives identical classes and logits")
    finally:
        ctrl[CTRL_SW1] = ctrl[CTRL_GYRO] = 0
        board.close()


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "fir"
    build()
    shm = BUILD / "bram.bin"
    shm.write_bytes(bytes(16384 + 64))
    pty_file = BUILD / "pty.txt"
    pty_file.unlink(missing_ok=True)
    stream_npz = BUILD / "pl_stream.npz"
    stream_npz.unlink(missing_ok=True)          # never compare with the previous run's data
    procs = []
    try:
        procs.append(subprocess.Popen([sys.executable, str(HERE / "pl_sim.py"), str(shm), kind, str(stream_npz),
                                       str(RATE)]))
        # start the PS only after pl_sim.py has written the reference and the BRAM header
        for _ in range(600):
            if stream_npz.exists() and np.fromfile(shm, dtype=np.uint32, count=1)[0] == 0x494D5531:
                break
            time.sleep(0.1)
        time.sleep(0.5)
        env = dict(os.environ, MOCK_SHM=str(shm), MOCK_PTY_FILE=str(pty_file), MOCK_SAMPLES=str(N))
        procs.append(subprocess.Popen([str(BUILD / "ps_imu_host")], env=env))
        for _ in range(50):
            if pty_file.exists() and pty_file.read_text().strip():
                break
            time.sleep(0.1)
        port = pty_file.read_text().strip()
        ref = np.load(stream_npz)
        ctrl = np.memmap(shm, dtype=np.uint32, mode="r+", shape=(16384 // 4 + 16,))[16384 // 4:]

        rc, out = tool(port, "info")
        check(rc == 0 and f"filter         {kind}" in out and f"n_samples      {N}" in out
              and "imu_ok         True" in out, "info: filter, window length, sensor ok")
        board = Board(port)
        try:
            classes = board.info()["n_classes"]
        finally:
            board.close()

        csv = BUILD / "stream.csv"
        rc, out = tool(port, "stream", "--seconds", "3", "--out", str(csv))
        check(rc == 0 and "no samples lost" in out, "stream 3 s without loss")
        rc, out = tool(port, "check", str(csv))
        check(rc == 0 and "PASS" in out, "check: streamed filtered values = filter_model.py on the raw values")
        d = np.loadtxt(csv, delimiter=",", skiprows=1, dtype=np.int64)
        check(np.array_equal(d[:, 2:8], ref["raw"][: len(d)]) and np.array_equal(d[:, 8:14], ref["filt"][: len(d)]),
              "stream: raw and filtered match the PL stand-in sample for sample")
        dts = np.diff(d[:, 1])
        check(abs(np.median(dts) - 1e6 / RATE) < 500, f"stream: timestamps step {np.median(dts):.0f} us ({RATE} Hz)")
        check(abs(len(d) - 3 * RATE) <= 2 and d[-1, 1] - d[0, 1] < 3e6,
              f"stream --seconds 3: 3 s of real time ({len(d)} samples)")

        rec = BUILD / "rec"
        shutil.rmtree(rec, ignore_errors=True)
        folder = rec / "circle"
        # auto: take 1 saved (Enter), take 2 recorded again (Space), then q stops the run
        rc, out = tool(port, "record", "--label", "circle", "--takes", "3", "--seconds", "1", "--warmup", "0.3",
                       "--auto", "--out", str(rec), keys="\n \nq\n")
        runs = sorted(folder.glob("runs/*/run.json"))
        meta = json.loads(runs[0].read_text()) if runs else {}
        takes = meta.get("takes", [])
        check(rc == 0 and len(runs) == 1 and [t["file"] for t in takes] == ["circle_001.csv"]
              and all(t["complete"] for t in takes) and len(meta.get("discarded", [])) == 2
              and (folder / "circle_001.csv").exists(),
              "record --auto: Enter saves circle_001.csv, Space redoes, q stops; run.json lists 1 saved, 2 discarded")
        check(all(abs(t["samples"] - RATE) <= 2 for t in takes) and abs(meta.get("fs_measured_hz", 0) - RATE) < 1,
              f"record --seconds 1: takes of 1 s real time ({[t['samples'] for t in takes]} samples)")
        # manual: Enter starts, Enter saves; the numbering continues
        rc, out = tool(port, "record", "--label", "circle", "--takes", "1", "--seconds", "1", "--warmup", "0.3",
                       "--out", str(rec), keys="\n\n")
        check(rc == 0 and (folder / "circle_002.csv").exists() and len(list(folder.glob("runs/*/run.json"))) == 2,
              "record: a second run saves circle_002.csv and its own run log")
        rc, out = tool(port, "check", str(folder))
        check(rc == 0 and out.count("PASS") == 2, "check: both runs of the shape folder")
        # a deleted take frees its number: the next run fills the gap first
        (folder / "circle_001.csv").unlink()
        rc, out = tool(port, "record", "--label", "circle", "--takes", "2", "--seconds", "1", "--warmup", "0.3",
                       "--out", str(rec), keys="\n\n\n\n")
        names = sorted(p.name for p in folder.glob("circle_*.csv"))
        check(rc == 0 and names == ["circle_001.csv", "circle_002.csv", "circle_003.csv"],
              f"record: the free number 001 is used again, then 003 ({names})")
        r = subprocess.run([sys.executable, str(REPO / "pc" / "imu_path.py"), str(folder)],
                           capture_output=True, text=True, timeout=60)
        check(r.returncode == 0 and "3 takes from 3 run(s), 1 deleted or replaced takes left out" in r.stdout
              and (folder / "path.html").exists(),
              "imu_path: 3 takes, the replaced circle_001 of the first run left out")

        time.sleep(N / RATE + 0.5)              # one full window since the last clear (record)
        win = BUILD / "window.csv"
        rc, out = tool(port, "window", "--out", str(win))
        w = np.loadtxt(win, delimiter=",", skiprows=1, dtype=np.int64)
        end = int(w[-1, 0]) + 1
        check(rc == 0 and len(w) == N and np.array_equal(w[:, 8:14], ref["filt"][end - N:end]),
              f"window: the newest {N} filtered samples, oldest first")

        res = BUILD / "infer.json"
        rc, out = tool(port, "infer", "--input", str(win), "--models", "both", "--json", str(res))
        r = json.loads(res.read_text()) if res.exists() else {"results": {}, "dfx_us": {}}
        s = int(w[:, 8:14].sum())
        exp_cls = s % classes
        cnn, snn = r["results"].get("cnn", {}), r["results"].get("snn", {})
        exp_cnn = [int(np.int16(np.int64(s + 1000 * i) & 0xFFFF)) for i in range(classes)]
        exp_snn = [int(np.int32(np.int64(s + 1000 * i) & 0xFFFFFFFF)) for i in range(classes + 4)]
        check(rc == 0 and cnn.get("class_id") == exp_cls and cnn.get("scores") == exp_cnn,
              "infer: CNN class and 16-bit scores from the window the PC sent")
        check(snn.get("class_id") == exp_cls and snn.get("scores") == exp_snn[:classes],
              "infer: SNN class and 32-bit logits")
        check(r["dfx_us"] == {"cnn": 1234, "snn": 1234}, "infer: one DFX load per model, timing reported")

        # "both" ran the SNN last, so it is still loaded: no switch for it
        rc, out = tool(port, "infer", "--input", str(win), "--models", "snn", "--classes", str(classes + 4),
                       "--json", str(res), ok=False)
        check(rc == 0 and "loaded by DFX" not in out, "infer again with the loaded model: no switch")
        snn = json.loads(res.read_text())["results"].get("snn", {})
        check(snn.get("scores") == exp_snn, "infer: SNN logits and all four spike counts")
        rc, out = tool(port, "infer", "--input", str(win), "--models", "cnn", ok=False)
        check(rc == 0 and "CNN loaded by DFX" in out, "infer with the other model: one switch")

        ctrl[2] = 1
        time.sleep(0.05)
        rc, out = tool(port, "infer", "--input", str(win), ok=False)
        check(rc != 0 and "SW1 is high" in out, "SW1 high: PC inference refused")
        rc, out = tool(port, "info")
        check("sw1            1" in out, "info: SW1 reported")
        ctrl[2] = 0

        # malformed requests: wrong length, wrong type, unknown command
        with serial.Serial(port, timeout=1) as ser:
            hdr = struct.Struct("<HBBI")

            def ask(kind_, body, ident):
                ser.write(b"\xa6\x6a" + hdr.pack(len(body), 1, kind_, ident) + body)
                data = ser.read(64)
                i = data.find(bytes([0xA5]) + hdr.pack(1, 1, 3, ident))
                return data[i + 9] if i >= 0 else None

            check(ask(17, struct.pack("<BBH", 1, 5, N) + bytes(100), 901) == 1, "infer with a short body: status 1")
            check(ask(1, bytes(10), 902) == 6, "request of an unknown type: status 6")
            check(ask(16, bytes([9]), 903) == 11, "unknown IMU command: status 11")
        test_live(port, ctrl, ref["filt"])
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=5)

    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
