#!/usr/bin/env python3
"""Robustness checks on the real board: malformed and invalid requests, framing
recovery, and a short stream without lost samples.

    python pc/board_selftest.py --port /dev/ttyUSB1
    python pc/board_selftest.py --port /dev/ttyUSB1 --sw1     # also asks you to flip SW1

The same malformed requests run against the PC stand-in in
ps/host_test/run_host_test.py; this runs them on the PYNQ-Z2. After every bad
request the board must still answer `info`. Exit code 0 when all checks pass.
"""
import argparse
import struct
import sys
import time

import numpy as np

from imu_tool import (
    Board, BoardError, Stream, CMD_STREAM_START, CMD_STREAM_STOP, DEFAULT_BAUD,
    HEADER, REQUEST_START, STATUS_NAMES,
)

INFER, IMU_CMD, DIAGNOSTIC = 17, 16, 3
failures = []


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def status_of(board, ident, timeout=3.0):
    """Status byte of the diagnostic reply to this request, or None."""
    try:
        kind, body = board.reply(ident, timeout)
    except BoardError:
        return None
    return body[0] if kind == DIAGNOSTIC and body else -kind     # negative: another reply type


def alive(board):
    try:
        return board.info()["imu_ok"]
    except BoardError:
        return False


def expect(board, ident, status, msg, timeout=3.0):
    got = status_of(board, ident, timeout)
    name = STATUS_NAMES.get(status, status)
    check(got == status, f"{msg}: status {status} ({name}), got {got}")
    check(alive(board), f"  board still answers info after: {msg}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", required=True)
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    p.add_argument("--stream-seconds", type=float, default=5.0)
    p.add_argument("--sw1", action="store_true", help="also check that PC inference is refused with SW1 high")
    args = p.parse_args()

    board = Board(args.port, args.baud)
    try:
        info = board.info()
        check(info["imu_ok"] and not info["sw1"], f"info: IMU ok, SW1 low, filter {info['filter']}, "
                                                  f"window {info['n_samples']}, {info['n_classes']} classes")
        n, classes = info["n_samples"], info["n_classes"]
        window = bytes(n * 6 * 2)

        # Invalid requests that are framed correctly
        expect(board, board.send(INFER, struct.pack("<BBH", 1, classes, n) + bytes(100)), 1,
               "infer with a short body")
        expect(board, board.send(INFER, struct.pack("<BBH", 1, classes, n - 50) + bytes((n - 50) * 12)), 1,
               "infer with the wrong window length")
        expect(board, board.send(INFER, struct.pack("<BBH", 0, classes, n) + window), 2,
               "infer with model mask 0")
        expect(board, board.send(INFER, struct.pack("<BBH", 7, classes, n) + window), 2,
               "infer with model mask 7")
        expect(board, board.send(1, bytes(10)), 6, "request of an unknown type")
        expect(board, board.send(IMU_CMD, bytes([9])), 11, "unknown IMU command")

        # A frame with the wrong protocol version
        ident = 0x1234
        board.ser.write(REQUEST_START + HEADER.pack(1, 2, IMU_CMD, ident) + bytes([0]))
        expect(board, ident, 5, "request with protocol version 2")

        # Framing: garbage without a start sequence, then a valid request
        board.ser.write(bytes(range(256)) * 2)
        time.sleep(0.2)
        check(alive(board), "512 bytes of garbage, then info: board resynchronises")

        # A frame that stops halfway: the PS should give up on it and answer later requests
        ident = 0x1235
        board.ser.write(REQUEST_START + HEADER.pack(100, 1, INFER, ident) + bytes(10))
        got = status_of(board, ident, timeout=5.0)
        check(got in (7, None), f"truncated request: status 7 (truncated request) or no reply, got {got}")
        time.sleep(0.5)
        check(alive(board), "  board still answers info after a truncated request")

        # A valid inference still works after all of the above
        try:
            results, _ = board.infer(np.zeros((n, 6), dtype=np.int16), 3, classes)
            check(all(r["status"] == 0 for r in results.values()),
                  "valid inference with both models after the bad requests")
        except BoardError as exc:
            check(False, f"valid inference after the bad requests ({exc})")

        # Stream: consecutive indices, nothing dropped silently
        board.command(CMD_STREAM_START, 1)
        stream = Stream(board)
        end = time.monotonic() + args.stream_seconds
        while time.monotonic() < end:
            stream.pump()
        board.command(CMD_STREAM_STOP)
        idx = [r[0] for r in stream.rows]
        consecutive = all(b == a + 1 for a, b in zip(idx, idx[1:]))
        rate = (len(idx) - 1) / ((stream.rows[-1][1] - stream.rows[0][1]) / 1e6) if len(idx) > 1 else 0
        check(stream.lost == 0 and consecutive and not stream.gaps,
              f"stream {args.stream_seconds:.0f} s: {len(idx)} samples at {rate:.2f} Hz, "
              f"lost {stream.lost}, gaps {len(stream.gaps)}")

        if args.sw1:
            input("\nSet SW1 HIGH, then press Enter ...")
            # the board must see SW1 high first, otherwise the inference simply runs
            high = board.info()["sw1"]
            check(high, "board reports SW1 high")
            if high:
                expect(board, board.send(INFER, struct.pack("<BBH", 1, classes, n) + window), 9,
                       "PC inference with SW1 high")
            input("Set SW1 LOW again, then press Enter ...")
            check(not board.info()["sw1"], "SW1 back low")
    finally:
        board.close()

    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
