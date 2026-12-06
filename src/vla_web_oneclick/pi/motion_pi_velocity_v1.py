"""Relay one authenticated SSH session to an exclusive Hub USB port."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import select
import signal
import sys
import time

import serial

from motion_pi_long_v1 import await_line, read_until, send

VERSION = "VLA_VELOCITY_V1"
PROGRAM = b"exec(open('motion_hub_velocity_v1.py').read(), {'__name__':'__main__'})"
VELOCITY = re.compile(rb"V,[1-9][0-9]{0,5},-?[0-9]{1,4},-?[0-9]{1,4},-?[0-9]{1,4}")


def start_hub(port):
    port.write(b"\r\x03\x03")
    time.sleep(.10)
    port.write(b"\r\x01")
    read_until(port, b"raw REPL; CTRL-B to exit\r\n>")
    port.write(PROGRAM + b"\x04")
    read_until(port, b"OK")
    await_line(port, "READY," + VERSION, seconds=5)


def relay(port, log):
    pending = {sys.stdin.fileno(): b"", port.fileno(): b""}
    stdin_fd, usb_fd = pending.keys()
    last_odometry = time.monotonic()
    while time.monotonic() - last_odometry < .40:
        readable, _, _ = select.select([stdin_fd, usb_fd], [], [], .05)
        for fd in readable:
            if fd == stdin_fd:
                incoming = os.read(fd, 4096)
                if not incoming:
                    return
            else:
                incoming = port.read(4096)
                if b"\x04" in incoming:
                    raise RuntimeError("HUB_EXITED")
            buffered = pending[fd] + incoming
            *lines, tail = buffered.split(b"\n")
            if len(tail) > 256:
                raise RuntimeError("LINE_TOO_LONG")
            pending[fd] = tail
            if fd == stdin_fd:
                command = None
                for line in lines:
                    if line == b"STOP":
                        return
                    if not VELOCITY.fullmatch(line):
                        raise RuntimeError("INVALID_PC_COMMAND")
                    command = line
                if command:
                    port.write(command + b"\r")
            else:
                for raw in lines:
                    line = raw.rstrip(b"\r").decode("ascii")
                    if not line:
                        continue
                    log.write("{:.6f},{}\n".format(time.monotonic(), line))
                    if line.startswith("ODOM,"):
                        last_odometry = time.monotonic()
                    print(line, flush=True)
                    if line.startswith(("STOPPED,", "ERR,")):
                        raise RuntimeError(line)
    raise RuntimeError("HUB_TELEMETRY_TIMEOUT")


def close_hub(port, ready):
    try:
        if ready:
            port.timeout = .02
            port.write(b"\rSTOP\rQUIT\r")
            await_line(port, "STOPPED,QUIT", seconds=1)
            read_until(port, b"\x04\x04>", seconds=1)
        else:
            port.write(b"\x03\x03")
    except (OSError, RuntimeError) as exc:
        print("HUB_STOP_UNCONFIRMED," + str(exc), flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--circ-mm", type=int)
    parser.add_argument("--arm-mm", type=int)
    parser.add_argument("--log-dir", type=Path, default=Path(__file__).parent / "logs_long_pilot")
    args = parser.parse_args()
    if not args.check and not (args.circ_mm is not None and 80 <= args.circ_mm <= 400 and
                               args.arm_mm is not None and 80 <= args.arm_mm <= 500):
        parser.error("Valid measured wheel circumference and arm are required.")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_dir / datetime.now().strftime("velocity_%Y%m%d_%H%M%S_%f.csv")
    with log_path.open("w", encoding="utf-8", buffering=1) as log, serial.Serial(
        args.port, 115200, timeout=.02, write_timeout=.1, exclusive=True
    ) as port:
        ready = False
        try:
            start_hub(port)
            ready = True
            if not args.check:
                send(port, "CFG,{},{}".format(args.circ_mm, args.arm_mm))
                await_line(port, "STREAM_READY", seconds=1)
                port.timeout = 0
                print("BRIDGE_READY," + VERSION, flush=True)
                relay(port, log)
        finally:
            close_hub(port, ready)
        if args.check:
            print("PASS,USB_AND_STOP_NO_MOTION", flush=True)


def terminate(*_):
    raise SystemExit(1)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, terminate)
    main()
