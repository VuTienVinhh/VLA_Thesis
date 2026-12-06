"""MicroPython mecanum wheel velocity controller for an explicitly opened USB session."""
import time

import motion_forward_r040 as hardware

VERSION = "VLA_VELOCITY_V1"
SAMPLE_MS = 50
WATCHDOG_MS = 250
IDLE_ARM_MS = 4000
MAX_RPM = 48
RPM_PER_S = 160
MAX_AXIS = (120, 80, 750)  # mm/s forward/left and mrad/s CCW
MAX_PWM = (36, 36, 28, 28)
Base = hardware.ShortMove


class VelocityController(Base):
    def __init__(self, motors, read_ticks):
        super().__init__(motors, read_ticks)
        self.seq = 0
        self.desired = (0, 0, 0, 0)
        self.target = [0.0] * 4
        self.integral = [0.0] * 4
        self.missing = [0] * 4

    def command(self, line, now):
        fields = line.split(",")
        if len(fields) == 3 and fields[0] == "CFG" and self.state == "IDLE":
            try:
                circumference, arm = map(int, fields[1:])
                if not (80 <= circumference <= 400 and 80 <= arm <= 500):
                    raise ValueError("geometry")
            except ValueError:
                self.stop("BAD_GEOMETRY")
                return
            self.circumference, self.arm = circumference, arm
            self.origin = self.previous = self.read_ticks()
            self.last_sample = now
            self.lease = time.ticks_add(now, IDLE_ARM_MS)
            self.state = "ARMED"
            print("STREAM_READY")
        elif len(fields) == 5 and fields[0] == "V":
            if self.state not in ("ARMED", "STREAM"):
                return
            if time.ticks_diff(now, self.lease) >= 0:
                self.stop("WATCHDOG")
                return
            try:
                seq, x, y, yaw = map(int, fields[1:])
                if seq <= self.seq or any(abs(v) > limit for v, limit in zip((x, y, yaw), MAX_AXIS)):
                    raise ValueError("velocity")
            except ValueError:
                self.stop("INVALID_VELOCITY")
                return
            turn = yaw * self.arm / 1000.0
            speeds = (x-y-turn, x+y+turn, x+y-turn, x-y+turn)
            rpm = [v * 60.0 / self.circumference for v in speeds]
            scale = max(1.0, max(abs(v) for v in rpm) / MAX_RPM)
            self.desired = [v / scale for v in rpm]
            self.seq = seq
            self.lease = time.ticks_add(now, WATCHDOG_MS)
            self.state = "STREAM"
        elif line in ("PING", "STATUS", "STOP", "QUIT"):
            super().command(line, now)
        else:
            self.stop("INVALID_COMMAND")

    def step(self, now):
        if self.state not in ("ARMED", "STREAM"):
            return
        if time.ticks_diff(now, self.lease) >= 0:
            self.stop("WATCHDOG")
            return
        elapsed = time.ticks_diff(now, self.last_sample)
        if elapsed < SAMPLE_MS:
            return
        if elapsed > 150:
            self.stop("SAMPLE_DELAY")
            return
        current = self.read_ticks()
        dt = elapsed / 1000.0
        advance = RPM_PER_S * dt
        for i, name in enumerate(hardware.NAMES):
            ticks = (current[i] - self.previous[i]) * hardware.ENC_SIGN[i]
            rpm = ticks * 60.0 / (hardware.TPR[i] * dt)
            if abs(rpm) > 120:
                self.stop("BAD_RPM_" + name)
                return
            target = hardware.clamp(self.desired[i], self.target[i] - advance, self.target[i] + advance)
            if target * self.target[i] < 0:
                target = 0.0  # Reset the wheel controller at reversals.
            self.target[i] = target
            if abs(target) < 2:
                self.integral[i] = 0.0
                self.missing[i] = 0
                self.power(i, 0)
                continue
            sign = 1 if target > 0 else -1
            if abs(target) >= 12 and sign * rpm < 2:
                self.missing[i] += elapsed
                if self.missing[i] >= 300:
                    self.stop("ENCODER_STALL_OR_WRONG_SIGN_" + name)
                    return
            else:
                self.missing[i] = 0
            error = abs(target) - sign * rpm
            self.integral[i] = hardware.clamp(self.integral[i] + 0.12 * error * dt, -5, 5)
            feedforward = 8 + hardware.BASE50[i] * abs(target) / 50.0
            pwm = hardware.clamp(feedforward + 0.22 * error + self.integral[i], 0, MAX_PWM[i])
            self.power(i, sign * pwm)
        self.last_sample = now
        self.previous = current
        ticks = [str((current[i] - self.origin[i]) * hardware.ENC_SIGN[i]) for i in range(4)]
        print("ODOM,{},".format(self.seq) + ",".join(ticks))


def main():
    saved = hardware.VERSION, hardware.ShortMove
    hardware.VERSION, hardware.ShortMove = VERSION, VelocityController
    try:
        hardware.main()
    finally:
        hardware.VERSION, hardware.ShortMove = saved


if __name__ == "__main__":
    main()
