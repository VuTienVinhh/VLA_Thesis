"""Layer P1: Independent STOP Supervisor enforcing the terminal AI_STOP contract."""
from __future__ import annotations

from dataclasses import dataclass

from .lightnav_client import LightNavPrediction

ZERO: tuple[int, int, int] = (0, 0, 0)
UNVERIFIED_STOP_TIMEOUT_S = 8.0


def is_valid_opos_id(opos_id: object) -> bool:
    """Validate a LightNav 48x27 pointing grid cell id (1..1296)."""
    return type(opos_id) is int and 1 <= opos_id <= 1296


@dataclass(frozen=True)
class StopDecision:
    """Immutable P1 arbitration output."""

    state: str                    # "NONE" | "HOLD_UNVERIFIED" | "LATCHED_AI_STOP" | "CLEARED"
    hold_zero: bool               # True => final output MUST be (0, 0, 0), bypass ramp
    terminal: bool                # True => end session immediately
    finish_reason: str | None     # "AI_STOP" | "TARGET_STOP_NOT_VERIFIED" | None
    mode: str | None              # "AI_STOP_CHECK" | "STOP_UNVERIFIED" | None
    reason: str
    changed: bool = False
    clear_plan: bool = False
    job_id: str | None = None
    visible: bool | None = None
    opos_id: int | None = None


class StopSupervisor:
    """Independent P1 STOP state machine.

    Invariants:
    1. A valid model STOP (stop=True, visible=True, opos_id in 1..1296) immediately
       commands ZERO, clears active plans/rollouts, and latches terminal AI_STOP.
       No subsequent prediction or module can clear the latch or emit non-zero speed.
    2. An ambiguous STOP holds (0, 0, 0) in STOP_UNVERIFIED and NEVER generates
       bypass/look/search commands. Only a fresh non-STOP captured strictly after
       held_stop_at may release the hold.
    """

    def __init__(self, unverified_timeout_s: float = UNVERIFIED_STOP_TIMEOUT_S) -> None:
        self.unverified_timeout_s = float(unverified_timeout_s)
        self.latched: bool = False
        self.latched_job_id: str | None = None
        self.held_stop_at: float | None = None
        self.hold_started_at: float | None = None
        self.held_stop_job_id: str | None = None
        self.nonzero_cmds_after_stop: int = 0

    @property
    def is_blocking_motion(self) -> bool:
        return self.latched or self.held_stop_at is not None

    def reset(self) -> None:
        self.latched = False
        self.latched_job_id = None
        self.held_stop_at = None
        self.hold_started_at = None
        self.held_stop_job_id = None
        self.nonzero_cmds_after_stop = 0

    def on_prediction(self, pred: LightNavPrediction, now: float) -> StopDecision:
        """Process a newly received LightNavPrediction."""
        if self.latched:
            return StopDecision(
                state="LATCHED_AI_STOP",
                hold_zero=True,
                terminal=True,
                finish_reason="AI_STOP",
                mode="AI_STOP_CHECK",
                reason="ALREADY_LATCHED_AI_STOP",
                changed=False,
                clear_plan=True,
                job_id=pred.job_id,
                visible=pred.visible,
                opos_id=pred.opos_id,
            )

        if pred.stop:
            if pred.job_id == self.held_stop_job_id and self.held_stop_at is not None:
                return StopDecision(
                    state="HOLD_UNVERIFIED",
                    hold_zero=True,
                    terminal=False,
                    finish_reason=None,
                    mode="STOP_UNVERIFIED",
                    reason="DUPLICATE_UNVERIFIED_STOP",
                    changed=False,
                    clear_plan=True,
                    job_id=pred.job_id,
                    visible=pred.visible,
                    opos_id=pred.opos_id,
                )

            accepted = (pred.visible is True) and is_valid_opos_id(pred.opos_id)
            if accepted:
                self.latched = True
                self.latched_job_id = pred.job_id
                self.held_stop_at = now
                if self.hold_started_at is None:
                    self.hold_started_at = now
                self.held_stop_job_id = pred.job_id
                return StopDecision(
                    state="LATCHED_AI_STOP",
                    hold_zero=True,
                    terminal=True,
                    finish_reason="AI_STOP",
                    mode="AI_STOP_CHECK",
                    reason="MODEL_TARGET_STOP",
                    changed=True,
                    clear_plan=True,
                    job_id=pred.job_id,
                    visible=pred.visible,
                    opos_id=pred.opos_id,
                )

            # Ambiguous STOP -> safety hold only, never bypass/look/search.
            self.held_stop_at = now
            if self.hold_started_at is None:
                self.hold_started_at = now
            self.held_stop_job_id = pred.job_id
            return StopDecision(
                state="HOLD_UNVERIFIED",
                hold_zero=True,
                terminal=False,
                finish_reason=None,
                mode="STOP_UNVERIFIED",
                reason="MODEL_STOP_TARGET_UNVERIFIED",
                changed=True,
                clear_plan=True,
                job_id=pred.job_id,
                visible=pred.visible,
                opos_id=pred.opos_id,
            )

        # Non-STOP prediction.
        if self.held_stop_at is not None:
            if pred.capture_mono > self.held_stop_at:
                self.held_stop_at = None
                self.hold_started_at = None
                return StopDecision(
                    state="CLEARED",
                    hold_zero=False,
                    terminal=False,
                    finish_reason=None,
                    mode=None,
                    reason="FRESH_NON_STOP_RESUME",
                    changed=True,
                    clear_plan=False,
                    job_id=pred.job_id,
                    visible=pred.visible,
                    opos_id=pred.opos_id,
                )
            return StopDecision(
                state="HOLD_UNVERIFIED",
                hold_zero=True,
                terminal=False,
                finish_reason=None,
                mode="STOP_UNVERIFIED",
                reason="STALE_NON_STOP_IGNORED",
                changed=False,
                clear_plan=True,
                job_id=pred.job_id,
                visible=pred.visible,
                opos_id=pred.opos_id,
            )

        return StopDecision(
            state="NONE",
            hold_zero=False,
            terminal=False,
            finish_reason=None,
            mode=None,
            reason="PASS",
            changed=False,
            clear_plan=False,
            job_id=pred.job_id,
            visible=pred.visible,
            opos_id=pred.opos_id,
        )

    def tick(self, now: float) -> StopDecision:
        """Evaluate P1 at each control tick (handles terminal latch and hold timeout)."""
        if self.latched:
            return StopDecision(
                state="LATCHED_AI_STOP",
                hold_zero=True,
                terminal=True,
                finish_reason="AI_STOP",
                mode="AI_STOP_CHECK",
                reason="LATCHED_AI_STOP",
                changed=False,
                clear_plan=True,
                job_id=self.latched_job_id,
            )

        if self.held_stop_at is not None:
            if (
                self.hold_started_at is not None
                and now - self.hold_started_at >= self.unverified_timeout_s
            ):
                return StopDecision(
                    state="HOLD_UNVERIFIED",
                    hold_zero=True,
                    terminal=True,
                    finish_reason="TARGET_STOP_NOT_VERIFIED",
                    mode="STOP_UNVERIFIED",
                    reason="UNVERIFIED_STOP_TIMEOUT",
                    changed=True,
                    clear_plan=True,
                    job_id=self.held_stop_job_id,
                )
            return StopDecision(
                state="HOLD_UNVERIFIED",
                hold_zero=True,
                terminal=False,
                finish_reason=None,
                mode="STOP_UNVERIFIED",
                reason="HOLDING_UNVERIFIED_STOP",
                changed=False,
                clear_plan=True,
                job_id=self.held_stop_job_id,
            )

        return StopDecision(
            state="NONE",
            hold_zero=False,
            terminal=False,
            finish_reason=None,
            mode=None,
            reason="PASS",
            changed=False,
            clear_plan=False,
        )

    def gate_command(self, axes: tuple[int, int, int]) -> tuple[int, int, int]:
        """Hard velocity gate: force ZERO whenever P1 is latched or holding."""
        if self.is_blocking_motion:
            return ZERO
        return axes

    def audit_sent_command(self, axes: tuple[int, int, int]) -> None:
        """Count any non-zero command emitted after P1 STOP latched/held (must remain 0)."""
        if self.is_blocking_motion and axes != ZERO:
            self.nonzero_cmds_after_stop += 1
