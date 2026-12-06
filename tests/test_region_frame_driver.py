"""Execution regions in the canonical real-mode frame drivers.

A toy program calls a far proc that a shared-memory region owns.  The entry
hook on the call instruction executes the call and hands off
(``RegionHandoff``); the frame drivers (``advance_replay_frame`` and the live
``run_frame_steps``) then advance the session instead of stepping the CPU until
it yields at the frame deadline or exits to the caller's continuation.  The
interpreted original is the oracle at every boundary.  INT 08h, delivered at
every frame boundary, runs on the CPU while the region is parked.

Restore re-entry: a region declaring ``restore_reentry`` (shared DOS memory
only) registers a probe; after a state restore (``apply_replay_state`` ->
``RegionDispatcher.reset``) or a fresh registration, the next frame asks the
probe and re-enters the interrupted activation.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from dos_re.cpu import CPU8086, CPUState
from dos_re.execution import (
    ExecutionRegionContract,
    RegionEntryPoint,
    RegionExitPoint,
    RegionStateOwnership,
    ResolvedExecutionRegion,
)
from dos_re.memory import Memory
from dos_re.player import GameFrontend, run_frame_steps
from dos_re.regions import (
    RegionDispatcher,
    RegionHandoff,
    RegionProgress,
    RegionReentry,
    ensure_region_dispatcher,
)
from dos_re.replay import GUEST_INSTRUCTION_COORDINATE, ReplayError, ReplayPoint, ReplayPointCoordinate

ROOT_DIR = __file__
REGION_CS, CALLER_CS, ISR_CS, DS = 0x1000, 0x2000, 0x3000, 0x0500
COUNT, TICK, DONE = 0x0100, 0x0102, 0x0104
CALL_SITE, CONTINUATION = (CALLER_CS, 0x0000), (CALLER_CS, 0x0005)

# 1000:0000 the region's far proc: 64 loop iterations, then retf
REGION_CODE = bytes.fromhex(
    "b94000"        # 0000 mov cx,40h
    "ff060001"      # 0003 inc word [0100]
    "e2fa"          # 0007 loop 0003
    "cb")           # 0009 retf
CALLER_CODE = bytes.fromhex(
    "9a00000010"    # 0000 call far 1000:0000     <- region entry seam
    "ff060401"      # 0005 inc word [0104]        <- region exit continuation
    "ebfe")         # 0009 jmp $
ISR_CODE = bytes.fromhex("ff060201" "cf")         # inc word [0102] / iret


def _machine() -> SimpleNamespace:
    mem = Memory()
    for cs, code in ((REGION_CS, REGION_CODE), (CALLER_CS, CALLER_CODE), (ISR_CS, ISR_CODE)):
        for i, b in enumerate(code):
            mem.wb(cs, i, b)
    mem.ww(0, 0x08 * 4, 0x0000)
    mem.ww(0, 0x08 * 4 + 2, ISR_CS)
    s = CPUState()
    s.cs, s.ip, s.ds, s.ss, s.sp = CALLER_CS, 0, DS, 0x0900, 0x0200
    s.flags = 0x0202
    return SimpleNamespace(cpu=CPU8086(mem, s), dos=None)


def _resolved(*, ownership=RegionStateOwnership.SHARED_DOS_MEMORY, reentry=False) -> ResolvedExecutionRegion:
    return ResolvedExecutionRegion(
        region_id="toy:region:loop", implementation_id="toy.loop-region",
        host_carrier_id="interpreted-cpu", region_carrier_id="toy-region",
        adapter_id="toy.loop-region/cpu", adapter_digest="r1", state_ownership=ownership,
        entries=(RegionEntryPoint("call", "toy:point:2000:0000"),),
        exits=(RegionExitPoint("done", "toy:point:2000:0005"),),
        covered_targets=("toy:function:1000:0000",), suppressed_bindings=(),
        replay_boundaries=("frame",), restore_reentry=reentry)


class LoopSession:
    """The region carrier for the toy: it runs the region's code itself (here
    by interpreting it) up to the published deadline over shared memory."""

    def __init__(self, cpu):
        self.cpu = cpu
        self.advances = 0

    def advance(self) -> RegionProgress:
        cpu = self.cpu
        self.advances += 1
        deadline = cpu.instruction_deadline
        assert deadline is not None, "a frame driver publishes the deadline"
        while cpu.instruction_count < deadline:
            if (cpu.s.cs, cpu.s.ip) == CONTINUATION:
                return RegionProgress.exited("done")
            assert cpu.s.cs == REGION_CS, f"region left its code at {cpu.s.cs:04X}:{cpu.s.ip:04X}"
            cpu.step()
        if (cpu.s.cs, cpu.s.ip) == CONTINUATION:
            return RegionProgress.exited("done")
        return RegionProgress.yielded("frame")


def _install_region(rt, *, reentry=False, probe=None):
    """What a port's RegionAdapter.activate does for this toy."""
    binding = _resolved(reentry=reentry)
    regions = ensure_region_dispatcher(rt)
    sessions = []

    def entry_hook(cpu):
        s = cpu.s
        s.sp = (s.sp - 2) & 0xFFFF
        cpu.mem.ww(s.ss, s.sp, s.cs)
        s.sp = (s.sp - 2) & 0xFFFF
        cpu.mem.ww(s.ss, s.sp, (s.ip + 5) & 0xFFFF)
        cpu.call_depth += 1
        s.cs, s.ip = REGION_CS, 0
        cpu.instruction_count += 1              # the call instruction
        session = LoopSession(cpu)
        sessions.append(session)
        regions.handoff(binding, "call", session, complete=lambda _exit: None)
    entry_hook.owns_time = True
    rt.cpu.replacement_hooks[CALL_SITE] = entry_hook
    if reentry:
        regions.register_reentry(binding, probe or (lambda: _probe(rt, sessions)))
    return regions, sessions


def _probe(rt, sessions):
    """Inside an activation iff CS is the region's and the caller's return
    frame (2000:0005) is on the stack -- all of it shared machine state."""
    cpu = rt.cpu
    if cpu.s.cs != REGION_CS:
        return None
    if (cpu.mem.rw(cpu.s.ss, cpu.s.sp), cpu.mem.rw(cpu.s.ss, cpu.s.sp + 2)) != (CONTINUATION[1], CALLER_CS):
        return None
    session = LoopSession(cpu)
    sessions.append(session)
    return RegionReentry("call", session, lambda _exit: None)


def _state(rt):
    cpu = rt.cpu
    return (dataclasses.astuple(cpu.s), cpu.instruction_count, cpu.call_depth, bytes(cpu.mem.data))


def _replay(rt, targets, start=0):
    fe = GameFrontend(ROOT_DIR)
    args = SimpleNamespace(timer_irqs_per_frame=1)
    states = []
    for n, target in enumerate(targets, start):
        fe.advance_replay_frame(rt, args, n, ReplayPointCoordinate(
            ReplayPoint(n + 1, "toy"), GUEST_INSTRUCTION_COORDINATE, target))
        states.append(_state(rt))
    return states


# frame 1: ISR (2) + call (1) + mov (1) + 10 iterations x 2 + phase
TARGETS = [2 + 1 + 1 + 20, 2 + 1 + 1 + 20 + 2 + 41, 2 + 1 + 1 + 20 + 2 + 41 + 2 + 200, 2000]


# ----------------------------------------------------------------- replay driver
@pytest.mark.parametrize("shift", range(3))
def test_replay_driver_hands_off_advances_and_exits(shift):
    targets = [t + shift for t in TARGETS]
    oracle = _replay(_machine(), targets)
    rt = _machine()
    regions, sessions = _install_region(rt)
    candidate = _replay(rt, targets[:1])
    assert regions.active and regions.last_entry_id == "call"
    candidate += _replay(rt, targets[1:], start=1)
    for n, (o, c) in enumerate(zip(oracle, candidate)):
        assert o == c, f"boundary {n + 1}"
    assert not regions.active and regions.last_exit_id == "done"
    assert len(sessions) == 1 and sessions[0].advances >= 3
    assert rt.cpu.mem.rw(DS, DONE) == 1 and rt.cpu.mem.rw(DS, COUNT) == 0x40
    assert rt.cpu.mem.rw(DS, TICK) == len(TARGETS)      # INT 08h every frame, region parked


def test_region_crossing_the_replay_point_fails_loud():
    rt = _machine()
    regions, sessions = _install_region(rt)

    class Overshoot(LoopSession):
        def advance(self):
            self.cpu.instruction_deadline += 1
            return super().advance()
    _replay(rt, TARGETS[:1])
    regions._active.session = Overshoot(rt.cpu)
    with pytest.raises(ReplayError, match="crossed replay point"):
        _replay(rt, TARGETS[1:2], start=1)


def test_region_yielding_without_progress_fails_loud():
    rt = _machine()
    regions, _ = _install_region(rt)
    _replay(rt, TARGETS[:1])

    class Stuck:
        def advance(self):
            return RegionProgress.yielded("frame")
    regions._active.session = Stuck()
    with pytest.raises(ReplayError, match="without progress"):
        _replay(rt, TARGETS[1:2], start=1)


def test_handoff_without_a_dispatcher_fails_loud():
    rt = _machine()

    def hook(cpu):
        raise RegionHandoff("toy:region:loop", "call")
    hook.owns_time = True
    rt.cpu.replacement_hooks[CALL_SITE] = hook
    with pytest.raises(RuntimeError, match="no active region dispatcher"):
        _replay(rt, TARGETS[:1])


def test_without_regions_the_replay_driver_is_unchanged():
    assert _replay(_machine(), TARGETS) == _replay(_machine(), TARGETS)
    rt = _machine()
    ensure_region_dispatcher(rt)                        # a dispatcher, no region entered
    assert _replay(rt, TARGETS) == _replay(_machine(), TARGETS)


# ----------------------------------------------------------------- live driver
def _live(rt, frames, steps):
    from dos_re.interrupts import deliver_interrupt
    out = []
    for _ in range(frames):
        deliver_interrupt(rt, 0x08)
        out.append(run_frame_steps(rt.cpu, steps, getattr(rt, "execution_regions", None)))
    return out


def test_live_frames_advance_the_region_to_each_deadline():
    oracle, rt = _machine(), _machine()
    regions, sessions = _install_region(rt)
    for frame in range(8):
        _live(oracle, 1, 30)
        _live(rt, 1, 30)
        assert _state(oracle) == _state(rt), f"frame {frame}"
        if 0 < frame < 4:
            assert regions.active
    assert regions.last_exit_id == "done" and rt.cpu.mem.rw(DS, DONE) == 1
    assert run_frame_steps(_machine().cpu, 25) == 25     # no region, no resume point: cpu.run


def test_live_frame_with_a_dispatcher_but_no_handoff_matches_cpu_run():
    a, b = _machine(), _machine()
    ensure_region_dispatcher(b)
    assert _live(a, 3, 20) == _live(b, 3, 20)
    assert _state(a) == _state(b)


# ----------------------------------------------------------------- restore re-entry
def test_contract_allows_restore_reentry_only_for_shared_memory():
    kw = dict(region_id="r", carrier_id="c", entries=(RegionEntryPoint("e", "p:e"),),
              exits=(RegionExitPoint("x", "p:x"),), restore_reentry=True)
    ExecutionRegionContract(state_ownership=RegionStateOwnership.SHARED_DOS_MEMORY, **kw)
    for ownership in (RegionStateOwnership.NATIVE_STATE, RegionStateOwnership.IMPORTED_NATIVE_STATE):
        with pytest.raises(ValueError, match="shared DOS memory"):
            ExecutionRegionContract(state_ownership=ownership, **kw)


def test_register_reentry_requires_the_declaration():
    regions = RegionDispatcher()
    with pytest.raises(RuntimeError, match="does not declare"):
        regions.register_reentry(_resolved(), lambda: None)
    with pytest.raises(RuntimeError, match="outside shared DOS memory"):
        regions.register_reentry(
            _resolved(ownership=RegionStateOwnership.NATIVE_STATE, reentry=True), lambda: None)
    regions.register_reentry(_resolved(reentry=True), lambda: None)
    with pytest.raises(RuntimeError, match="already registered"):
        regions.register_reentry(_resolved(reentry=True), lambda: None)


def _copy_state(src, dst):
    dst.cpu.mem.data[:] = src.cpu.mem.data
    for f in dataclasses.fields(src.cpu.s):
        setattr(dst.cpu.s, f.name, getattr(src.cpu.s, f.name))
    dst.cpu.instruction_count, dst.cpu.call_depth = src.cpu.instruction_count, src.cpu.call_depth


@pytest.mark.parametrize("cut", [1, 2])
def test_restore_inside_the_region_reenters_on_the_next_frame(cut):
    """A boundary state inside the region, restored into a fresh runtime whose
    plan binds the region (fresh registration = pending), continues through a
    re-entered session to the oracle's states."""
    oracle = _replay(_machine(), TARGETS)
    source = _machine()
    _install_region(source, reentry=True)
    _replay(source, TARGETS[:cut])
    assert source.execution_regions.active
    fresh = _machine()
    regions, sessions = _install_region(fresh, reentry=True)
    _copy_state(source, fresh)
    assert regions.reentry_pending and not regions.active
    states = _replay(fresh, TARGETS[cut:], start=cut)
    assert regions.reentries == 1 and len(sessions) == 1
    assert states == oracle[cut:]
    assert regions.last_exit_id == "done"


def test_apply_replay_state_resets_and_reenters_in_the_same_runtime():
    """GameFrontend.apply_replay_state drops the live session (reset) before
    the restore; the next frame re-enters from the restored image."""
    oracle = _replay(_machine(), TARGETS)
    rt = _machine()
    regions, sessions = _install_region(rt, reentry=True)
    _replay(rt, TARGETS[:1])
    snap = _machine()
    _copy_state(rt, snap)
    _replay(rt, TARGETS[1:2], start=1)                  # run on, then go back
    fe = GameFrontend(ROOT_DIR)
    fe_apply = []

    def fake_apply(runtime, state):
        fe_apply.append(state)
        _copy_state(snap, runtime)
    import dos_re.player as player_mod
    original = player_mod.apply_runtime_continuation
    player_mod.apply_runtime_continuation = fake_apply
    try:
        fe.apply_replay_state(rt, "state-at-1")
    finally:
        player_mod.apply_runtime_continuation = original
    assert fe_apply == ["state-at-1"] and not regions.active and regions.reentry_pending
    states = _replay(rt, TARGETS[1:], start=1)
    assert states == oracle[1:]
    assert regions.reentries == 1                      # the boot registration found no activation
    assert len(sessions) == 2                          # entry handoff + re-entered session


def test_restore_outside_the_region_does_not_reenter():
    oracle = _replay(_machine(), TARGETS)
    rt = _machine()
    regions, sessions = _install_region(rt, reentry=True)
    states = _replay(rt, TARGETS)                       # boot state: probe says no
    assert states == oracle and regions.reentries == 0 and len(sessions) == 1


def test_reentry_failures_are_loud():
    rt = _machine()
    regions, _ = _install_region(rt, reentry=True)
    _replay(rt, TARGETS[:1])
    regions._reentry_pending = True                     # restore without reset()
    with pytest.raises(RuntimeError, match="reset\\(\\) must precede"):
        regions.reenter_after_restore()

    regions = RegionDispatcher()
    a = dataclasses.replace(_resolved(reentry=True), region_id="toy:region:a")
    b = dataclasses.replace(_resolved(reentry=True), region_id="toy:region:b")
    claim = RegionReentry("call", LoopSession(rt.cpu), lambda _e: None)
    regions.register_reentry(a, lambda: claim)
    regions.register_reentry(b, lambda: claim)
    with pytest.raises(RuntimeError, match="claimed by several regions"):
        regions.reenter_after_restore()


def test_negative_control_without_reentry_the_restored_region_is_lost():
    """Without restore re-entry the restored machine is inside the region's
    code with no session: the CPU interprets it (here the toy's region code
    is still present) -- the state matches only because the toy region is
    interpretable; a region whose code is replaced would hit its frontier.
    The re-entered run, unlike this one, advances a session."""
    source = _machine()
    _install_region(source)
    _replay(source, TARGETS[:1])
    fresh = _machine()
    regions, sessions = _install_region(fresh)
    _copy_state(source, fresh)
    _replay(fresh, TARGETS[1:], start=1)
    assert sessions == [] and regions.last_region_id == ""
