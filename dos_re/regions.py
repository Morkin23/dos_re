"""Runtime-neutral control handoff for long-lived execution islands.

The planner owns selection and contracts.  A port-side region adapter creates
one session when its declared entry seam is reached.  Player/backend code then
advances that session at semantic replay boundaries until it returns one of the
declared exits.  The dispatcher validates the route but knows nothing about CPU
registers, DOS memory, native state, or game-specific transition mechanics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from .execution import RegionExitPoint, RegionStateOwnership, ResolvedExecutionRegion


@dataclass(frozen=True)
class RegionProgress:
    """One semantic yield or terminal exit from an active region session."""

    boundary_id: str = ""
    exit_id: str = ""

    def __post_init__(self) -> None:
        if bool(self.boundary_id) == bool(self.exit_id):
            raise ValueError(
                "region progress must contain exactly one boundary or exit ID"
            )

    @classmethod
    def yielded(cls, boundary_id: str) -> "RegionProgress":
        return cls(boundary_id=boundary_id)

    @classmethod
    def exited(cls, exit_id: str) -> "RegionProgress":
        return cls(exit_id=exit_id)


class RegionSession(Protocol):
    """Backend-neutral active island. State remains owned by its adapter."""

    def advance(self) -> RegionProgress: ...


class RegionHandoff(RuntimeError):
    """Unwind the surrounding carrier after an island acquires control."""

    def __init__(self, region_id: str, entry_id: str):
        self.region_id = region_id
        self.entry_id = entry_id
        super().__init__(f"entered execution region {region_id!r} at {entry_id!r}")


@dataclass
class _ActiveRegion:
    binding: ResolvedExecutionRegion
    entry_id: str
    session: RegionSession
    complete: Callable[[RegionExitPoint], None]


@dataclass(frozen=True)
class RegionReentry:
    """A session rebuilt from restored shared machine state.

    ``entry_id`` names the declared entry through which the interrupted
    activation entered the region; the session continues that activation.
    """

    entry_id: str
    session: RegionSession
    complete: Callable[[RegionExitPoint], None]


RegionReentryProbe = Callable[[], "RegionReentry | None"]


class RegionDispatcher:
    """Own at most one active island and enforce its materialized contract."""

    def __init__(self) -> None:
        self._active: _ActiveRegion | None = None
        self._reentry: dict[str, tuple[ResolvedExecutionRegion, RegionReentryProbe]] = {}
        self._reentry_pending = False
        self.last_region_id = ""
        self.last_entry_id = ""
        self.last_exit_id = ""
        self.reentries = 0

    @property
    def active(self) -> bool:
        return self._active is not None

    @property
    def active_region_id(self) -> str:
        return "" if self._active is None else self._active.binding.region_id

    def register_reentry(
        self, binding: ResolvedExecutionRegion, probe: RegionReentryProbe,
    ) -> None:
        """Declare how a restored machine re-enters ``binding``.

        Only a region whose contract declares ``restore_reentry`` -- which the
        contract permits only for shared DOS memory, where the whole
        continuation lives in the restored image -- may register.  The probe
        inspects the restored machine and returns a :class:`RegionReentry` when
        the machine is inside an activation of the region, else ``None``.  A
        fresh registration counts as a restore: the runtime may already hold a
        restored state when its plan is bound.
        """
        if not binding.restore_reentry:
            raise RuntimeError(
                f"region {binding.region_id!r} does not declare restore re-entry"
            )
        if binding.state_ownership is not RegionStateOwnership.SHARED_DOS_MEMORY:
            raise RuntimeError(
                f"region {binding.region_id!r} owns state outside shared DOS "
                "memory; a restored image cannot rebuild its session"
            )
        if binding.region_id in self._reentry:
            raise RuntimeError(
                f"region {binding.region_id!r} already registered a re-entry probe"
            )
        self._reentry[binding.region_id] = (binding, probe)
        self._reentry_pending = True

    @property
    def reentry_pending(self) -> bool:
        return self._reentry_pending

    def reenter_after_restore(self) -> bool:
        """Rebuild the session of a region interrupted by a state restore.

        A no-op unless a restore happened since the last check (``reset`` or a
        new registration).  Every registered probe is asked; at most one may
        claim the machine.  Returns True when a session was re-entered.
        """
        if not self._reentry_pending:
            return False
        self._reentry_pending = False
        if self._active is not None:
            raise RuntimeError(
                f"region {self._active.binding.region_id!r} is active across a "
                "state restore; reset() must precede the restore"
            )
        claims = [
            (binding, found)
            for binding, probe in self._reentry.values()
            if (found := probe()) is not None
        ]
        if len(claims) > 1:
            raise RuntimeError(
                "restored machine claimed by several regions: "
                + ", ".join(binding.region_id for binding, _ in claims)
            )
        if not claims:
            return False
        binding, found = claims[0]
        self.enter(binding, found.entry_id, found.session, complete=found.complete)
        self.reentries += 1
        return True

    def enter(
        self,
        binding: ResolvedExecutionRegion,
        entry_id: str,
        session: RegionSession,
        *,
        complete: Callable[[RegionExitPoint], None],
    ) -> None:
        if self._active is not None:
            raise RuntimeError(
                f"cannot enter {binding.region_id!r}; region "
                f"{self._active.binding.region_id!r} already owns execution"
            )
        if entry_id not in {item.entry_id for item in binding.entries}:
            raise RuntimeError(
                f"region {binding.region_id!r} does not declare entry {entry_id!r}"
            )
        self._active = _ActiveRegion(binding, entry_id, session, complete)
        self.last_region_id = binding.region_id
        self.last_entry_id = entry_id
        self.last_exit_id = ""

    def handoff(
        self,
        binding: ResolvedExecutionRegion,
        entry_id: str,
        session: RegionSession,
        *,
        complete: Callable[[RegionExitPoint], None],
    ) -> None:
        """Enter and unwind the surrounding carrier to its frame driver."""
        self.enter(binding, entry_id, session, complete=complete)
        raise RegionHandoff(binding.region_id, entry_id)

    def advance(self) -> RegionProgress:
        active = self._active
        if active is None:
            raise RuntimeError("no execution region is active")
        progress = active.session.advance()
        if progress.boundary_id:
            allowed = set(active.binding.replay_boundaries)
            if progress.boundary_id not in allowed:
                raise RuntimeError(
                    f"region {active.binding.region_id!r} yielded undeclared "
                    f"replay boundary {progress.boundary_id!r}"
                )
            return progress
        exits = {item.exit_id: item for item in active.binding.exits}
        exit_point = exits.get(progress.exit_id)
        if exit_point is None:
            raise RuntimeError(
                f"region {active.binding.region_id!r} returned undeclared "
                f"exit {progress.exit_id!r}"
            )
        active.complete(exit_point)
        self.last_exit_id = progress.exit_id
        self._active = None
        return progress

    def reset(self) -> None:
        """Discard transient carrier/session objects before state restore.

        A region whose contract uses shared machine state must materialize all
        continuation data at its declared replay boundaries.  Restoring that
        machine state then reconstructs a fresh session at the entry seam --
        or, for a region declaring ``restore_reentry``, through its registered
        probe at the next frame (``reenter_after_restore``); retaining the old
        Python session would mix two continuations.
        """
        self._active = None
        self._reentry_pending = bool(self._reentry)
        self.last_region_id = ""
        self.last_entry_id = ""
        self.last_exit_id = ""


def ensure_region_dispatcher(runtime: object) -> RegionDispatcher:
    dispatcher = getattr(runtime, "execution_regions", None)
    if dispatcher is None:
        dispatcher = RegionDispatcher()
        setattr(runtime, "execution_regions", dispatcher)
    if not isinstance(dispatcher, RegionDispatcher):
        raise TypeError("runtime.execution_regions is not a RegionDispatcher")
    return dispatcher
