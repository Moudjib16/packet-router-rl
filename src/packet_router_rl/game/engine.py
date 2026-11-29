"""The game engine: headless, deterministic and tick-based.

Usage::

    game = Game(seed=0)
    while not game.done:
        game.toggle(3)          # any number of actions between ticks
        events = game.step()    # resolve one tick

``step()`` returns the events of the tick, including those caused by the
actions applied just before it. ``Game`` never imports pygame.
"""

from __future__ import annotations

from collections import Counter, deque
from enum import Enum, IntEnum
from typing import Iterator, NamedTuple

from . import topology as topo
from .config import DEFAULT_CONFIG, GameConfig
from .entities import Link, Packet, PacketKind, Quarantine, Router, Server
from .events import Event, EventKind, LossReason
from .spawner import SpawnSchedule, build_schedule

N_ROUTERS = len(topo.ROUTERS)
_LAYER1 = tuple(topo.ROUTERS.index(r) for r in topo.LAYER1)
_LAYER2 = tuple(topo.ROUTERS.index(r) for r in topo.LAYER2)
_ENTRY_LINKS = tuple(topo.ENTRY_LINK[e] for e in topo.ENTRIES)
_MIDDLE_LINKS = tuple(i for i, (src, _) in enumerate(topo.LINKS) if src in topo.LAYER1)
_SERVER_SINK_LINKS = tuple(topo.SINK_INPUT_LINKS[s] for s in topo.SERVERS)
_QUARANTINE_LINKS = topo.SINK_INPUT_LINKS[topo.QUARANTINE]
_NEIGHBOURS = tuple(
    tuple(topo.ROUTERS.index(n) for n in topo.NEIGHBOURS[name]) for name in topo.ROUTERS
)


class Outcome(Enum):
    RUNNING = "running"
    WON = "won"
    LOST = "lost"


class ActionKind(IntEnum):
    TOGGLE = 0  # gate to the next output (cycles)
    PURGE = 1
    SELECT = 2  # gate straight to one output


class Action(NamedTuple):
    kind: ActionKind
    router: int  # 0..5 for R1..R6
    output: int = -1  # SELECT only: index into the router's gate outputs

    @classmethod
    def toggle(cls, router: int) -> Action:
        return cls(ActionKind.TOGGLE, router)

    @classmethod
    def purge(cls, router: int) -> Action:
        return cls(ActionKind.PURGE, router)

    @classmethod
    def select(cls, router: int, output: int) -> Action:
        return cls(ActionKind.SELECT, router, output)


class Game:
    def __init__(
        self,
        config: GameConfig = DEFAULT_CONFIG,
        seed: int | None = None,
        schedule: SpawnSchedule | None = None,
    ) -> None:
        self.config = config
        self.reset(seed, schedule)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None, schedule: SpawnSchedule | None = None, start_wave: int = 0) -> None:
        """Start a new game. ``schedule`` overrides the traffic drawn from ``seed``.

        ``start_wave`` (0-based) skips the earlier waves, for practice: the
        traffic of the remaining waves is the same as in a full game.
        """
        cfg = self.config
        if not 0 <= start_wave < cfg.n_waves:
            raise ValueError(f"start_wave must be in 0..{cfg.n_waves - 1}")
        self.seed = seed
        self.start_wave = start_wave
        self.schedule = schedule if schedule is not None else build_schedule(cfg, seed)
        self.tick = start_wave * cfg.wave_ticks
        self.score = 0
        self.integrity = cfg.integrity
        self.outcome = Outcome.RUNNING

        self.links = [Link(i, src, dst, cfg.link_length) for i, (src, dst) in enumerate(topo.LINKS)]
        self.routers = [
            Router(
                i,
                name,
                targets=topo.GATE_OUTPUTS[name],
                outputs=topo.ROUTER_OUTPUT_LINKS[name],
                inputs=topo.ROUTER_INPUT_LINKS[name],
            )
            for i, name in enumerate(topo.ROUTERS)
        ]
        self.servers = [
            Server(i, name, cfg.server_service_ticks[i], cfg.server_buffer)
            for i, name in enumerate(topo.SERVERS)
        ]
        self.quarantine = Quarantine(cfg.quarantine_capacity, cfg.quarantine_destroy_ticks)
        # Red packets waiting to enter each entry link (attack traffic retries).
        self.backlog: list[deque[Packet]] = [deque() for _ in topo.ENTRIES]

        # Statistics for the HUD, the evaluation and the tests.
        self.spawned: Counter[PacketKind] = Counter()
        self.counts: Counter[EventKind] = Counter()
        self.losses: Counter[LossReason] = Counter()

        s = cfg.score
        self._points = {
            EventKind.DELIVERED: s.green_delivered,
            EventKind.PRIORITY_ON_TIME: s.yellow_on_time,
            EventKind.PRIORITY_LATE: s.yellow_late,
            EventKind.QUARANTINED: s.red_stopped,
            EventKind.PURGED: s.red_stopped,
            EventKind.LEAKED: s.red_leaked,
            EventKind.LOST: s.valid_lost,
            EventKind.SERVER_CRASH: s.server_crash,
        }
        self._burst_starts = {b.start: b for b in self.schedule.bursts}
        self._events: list[Event] = []
        self._next_pid = 0

    # ------------------------------------------------------------- properties
    @property
    def done(self) -> bool:
        return self.outcome is not Outcome.RUNNING

    @property
    def wave(self) -> int:
        """0-based index of the current wave."""
        return self.config.wave_of(min(self.tick, self.config.total_ticks - 1))

    @property
    def wave_tick(self) -> int:
        """Ticks elapsed in the current wave."""
        return min(self.tick, self.config.total_ticks) - self.wave * self.config.wave_ticks

    @property
    def flushing(self) -> bool:
        """True after the last wave, while red packets are still in the network."""
        return not self.done and self.tick >= self.config.total_ticks

    def red_in_network(self) -> int:
        """Red packets on links, in routers and waiting at entries (not yet resolved)."""
        n = sum(p.kind is PacketKind.MALICIOUS for p, _, _ in self.packets_in_network())
        return n + sum(len(b) for b in self.backlog)

    @property
    def pending_events(self) -> tuple[Event, ...]:
        """Events caused by actions since the last tick; ``step()`` will return them too."""
        return tuple(self._events)

    def packets_in_network(self) -> Iterator[tuple[Packet, Link | Router, int]]:
        """Packets on links and in routers, as ``(packet, container, cell)``.

        ``cell`` is the cell index on a link and -1 inside a router.
        """
        for link in self.links:
            for i, packet in enumerate(link.cells):
                if packet is not None:
                    yield packet, link, i
        for router in self.routers:
            if router.slot is not None:
                yield router.slot, router, -1

    # ---------------------------------------------------------------- actions
    def apply(self, action: Action) -> bool:
        """Apply one action before the next tick. Returns False if it had no effect."""
        if action.kind is ActionKind.TOGGLE:
            return self.toggle(action.router)
        if action.kind is ActionKind.SELECT:
            return self.select(action.router, action.output)
        return self.purge(action.router)

    def toggle(self, router: int) -> bool:
        """Point ``router``'s gate at its next output."""
        if self.done:
            return False
        r = self.routers[router]
        r.gate = (r.gate + 1) % len(r.outputs)
        self._emit(EventKind.TOGGLE, r.name)
        return True

    def select(self, router: int, output: int) -> bool:
        """Point ``router``'s gate straight at output ``output`` (one action, whatever the
        current position). Returns False if the gate already points there."""
        r = self.routers[router]
        if not 0 <= output < len(r.outputs):
            raise ValueError(f"{r.name} has no output {output}")
        if self.done or r.gate == output:
            return False
        r.gate = output
        self._emit(EventKind.TOGGLE, r.name)
        return True

    def can_purge(self, router: int) -> bool:
        """A router can purge while it is not hot (and its cooldown, if any, is over)."""
        r = self.routers[router]
        return not self.done and self.tick >= r.purge_ready_at and r.heat < self.config.hot_threshold

    def purge_cooldown_left(self, router: int) -> int:
        """Ticks until ``router`` can purge again (0 when ready): until it has cooled
        below the hot threshold, and until its cooldown (if any) is over."""
        cfg = self.config
        r = self.routers[router]
        cooling = 0
        if r.heat >= cfg.hot_threshold:
            cooling = -(-(r.heat - cfg.hot_threshold + 1) // max(1, cfg.heat_decay))
        return max(0, r.purge_ready_at - self.tick, cooling)

    def is_hot(self, router: int) -> bool:
        return self.routers[router].heat >= self.config.hot_threshold

    def purge(self, router: int) -> bool:
        """Thermal firewall: destroy every red packet in ``router`` and on the links into it.

        Heat is the purge's resource. The purge heats the router itself, so it
        cannot purge again until it cools down, and vents heat into its
        neighbours, which then forward at half speed and cannot purge either
        while hot. Purging twice in one area soon is therefore impossible.
        """
        if not self.can_purge(router):
            return False
        cfg = self.config
        r = self.routers[router]
        self._emit(EventKind.PURGE, r.name)
        if r.slot is not None and r.slot.kind is PacketKind.MALICIOUS:
            self._emit(EventKind.PURGED, r.name, r.slot)
            r.slot = None
        for i in r.inputs:
            cells = self.links[i].cells
            for c, packet in enumerate(cells):
                if packet is not None and packet.kind is PacketKind.MALICIOUS:
                    cells[c] = None
                    self._emit(EventKind.PURGED, r.name, packet)
        r.heat = min(cfg.heat_max, r.heat + cfg.purge_self_heat)
        for n in _NEIGHBOURS[router]:
            neighbour = self.routers[n]
            neighbour.heat = min(cfg.heat_max, neighbour.heat + cfg.purge_heat)
        r.purge_ready_at = self.tick + cfg.purge_cooldown
        return True

    # ------------------------------------------------------------------- tick
    def step(self) -> list[Event]:
        """Resolve one tick and return its events. Does nothing once the game is over."""
        if self.done:
            return []
        t = self.tick
        cfg = self.config
        if t % cfg.wave_ticks == 0 and t < cfg.total_ticks:
            self._emit(EventKind.WAVE_START, "")
        burst = self._burst_starts.get(t)
        if burst is not None:
            self._emit(EventKind.DDOS_BURST, topo.ENTRIES[burst.entry])

        # Downstream first, so a cell freed this tick can be filled this tick.
        self._process_sinks(t)
        self._arrivals(t)
        for r in _LAYER2:
            self._route(self.routers[r], t)
        for i in _MIDDLE_LINKS:
            self.links[i].advance()
        for r in _LAYER1:
            self._route(self.routers[r], t)
        for i in _ENTRY_LINKS:
            self.links[i].advance()
        self._spawn(t)
        for router in self.routers:
            if router.heat > 0:
                router.heat = max(0, router.heat - cfg.heat_decay)

        self.tick += 1
        if self.tick >= cfg.total_ticks and self.integrity > 0:
            self._end_of_game()
        if self.integrity <= 0:
            self.outcome = Outcome.LOST

        events, self._events = self._events, []
        return events

    def _end_of_game(self) -> None:
        """Final flush: the game is won only once no red packet is left in the network.

        No traffic spawns after the last wave, but red packets still on the links,
        in routers or waiting at entries must be handled, so running out the clock
        never saves a jammed network. Those still there after ``final_flush_ticks``
        get through (one leak each).
        """
        cfg = self.config
        if self.red_in_network() and self.tick < cfg.total_ticks + cfg.final_flush_ticks:
            return
        for link in self.links:
            for c, packet in enumerate(link.cells):
                if packet is not None and packet.kind is PacketKind.MALICIOUS:
                    link.cells[c] = None
                    self._emit(EventKind.LEAKED, topo.ENTRIES[packet.entry], packet)
        for router in self.routers:
            if router.slot is not None and router.slot.kind is PacketKind.MALICIOUS:
                self._emit(EventKind.LEAKED, topo.ENTRIES[router.slot.entry], router.slot)
                router.slot = None
        for entry, backlog in enumerate(self.backlog):
            while backlog:
                self._emit(EventKind.LEAKED, topo.ENTRIES[entry], backlog.popleft())
        if self.integrity > 0:
            self.outcome = Outcome.WON

    def _process_sinks(self, t: int) -> None:
        for server in self.servers:
            if server.is_crashed(t):
                continue
            if t == server.crashed_until and t > 0:
                self._emit(EventKind.SERVER_RECOVERED, server.name)
            if not server.buffer:
                continue
            server.progress += 1
            if server.progress >= server.service_ticks:
                server.progress = 0
                packet = server.buffer.popleft()
                if packet.kind is PacketKind.NORMAL:
                    self._emit(EventKind.DELIVERED, server.name, packet)
                elif packet.kind is PacketKind.PRIORITY:
                    on_time = t - packet.spawn_tick <= self.config.priority_deadline
                    kind = EventKind.PRIORITY_ON_TIME if on_time else EventKind.PRIORITY_LATE
                    self._emit(kind, server.name, packet)
                # A red packet in a buffer was already scored when it arrived.

        q = self.quarantine
        if q.buffer:
            q.progress += 1
            if q.progress >= q.destroy_ticks:
                q.progress = 0
                q.buffer.popleft()

    def _arrivals(self, t: int) -> None:
        """Packets at the end of server links enter S1/S2/S3/Q, then those links advance."""
        for server, link_ids in zip(self.servers, _SERVER_SINK_LINKS):
            for i in link_ids:
                link = self.links[i]
                packet = link.cells[-1]
                if packet is not None:
                    link.cells[-1] = None
                    self._arrive_at_server(server, packet, t)
                link.advance()
        for i in _QUARANTINE_LINKS:
            link = self.links[i]
            packet = link.cells[-1]
            if packet is not None:
                link.cells[-1] = None
                self._arrive_at_quarantine(packet)
            link.advance()

    def _arrive_at_server(self, server: Server, packet: Packet, t: int) -> None:
        if packet.kind is PacketKind.MALICIOUS:
            self._emit(EventKind.LEAKED, server.name, packet)
        if server.is_crashed(t):
            if packet.kind.is_valid:
                self._emit(EventKind.LOST, server.name, packet, LossReason.SERVER_DOWN)
            return
        server.buffer.append(packet)
        if len(server.buffer) >= server.capacity:
            self._crash(server, t)

    def _crash(self, server: Server, t: int) -> None:
        """Buffer bloat: the server wipes its buffer and goes down for a while.

        A downed server is a successful attack on availability, so it also costs
        integrity (``crash_integrity``): overloading servers can lose the game.
        """
        for packet in server.buffer:
            if packet.kind.is_valid:
                self._emit(EventKind.LOST, server.name, packet, LossReason.CRASH_WIPE)
        server.buffer.clear()
        server.progress = 0
        server.crashed_until = t + self.config.crash_ticks
        self.integrity = max(0, self.integrity - self.config.crash_integrity)
        self._emit(EventKind.SERVER_CRASH, server.name)

    def _arrive_at_quarantine(self, packet: Packet) -> None:
        q = self.quarantine
        if packet.kind.is_valid:
            self._emit(EventKind.LOST, q.name, packet, LossReason.SENT_TO_QUARANTINE)
        elif q.is_full:
            self._emit(EventKind.LEAKED, q.name, packet)  # breach
        else:
            q.buffer.append(packet)
            self._emit(EventKind.QUARANTINED, q.name, packet)

    def _route(self, router: Router, t: int) -> None:
        """Forward the held packet through the gate, then take the next one in.

        A hot router forwards only once every ``hot_forward_interval`` ticks.
        """
        packet = router.slot
        if packet is not None and t >= router.next_forward_at:
            out = self.links[router.outputs[router.gate]]
            if out.cells[0] is None:
                out.cells[0] = packet
                router.slot = None
                hot = router.heat >= self.config.hot_threshold
                router.next_forward_at = t + (self.config.hot_forward_interval if hot else 1)
        if router.slot is None:
            n = len(router.inputs)
            for k in range(n):
                link = self.links[router.inputs[(router.next_input + k) % n]]
                if link.cells[-1] is not None:
                    router.slot = link.cells[-1]
                    link.cells[-1] = None
                    router.next_input = (router.next_input + k + 1) % n
                    break

    def _spawn(self, t: int) -> None:
        """New packets enter the entry links.

        Attack traffic retries: a red packet that finds its entry link full waits
        in the entry's backlog and enters as soon as cell 0 is free (before any new
        packet). The backlog holds at most ``entry_backlog_limit`` packets: one more
        overflows the entry and counts as a leak, so jamming the network is never a
        free defence. A valid packet that finds the entry full is lost.
        """
        for backlog, link_id in zip(self.backlog, _ENTRY_LINKS):
            cells = self.links[link_id].cells
            if backlog and cells[0] is None:
                cells[0] = backlog.popleft()
        for entry, kind in self.schedule.at(t):
            packet = Packet(self._next_pid, kind, t, entry)
            self._next_pid += 1
            self.spawned[kind] += 1
            cells = self.links[_ENTRY_LINKS[entry]].cells
            if cells[0] is None:
                cells[0] = packet
            elif kind is PacketKind.MALICIOUS:
                if len(self.backlog[entry]) < self.config.entry_backlog_limit:
                    self.backlog[entry].append(packet)
                else:
                    self._emit(EventKind.LEAKED, topo.ENTRIES[entry], packet)  # overflow
            else:
                self._emit(EventKind.LOST, topo.ENTRIES[entry], packet, LossReason.ENTRY_FULL)

    # ---------------------------------------------------------------- scoring
    def _emit(
        self,
        kind: EventKind,
        node: str,
        packet: Packet | None = None,
        reason: LossReason | None = None,
    ) -> None:
        points = self._points.get(kind, 0)
        self.score += points
        self.counts[kind] += 1
        if reason is not None:
            self.losses[reason] += 1
        if kind is EventKind.LEAKED:
            self.integrity = max(0, self.integrity - 1)
        self._events.append(
            Event(
                kind=kind,
                tick=self.tick,
                node=node,
                points=points,
                packet=packet.kind if packet is not None else None,
                reason=reason,
                pid=packet.pid if packet is not None else -1,
            )
        )
