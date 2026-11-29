"""Every tunable number of the game.

Change values here (or pass a modified ``GameConfig``) to rebalance the game.
Waves are counted from 0 in code; ``ddos_first_wave`` is counted from 1, the way
the player sees it on screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScoreTable:
    """Points awarded for each game event (the score shown on screen)."""

    green_delivered: int = 1
    yellow_on_time: int = 3
    yellow_late: int = 1
    red_stopped: int = 1  # quarantined or purged
    red_leaked: int = -5  # reached a server or breached a full quarantine
    valid_lost: int = -1  # green/yellow sent to Q, dropped at a crashed server, ...
    server_crash: int = -5


@dataclass(frozen=True)
class GameConfig:
    # --- time -------------------------------------------------------------
    tick_seconds: float = 0.1  # on-screen duration of one tick
    n_waves: int = 10
    wave_ticks: int = 300
    # Breather: nothing spawns in the last ticks of each wave, so pressure
    # rises in steps (wave, short rest, harder wave) rather than one long ramp.
    wave_rest_ticks: int = 30

    # --- network ----------------------------------------------------------
    link_length: int = 4  # cells per link

    # --- servers (S1, S2, S3) ---------------------------------------------
    server_buffer: int = 10  # a server crashes when its buffer reaches this
    # Ticks per packet. S1 alone (0.2 packets/tick) cannot keep up with
    # mid-game traffic, while the three together (0.49) can: sending every
    # packet to the fastest server is a trap (see docs/GAME_PLAN.md, section 4).
    server_service_ticks: tuple[int, int, int] = (5, 6, 8)
    crash_ticks: int = 50
    crash_integrity: int = 1  # integrity lost when a server crashes

    # --- quarantine -------------------------------------------------------
    quarantine_capacity: int = 6
    quarantine_destroy_ticks: int = 10

    # --- traffic ----------------------------------------------------------
    # Spawn probability per entry per tick, from the first wave to the last.
    spawn_rate_first: float = 0.035
    spawn_rate_last: float = 0.20
    # Packet mix (green, yellow, red), from the first wave to the last.
    mix_first: tuple[float, float, float] = (0.85, 0.15, 0.00)
    mix_last: tuple[float, float, float] = (0.50, 0.15, 0.35)
    # Difficulty curve: wave w sits at progress (w / (n_waves - 1)) ** curve
    # between the first and last values above. 1.0 is a straight line; above 1
    # the early waves stay gentle while the player learns, and the pressure
    # builds faster towards the same final wave.
    difficulty_curve: float = 1.6
    # DDoS bursts: ``ddos_burst_length`` red packets in a row from one entry.
    ddos_first_wave: int = 4  # 1-based
    ddos_burst_length: int = 8
    ddos_bursts_first: int = 1  # bursts in wave ``ddos_first_wave``
    ddos_bursts_last: int = 3  # bursts in the last wave
    # Players (and the agent's observation) are warned this many ticks before a
    # burst starts. Information only: it does not change the traffic.
    ddos_warning_ticks: int = 30
    priority_deadline: int = 60  # yellow packets: ticks from spawn to delivery
    # Red packets that find their entry link full wait in a backlog of at most
    # this size; one more overflows the entry and leaks (-1 integrity). Without
    # the limit, a jammed network would hold attacks back for free.
    entry_backlog_limit: int = 4
    # After the last wave nothing spawns, but the game ends only when no red
    # packet is left in the network (or after this many ticks, when the rest
    # leak). Running out the clock is never a defence.
    final_flush_ticks: int = 150

    # --- thermal firewall -------------------------------------------------
    # Heat is the purge's resource: a router may purge only while it is not
    # hot, and a purge heats the router itself and its neighbours.
    purge_self_heat: int = 60  # heat added to the purging router
    purge_heat: int = 50  # heat vented into each neighbouring router
    heat_decay: int = 1  # per tick
    hot_threshold: int = 30  # heat >= this: the router is hot
    heat_max: int = 100
    hot_forward_interval: int = 2  # a hot router forwards once every N ticks
    purge_cooldown: int = 0  # extra minimum ticks between two purges at one router (0: heat only)

    # --- integrity & score ------------------------------------------------
    integrity: int = 10
    score: ScoreTable = field(default_factory=ScoreTable)

    def __post_init__(self) -> None:
        positive = {
            "n_waves": self.n_waves,
            "wave_ticks": self.wave_ticks,
            "link_length": self.link_length,
            "server_buffer": self.server_buffer,
            "quarantine_capacity": self.quarantine_capacity,
            "quarantine_destroy_ticks": self.quarantine_destroy_ticks,
            "hot_forward_interval": self.hot_forward_interval,
            "integrity": self.integrity,
        }
        for name, value in positive.items():
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if len(self.server_service_ticks) != 3 or min(self.server_service_ticks) < 1:
            raise ValueError("server_service_ticks needs 3 values >= 1")
        for name in ("spawn_rate_first", "spawn_rate_last"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be a probability")
        for name in ("mix_first", "mix_last"):
            mix = getattr(self, name)
            if len(mix) != 3 or min(mix) < 0 or abs(sum(mix) - 1.0) > 1e-9:
                raise ValueError(f"{name} must be 3 non-negative shares summing to 1")
        if not 0 <= self.wave_rest_ticks < self.wave_ticks:
            raise ValueError("wave_rest_ticks must be shorter than a wave")
        if self.ddos_first_wave < 1:
            raise ValueError("ddos_first_wave is 1-based and must be >= 1")
        if self.final_flush_ticks < 0:
            raise ValueError("final_flush_ticks must be >= 0")
        if self.entry_backlog_limit < 0:
            raise ValueError("entry_backlog_limit must be >= 0")
        if self.difficulty_curve <= 0:
            raise ValueError("difficulty_curve must be > 0")

    # --- derived values ----------------------------------------------------
    @property
    def total_ticks(self) -> int:
        return self.n_waves * self.wave_ticks

    def in_rest(self, tick: int) -> bool:
        """True during the breather at the end of a wave (no spawns)."""
        return tick % self.wave_ticks >= self.wave_ticks - self.wave_rest_ticks

    def wave_of(self, tick: int) -> int:
        """0-based wave index of ``tick``."""
        return min(tick // self.wave_ticks, self.n_waves - 1)

    def progress(self, wave: int) -> float:
        """Difficulty of 0-based ``wave``: 0.0 in the first wave, 1.0 in the last one."""
        if self.n_waves == 1:
            return 1.0
        return (wave / (self.n_waves - 1)) ** self.difficulty_curve

    def spawn_rate(self, wave: int) -> float:
        t = self.progress(wave)
        return self.spawn_rate_first + t * (self.spawn_rate_last - self.spawn_rate_first)

    def mix(self, wave: int) -> tuple[float, float, float]:
        t = self.progress(wave)
        green, yellow, red = (a + t * (b - a) for a, b in zip(self.mix_first, self.mix_last))
        total = green + yellow + red
        return (green / total, yellow / total, red / total)

    def ddos_bursts(self, wave: int) -> int:
        """Number of DDoS bursts in 0-based ``wave``."""
        first = self.ddos_first_wave - 1
        if wave < first:
            return 0
        span = (self.n_waves - 1) - first
        t = (wave - first) / span if span > 0 else 1.0
        return int(self.ddos_bursts_first + t * (self.ddos_bursts_last - self.ddos_bursts_first) + 0.5)


DEFAULT_CONFIG = GameConfig()
