"""Gymnasium environment around the game engine.

One decision every ``decision_ticks`` ticks (2 by default, so a full game is
about 1500 decisions). Actions are the shared 21-action table of
``game/actions.py`` (no-op, 14 gate selections, 6 purges); ``action_masks()``
hides the ones that would do nothing, for MaskablePPO.

Observation (all values in [0, 1]):

    links    (2, 17, 4)  per link and cell: a green packet / a red packet is there
    routers  (6, 8)      gate one-hot (3, R1-R3 and R5 use 2), heat, hot flag,
                         time until it can purge, green / red packet held
    servers  (4, 5)      S1, S2, S3, Q: buffer fill, crash time left, service time,
                         red share of the buffer, is-quarantine flag
    global   (13,)       integrity, wave, progress in the wave, red share of the
                         next wave, DDoS warning, DDoS active, breather, final
                         flush, red packets left in the network, red waiting at
                         each entry (3), time until the next wave

Reward per decision: score change / ``score_scale``, minus ``integrity_penalty``
per integrity point lost; at the end, ``+win_bonus`` or ``-loss_penalty``. The
raw game score is reported in ``info`` so it can be logged separately.

Seeds: ``reset(seed=s)`` seeds the environment's generator, which draws the
traffic seed of each game from ``train_seeds`` (10000 and up by default), so
training never sees the evaluation seeds 0-499. ``reset(options={"game_seed": n})``
plays traffic seed ``n`` exactly (evaluation, observe.py), and
``options={"start_wave": k}`` starts at 0-based wave ``k`` (curriculum).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..game import N_ACTIONS, EventKind, Game, GameConfig, Outcome, PacketKind, apply_index, valid_actions
from ..game import topology as topo

N_LINKS = len(topo.LINKS)
N_ROUTERS = len(topo.ROUTERS)
LINK_CHANNELS = 2
ROUTER_FEATURES = 8
SERVER_FEATURES = 5
GLOBAL_FEATURES = 13
MAX_GATE_OUTPUTS = max(len(o) for o in topo.GATE_OUTPUTS.values())


class RouterEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        config: GameConfig | None = None,
        render_mode: str | None = None,
        decision_ticks: int = 2,
        score_scale: float = 5.0,
        win_bonus: float = 10.0,
        loss_penalty: float = 10.0,
        integrity_penalty: float = 0.0,
        train_seeds: tuple[int, int] = (10_000, 1_010_000),
        start_wave: int = 0,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}")
        self.config = config or GameConfig()
        self.render_mode = render_mode
        self.decision_ticks = decision_ticks
        self.score_scale = score_scale
        self.win_bonus = win_bonus
        self.loss_penalty = loss_penalty
        self.integrity_penalty = integrity_penalty
        self.train_seeds = train_seeds
        self.start_wave = start_wave

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Dict(
            {
                "links": spaces.Box(0.0, 1.0, (LINK_CHANNELS, N_LINKS, self.config.link_length), np.float32),
                "routers": spaces.Box(0.0, 1.0, (N_ROUTERS, ROUTER_FEATURES), np.float32),
                "servers": spaces.Box(0.0, 1.0, (len(topo.SINKS), SERVER_FEATURES), np.float32),
                "global": spaces.Box(0.0, 1.0, (GLOBAL_FEATURES,), np.float32),
            }
        )
        cfg = self.config
        self._purge_wait_max = cfg.purge_cooldown + (cfg.heat_max - cfg.hot_threshold + 1) / max(1, cfg.heat_decay)
        self._service_max = max(cfg.server_service_ticks)
        self.game = Game(cfg, seed=0)
        self._window = None
        self._renderer = None

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        game_seed = options.get("game_seed")
        if game_seed is None:
            game_seed = int(self.np_random.integers(*self.train_seeds))
        start_wave = int(options.get("start_wave", self.start_wave))
        self.game.reset(int(game_seed), start_wave=start_wave)
        if self._renderer is not None:
            self._renderer.attach(self.game)
        if self.render_mode == "human":
            self.render()
        return self._observe(), self._info()

    def step(self, action):
        game = self.game
        score0, integrity0 = game.score, game.integrity
        if self.action_masks()[int(action)]:  # invalid actions (masked out) do nothing
            apply_index(game, int(action))
        events: list = []
        for _ in range(self.decision_ticks):
            if game.done:
                break
            tick_events = game.step()
            events.extend(tick_events)
            if self._renderer is not None:
                self._renderer.on_tick(tick_events, game.tick * self.config.tick_seconds)
        reward = (game.score - score0) / self.score_scale
        reward -= self.integrity_penalty * (integrity0 - game.integrity)
        terminated = game.done
        if terminated:
            reward += self.win_bonus if game.outcome is Outcome.WON else -self.loss_penalty
        if self.render_mode == "human":
            self.render()
        return self._observe(), float(reward), terminated, False, self._info()

    def action_masks(self) -> np.ndarray:
        return np.asarray(valid_actions(self.game), dtype=bool)

    def observation(self) -> dict[str, np.ndarray]:
        """The observation of the current game state (what ``step`` would return now)."""
        return self._observe()

    # --------------------------------------------------------- observation
    def _observe(self) -> dict[str, np.ndarray]:
        game, cfg = self.game, self.config
        links = np.zeros((LINK_CHANNELS, N_LINKS, cfg.link_length), np.float32)
        for i, link in enumerate(game.links):
            for c, packet in enumerate(link.cells):
                if packet is not None:
                    links[int(packet.kind is PacketKind.MALICIOUS), i, c] = 1.0

        routers = np.zeros((N_ROUTERS, ROUTER_FEATURES), np.float32)
        for r in game.routers:
            row = routers[r.index]
            row[r.gate] = 1.0
            row[MAX_GATE_OUTPUTS] = r.heat / cfg.heat_max
            row[MAX_GATE_OUTPUTS + 1] = float(game.is_hot(r.index))
            row[MAX_GATE_OUTPUTS + 2] = min(1.0, game.purge_cooldown_left(r.index) / self._purge_wait_max)
            if r.slot is not None:
                row[MAX_GATE_OUTPUTS + 3 + int(r.slot.kind is PacketKind.MALICIOUS)] = 1.0

        servers = np.zeros((len(topo.SINKS), SERVER_FEATURES), np.float32)
        for s in game.servers:
            n = len(s.buffer)
            servers[s.index] = (
                n / s.capacity,
                max(0, s.crashed_until - game.tick) / cfg.crash_ticks,
                s.service_ticks / self._service_max,
                sum(p.kind is PacketKind.MALICIOUS for p in s.buffer) / n if n else 0.0,
                0.0,
            )
        q = game.quarantine
        servers[-1] = (len(q.buffer) / q.capacity, 0.0, q.destroy_ticks / (q.destroy_ticks + self._service_max), 1.0 if q.buffer else 0.0, 1.0)

        tick = min(game.tick, cfg.total_ticks - 1)
        wave = cfg.wave_of(tick)
        next_wave = min(wave + 1, cfg.n_waves - 1)
        schedule = game.schedule
        glob = np.array(
            [
                game.integrity / cfg.integrity,
                wave / max(1, cfg.n_waves - 1),
                game.wave_tick / cfg.wave_ticks,
                cfg.red_share(next_wave),
                float(bool(schedule.upcoming_bursts(game.tick, cfg.ddos_warning_ticks))),
                float(bool(schedule.active_bursts(game.tick))),
                float(game.tick < cfg.total_ticks and cfg.in_rest(game.tick)),
                float(game.flushing),
                min(1.0, game.red_in_network() / 10),
                *(len(b) / max(1, cfg.entry_backlog_limit) for b in game.backlog),
                (cfg.wave_ticks - game.wave_tick) / cfg.wave_ticks,
            ],
            np.float32,
        )
        return {
            "links": links,
            "routers": routers,
            "servers": np.clip(servers, 0.0, 1.0),
            "global": np.clip(glob, 0.0, 1.0),
        }

    def _info(self) -> dict[str, Any]:
        game = self.game
        c = game.counts
        return {
            "score": game.score,
            "integrity": game.integrity,
            "wave": game.wave + 1,
            "tick": game.tick,
            "game_seed": game.seed,
            "won": game.outcome is Outcome.WON,
            "delivered": c[EventKind.DELIVERED],
            "leaked": c[EventKind.LEAKED],
            "crashes": c[EventKind.SERVER_CRASH],
            "purges": c[EventKind.PURGE],
            "quarantined": c[EventKind.QUARANTINED],
            "purged": c[EventKind.PURGED],
        }

    # ------------------------------------------------------------- render
    def render(self):
        if self.render_mode is None:
            return None
        import pygame  # only the rendering modes need pygame

        from ..render import Renderer

        if self._renderer is None:
            if self.render_mode == "human":
                from ..render import Window

                self._window = Window("Packet Router: Cyber Defense")
            else:
                pygame.font.init()
            self._renderer = Renderer(self.game, sfx=None, shake=0.0)
            from ..render import HEIGHT, WIDTH

            self._canvas = self._window.canvas if self._window else pygame.Surface((WIDTH, HEIGHT))
            self._clock = pygame.time.Clock()
        now = pygame.time.get_ticks() / 1000.0 if self.render_mode == "human" else self.game.tick * self.config.tick_seconds
        self._renderer.draw(self._canvas, 0.0, now)
        if self.render_mode == "human":
            pygame.event.pump()  # keep the window responsive
            self._window.present()
            self._clock.tick(self.metadata["render_fps"] / self.decision_ticks)
            return None
        return np.transpose(pygame.surfarray.array3d(self._canvas), (1, 0, 2))

    def close(self):
        if self._window is not None:
            import pygame

            pygame.display.quit()
            self._window = None
        self._renderer = None
