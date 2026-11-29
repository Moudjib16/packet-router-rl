"""Rule-based baseline agent.

It plays under the same conditions as the RL agent: one action from the shared
21-action table per decision (every 2 ticks), chosen by fixed rules from the
full game state. At each decision it takes the single most urgent action:

1. Purge. A router that can purge does so when
   - 3 or more red packets are in its zone (inside it or on the links into it), or
   - a red packet is about to pass a layer-2 router that cannot send it to Q
     (R5 has no quarantine output), or
   - a red packet is about to pass a layer-2 router while Q is nearly full.
2. Layer-2 gates, for the packet each router handles next: a red packet goes to
   Q when the router has a quarantine output and Q has room; a valid packet goes
   to the server that would finish it soonest (buffer x service time, crashed
   servers excluded). The gate only moves to another server when that server is
   clearly better, so actions are not wasted on small differences.
3. Layer-1 gates: a red packet is steered towards a router with a quarantine
   output (R4 or R6); valid traffic goes to the less loaded router.
4. Otherwise, do nothing.

Its blind spots are deliberate and are what the RL agent can improve on: it
purges greedily without weighing the heat it creates (which blocks the
neighbours' purges), it reacts to packets instead of preparing for waves and
announced DDoS bursts, and it ignores the breathers between waves.
"""

from __future__ import annotations

from ..game import NOOP, Action, Game, PacketKind, action_index
from ..game import topology as topo

_IDX = {name: i for i, name in enumerate(topo.ROUTERS)}
_RED = PacketKind.MALICIOUS


class RuleBasedAgent:
    """``agent.act(game) -> action index``; also usable as ``agent(game)``."""

    name = "rule"

    def __init__(self, purge_threshold: int = 3, switch_margin: float = 1.5) -> None:
        self.purge_threshold = purge_threshold
        self.switch_margin = switch_margin  # how much better a server must be to switch

    def __call__(self, game: Game) -> int:
        return self.act(game)

    def reset(self) -> None:
        """No memory between games; kept for a uniform agent interface."""

    # ------------------------------------------------------------- helpers
    @staticmethod
    def next_packet(game: Game, r: int):
        """The packet router ``r`` forwards next: the one it holds, else the one it pulls next."""
        router = game.routers[r]
        if router.slot is not None:
            return router.slot
        n = len(router.inputs)
        for k in range(n):
            link = game.links[router.inputs[(router.next_input + k) % n]]
            if link.cells[-1] is not None:
                return link.cells[-1]
        return None

    @staticmethod
    def zone_reds(game: Game, r: int) -> int:
        router = game.routers[r]
        n = sum(p.kind is _RED for i in router.inputs for p in game.links[i].packets())
        return n + (router.slot is not None and router.slot.kind is _RED)

    @staticmethod
    def server_cost(game: Game, name: str) -> float:
        server = game.servers[topo.SERVERS.index(name)]
        if server.is_crashed(game.tick) or len(server.buffer) >= server.capacity - 1:
            return float("inf")
        return (len(server.buffer) + 1) * server.service_ticks

    @staticmethod
    def router_load(game: Game, name: str) -> int:
        router = game.routers[_IDX[name]]
        return sum(1 for i in router.inputs for _ in game.links[i].packets()) + (router.slot is not None)

    @staticmethod
    def select(game: Game, r: int, target: str) -> int:
        return action_index(Action.select(r, game.routers[r].targets.index(target)))

    # --------------------------------------------------------------- rules
    def _purge(self, game: Game) -> int | None:
        q = game.quarantine
        q_tight = len(q.buffer) >= q.capacity - 1
        best, best_reds = None, 0
        for r, name in enumerate(topo.ROUTERS):
            if not game.can_purge(r):
                continue
            reds = self.zone_reds(game, r)
            urgent = False
            if name in topo.LAYER2:
                nxt = self.next_packet(game, r)
                no_q = topo.QUARANTINE not in topo.GATE_OUTPUTS[name]
                urgent = nxt is not None and nxt.kind is _RED and (no_q or q_tight)
            if (reds >= self.purge_threshold or urgent) and reds > best_reds:
                best, best_reds = r, reds
        return None if best is None else action_index(Action.purge(best))

    def _layer2(self, game: Game) -> int | None:
        # Routers holding a packet first: their decision is due this tick.
        order = sorted((_IDX[n] for n in topo.LAYER2), key=lambda r: game.routers[r].slot is None)
        for r in order:
            router = game.routers[r]
            nxt = self.next_packet(game, r)
            if nxt is None:
                continue
            q = game.quarantine
            if nxt.kind is _RED:
                if topo.QUARANTINE in router.targets and not q.is_full:
                    if router.target != topo.QUARANTINE:
                        return self.select(game, r, topo.QUARANTINE)
                continue  # handled by a purge, or nothing better to do
            servers = [t for t in router.targets if t != topo.QUARANTINE]
            best = min(servers, key=lambda s: self.server_cost(game, s))
            current = router.target
            if current == topo.QUARANTINE:
                return self.select(game, r, best)
            if current != best and self.server_cost(game, current) > self.switch_margin * self.server_cost(game, best):
                return self.select(game, r, best)
        return None

    def _layer1(self, game: Game) -> int | None:
        for name in topo.LAYER1:
            r = _IDX[name]
            router = game.routers[r]
            nxt = self.next_packet(game, r)
            if nxt is None:
                continue
            options = list(router.targets)
            if nxt.kind is _RED:
                options = [t for t in options if topo.QUARANTINE in topo.GATE_OUTPUTS[t]] or options
            target = min(options, key=lambda t: self.router_load(game, t))
            if router.target not in options or (
                router.target != target and self.router_load(game, router.target) > self.router_load(game, target) + 1
            ):
                return self.select(game, r, target)
        return None

    def act(self, game: Game) -> int:
        if game.done:
            return NOOP
        for rule in (self._purge, self._layer2, self._layer1):
            action = rule(game)
            if action is not None:
                return action
        return NOOP
