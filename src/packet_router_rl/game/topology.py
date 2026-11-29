"""The fixed network layout.

    ENTRIES      LAYER 1          LAYER 2             SERVERS
      E1 ──────►   R1  ──┐   ┌──►   R4  ──┐   ┌──►  S1  fast
      E2 ──────►   R2  ──┼───┼──►   R5  ──┼───┼──►  S2  medium
      E3 ──────►   R3  ──┘   └──►   R6  ──┘   ├──►  S3  slow
                                              └──►  Q   quarantine

Only R4 and R6 have a quarantine output; R5 is the clean lane to S2 and S3.
Layer-1 gates therefore decide which red packets can reach Q at all (with Q
behind every layer-2 router, layer 1 made no difference to the outcome).

Nodes are named by short strings ("E1", "R4", "Q", ...). Links are numbered
0..16 in the order of ``LINKS``: the 3 entry links first, then each router's
outputs in gate order. The engine works with these indices.
"""

from __future__ import annotations

from collections import deque

ENTRIES: tuple[str, ...] = ("E1", "E2", "E3")
ROUTERS: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6")
LAYER1: tuple[str, ...] = ROUTERS[:3]
LAYER2: tuple[str, ...] = ROUTERS[3:]
SERVERS: tuple[str, ...] = ("S1", "S2", "S3")
QUARANTINE = "Q"
SINKS: tuple[str, ...] = SERVERS + (QUARANTINE,)

SERVER_LABELS: dict[str, str] = {"S1": "fast", "S2": "medium", "S3": "slow"}

ENTRY_TARGET: dict[str, str] = {"E1": "R1", "E2": "R2", "E3": "R3"}

# Toggling a gate moves it to the next output in this list (wrapping around).
GATE_OUTPUTS: dict[str, tuple[str, ...]] = {
    "R1": ("R4", "R5"),
    "R2": ("R5", "R6"),
    "R3": ("R6", "R4"),
    "R4": ("S1", "S2", QUARANTINE),
    "R5": ("S2", "S3"),  # no quarantine output
    "R6": ("S3", "S1", QUARANTINE),
}

LINKS: tuple[tuple[str, str], ...] = tuple(
    [(entry, ENTRY_TARGET[entry]) for entry in ENTRIES]
    + [(router, out) for router in ROUTERS for out in GATE_OUTPUTS[router]]
)
LINK_INDEX: dict[tuple[str, str], int] = {link: i for i, link in enumerate(LINKS)}

ENTRY_LINK: dict[str, int] = {e: LINK_INDEX[(e, ENTRY_TARGET[e])] for e in ENTRIES}
# Output link of each gate position, in gate order.
ROUTER_OUTPUT_LINKS: dict[str, tuple[int, ...]] = {
    r: tuple(LINK_INDEX[(r, out)] for out in GATE_OUTPUTS[r]) for r in ROUTERS
}
# Links that end at each router (the ones a purge clears).
ROUTER_INPUT_LINKS: dict[str, tuple[int, ...]] = {
    r: tuple(i for i, (_, dst) in enumerate(LINKS) if dst == r) for r in ROUTERS
}
# Links that end at each sink.
SINK_INPUT_LINKS: dict[str, tuple[int, ...]] = {
    s: tuple(i for i, (_, dst) in enumerate(LINKS) if dst == s) for s in SINKS
}
# Routers directly joined to each router by a link (either direction).
NEIGHBOURS: dict[str, tuple[str, ...]] = {
    r: tuple(
        other
        for other in ROUTERS
        if (r, other) in LINK_INDEX or (other, r) in LINK_INDEX
    )
    for r in ROUTERS
}


def reachable(node: str) -> set[str]:
    """Every node reachable from ``node`` by following links."""
    seen: set[str] = set()
    queue = deque([node])
    while queue:
        current = queue.popleft()
        for src, dst in LINKS:
            if src == current and dst not in seen:
                seen.add(dst)
                queue.append(dst)
    return seen
