import pytest

from helpers import G, R, ROUTER, Y, game_with, link, packet, run
from packet_router_rl.game import Action, EventKind, GameConfig


def test_purge_destroys_red_packets_in_the_router_and_its_input_links():
    game = game_with()
    r4 = game.routers[ROUTER["R4"]]
    r4.slot = packet(R)
    from_r1 = link(game, "R1", "R4")
    from_r3 = link(game, "R3", "R4")
    keep = [packet(G), packet(Y)]
    from_r1.cells[:] = [packet(R), keep[0], packet(R), None]
    from_r3.cells[:] = [None, packet(R), None, keep[1]]
    elsewhere = [packet(R), packet(R)]
    link(game, "R2", "R5").cells[0] = elsewhere[0]  # not an input of R4
    link(game, "R4", "S1").cells[0] = elsewhere[1]  # an output, not an input

    assert game.apply(Action.purge(ROUTER["R4"]))
    events = game.step()

    purged = [e for e in events if e.kind is EventKind.PURGED]
    assert len(purged) == 4 and all(e.node == "R4" for e in purged)
    assert [e.kind for e in events][0] is EventKind.PURGE
    assert game.score == 4
    remaining = {p.pid for p, _, _ in game.packets_in_network()}
    assert {p.pid for p in keep + elsewhere} <= remaining
    assert len(remaining) == 4


def test_purge_heats_neighbours_only():
    game = game_with()
    game.purge(ROUTER["R4"])
    heat = {r.name: r.heat for r in game.routers}
    assert heat == {"R1": 50, "R2": 0, "R3": 50, "R4": 0, "R5": 0, "R6": 0}
    assert game.is_hot(ROUTER["R1"]) and not game.is_hot(ROUTER["R4"])


def test_heat_decays_and_is_capped():
    game = game_with(config=GameConfig(purge_cooldown=1))
    game.purge(ROUTER["R4"])
    game.step()
    game.purge(ROUTER["R4"])
    game.step()
    game.purge(ROUTER["R4"])
    r1 = game.routers[ROUTER["R1"]]
    assert r1.heat == 100  # 50 - 1 + 50 - 1 + 50, capped
    run(game, 10)
    assert r1.heat == 90
    run(game, 61)
    assert r1.heat == 29 and not game.is_hot(ROUTER["R1"])


def _forwards_from_r1(game, ticks):
    """How many packets R1 puts on its output link in ``ticks`` ticks."""
    out = link(game, "R1", "R4")
    seen = set()
    for _ in range(ticks):
        game.step()
        if out.cells[0] is not None:
            seen.add(out.cells[0].pid)
    return len(seen)


@pytest.mark.parametrize(("heat", "expected"), [(0, 20), (29, 20), (30, 10), (100, 10)])
def test_hot_router_forwards_at_half_speed(heat, expected):
    stream = {t: [(0, G)] for t in range(200)}
    game = game_with(stream, config=GameConfig(heat_decay=0))
    run(game, 10)  # fill the pipe
    game.routers[ROUTER["R1"]].heat = heat
    assert _forwards_from_r1(game, 20) == expected


def test_purge_recharges_for_40_ticks():
    game = game_with()
    r = ROUTER["R2"]
    assert game.purge(r)
    assert not game.can_purge(r) and not game.purge(r)
    assert game.purge_cooldown_left(r) == 40
    run(game, 39)
    assert game.purge_cooldown_left(r) == 1 and not game.purge(r)
    game.step()
    assert game.can_purge(r) and game.purge(r)
    assert game.counts[EventKind.PURGE] == 2


def test_purge_without_red_packets_still_costs_heat_and_cooldown():
    game = game_with()
    link(game, "E1", "R1").cells[0] = packet(G)
    assert game.purge(ROUTER["R1"])
    assert game.score == 0
    assert game.routers[ROUTER["R4"]].heat == 50
    assert not game.can_purge(ROUTER["R1"])


def test_purging_layer1_router_clears_its_entry_link():
    game = game_with()
    link(game, "E3", "R3").cells[:] = [packet(R), packet(R), packet(G), packet(R)]
    game.purge(ROUTER["R3"])
    assert [p is None for p in link(game, "E3", "R3").cells] == [True, True, False, True]
    assert {r.name for r in game.routers if r.heat} == {"R4", "R6"}


def test_no_purge_after_the_game_ends():
    game = game_with(config=GameConfig(integrity=1))
    link(game, "R4", "S1").cells[-1] = packet(R)
    game.step()
    assert game.done and not game.can_purge(0) and not game.purge(0)
