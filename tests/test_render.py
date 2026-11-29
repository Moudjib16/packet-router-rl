"""Smoke tests for the pygame view, run without a real window."""

import os
import random

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

from packet_router_rl.game import Game, GameConfig  # noqa: E402
from packet_router_rl.game import topology as topo  # noqa: E402
from packet_router_rl.render import HEIGHT, WIDTH, Renderer  # noqa: E402
from packet_router_rl.render.layout import Layout  # noqa: E402
from packet_router_rl.render.theme import BG  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def display():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def test_layout_places_every_cell_on_the_canvas():
    layout = Layout.build(4)
    assert len(layout.cells) == len(topo.LINKS)
    for cells in layout.cells:
        assert len(cells) == 4
        for x, y in cells:
            assert 0 < x < WIDTH and 64 < y < 684
    for i, name in enumerate(topo.ROUTERS):
        assert layout.router_at(layout.node[name]) == name
    assert layout.router_at((5, 5)) is None


def test_renderer_draws_a_whole_game_with_overlays():
    game = Game(GameConfig(), seed=1)
    renderer = Renderer(game)
    canvas = pygame.Surface((WIDTH, HEIGHT))
    rng = random.Random(0)
    now = 0.0
    while not game.done:
        if rng.random() < 0.2:
            game.toggle(rng.randrange(6))
        if rng.random() < 0.03:
            game.purge(rng.randrange(6))
        renderer.sync(now)
        now += 0.1
        renderer.on_tick(game.step(), now)
        if game.tick % 150 == 0:
            renderer.draw(canvas, 0.5, now, hover=game.tick % 6, paused=True)
    renderer.draw(canvas, 0.0, now)  # end screen
    renderer.draw(canvas, 0.0, now, show_help=True)

    # Routers are drawn where the layout says they are.
    fresh = Game(GameConfig(), seed=1)
    renderer.attach(fresh)
    renderer.draw(canvas, 0.0, 0.0)
    for name in topo.ROUTERS:
        x, y = renderer.layout.node[name]
        assert canvas.get_at((int(x), int(y)))[:3] != BG


def test_router_hit_test_returns_indices():
    renderer = Renderer(Game(seed=0))
    for i, name in enumerate(topo.ROUTERS):
        assert renderer.router_at(renderer.layout.node[name]) == i


def test_purge_preview_marks_exactly_the_red_packets_a_purge_destroys():
    from helpers import G, R, ROUTER, link, packet

    game = Game(GameConfig(), seed=0)
    renderer = Renderer(game)
    r4 = game.routers[ROUTER["R4"]]
    red_in, red_out, green_in = packet(R), packet(R), packet(G)
    link(game, "R1", "R4").cells[1] = red_in
    link(game, "R1", "R4").cells[2] = green_in
    link(game, "R4", "S1").cells[0] = red_out  # downstream: not in the purge zone
    assert renderer._purge_zone_reds(r4) == {red_in.pid}

    canvas = pygame.Surface((WIDTH, HEIGHT))
    renderer.attach(game)
    renderer.draw(canvas, 0.0, 1.0, hover=r4.index)  # preview path draws without error
    game.purge(r4.index)
    events = [e.pid for e in game.pending_events if e.pid >= 0]
    assert events == [red_in.pid]


def test_ddos_warning_is_announced_once_before_the_burst():
    game = Game(GameConfig(integrity=1000), seed=0)  # idle play must survive until the burst
    renderer = Renderer(game)
    burst = game.schedule.bursts[0]
    now = 0.0
    while game.tick < burst.start:
        now += 0.1
        renderer.on_tick(game.step(), now)
        if game.tick == burst.start - game.config.ddos_warning_ticks - 1:
            assert (burst.start, burst.entry) not in renderer._warned
    assert (burst.start, burst.entry) in renderer._warned
    flashes = [fx for fx in renderer._effects if fx.target == topo.ENTRIES[burst.entry]]
    assert len(flashes) == 1


def _leak_into_s1(game):
    """Put a red packet at the end of R4 -> S1 and run until it reaches the server."""
    from helpers import R, link, packet

    link(game, "R4", "S1").cells[-1] = packet(R)
    return game.step()


def test_shake_settles_back_to_rest_and_can_be_turned_off():
    from packet_router_rl.render.renderer import TRAUMA_DECAY

    game = Game(GameConfig(), seed=0)
    renderer = Renderer(game)
    renderer.on_tick(_leak_into_s1(game), 0.0)
    assert game.integrity == GameConfig().integrity - 1
    canvas = pygame.Surface((WIDTH, HEIGHT))
    shakes = []
    t = 0.0
    while t < 1 / TRAUMA_DECAY + 0.05:
        renderer.draw(canvas, 0.0, t)
        shakes.append(renderer.shake)
        t += 1 / 60
    assert any(s != (0, 0) for s in shakes)
    assert renderer.shake == (0, 0) and renderer._trauma == 0.0

    calm = Renderer(Game(GameConfig(), seed=0), shake=0.0)
    calm.on_tick(_leak_into_s1(calm.game), 0.0)
    for i in range(30):
        calm.draw(canvas, 0.0, i / 60)
        assert calm.shake == (0, 0)


def test_effects_record_pip_loss_and_expire_without_touching_the_game():
    from helpers import R, ROUTER, link, packet

    game = Game(GameConfig(), seed=0)
    renderer = Renderer(game)
    renderer.on_tick(_leak_into_s1(game), 0.0)
    assert [i for i, _ in renderer._pip_losses] == [game.integrity]

    link(game, "R1", "R4").cells[1] = packet(R)
    game.purge(ROUTER["R4"])
    renderer.sync(0.1)
    assert renderer._particles  # shards for the purged packet
    renderer.deny(ROUTER["R4"], 0.1)  # recharging: feedback only
    assert not game.can_purge(ROUTER["R4"])

    canvas = pygame.Surface((WIDTH, HEIGHT))
    renderer.draw(canvas, 0.0, 0.2)
    renderer.draw(canvas, 0.0, 5.0)
    assert not renderer._particles and not renderer._pip_losses and not renderer._pulses


def test_output_links_can_be_picked_near_their_router():
    renderer = Renderer(Game(seed=0))
    layout = renderer.layout
    for r, name in enumerate(topo.ROUTERS):
        for o, link_id in enumerate(topo.ROUTER_OUTPUT_LINKS[name]):
            a, b = layout.link_ends[link_id]
            near = (a[0] + (b[0] - a[0]) * 0.2, a[1] + (b[1] - a[1]) * 0.2)
            assert renderer.output_at(near) == (r, o), (name, o)
    assert renderer.output_at(layout.node["R4"]) is None  # the router itself wins
    assert renderer.output_at((40, 650)) is None


def test_hovering_a_link_draws_its_preview():
    game = Game(seed=0)
    renderer = Renderer(game)
    canvas = pygame.Surface((WIDTH, HEIGHT))
    renderer.draw(canvas, 0.0, 1.0, hover_output=(3, 2))
    renderer.draw(canvas, 0.0, 1.1, hover_output=(3, 0))  # the current output


def test_each_early_wave_teaches_one_new_idea():
    renderer = Renderer(Game(seed=0))
    lessons = renderer.lessons()
    assert set(lessons) == {0, 1, 2, 3, 4, 9}
    assert len(set(lessons.values())) == len(lessons)
    assert "quarantine" in lessons[1] and "purge" in lessons[2] and "DDoS" in lessons[3] and "crashes" in lessons[4]
    canvas = pygame.Surface((WIDTH, HEIGHT))
    renderer.draw_help(canvas, quick=True)
    renderer.draw_help(canvas)
