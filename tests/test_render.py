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
