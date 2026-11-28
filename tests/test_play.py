"""Drive play.py with synthetic input, without a real window."""

import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

import play  # noqa: E402
from packet_router_rl.game import EventKind  # noqa: E402
from packet_router_rl.game import topology as topo  # noqa: E402
from packet_router_rl.render import HEIGHT, WIDTH  # noqa: E402


@pytest.fixture
def session():
    s = play.PlaySession(seed=3, speed=1.0)
    yield s
    pygame.quit()


def key(k, scancode=None, mod=0):
    return pygame.event.Event(pygame.KEYDOWN, key=k, scancode=scancode, mod=mod)


def click(session, router_name, button):
    """A click on a router, converted from canvas to window coordinates."""
    x, y = session.renderer.layout.node[router_name]
    v = session.window._view
    pos = (round(v.x + x * v.w / WIDTH), round(v.y + y * v.h / HEIGHT))
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos)


def frames(session, n, dt=0.05):
    for _ in range(n):
        session.renderer.sync(0.0)
        session.advance(dt, 0.0)
        session.renderer.draw(session.window.canvas, 0.0, 0.0, show_help=session.show_help)


def test_help_screen_blocks_time_until_closed(session):
    assert session.show_help
    frames(session, 10)
    assert session.game.tick == 0
    session.on_key(key(pygame.K_SPACE))
    assert not session.show_help
    frames(session, 10)  # 10 x 0.05 s at x1 = 5 ticks
    assert session.game.tick == 5


def test_mouse_and_keys_control_routers(session):
    session.show_help = False
    r4 = session.game.routers[topo.ROUTERS.index("R4")]
    session.on_click(click(session, "R4", 1))
    assert r4.target == "S2"
    session.on_click(click(session, "R4", 3))
    assert not session.game.can_purge(r4.index)
    session.on_click(click(session, "R4", 3))  # still recharging: denied, with feedback
    assert any(fx.kind == "deny" for fx in session.renderer._effects)

    r2 = session.game.routers[1]
    session.on_key(key(pygame.K_AMPERSAND, scancode=pygame.KSCAN_2))  # AZERTY "2" key
    assert r2.target == "R6"
    session.on_key(key(pygame.K_2, scancode=pygame.KSCAN_2, mod=pygame.KMOD_LSHIFT))
    assert not session.game.can_purge(1)
    session.on_key(key(pygame.K_KP6))
    assert session.game.routers[5].gate == 1
    assert session.game.counts[EventKind.PURGE] == 2


def test_pause_speed_restart_and_quit(session):
    session.show_help = False
    session.on_key(key(pygame.K_SPACE))
    frames(session, 10)
    assert session.paused and session.game.tick == 0
    session.on_key(key(pygame.K_SPACE))
    session.on_key(key(pygame.K_UP))
    assert session.speed == 1.5
    frames(session, 4)  # 4 x 0.05 s at x1.5 = 3 ticks
    assert session.game.tick == 3

    session.on_key(key(pygame.K_r))
    assert session.game.tick == 0 and session.game.seed == 3
    session.on_key(key(pygame.K_n))
    assert session.game.tick == 0

    session.on_key(key(pygame.K_ESCAPE))
    assert not session.running


def test_a_full_game_reaches_the_end_screen(session):
    session.show_help = False
    session.speed_index = len(play.SPEEDS) - 1
    while not session.game.done:
        session.advance(0.25, 0.0)
    session.renderer.draw(session.window.canvas, 0.0, 0.0)
    session.on_key(key(pygame.K_SPACE))  # ignored once the game is over
    assert session.game.done
    session.on_key(key(pygame.K_r))
    assert not session.game.done
