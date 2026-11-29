"""Drive play.py with synthetic input, without a real window."""

import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

import play  # noqa: E402
from packet_router_rl.game import EventKind  # noqa: E402
from packet_router_rl.game import topology as topo  # noqa: E402
from packet_router_rl.render import COUNTDOWN_SECONDS, HEIGHT, WIDTH  # noqa: E402


@pytest.fixture
def session():
    s = play.PlaySession(seed=3, speed=1.0)
    yield s
    pygame.quit()


def key(k, scancode=None, mod=0):
    return pygame.event.Event(pygame.KEYDOWN, key=k, scancode=scancode, mod=mod)


def to_window(session, pos):
    v = session.window._view
    return (round(v.x + pos[0] * v.w / WIDTH), round(v.y + pos[1] * v.h / HEIGHT))


def click_at(session, canvas_pos, button=1):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=to_window(session, canvas_pos))


def click(session, router_name, button):
    """A click on a router, converted from canvas to window coordinates."""
    return click_at(session, session.renderer.layout.node[router_name], button)


class Clock:
    t = 0.0


def frames(session, n, dt=0.05):
    for _ in range(n):
        Clock.t += dt
        session.update(dt, Clock.t)
        session.draw(Clock.t, hover=0)


def into_game(session):
    """Title screen -> Play -> help (first game) -> countdown -> running."""
    session.on_key(key(pygame.K_RETURN))
    if session.top == "help":
        session.on_key(key(pygame.K_SPACE))
    frames(session, round(COUNTDOWN_SECONDS / 0.05) + 1)
    assert session.top == "game" and session.countdown_left == 0


def test_opens_on_the_title_screen_with_a_live_demo(session):
    assert session.stack == ["menu"]
    demo_tick = session.attract.game.tick
    frames(session, 10)
    assert session.game.tick == 0  # the player's game has not started
    assert session.attract.game.tick > demo_tick  # the backdrop is animated
    assert len(session.main_menu.rects) == 4


def test_first_play_shows_help_then_counts_down_before_time_runs(session):
    session.on_key(key(pygame.K_RETURN))  # "Play" is focused
    assert session.stack == ["game", "help"]
    assert session.renderer.help_prompt == play.PROMPT_START
    assert session.renderer.quick_help  # the short quick start, not every rule
    frames(session, 10)
    assert session.game.tick == 0
    session.on_key(key(pygame.K_SPACE))
    assert session.top == "game"
    frames(session, 20)  # 1.0 s of the 1.8 s countdown
    assert session.game.tick == 0 and session.countdown_left > 0
    frames(session, 16 + 10)  # countdown over, then 10 x 0.05 s at x1 = 5 ticks
    assert session.countdown_left == 0
    assert session.game.tick == 5


def test_menu_keyboard_and_mouse_navigation(session):
    menu = session.main_menu
    frames(session, 1)  # lays out the items
    session.on_key(key(pygame.K_DOWN))
    session.on_key(key(pygame.K_s))
    assert menu.current.key == "settings"
    session.on_key(key(pygame.K_UP))
    assert menu.current.key == "howto"
    session.on_key(key(pygame.K_w))
    session.on_key(key(pygame.K_w))  # wraps around
    assert menu.current.key == "quit"

    session.on_mouse_move(to_window(session, menu.rects[2].center))
    assert menu.current.key == "settings"
    session.on_click(click_at(session, menu.rects[2].center))
    assert session.stack == ["menu", "settings"]
    session.on_key(key(pygame.K_ESCAPE))
    assert session.stack == ["menu"]

    session.on_click(click_at(session, menu.rects[1].center))
    assert session.top == "help" and session.renderer.help_prompt == play.PROMPT_BACK
    session.on_click(click_at(session, (10, 10)))
    assert session.top == "menu"
    frames(session, 1)
    session.on_click(click_at(session, menu.rects[3].center))
    assert not session.running


def test_settings_change_sound_shake_and_speed(session):
    session.push("settings")
    settings = session.settings_menu
    assert settings.item("sound").value == "On"
    session.on_key(key(pygame.K_RETURN))  # sound
    assert session.sfx.muted and settings.item("sound").value == "Off"
    session.on_key(key(pygame.K_DOWN))
    session.on_key(key(pygame.K_RIGHT))  # shake
    assert session.renderer.shake_strength == 0 and settings.item("shake").value == "Off"
    session.on_key(key(pygame.K_DOWN))
    session.on_key(key(pygame.K_LEFT))  # speed x1 -> x0.75
    assert session.speed == 0.75 and settings.item("speed").value == "x0.75"
    session.on_key(key(pygame.K_m))  # the in-game mute key keeps the menu in sync
    assert settings.item("sound").value == "On"
    session.on_key(key(pygame.K_DOWN))
    session.on_key(key(pygame.K_RIGHT))  # practice: start at wave 2
    assert session.start_wave == 1 and settings.item("start_wave").value == "2"
    session.start_game(None)
    assert session.game.wave == 1 and session.game.tick == session.config.wave_ticks
    assert session.renderer.mode_label == "PRACTICE"


def test_mouse_and_keys_control_routers(session):
    into_game(session)
    r4 = session.game.routers[topo.ROUTERS.index("R4")]
    session.on_click(click(session, "R4", 1))
    assert r4.target == "S2"
    session.on_click(click(session, "R4", 3))
    assert not session.game.can_purge(r4.index)
    session.on_click(click(session, "R4", 3))  # still recharging: denied, with feedback
    assert any(fx.kind == "deny" for fx in session.renderer._effects)

    a, b = session.renderer.layout.link_ends[r4.outputs[2]]  # R4 -> Q
    session.on_click(click_at(session, (a[0] + (b[0] - a[0]) * 0.2, a[1] + (b[1] - a[1]) * 0.2)))
    assert r4.target == "Q"  # one click on the link, whatever the gate's position

    r2 = session.game.routers[1]
    session.on_key(key(pygame.K_AMPERSAND, scancode=pygame.KSCAN_2))  # AZERTY "2" key
    assert r2.target == "R6"
    session.on_key(key(pygame.K_2, scancode=pygame.KSCAN_2, mod=pygame.KMOD_LSHIFT))
    assert not session.game.can_purge(1)
    session.on_key(key(pygame.K_KP6))
    assert session.game.routers[5].gate == 1
    assert session.game.counts[EventKind.PURGE] == 2


def test_quick_pause_pause_menu_speed_and_restart(session):
    into_game(session)
    tick = session.game.tick
    session.on_key(key(pygame.K_SPACE))
    frames(session, 10)
    assert session.paused and session.game.tick == tick
    session.on_key(key(pygame.K_SPACE))
    session.on_key(key(pygame.K_UP))
    assert session.speed == 1.5
    frames(session, 4)  # 4 x 0.05 s at x1.5 = 3 ticks
    assert session.game.tick == tick + 3

    session.on_key(key(pygame.K_ESCAPE))
    assert session.stack == ["game", "pause"]
    frames(session, 10)
    assert session.game.tick == tick + 3  # the pause menu stops time
    session.on_key(key(pygame.K_ESCAPE))
    assert session.top == "game"

    session.on_key(key(pygame.K_ESCAPE))
    session.on_key(key(pygame.K_DOWN))
    session.on_key(key(pygame.K_RETURN))  # "Restart (same traffic)"
    assert session.top == "game" and session.game.tick == 0 and session.game.seed == 3
    assert session.countdown_left == 0 and session.needs_countdown  # counts down again
    session.on_key(key(pygame.K_n))
    assert session.game.tick == 0

    session.on_key(key(pygame.K_ESCAPE))
    session.pause_menu.focus = len(session.pause_menu.items) - 1  # "Main menu"
    session.on_key(key(pygame.K_RETURN))
    assert session.stack == ["menu"]
    session.on_key(key(pygame.K_ESCAPE))
    assert not session.running


def test_a_full_game_reaches_the_end_screen_and_returns_to_the_menu(session):
    into_game(session)
    session.speed_index = len(play.SPEEDS) - 1
    while not session.game.done:
        session.advance(0.25, 0.0)
    session.draw(0.0)
    assert session.last_result and "points" in session.last_result
    session.on_key(key(pygame.K_SPACE))  # ignored once the game is over
    assert session.game.done
    session.on_key(key(pygame.K_ESCAPE))
    assert session.stack == ["menu"]
    frames(session, 2)  # the title screen shows the last result
    session.on_key(key(pygame.K_RETURN))  # second game: no help panel this time
    assert session.stack == ["game"] and not session.game.done


def test_baseline_mode_matches_the_agents_conditions_and_logs_every_game(tmp_path):
    import csv

    log = tmp_path / "human_scores.csv"
    s = play.PlaySession(seed=None, speed=2.0, baseline=True, player="tester", log_path=log)
    try:
        assert s.speed == 1.0  # locked, whatever --speed says
        s.change_setting("speed", +1)
        assert s.speed == 1.0

        into_game(s)
        assert s.game.seed == 0 and s.renderer.mode_label == "BASELINE"
        s.on_key(key(pygame.K_UP))
        assert s.speed == 1.0
        s.on_key(key(pygame.K_SPACE))  # quick pause: no thinking time
        r4 = s.game.routers[topo.ROUTERS.index("R4")]
        s.on_click(click(s, "R4", 1))
        assert r4.target == "S1" and s.actions_taken == 0
        s.on_key(key(pygame.K_SPACE))
        s.on_click(click(s, "R4", 1))
        assert r4.target == "S2" and s.actions_taken == 1

        s.on_key(key(pygame.K_n))  # abandons game 0, starts seed 1
        assert s.game.seed == 1
        while not s.game.done:
            s.advance(0.25, 0.0)
        s.on_key(key(pygame.K_ESCAPE))  # back to the menu: already logged, not twice
    finally:
        pygame.quit()

    rows = list(csv.DictReader(log.open(encoding="utf-8")))
    assert [r["seed"] for r in rows] == ["0", "1"]
    assert rows[0]["outcome"] == "abandoned" and rows[0]["actions"] == "1"
    assert rows[1]["outcome"] in ("won", "lost") and rows[1]["abandoned"] == "False"
    assert all(r["player"] == "tester" for r in rows)
    assert float(rows[1]["hot_ratio"]) >= 0 and "actions_per_s" in rows[1]
