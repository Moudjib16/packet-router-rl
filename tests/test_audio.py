"""Sound effects: they build, they are throttled, and muting silences them."""

import os

import pytest

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

from packet_router_rl.render.audio import RECIPES, Sfx  # noqa: E402


@pytest.fixture
def sfx():
    pygame.mixer.init(44100, -16, 2, 512)
    s = Sfx()
    if not s.available:
        pytest.skip("no audio device, even with the dummy driver")
    yield s
    pygame.mixer.quit()


def test_every_recipe_builds_a_short_sound_without_clipping(sfx):
    for name in RECIPES:
        sound = sfx._sounds[name]
        assert 0.03 < sound.get_length() < 1.0, name
        samples = pygame.sndarray.array(sound)
        assert abs(samples).max() <= 0.46 * 32767, name


def test_repeated_sounds_are_throttled(sfx):
    assert sfx.play("leak", now=10.0)
    assert not sfx.play("leak", now=10.05)  # within its 0.12 s interval
    assert sfx.play("leak", now=10.2)
    assert sfx.play("toggle", now=10.2) and sfx.play("toggle", now=10.2)  # never throttled


def test_mute_silences_everything(sfx):
    sfx.toggle_mute()
    assert not sfx.play("crash", now=0.0)
    sfx.toggle_mute()
    assert sfx.play("crash", now=0.0)


def test_disabled_sfx_is_silent_and_safe():
    s = Sfx(enabled=False)
    assert not s.available
    assert not s.play("purge")
    s.play_all(["deliver", "leak"])


def test_deliveries_rotate_variants_and_share_one_throttle(sfx):
    assert sfx.play("deliver", now=0.0)
    assert not sfx.play("deliver", now=0.03)
    assert sfx.play("deliver", now=0.1)
    assert sfx._deliver_turn == 2
