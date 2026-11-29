from collections import Counter

import pytest

from packet_router_rl.game.config import GameConfig
from packet_router_rl.game.entities import PacketKind
from packet_router_rl.game.spawner import build_schedule

CFG = GameConfig()


def test_same_seed_gives_same_traffic():
    assert build_schedule(CFG, 7) == build_schedule(CFG, 7)


def test_different_seeds_give_different_traffic():
    assert build_schedule(CFG, 1).spawns != build_schedule(CFG, 2).spawns


def test_schedule_covers_whole_game_with_at_most_one_spawn_per_entry():
    schedule = build_schedule(CFG, 0)
    assert len(schedule) == CFG.total_ticks
    for tick in range(CFG.total_ticks):
        entries = [e for e, _ in schedule.at(tick)]
        assert len(entries) == len(set(entries))
    assert schedule.at(-1) == () and schedule.at(CFG.total_ticks) == ()


def _kind_shares(wave: int, seeds=range(30)) -> tuple[dict, int]:
    counts: Counter = Counter()
    for seed in seeds:
        schedule = build_schedule(CFG, seed)
        for tick in range(wave * CFG.wave_ticks, (wave + 1) * CFG.wave_ticks):
            if any(b.covers(tick) for b in schedule.bursts):
                continue  # look at regular traffic only
            counts.update(k for _, k in schedule.at(tick))
    total = sum(counts.values())
    return {k: counts[k] / total for k in PacketKind}, total


def test_first_wave_mix_and_rate():
    shares, total = _kind_shares(0)
    assert shares[PacketKind.MALICIOUS] == 0.0
    assert shares[PacketKind.NORMAL] == pytest.approx(0.85, abs=0.03)
    assert shares[PacketKind.PRIORITY] == pytest.approx(0.15, abs=0.03)
    expected = 30 * (CFG.wave_ticks - CFG.wave_rest_ticks) * 3 * CFG.spawn_rate(0)
    assert total == pytest.approx(expected, rel=0.08)


@pytest.mark.parametrize("seed", range(5))
def test_nothing_spawns_during_the_breather_at_the_end_of_each_wave(seed):
    schedule = build_schedule(CFG, seed)
    for tick in range(CFG.total_ticks):
        if CFG.in_rest(tick):
            assert schedule.at(tick) == ()
    for burst in schedule.bursts:
        assert not any(CFG.in_rest(t) for t in range(burst.start, burst.end))
    assert CFG.in_rest(299) and CFG.in_rest(270) and not CFG.in_rest(269) and not CFG.in_rest(300)


def test_last_wave_mix():
    shares, _ = _kind_shares(9)
    assert shares[PacketKind.NORMAL] == pytest.approx(0.50, abs=0.03)
    assert shares[PacketKind.PRIORITY] == pytest.approx(0.15, abs=0.03)
    assert shares[PacketKind.MALICIOUS] == pytest.approx(0.35, abs=0.03)


@pytest.mark.parametrize("seed", range(10))
def test_bursts_follow_the_rules(seed):
    schedule = build_schedule(CFG, seed)
    per_wave = Counter(b.wave for b in schedule.bursts)
    for wave in range(CFG.n_waves):
        assert per_wave[wave] == CFG.ddos_bursts(wave)
    for burst in schedule.bursts:
        assert burst.wave >= CFG.ddos_first_wave - 1
        assert burst.length == 8
        assert burst.wave * CFG.wave_ticks <= burst.start
        assert burst.end <= (burst.wave + 1) * CFG.wave_ticks
        for tick in range(burst.start, burst.end):
            assert (burst.entry, PacketKind.MALICIOUS) in schedule.at(tick)
    for wave in range(CFG.n_waves):
        entries = [b.entry for b in schedule.bursts if b.wave == wave]
        assert len(entries) == len(set(entries))


def test_no_traffic_when_rates_are_zero():
    quiet = GameConfig(spawn_rate_first=0.0, spawn_rate_last=0.0, ddos_first_wave=11)
    schedule = build_schedule(quiet, 3)
    assert schedule.count() == 0 and schedule.bursts == ()


def test_upcoming_bursts_cover_the_warning_window_only():
    schedule = build_schedule(CFG, 0)
    burst = schedule.bursts[0]
    horizon = CFG.ddos_warning_ticks
    assert burst not in schedule.upcoming_bursts(burst.start - horizon - 1, horizon)
    assert burst in schedule.upcoming_bursts(burst.start - horizon, horizon)
    assert burst in schedule.upcoming_bursts(burst.start - 1, horizon)
    assert burst not in schedule.upcoming_bursts(burst.start, horizon)  # active now, not upcoming
