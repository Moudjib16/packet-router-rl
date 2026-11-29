import random

import pytest

from helpers import G, R, ROUTER, SERVER, Y, game_with, link, packet, run
from packet_router_rl.game import (
    Action,
    EventKind,
    Game,
    GameConfig,
    LossReason,
    Outcome,
)
from packet_router_rl.game.events import OUTCOME_EVENTS


def kinds(events):
    return [e.kind for e in events]


# --------------------------------------------------------------- movement
def test_green_packet_travel_time_to_s1():
    # Spawned at tick 0: 4 entry cells, R1, 4 cells, R4, 4 cells -> enters S1's
    # buffer at tick 14, then S1 needs its service time.
    game = game_with({0: [(0, G)]})
    delivered_at = 14 + game.config.server_service_ticks[0]
    run(game, delivered_at)
    assert game.counts[EventKind.DELIVERED] == 0
    events = game.step()
    assert EventKind.DELIVERED in kinds(events)
    assert [e.node for e in events if e.kind is EventKind.DELIVERED] == ["S1"]
    assert game.score == 1


def test_link_advance_moves_queues_and_keeps_the_tail():
    game = game_with()
    entry = link(game, "E1", "R1")
    a, b, c = packet(G), packet(G), packet(G)
    entry.cells[:] = [a, b, None, c]
    entry.advance()
    assert entry.cells == [None, a, b, c]
    entry.advance()
    assert entry.cells == [None, a, b, c]  # blocked: the tail waits for R1


def test_packets_wait_when_the_next_cell_is_taken():
    game = game_with()
    r1, r4 = game.routers[ROUTER["R1"]], game.routers[ROUTER["R4"]]
    # Both inputs of R4 are full; R4 takes from R3's link first.
    link(game, "R1", "R4").cells[:] = [packet(G) for _ in range(4)]
    link(game, "R3", "R4").cells[:] = [packet(G) for _ in range(4)]
    r4.slot = packet(G)
    r4.next_input = 1
    held, waiting = packet(G), packet(G)
    r1.slot = held
    link(game, "E1", "R1").cells[-1] = waiting

    game.step()  # R1 -> R4 did not move, so R1 and E1 wait
    assert r1.slot is held
    assert link(game, "E1", "R1").cells[-1] is waiting

    game.step()  # now R4 takes from R1's link and the queue moves
    assert link(game, "R1", "R4").cells[0] is held
    assert r1.slot is waiting


def test_merging_two_entries_into_one_router_builds_congestion():
    traffic = {t: [(0, G), (1, R)] for t in range(80)}
    separate = game_with(traffic)  # R1 -> R4 and R2 -> R5: no shared router
    run(separate, 80)
    assert separate.losses[LossReason.ENTRY_FULL] == 0
    assert not separate.backlog[1]

    merged = game_with(traffic)
    merged.toggle(ROUTER["R1"])  # R1 -> R5: R5 now gets two packets per tick
    events = run(merged, 40)
    entry_losses = [e for e in events if e.reason is LossReason.ENTRY_FULL]
    assert len(entry_losses) > 3 and {e.node for e in entry_losses} == {"E1"}
    # Red packets wait instead of vanishing, up to the backlog limit...
    assert len(merged.backlog[1]) == merged.config.entry_backlog_limit
    # ...and the next ones overflow the jammed entry: jamming is not a free defence.
    overflows = [e for e in events if e.kind is EventKind.LEAKED and e.node == "E2"]
    assert overflows and all(e.packet is R for e in overflows)


def _jam(game, until: int) -> None:
    """Freeze R1 (holding a packet) until tick ``until`` and fill E1's link behind it."""
    r1 = game.routers[ROUTER["R1"]]
    r1.slot, r1.next_forward_at = packet(G), until
    link(game, "E1", "R1").cells[:] = [packet(G) for _ in range(4)]


def test_backlog_limit_zero_means_red_at_a_full_entry_leaks_at_once():
    game = game_with({0: [(0, R)]}, GameConfig(entry_backlog_limit=0))
    _jam(game, until=10**6)
    leaks = [e for e in game.step() if e.kind is EventKind.LEAKED]
    assert [e.node for e in leaks] == ["E1"]
    assert game.integrity == GameConfig().integrity - 1 and not game.backlog[0]


def _short(**kw) -> GameConfig:
    """A one-wave game, to reach the end quickly."""
    return GameConfig(n_waves=1, wave_ticks=20, wave_rest_ticks=0, ddos_first_wave=2, **kw)


def test_final_flush_waits_for_red_packets_still_in_the_network():
    cfg = _short(final_flush_ticks=100)
    game = game_with({}, cfg)
    _jam(game, until=cfg.total_ticks - 2)
    link(game, "E1", "R1").cells[0] = packet(R)  # last in the frozen queue
    run(game, cfg.total_ticks)
    assert not game.done and game.flushing and game.red_in_network() == 1
    game.toggle(ROUTER["R4"])
    game.toggle(ROUTER["R4"])  # R4 -> Q
    for _ in range(60):
        if game.done:
            break
        game.step()
    assert game.outcome is Outcome.WON and game.tick > cfg.total_ticks
    assert game.counts[EventKind.QUARANTINED] == 1 and game.integrity == cfg.integrity


def test_red_packets_left_after_the_flush_get_through():
    cfg = _short(final_flush_ticks=5)
    game = game_with({}, cfg)
    _jam(game, until=10**6)
    link(game, "E1", "R1").cells[0] = packet(R)
    game.backlog[0].extend([packet(R), packet(R)])
    run(game, cfg.total_ticks + cfg.final_flush_ticks)
    assert game.done and game.tick == cfg.total_ticks + cfg.final_flush_ticks
    assert game.red_in_network() == 0
    assert game.counts[EventKind.LEAKED] == 3 and game.integrity == cfg.integrity - 3
    assert game.outcome is Outcome.WON  # integrity left


def test_a_clean_network_wins_right_at_the_last_tick():
    cfg = _short()
    game = game_with({}, cfg)
    run(game, cfg.total_ticks)
    assert game.outcome is Outcome.WON and game.tick == cfg.total_ticks


def test_red_packets_retry_at_a_full_entry_while_valid_ones_are_lost():
    game = game_with({0: [(0, R), (1, G)], 1: [(0, G)]})
    entry1, entry2 = link(game, "E1", "R1"), link(game, "E2", "R2")
    blockers = [packet(G), packet(G)]
    entry1.cells[1], entry2.cells[1] = blockers
    entry1.cells[0], entry2.cells[0] = packet(G), packet(G)
    # Hold both queues still for one tick: the routers are full and cannot pull.
    entry1.cells[2:] = [packet(G), packet(G)]
    entry2.cells[2:] = [packet(G), packet(G)]
    for name in ("R1", "R2"):
        game.routers[ROUTER[name]].slot = packet(G)
        game.routers[ROUTER[name]].next_forward_at = 5
    game.step()  # tick 0: both entries are full
    assert len(game.backlog[0]) == 1 and game.losses[LossReason.ENTRY_FULL] == 1
    red = game.backlog[0][0]
    run(game, 5)  # tick 1's green packet at E1 is lost too: the red one is ahead
    assert game.losses[LossReason.ENTRY_FULL] == 2
    for _ in range(10):
        if not game.backlog[0]:
            break
        game.step()
    assert not game.backlog[0]
    assert any(p is red for p, _, _ in game.packets_in_network())


def test_router_pulls_round_robin_from_its_inputs():
    game = game_with()
    r4 = game.routers[ROUTER["R4"]]
    from_r1 = [packet(G), packet(G)]
    from_r3 = [packet(G), packet(G)]
    link(game, "R1", "R4").cells[2:] = from_r1
    link(game, "R3", "R4").cells[2:] = from_r3
    seen = []
    for _ in range(4):
        game.step()
        seen.append(r4.slot)
    assert seen == [from_r1[1], from_r3[1], from_r1[0], from_r3[0]]


def test_toggle_cycles_through_gate_outputs():
    game = game_with()
    r4 = game.routers[ROUTER["R4"]]
    targets = []
    for _ in range(4):
        targets.append(r4.target)
        assert game.apply(Action.toggle(ROUTER["R4"]))
    assert targets == ["S1", "S2", "Q", "S1"]
    assert game.counts[EventKind.TOGGLE] == 4


def test_toggle_redirects_the_packet_inside_the_router():
    game = game_with()
    held = packet(G)
    game.routers[ROUTER["R4"]].slot = held
    game.toggle(ROUTER["R4"])
    game.step()
    assert link(game, "R4", "S2").cells[0] is held


# ---------------------------------------------------------------- servers
@pytest.mark.parametrize("server", ["S1", "S2", "S3"])
def test_server_processing_rate(server):
    game = game_with()
    s = game.servers[SERVER[server]]
    service = game.config.server_service_ticks[SERVER[server]]
    assert s.service_ticks == service
    s.buffer.extend(packet(G) for _ in range(5))
    run(game, 5 * service - 1)
    assert game.counts[EventKind.DELIVERED] == 4
    game.step()
    assert game.counts[EventKind.DELIVERED] == 5


def test_priority_deadline():
    game = game_with()
    s1 = game.servers[SERVER["S1"]]
    s1.buffer.extend([packet(Y, spawn_tick=0), packet(Y, spawn_tick=-100)])
    run(game, 2 * s1.service_ticks)
    assert game.counts[EventKind.PRIORITY_ON_TIME] == 1
    assert game.counts[EventKind.PRIORITY_LATE] == 1
    assert game.score == 3 + 1


def test_red_packet_at_a_server_leaks_and_takes_a_buffer_slot():
    game = game_with()
    s1 = game.servers[SERVER["S1"]]
    link(game, "R4", "S1").cells[-1] = packet(R)
    events = game.step()
    assert EventKind.LEAKED in kinds(events)
    assert game.integrity == 9 and game.score == -5
    assert len(s1.buffer) == 1


def test_full_buffer_crashes_the_server():
    game = game_with()
    s3 = game.servers[SERVER["S3"]]
    s3.buffer.extend(packet(G) for _ in range(8))
    s3.buffer.append(packet(R))  # already scored when it arrived
    link(game, "R6", "S3").cells[-1] = packet(G)  # 10th packet
    events = game.step()
    assert EventKind.SERVER_CRASH in kinds(events)
    assert len(s3.buffer) == 0
    assert game.losses[LossReason.CRASH_WIPE] == 9  # 8 + the arriving one, not the red one
    assert game.score == -5 - 9
    assert game.integrity == game.config.integrity - game.config.crash_integrity  # availability lost

    # While down, every packet sent to it is lost.
    link(game, "R6", "S3").cells[-1] = packet(G)
    game.step()
    assert game.losses[LossReason.SERVER_DOWN] == 1
    assert s3.is_crashed(game.tick)

    # Crashed at tick 0, back at tick 50 with an empty buffer.
    events = run(game, 48)
    assert EventKind.SERVER_RECOVERED not in kinds(events)
    events = game.step()
    assert EventKind.SERVER_RECOVERED in kinds(events)
    assert not s3.is_crashed(game.tick)
    link(game, "R6", "S3").cells[-1] = packet(G)
    game.step()
    assert len(s3.buffer) == 1


def test_red_packet_at_a_crashed_server_still_leaks():
    game = game_with()
    s1 = game.servers[SERVER["S1"]]
    s1.crashed_until = 10
    link(game, "R4", "S1").cells[-1] = packet(R)
    game.step()
    assert game.counts[EventKind.LEAKED] == 1 and len(s1.buffer) == 0


# ------------------------------------------------------------- quarantine
def test_quarantine_stores_red_and_loses_valid_packets():
    game = game_with()
    q_links = [link(game, r, "Q") for r in ("R4", "R6")]
    q_links[0].cells[-1] = packet(R)
    q_links[1].cells[-1] = packet(G)
    game.step()
    assert len(game.quarantine.buffer) == 1
    assert game.counts[EventKind.QUARANTINED] == 1
    assert game.losses[LossReason.SENT_TO_QUARANTINE] == 1
    assert game.score == 1 - 1


def test_quarantine_destroys_one_packet_every_10_ticks():
    game = game_with()
    game.quarantine.buffer.extend(packet(R) for _ in range(3))
    run(game, 9)
    assert len(game.quarantine.buffer) == 3
    game.step()
    assert len(game.quarantine.buffer) == 2
    run(game, 10)
    assert len(game.quarantine.buffer) == 1


def test_full_quarantine_is_breached():
    game = game_with()
    game.quarantine.buffer.extend(packet(R) for _ in range(6))
    link(game, "R6", "Q").cells[-1] = packet(R)
    game.step()
    assert game.counts[EventKind.LEAKED] == 1
    assert game.integrity == 9
    assert len(game.quarantine.buffer) == 6


# ---------------------------------------------------------------- spawning
def test_wave_and_burst_events():
    game = Game(GameConfig(integrity=10_000), seed=3)
    events = run(game, game.config.total_ticks)
    assert kinds(events).count(EventKind.WAVE_START) == 10
    assert kinds(events).count(EventKind.DDOS_BURST) == len(game.schedule.bursts)


# ------------------------------------------------------------- end of game
def test_game_is_lost_when_integrity_reaches_zero():
    game = game_with(config=GameConfig(integrity=1))
    link(game, "R4", "S1").cells[-1] = packet(R)
    game.step()
    assert game.outcome is Outcome.LOST and game.done
    assert game.step() == [] and game.tick == 1
    assert not game.toggle(0)


def test_game_is_won_after_the_last_wave():
    config = GameConfig(n_waves=2, wave_ticks=20, wave_rest_ticks=0)
    game = game_with(config=config)
    run(game, 39)
    assert game.outcome is Outcome.RUNNING
    game.step()
    assert game.outcome is Outcome.WON
    assert game.wave == 1 and game.wave_tick == 20


# ------------------------------------------------------ whole-game checks
def _random_game(seed: int):
    """A full game with random toggles and purges, checked for packet conservation."""
    game = Game(seed=seed)
    rng = random.Random(seed)
    all_events = []
    while not game.done:
        if rng.random() < 0.3:
            game.toggle(rng.randrange(6))
        if rng.random() < 0.05:
            game.purge(rng.randrange(6))
        all_events.extend(game.step())

        outcomes = sum(game.counts[k] for k in OUTCOME_EVENTS)
        in_network = sum(1 for _ in game.packets_in_network())
        waiting = sum(len(b) for b in game.backlog)
        valid_in_servers = sum(p.kind.is_valid for s in game.servers for p in s.buffer)
        assert outcomes + in_network + waiting + valid_in_servers == sum(game.spawned.values())
    return game, all_events


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_packet_is_accounted_for_and_score_matches_events(seed):
    game, events = _random_game(seed)
    assert game.score == sum(e.points for e in events)
    assert game.integrity == max(0, 10 - game.counts[EventKind.LEAKED])
    pids = [e.pid for e in events if e.kind in OUTCOME_EVENTS]
    assert len(pids) == len(set(pids))  # at most one outcome per packet


def test_same_seed_and_actions_give_the_same_game():
    a, events_a = _random_game(5)
    b, events_b = _random_game(5)
    assert events_a == events_b and a.score == b.score and a.tick == b.tick


def test_practice_start_skips_waves_but_keeps_their_traffic():
    full, practice = Game(GameConfig(), seed=5), Game(GameConfig(), seed=5)
    practice.reset(5, start_wave=3)
    assert practice.tick == 900 and practice.wave == 3 and practice.start_wave == 3
    assert practice.schedule == full.schedule
    events = practice.step()
    assert EventKind.WAVE_START in [e.kind for e in events]
    with pytest.raises(ValueError):
        practice.reset(5, start_wave=10)
