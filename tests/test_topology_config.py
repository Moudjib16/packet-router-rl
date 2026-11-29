import pytest

from packet_router_rl.game import topology as topo
from packet_router_rl.game.config import GameConfig


def test_network_has_17_unique_links():
    assert len(topo.LINKS) == 17
    assert len(set(topo.LINKS)) == 17


def test_gate_outputs_match_spec():
    assert topo.GATE_OUTPUTS == {
        "R1": ("R4", "R5"),
        "R2": ("R5", "R6"),
        "R3": ("R6", "R4"),
        "R4": ("S1", "S2", "Q"),
        "R5": ("S2", "S3"),
        "R6": ("S3", "S1", "Q"),
    }


@pytest.mark.parametrize("entry", topo.ENTRIES)
def test_every_entry_reaches_every_sink(entry):
    assert set(topo.SINKS) <= topo.reachable(entry)


def test_link_index_tables_are_consistent():
    for router, outputs in topo.ROUTER_OUTPUT_LINKS.items():
        assert [topo.LINKS[i] for i in outputs] == [(router, o) for o in topo.GATE_OUTPUTS[router]]
    assert {topo.LINKS[i][0] for i in topo.ROUTER_INPUT_LINKS["R4"]} == {"R1", "R3"}
    assert topo.ROUTER_INPUT_LINKS["R1"] == (topo.ENTRY_LINK["E1"],)
    assert {topo.LINKS[i][0] for i in topo.SINK_INPUT_LINKS["Q"]} == {"R4", "R6"}


def test_red_from_every_entry_can_reach_q_only_through_r4_or_r6():
    assert "Q" not in topo.GATE_OUTPUTS["R5"]
    for layer1 in topo.LAYER1:  # each layer-1 router can steer to a router with a Q output
        assert {"R4", "R6"} & set(topo.GATE_OUTPUTS[layer1])


def test_neighbours_are_linked_routers():
    assert topo.NEIGHBOURS["R1"] == ("R4", "R5")
    assert topo.NEIGHBOURS["R4"] == ("R1", "R3")
    assert topo.NEIGHBOURS["R5"] == ("R1", "R2")


def test_config_derived_values():
    cfg = GameConfig()
    assert cfg.total_ticks == 3000
    assert cfg.wave_of(0) == 0 and cfg.wave_of(299) == 0 and cfg.wave_of(300) == 1
    assert cfg.wave_of(2999) == 9
    assert cfg.red_share(0) == 0.0
    assert cfg.red_share(9) == pytest.approx(cfg.red_share_last) and cfg.red_share_last > 0
    rates = [cfg.spawn_rate(w) for w in range(10)]
    assert rates == sorted(rates) and rates[0] < rates[-1]
    reds = [cfg.red_share(w) for w in range(10)]
    assert reds == sorted(reds)


def test_difficulty_curve_starts_gentle_and_reaches_the_same_peak():
    curved, linear = GameConfig(), GameConfig(difficulty_curve=1.0)
    assert curved.difficulty_curve > 1
    for w in (0, 9):  # same first and last waves
        assert curved.spawn_rate(w) == pytest.approx(linear.spawn_rate(w))
        assert curved.red_share(w) == pytest.approx(linear.red_share(w))
    for w in range(1, 9):  # every wave in between is easier than a straight line
        assert curved.spawn_rate(w) < linear.spawn_rate(w)
        assert curved.red_share(w) < linear.red_share(w)
    steps = [curved.spawn_rate(w + 1) - curved.spawn_rate(w) for w in range(9)]
    assert steps == sorted(steps)  # each wave adds more traffic than the previous one
    assert linear.progress(3) == pytest.approx(3 / 9)
    with pytest.raises(ValueError):
        GameConfig(difficulty_curve=0)


def test_ddos_bursts_start_at_wave_4():
    cfg = GameConfig()
    bursts = [cfg.ddos_bursts(w) for w in range(10)]
    assert bursts[:3] == [0, 0, 0]
    assert bursts[3] == 1 and bursts[9] == 3
    assert bursts == sorted(bursts)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"red_share_last": 1.5},
        {"spawn_rate_last": 1.5},
        {"server_service_ticks": (2, 3)},
        {"link_length": 0},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        GameConfig(**kwargs)
