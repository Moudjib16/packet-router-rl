# Packet Router: Cyber Defense

RLOC 2026/2027 project. A grid-based network-defense arcade game: green and red data packets flow from entry nodes through routers to servers.
The player points router gates to balance the load across servers, and fires firewall purges to destroy malicious packets.

| Packet | Shape | Goal |
|---|---|---|
| Normal | green square | Deliver to any working server (+1) |
| Malicious (DDoS) | red triangle | Keep away from servers: quarantine or purge (+1). Each one that gets through costs −5 and 1 integrity |

Each packet type has its own shape as well as its own colour, so the game stays playable with colour blindness.

Two original mechanics:
- **Server overheat (buffer bloat):** a server whose buffer reaches 10/10 crashes for 5 s, loses its buffer and costs 1 integrity. The fastest server alone cannot keep up with mid-game traffic, so always using it is a trap.
- **Thermal firewall:** a purge destroys red packets in a router and on the links into it, but heats that router and its neighbours. Hot routers cannot purge until they cool down (about 3 s after a purge), so purging twice in one area soon is impossible.

We train a **MaskablePPO** agent with a custom weight-sharing network and compare it to a rule-based agent.

Inspiration: the pipe-routing puzzle genre (*Pipe Mania*, The Assembly Line, 1989), the tower-defense genre, and RL packet routing (Q-routing, Boyan & Littman, 1994). We only borrow ideas; the code, art and levels are our own.

## Setup

```bash
uv sync
```

## Usage

| Command | What it does |
|---|---|
| `uv run play.py` | Play the game yourself (interactive mode) |
| `uv run python -m packet_router_rl.game.headless --policy random --episodes 10` | Play games without a window (headless mode) and print statistics |
| `uv run pytest` | Run the test suite |
| `uv run train.py [--timesteps 2000000 --run smoke]` | Train the RL agent (headless) → `models/<run>/`, `logs/<run>/`, `logs/tensorboard/` |
| `uv run tensorboard --logdir logs` | Watch training curves (SB3 curves and the total reward of every episode) |
| `uv run test.py [--model models/best_model.zip --games 500]` | Evaluate the RL, rule-based and random agents on seeds 0–499 → `results/evaluation.csv`, `summary.csv`, `stats.csv` |
| `uv run observe.py --agent rl --seed 0` | Watch one game played by an agent (`rl`, `rule` or `random`); Space pauses, Up / Down change speed, R replays the seed |
| `uv run jupyter notebook evaluate.ipynb` | Learning curves, evaluation plots and tables (reads `logs/` and `results/`, saves PNGs to `figures/`) |

### Playing

`uv run play.py [--seed N] [--speed 0.5] [--mute] [--no-shake]`. The same seed always gives the same traffic, whatever you do.

The game opens on a title screen (Play, How to play, Settings, Quit) with a live demo network behind it. Menus work with the arrow keys (or W / S), Enter and Esc, or with the mouse. Settings: sound, screen shake, game speed and a practice start (begin at a later wave; such games are marked as practice). The first game of a session opens on a short quick start, and the banner of each early wave introduces one new rule (H shows them all); every game starts with a 3-2-1 countdown.

| Input (in game) | Action |
|---|---|
| Left-click an output link | Point its router's gate there (one click, whatever the gate's position) |
| Left-click a router, or keys 1–6 | Gate to the router's next output |
| Right-click a router, or Shift + 1–6 | Purge |
| Space or P | Quick pause (you can still act while paused) |
| Esc | Pause menu: resume, restart, new game, help, main menu |
| Up / Down | Game speed ×0.25 … ×4 |
| M | Mute / unmute sound |
| H | Help |
| R / N | Replay the same seed / new game |

The number keys are read by physical position, so they also work on AZERTY keyboards.

**Human baseline.** `uv run play.py --baseline --player NAME` plays under the agents' evaluation conditions: seeds 0, 1, 2, … in order (or from `--seed`), speed locked at ×1, and no actions while paused (the agent gets no thinking time either). Every game, including one abandoned before the end, is appended to `results/human_scores.csv` with the headless statistics plus the player, the actions per second and the share of time routers were hot. Each team member plays 5 games.

On-screen cues: hovering a router previews both clicks (blue halo: where the gate would point next; violet halo: the purge zone, with the red packets it would destroy and the routers it would heat). Each DDoS burst is announced on its entry 3 s ahead (`ddos_warning_ticks` in `config.py`). Each wave ends with a 3 s breather without new traffic, and a banner previews the next wave.

Sound effects are synthesised in code when the game starts (`render/audio.py`), so there are no audio files. Without an audio device the game runs silently.

## Project structure

```
play.py                         human play (interactive mode)
src/packet_router_rl/
  game/                         rules engine, no pygame (headless mode)
    config.py                   every tunable number of the game
    topology.py                 the fixed network: 3 entries, 6 routers, 3 servers + quarantine, 17 links
    spawner.py                  seeded wave traffic and DDoS bursts
    engine.py                   Game: reset / select / toggle / purge / step
    actions.py                  the 21 discrete actions shared by human play and the agent, and their mask
    entities.py, events.py      packets, links, routers, servers; scored events
    headless.py                 play many games without a window
  render/                       pygame view (layout, theme, shapes, renderer, menus, sound, window)
  env/, agents/, models/        Gymnasium environment, agents, policy network (next phase)
tests/                          pytest suite (engine rules, spawner, firewall, render and play smoke tests)
docs/GAME_PLAN.md               design decisions, tick order and balance results
```

*(Status: the game is complete and playable, in both interactive and headless mode. The RL environment, the agents and the evaluation scripts come next.)*
