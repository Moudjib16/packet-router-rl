# Game plan: Packet Router: Cyber Defense

This document records how the game was designed: the rules engine, the pygame view and `play.py` (§1–4), and how the reinforcement-learning side plugs into it (§5). The sections of §4 are in the order the changes were made, so earlier tables describe earlier versions of the rules; `game/config.py` holds the current values.

## 1. Architecture

The course brief asks for two modes. They map onto two layers:

| Layer | Package | Depends on | Used by |
|---|---|---|---|
| **Engine** (headless mode) | `packet_router_rl.game` | numpy only | RL env, training, tests, `play.py` |
| **View** (interactive mode) | `packet_router_rl.render` | pygame + engine | `play.py`, `observe.py` |

The engine never imports pygame. It runs tick by tick and returns a list of events (delivered, leaked, crash, …), so any front end (window, Gym env, test) can react to them.

**Determinism.** `Game(config, seed)` builds the full spawn schedule (3000 ticks × 3 entries) from its own seeded generator during `reset()`. Player actions never touch that generator, so a given seed produces the same traffic for every player and agent.

### File layout

```
src/packet_router_rl/game/
  config.py      every tunable number (GameConfig + ScoreTable dataclasses)
  topology.py    fixed network: entries, routers, sinks, 17 links, gate outputs, neighbours
  entities.py    Packet, Link, Router, Server, Quarantine
  events.py      EventKind, LossReason, Event
  spawner.py     waves, packet mix, DDoS bursts → per-tick spawn schedule
  engine.py      Game: reset / select / toggle / purge / step / state queries / stats
  actions.py     the 21 discrete actions (shared by human play and the agents) and their mask
  headless.py    run_episode(policy, seed) + CLI to simulate games without a window
src/packet_router_rl/render/
  theme.py       colours, fonts, sizes
  layout.py      screen position of every node and link cell
  shapes.py      packet shapes (square / triangle)
  renderer.py    draws a Game (smooth movement, effects, HUD, overlays)
  window.py      window creation, DPI awareness, scaling, mouse mapping
  menu.py, audio.py, attract.py   title and pause menus, synthesised sound, demo behind the menu
src/packet_router_rl/env/, agents/, models/, utils/   RL side (§5)
play.py          human play
tests/           pytest suite (engine, render and play smoke tests, environment, agents, training)
```

## 2. Rules as implemented

Everything in the project brief is implemented as written. These are the points the brief leaves open, with the choice made:

| Question | Decision | Why |
|---|---|---|
| Can a router hold packets? | Yes, **1 slot**. Purge clears it. | "inside router R" in the purge rule |
| Router with two input links | Pulls **round-robin** from the inputs | Fair, no starvation |
| When is a packet "delivered"? | When the server **finishes processing** it | Buffer waits are part of the trip |
| Red packet reaching a server | −5, −1 integrity, and it **takes a buffer slot** | A DDoS should also eat server capacity |
| Red packet at a crashed server | Still a leak | One simple rule: red reaching a server = leak |
| Valid packets in the buffer when a server crashes | Each counts as **lost** (−1) on top of the −5 crash | Every packet ends with exactly one outcome |
| Server crash and integrity | A crash also costs **1 integrity** (`crash_integrity`) | A downed server is a successful attack on availability; without it, crashes never changed the outcome (§4) |
| Valid packet sent to Q | Lost at once, takes no Q slot | Q capacity is for red packets |
| Red packet spawning on a full entry link | **Attack traffic retries**: it waits in a backlog at the entry and enters as soon as there is room (before new packets). The backlog holds at most **4** red packets (`entry_backlog_limit`); one more **overflows the entry and leaks** (−5, −1 integrity). A valid packet finding the entry full is lost (−1) | First version dropped red packets for free; the balance pass showed this made congestion a free weapon against DDoS (§4). Retrying also lets a burst crowd out real traffic, as a real DDoS does. The limit stops a jammed entry from holding attacks back forever |
| DDoS burst timing | 1 red packet per tick for 8 ticks from one entry; 1 burst in wave 4 rising to 3 in wave 10 | "8 in a row" |
| Purge with no red packet nearby | Allowed (costs heat) | Keeps the action always valid when the router is cool |
| Which routers are "neighbours"? | Routers joined by a link (R1 ↔ R4, R5 …) | Matches the network drawing |
| Heat cap | 100 | Stops heat stacking forever |
| Hot router | Cannot purge (it forwarded at half speed in earlier versions; see §4) | Heat is the purge resource; the slowdown changed nothing and invited jamming |
| Game end | Integrity 0 → loss. After tick 3000 nothing spawns, but the game is won only when **no red packet is left** on links, in routers or in entry backlogs (**final flush**). Red packets still there after 150 more ticks (`final_flush_ticks`) leak, one integrity each | Without the flush, red packets stuck in a slowed or jammed network were never counted: running out the clock was a defence |

### Tick order

Actions (gate select or toggle / purge) are applied first, then the tick is resolved **downstream first**, so a free cell can be filled in the same tick (a moving queue advances as a whole):

1. Servers and Q process their buffers; crashed servers recover when their timer ends.
2. Packets at the end of server links arrive at S1/S2/S3/Q; server links advance.
3. Layer-2 routers forward (if the next cell is free), then pull one packet from an input link.
4. Middle links advance.
5. Layer-1 routers forward, then pull.
6. Entry links advance.
7. Waiting red packets enter their entry link if cell 0 is free, then new packets spawn (valid ones are lost if cell 0 is taken, red ones wait).
8. Heat decays by 1; the game checks for win or loss (after tick 3000: win once the network holds no red packet, see the final flush above).

Minimum trip: a packet spawned at tick 0 enters a server buffer at tick 14, then waits for its service time (S1 at 5 ticks per packet: delivered at tick 19).

## 3. Tasks

Each task ends with passing tests and one commit.

| # | Task | Done when | 
|---|---|---|
| T0 | This plan | Committed |
| T1 | `config.py` + `topology.py` | Links of 4 cells (18 at first, 17 since R5 lost its Q output); every entry can reach S1, S2, S3 and Q; tests pass |
| T2 | `spawner.py` | Same seed ⇒ same schedule; red share ramps from 0% (first version: green/yellow/red 85/15/0 → 50/15/35); bursts only from wave 4; tests pass |
| T3 | `entities.py`, `events.py`, `engine.py`: movement, routers, gates, servers, **server overheat**, Q, score, integrity, win/loss | Rule tests for each mechanic; a packet-conservation test (every spawned packet is in flight or has exactly one outcome) |
| T4 | **Thermal firewall**: purge, heat, hot routers, cooldown, action mask | Purge / heat / cooldown tests pass |
| T5 | `headless.py` + balance pass | `python -m packet_router_rl.game.headless` runs games without a window; idle and random play lose, simple scripted play survives longer; numbers recorded below |
| T6 | Renderer + window | A rendered frame from a mid-game state shows every element; smoke test passes with the dummy video driver |
| T7 | `play.py` + README | Playable: mouse and keyboard controls, pause, speed, restart, end screen |

### Controls (`play.py`)

| Input | Action |
|---|---|
| Left-click an output link | Point its router's gate there |
| Left-click a router / keys 1–6 | Gate to the next output |
| Right-click a router / Shift + 1–6 | Purge |
| Space or P | Pause |
| ↑ / ↓ | Game speed ×0.25 … ×4 |
| H | Show or hide help |
| R | Restart (same seed) |
| N | New game (new seed) |
| Esc | Quit |

Number keys use physical key positions, so they also work on AZERTY keyboards.

## 4. Balancing targets (T5)

All numbers live in `game/config.py`. A good balance means:

- doing nothing loses (integrity reaches 0 once red traffic ramps up);
- random clicking loses;
- a simple scripted strategy survives several waves but rarely all ten, which leaves room for the RL agent to do better.

### Results (20 seeds each, final defaults)

Scripted strategies used only for balancing (not the project's rule-based agent): *prioritised* does the single most urgent action per tick; *unlimited* may toggle several gates per tick; *aggressive* also purges whenever Q is under pressure.

| Strategy | Wins | Mean wave reached | Score | Valid delivered | Red blocked |
|---|---|---|---|---|---|
| idle | 0/20 | 3.5 | 198 | 97.3% | 0% |
| random | 0/20 | 4.0 | 72 | 65.2% | 29.9% |
| prioritised, 1 action/tick | 0/20 | 7.8 | 785 | 89.9% | 93.3% |
| scripted, unlimited | 0/20 | 8.5 | 1067 | 98.9% | 94.8% |
| aggressive, unlimited | 1/20 | 9.4 | 1290 | 99.0% | 96.4% |

The game is hard but beatable, and there is a wide gap between random play and good play, which leaves room for the RL agent.

### Changes made by the balance pass

| Setting | First value | Final value | Reason |
|---|---|---|---|
| `server_service_ticks` | (2, 3, 4) | **(3, 4, 6)**, later (5, 6, 8) (see below) | With (2, 3, 4), valid traffic peaks at ~0.39 packets/tick while S1 alone serves 0.5, so "always send to S1" never crashed it (0.1 crashes per game) and the overheat trap did not exist. With (3, 4, 6), always-S1 crashes 4.7 times per game and scores 28% less (931 vs 1290), while balanced routing is unaffected (0 crashes). |
| `spawn_rate_last` | 0.25 | **0.20** | At 0.25 the best scripted strategy never won (0/20, mean wave 9.0); at 0.20 a strong strategy wins sometimes. |
| Red packet at a full entry | dropped | **waits and retries** | With dropping, the heat slowdown *helped* the player: hot routers backed traffic up and ~14 red packets per game vanished for free. With retries, nothing vanishes for free, and turning the slowdown off no longer changes the outcome (mean wave 9.4 in both cases), so heat is a real trade-off: it costs valid packets at full entries and slows red arrivals into Q. |

Everything else is as in the project brief. Each value is a single line in `game/config.py` if the team prefers the original numbers.

### Difficulty curve (added after the balance pass)

The results above used a straight-line ramp, which made wave 1 already fairly busy (1.8 packets/s) and brought red packets in quickly. Players need time to learn the controls, so the ramp now eases in: wave `w` sits at progress `(w / 9) ** difficulty_curve` between the first-wave and last-wave values, with `difficulty_curve = 1.6` and `spawn_rate_first` lowered from 0.06 to **0.035**. The last wave is unchanged (6 packets/s, 35% red), and the DDoS bursts still start in wave 4.

| Wave | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Packets/s, straight line (before) | 1.8 | 2.3 | 2.7 | 3.2 | 3.7 | 4.1 | 4.6 | 5.1 | 5.5 | 6.0 |
| Packets/s, curve (now) | 1.1 | 1.2 | 1.5 | 1.9 | 2.4 | 3.0 | 3.6 | 4.4 | 5.1 | 6.0 |
| Red %, straight line (before) | 0 | 4 | 8 | 12 | 16 | 19 | 23 | 27 | 31 | 35 |
| Red %, curve (now) | 0 | 1 | 3 | 6 | 10 | 14 | 18 | 23 | 29 | 35 |

Effect on simple policies (40 seeds each, before → now). *router* sends red to Q and valid packets to the least loaded server; *router+purge* also purges a router holding 3+ red packets, or a layer-2 router with red when Q is nearly full. Both are scratch scripts, not the project's rule-based agent.

| Policy | Wins | Mean wave reached | First leak in wave |
|---|---|---|---|
| idle | 0 → 0 | 3.6 → 4.0 | 2.0 → 2.8 |
| random | 0 → 0 | 4.0 → 4.5 | 2.2 → 3.0 |
| router | 0 → 0 | 6.0 → 6.3 | 4.0 → 4.0 |
| router+purge | 0 → 0 | 8.5 → 9.2 | 7.1 → 8.1 |

Doing nothing still loses early, and good play now goes further before the late waves overwhelm it. Win rates still need the planned balance pass against the rule-based agent (target: 20–40% wins).

### Gate control: direct selection

At first a gate could only be toggled to its next output, so sending a red packet from a layer-2 router to Q took up to 2 actions, and pointing the gate back at a server 1-2 more. A scripted player needed 2.4 actions per second in wave 1 and 7.9 by wave 8, and with the agent's budget (one action every 2 ticks) it only reached wave 5.3. Gates are now pointed **straight at an output** (one action per change); toggling stays available on the keyboard. Same decision logic, 30 seeds:

| Gate control | Actions/s, wave 1 → 8 | Mean wave, unlimited | 1 action per tick | 1 action per 2 ticks |
|---|---|---|---|---|
| Toggle (before) | 2.4 → 7.9 | 9.4 | 7.1 | 5.3 |
| Direct selection (now) | 1.6 → 5.3 | 9.4 | 9.0 | 7.0 |

The action space grew from 13 to 22 (`game/actions.py`): no-op, 15 gate selections (3 layer-1 routers x 2 outputs, 3 layer-2 routers x 3 outputs) and 6 purges; the layer-2 change below brings it to 21. Selecting the output a gate already points at is masked out like a purge at a hot router.

### Layer 2: only R4 and R6 reach Q

With Q behind every layer-2 router, layer-1 gates made no difference: a scripted player did as well with them frozen (wave 9.4) as with them steered (9.2). R5 lost its quarantine output, so red packets reach Q only through R4 or R6 and layer-1 routers decide which ones can. Same decision logic with direct selection, 30 seeds, mean wave reached:

| Layout | Layer 1 steered | Layer 1 frozen | One action per 2 ticks, steered |
|---|---|---|---|
| Q from R4, R5, R6 (before) | 9.2 | 9.4 | 6.6 |
| Q from R4 and R6 (now) | 9.1 | 6.9 | 6.8 |
| Q from R5 only (rejected) | 9.1 | 5.7 | 6.2 |

Layer 1 is now worth about two waves, the ceiling for good play is unchanged, and the agent's budget is not hurt. Funnelling all red traffic through R5 made layer 1 matter even more but turned R5 into a bottleneck. The network now has 17 links and the action space 21 actions (no-op, 14 gate selections, 6 purges).

### Thermal firewall: heat is the resource

First version: a purge heated the neighbouring routers (hot routers forward at half speed) and the purging router waited a fixed 40-tick cooldown. Heat barely mattered: with Q reachable from every layer-2 router, turning heat off left the scripted player at the same wave (9.2), while removing the cooldown won every game. The cooldown was the real resource and heat was decoration.

Now a router may purge only **while it is not hot**, and a purge heats the router itself (+60) as well as its neighbours (+50); the fixed cooldown is gone (`purge_cooldown = 0`). A router can purge again about 3 s after its own purge, and a purge blocks its neighbours' purges for about 2 s. Same scripted player, current layout, 30 seeds, mean wave reached:

| Firewall rule | Unlimited actions | 1 action per 2 ticks |
|---|---|---|
| 40-tick cooldown, neighbours heated (before) | 8.5 | 6.5 |
| Heat only: self +60, neighbours +50 (now) | 8.4 | 6.8 |
| Now, but neighbours not heated | 9.1 | 6.9 |
| Now, but hot routers not slowed | 8.5 | 6.5 |

Heat is now worth about 0.7 waves through the purges it blocks; the half-speed slowdown on its own matters little.

### Server overheat: crashes cost integrity

After the layout and firewall changes, crashes never changed the outcome: integrity alone decides the game, and a crash only cost score. Sending every valid packet to S1 crashed it about once per game with (3, 4, 6) and still reached the same wave as balanced routing. Two changes make the trap real: a crash now costs **1 integrity**, and servers are slower, **(5, 6, 8) ticks per packet**, so S1 alone serves 0.2 packets/tick (less than mid-game traffic) while the three together serve 0.49 (more than the last wave's 0.39). 20 seeds, mean wave reached and crashes per game:

| Servers, crash cost | Balanced routing | Everything to S1 |
|---|---|---|
| (3, 4, 6), score only (before) | 8.3, 0 crashes | 8.4, 1.1 crashes |
| (3, 4, 6), 1 integrity | 8.3, 0 crashes | 8.3, 1.1 crashes |
| (5, 6, 8), score only | 8.3, 0 crashes | 8.4, 6.8 crashes |
| (5, 6, 8), 1 integrity (now) | 8.3, 0 crashes | 7.8, 5.5 crashes |

Balanced routing is unaffected (no crash, 98% of valid packets delivered, the same wave with the agent's action budget), while the fastest-server plan now loses about half a wave and 5 integrity to crashes.

### Heat no longer slows routers

With heat as the purge resource, the half-speed slowdown of hot routers changed the scripted player's result by 0.1 waves, and a harsher slowdown was the one way back to the jamming exploit (§4, first section). It was removed: heat now only blocks purges. The rules are simpler to explain and the observation loses nothing the outcome depends on.

### Priority packets removed

The first version had a third packet type: yellow priority packets worth +3 if delivered within 6 s of spawning (+1 when late). No decision affected them: they arrived on time 100% of the time when the player did nothing, 99.5% with random clicks and 100% with the scripted player at the agent's action budget (30 seeds each). A tighter deadline only added noise (25 ticks: 82% scripted, 78% random), because being on time just means a short server queue, which load balancing already rewards. They were removed: traffic is now valid (green) or malicious (red), and the red share ramps from 0% in wave 1 to 35% in wave 10 (22% since the balance pass below).

### Pacing: a breather at the end of each wave

Pressure used to rise without a break for five minutes. Now nothing spawns in the last 3 s of each wave (`wave_rest_ticks = 30`; DDoS bursts end before it), so the network drains and the pressure rises in steps: wave, rest, harder wave. When the rest starts, a banner announces the cleared wave and previews the next one (packets per second, red share, DDoS bursts), so a new threat is never a surprise. Each wave now carries 10% fewer packets: the scripted player reaches wave 8.6 instead of 8.4 (6.9 instead of 6.8 with one action per 2 ticks). For human players only, a practice setting starts a game at a later wave (same traffic as the full game from that point), so a loss in wave 8 does not mean replaying seven easy waves; baseline games and the agent always play full games.

### Teaching: one new idea per wave

The help screen used to list every rule before the first tick. The first game now opens on a short quick start (goal, the three packets, how to route) and each early wave's banner introduces one idea, held on screen longer: wave 1 routing, wave 2 red packets and Q, wave 3 purge and heat, wave 4 DDoS bursts, wave 5 server crashes. The full rules stay one key away (H, or How to play in the menu).

### Balance pass against the rule-based agent

Target: the rule-based agent (`agents/rule_based.py`, one action per decision like the RL agent) wins 20-40% of games, which leaves room for the RL agent to do better and makes it clear if it does worse. Settings were tuned on seeds 500-579 and checked on seeds 600-759, so the evaluation seeds 0-499 were never used for tuning.

With the rules above the agent won no game (mean wave 8.5). Tracing every leak showed why: most red packets that got through either breached a full Q or passed a layer-2 router that had no quarantine output or no purge left, i.e. late waves brought about 0.21 red packets per tick while Q destroyed 0.1. Lowering the spawn rate or raising integrity alone did not reach the target (at most 4% wins); giving Q more capacity did:

| Setting | Before | After |
|---|---|---|
| `red_share_last` (red share in wave 10) | 0.35 | **0.22** |
| `quarantine_destroy_ticks` | 10 | **6** |
| `quarantine_capacity` | 6 | **8** |

| Player (after) | Wins | Mean wave reached |
|---|---|---|
| Rule-based agent, 160 fresh seeds | 36.2% | 9.9 |
| Idle, 30 seeds | 0% | 4.0 |
| Random clicks, 30 seeds | 0% | 4.5 |

### Ablations: every mechanic matters (`tools/ablations.py`)

`uv run python tools/ablations.py` replays 100 games per variant (seeds 500-599) with the rule-based agent, switching one rule or one ability off at a time, and writes `results/ablations.csv`:

| Variant | Wins | Mean wave | What it shows |
|---|---|---|---|
| Full game | 29% | 9.84 | reference |
| Always the fastest server | 0% | 8.79 (7.5 crashes) | the overheat trap is real |
| ...if a crash cost no integrity | 68% | 9.99 (11.8 crashes) | the integrity cost is what makes it a trap |
| Purges cause no heat | 93% | 10.00 | heat is what limits purging |
| Neighbours not heated | 58% | 9.98 | heating the neighbours matters |
| Never purge (Q only) | 0% | 8.28 | Q alone is not enough |
| Never use Q (purge only) | 0% | 5.35 | purging alone is not enough |
| Layer-1 gates never moved | 0% | 6.99 | layer 1 matters |
| No final flush | 29% | 9.84 | a safety rule: this agent never jams the network |

### Visual language

- **Colours mean one thing each.** Green and red are for packets only. Normal states stay quiet (plain text colours), positive outcomes and prompts use the cyan accent, overload and incoming threats are orange (the heat colour; a filling server also says NEAR FULL in words), and damage is red, the colour of the attack that caused it.
- **Figure and ground.** Live routes and packets stand out; links no gate uses, and empty cells (small dots), stay in the background.
- **One signature element.** Each gate is drawn as a railway switch: a socket per output and a blade that swings to the output in use, which is exactly what a gate does.

### Known limits (for the report)

- Most red packets must be purged in late waves: Q destroys 0.1 packets/tick while red traffic reaches ~0.26/tick. Q is the tool for a trickle and purge the tool for a flood.
- Leaks are what end good games: 10 integrity against ~400 red packets per game means a winning player blocks about 98% of them. Crashes end careless ones.

## 5. The reinforcement-learning side

| Part | File | Role |
|---|---|---|
| Environment | `env/router_env.py` | Gymnasium wrapper around `Game` (below) |
| Rule-based agent | `agents/rule_based.py` | the baseline: one most-urgent action per decision |
| Policy network | `models/feature_extractor.py` | weight-sharing encoders for links, routers and servers, then policy and value heads |
| Training | `train.py`, `utils/callbacks.py` | MaskablePPO, 8 parallel games, total reward of every episode to TensorBoard and CSV, validation on seeds 500–599 |
| Evaluation | `test.py`, `utils/evaluation.py`, `evaluate.ipynb` | RL, rule-based and random agents on seeds 0–499, metrics, Mann–Whitney tests, plots |
| Watching | `observe.py` | one game played by an agent, with the environment's decision timing |

### The environment as built (`env/router_env.py`)

- `RouterEnv` (also registered as `PacketRouter-v0`): one decision every 2 ticks, `Discrete(21)`, `action_masks()` for MaskablePPO; a masked (invalid) action does nothing.
- Observation `Dict`: `links (2, 17, 4)` green / red packet per cell; `routers (6, 8)` gate one-hot (3 slots), heat, hot flag, time until it can purge, green / red packet held; `servers (4, 5)` for S1-S3 and Q: fill, crash time left, service time, red share of the buffer, quarantine flag; `global (13,)` integrity, wave, progress in the wave, red share of the next wave, DDoS warning, DDoS active, breather, final flush, red packets left, red waiting at each entry, time to the next wave. All values in [0, 1].
- Reward: score change / 5 − `integrity_penalty` × integrity lost, ± the end-of-game terms (`win_bonus`, `loss_penalty`); the raw score is in `info`.
- Seeds: training games draw their traffic seed from 10000 upwards; `reset(options={"game_seed": n})` replays a given seed, `{"start_wave": k}` starts later (curriculum).
- Speed: about 10,000 decisions per second in one process.

### Reward choice: the smoke runs

Two 2M-step runs (about an hour each), the plain reward against the reward with an extra −2 per integrity point lost (`--integrity-penalty 2`), each best model then playing 100 validation games (seeds 500–599):

| Model | Score | Wins | Waves | Red blocked | Delivered | Purges | Time hot |
|---|---|---|---|---|---|---|---|
| Plain reward | 447 | 6% | 8.56 | 94% | 79% | 89 | 63% |
| Integrity penalty 2 | 409 | 5% | 8.37 | 93% | 78% | 118 | 84% |
| Rule-based agent | 708 | 29% | 9.13 | 95% | 94% | 19 | 9% |

The plain reward scores higher (Mann–Whitney p < 1e-5) and survives as long (p = 0.13), so the final run uses it. The penalty made the agent purge even more, not defend better. Both agents were still improving at 2M steps; their main weakness against the rule-based agent is over-purging (about 5 times as many purges), which keeps routers hot two thirds of the time and costs valid packets.

### Notes written before the environment

The rule changes of §4 change some details of the planned MDP:

- **Actions.** `Discrete(21)` from `game/actions.py`, mask from `valid_actions(game)`; `apply_index(game, i)` applies one. Human play uses the same actions.
- **Observation.** Per router, the purge feature becomes "ticks until it can purge" (`purge_cooldown_left`, from heat) instead of a fixed cooldown; heat and the hot flag stay. The "DDoS warning" global flag is `schedule.upcoming_bursts(tick, ddos_warning_ticks)` being non-empty (the same 3 s warning the player sees). Add a "final flush" flag (`game.flushing`) and "red packets left" (`game.red_in_network()`), since the episode no longer ends exactly at tick 3000. R5 has 2 outputs, so its gate one-hot has a padded third position.
- **Episode length.** Up to 3000 + 150 ticks (final flush), so up to 1575 decisions at one decision every 2 ticks.
- **Reward (settled by the smoke runs above: plain reward).** The planned reward is the score change / 5 plus ±10 at the end. A typical game scores several hundred points, so ±10 is worth only 50 points and a leak costs just −1 reward: the agent could trade integrity for deliveries until late in the game. Two options to compare in the 2M-step smoke run: a larger terminal term (for example ±50), or an extra −2 per integrity point lost (leak or crash) on top of the score change. Either is reward shaping and goes in the report (Ng et al., 1999); log the raw game score separately as planned.

