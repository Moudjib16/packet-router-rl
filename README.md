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

We train a **MaskablePPO** agent with a custom weight-sharing network and compare it to a rule-based agent. The slides of the report are in [`report/slides.pdf`](report/slides.pdf).

Inspiration: the pipe-routing puzzle genre (*Pipe Mania*, The Assembly Line, 1989), the tower-defense genre, and RL packet routing (Q-routing, Boyan & Littman, 1994). We only borrow ideas; the code, art and levels are our own (see [References](#references)).

## Team

RLOC 2026/2027, 3CS AI & DS.

| Member | Group |
|---|---|
| Abdelmoudjib Zerrougue | G01 |
| Mohamed Qasmieh | G01 |
| Ayoub Abdelkayoum Cheriti | G01 |
| Mohamed Djawed Neguadi | G01 |
| Ahmed Rami Kadache | G02 |
| Mohamed Islem Bouhlais | G02 |

## Setup

Requires [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync          # creates .venv with the exact versions of uv.lock (Python 3.12, CPU PyTorch)
uv run pytest    # optional: check the install (about a minute)
```

## Usage

| Command | What it does |
|---|---|
| `uv run play.py` | Play the game yourself (interactive mode) |
| `uv run python -m packet_router_rl.game.headless --policy random --episodes 10` | Play games without a window (headless mode) and print statistics |
| `uv run pytest` | Run the test suite |
| `uv run train.py [--timesteps 2000000 --run smoke]` | Train the RL agent (headless) → `models/<run>/`, `logs/<run>/`, `logs/tensorboard/`, and a copy of the logs in `results/training/<run>/` |
| `uv run train.py --run final --resume models/final/final_model.zip --timesteps 5000000` | Continue a run; its logs, validation history and best model carry on |
| `uv run tensorboard --logdir results/training` | Training curves: SB3 curves and the total reward of every episode with its rolling mean (`episode/` tags). Use `--logdir logs` during a run |
| `uv run python tools/progress.py --run final [--watch 60]` | Progress of a running training from another terminal: steps, speed, time left, recent games, best validation |
| `uv run test.py [--model models/best_model.zip --games 500]` | Evaluate the RL, rule-based and random agents on seeds 0–499 → `results/evaluation.csv`, `summary.csv`, `stats.csv` |
| `uv run observe.py --agent rl --seed 0` | Watch one game played by an agent (`rl`, `rule` or `random`); Space pauses, Up / Down change speed, R replays the seed |
| `uv run jupyter notebook evaluate.ipynb` | Learning curves, evaluation plots and tables (reads `results/` and `logs/`, saves PNGs to `figures/`) |
| `uv run python tools/ablations.py` | Rule-based agent with one mechanic switched off at a time → `results/ablations.csv` |

### Reproduce the results

```bash
uv run train.py --run final                                    # 10M steps, several hours on 8 CPU processes
cp models/final/best_model.zip models/best_model.zip           # the model test.py and observe.py load
uv run test.py                                                 # 500 games per agent -> results/*.csv
uv run jupyter nbconvert --execute --to notebook --inplace evaluate.ipynb   # figures/*.png
cd report && pdflatex slides.tex && pdflatex slides.tex        # report/slides.pdf (needs a LaTeX install)
```

Every game is seeded: training uses traffic seeds 10000 and up, validation 500–599, and the evaluation 0–499, so no evaluation game is seen during training, and every agent plays exactly the same 500 games.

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

**Human baseline (optional).** `uv run play.py --baseline --player NAME` plays under the agents' evaluation conditions: seeds 0, 1, 2, … in order (or from `--seed`), speed locked at ×1, and no actions while paused (the agent gets no thinking time either). Every game, including one abandoned before the end, is appended to `results/human_scores.csv` with the headless statistics plus the player, the actions per second and the share of time routers were hot.

On-screen cues: hovering a router previews both clicks (blue halo: where the gate would point next; violet halo: the purge zone, with the red packets it would destroy and the routers it would heat). Each DDoS burst is announced on its entry 3 s ahead (`ddos_warning_ticks` in `config.py`). Each wave ends with a 3 s breather without new traffic, and a banner previews the next wave.

Sound effects are synthesised in code when the game starts (`render/audio.py`), so there are no audio files. Without an audio device the game runs silently.

## Results

**Training.** MaskablePPO, 10M decisions (about 7,500 games, 5 hours on the laptop CPU below). The total reward per episode rises quickly between 1M and 4M steps and levels off from about 5M (mean 161 over 5–7.5M steps, 165 over 7.5–10M). The model kept is the best on validation (seeds 500–599), at 6.95M steps.

![Total reward per training episode](figures/learning_curves.png)

**Evaluation.** `test.py`, 500 games per agent on the same traffic seeds 0–499 (never seen in training):

| Per game | RL (MaskablePPO) | Rule-based | Random |
|---|---|---|---|
| Games won | **95.8%** | 34.4% | 0% |
| Score (mean ± std) | **796 ± 38** | 725 ± 78 | 39 ± 24 |
| Waves survived (of 10) | **9.96** | 9.22 | 3.65 |
| Integrity left (of 10) | **6.6** | 1.0 | 0 |
| Red packets blocked | **98.5%** | 95.2% | 22.8% |
| Red packets leaked | **3.2** | 9.0 | 9.9 |
| Valid packets delivered | 93.3% | 94.4% | 74.8% |
| Server crashes | 0.19 | 0.08 | 0.07 |
| Purges | 66 | 20 | 58 |
| Router time hot | 41% | 9% | 83% |

The RL agent scores higher than the rule-based agent on 84% of the seeds (Mann–Whitney p = 7.5·10⁻⁶⁰, rank-biserial r = +0.60). It found a different defence: it purges 3.4 times more often and accepts hot routers, and leaks 2.8 times fewer malicious packets, while balancing the servers as well as the rules. Its remaining losses are concentrated in waves 9 and 10. All plots and tables: [`evaluate.ipynb`](evaluate.ipynb), [`figures/`](figures/), [`report/slides.pdf`](report/slides.pdf).

## Project structure

```
pyproject.toml, uv.lock         uv project: dependencies with exact versions (uv sync)
play.py                         a human plays the game (interactive mode); --baseline logs human scores
train.py                        trains MaskablePPO in the headless game (parallel environments)
test.py                         evaluates the RL, rule-based and random agents on the same 500 seeds
observe.py                      watches one game played by an agent (rl, rule or random)
evaluate.ipynb                  plots and tables of the training and the evaluation
tools/ablations.py              what each game mechanic is worth (rule-based agent, one rule off at a time)
src/packet_router_rl/
  game/                         rules engine, no pygame (headless mode)
    config.py                   every tunable number of the game
    topology.py                 the fixed network: 3 entries, 6 routers, 3 servers + quarantine, 17 links
    spawner.py                  seeded wave traffic and DDoS bursts
    engine.py                   Game: reset / select / toggle / purge / step
    actions.py                  the 21 discrete actions shared by human play and the agents, and their mask
    entities.py, events.py      packets, links, routers, servers; scored events
    headless.py                 play many games without a window
  render/                       pygame view: layout, theme, shapes, renderer, menus, sound, window, attract demo
  env/router_env.py             Gymnasium environment: Dict observation, Discrete(21) with action masks, reward
  agents/rule_based.py          rule-based baseline agent
  models/feature_extractor.py   custom policy network (weight-sharing encoders for links, routers, servers)
  utils/callbacks.py            logs the total reward of every training episode (TensorBoard + CSV)
  utils/evaluation.py           plays the evaluation games, metrics, summary, Mann-Whitney tests
  utils/human_log.py            human baseline log (play.py --baseline)
tests/                          pytest suite: engine rules, spawner, firewall, environment, agents, network,
                                training, evaluation, render and play smoke tests
docs/GAME_PLAN.md               design decisions, tick order, balance results and ablations
report/slides.tex, slides.pdf   the report (slides)
```

### Where the outputs go

| What | Where | In git |
|---|---|---|
| Final model (loaded by `test.py` and `observe.py`) | `models/best_model.zip` | yes |
| Models of each run (best on validation, last) | `models/<run>/best_model.zip`, `final_model.zip` | no |
| Checkpoints every 1M steps | `models/checkpoints/<run>/` | no |
| Training logs: total reward per episode (CSV), validation results, run arguments | `logs/<run>/episodes.csv`, `evaluations.npz`, `config.json` | copy in `results/training/<run>/` |
| TensorBoard: total reward per episode + rolling mean (100) | `logs/<run>/episodes/` | copy in `results/training/<run>/episodes/` |
| TensorBoard: SB3 curves (losses, entropy, `rollout/ep_rew_mean`) | `logs/tensorboard/<run>_1/` | copy in `results/training/<run>/tensorboard/` |
| Evaluation: one row per game / per agent / significance tests | `results/evaluation.csv`, `summary.csv`, `stats.csv` | yes |
| Human baseline games (optional, via `play.py --baseline`) | `results/human_scores.csv` | if recorded |
| Ablations | `results/ablations.csv` | yes |
| Figures | `figures/*.png` (written by `evaluate.ipynb`) | yes |
| Tables of the slides | `report/tables/summary.tex`, `stats.tex` (written by `evaluate.ipynb`) | yes |
| Slides | `report/slides.tex` → `report/slides.pdf` | yes |

## Working environment

| | |
|---|---|
| Machine | Lenovo ThinkPad T14s Gen 3 (AMD) |
| CPU | AMD Ryzen 5 PRO 6650U, 6 cores / 12 threads (training uses 8 environment processes) |
| RAM | 16 GB (14.8 GB usable) |
| GPU | none used: integrated AMD Radeon graphics, training runs on the CPU |
| OS | Windows 11 Pro |
| Python, uv | Python 3.12.16, uv 0.13.9 |

Main packages (`uv pip list`): torch 2.15.0, stable-baselines3 2.9.2, sb3-contrib 2.9.2 (MaskablePPO), gymnasium 1.4.0, pygame 2.6.1, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, matplotlib 3.11.2, tensorboard 2.21.0; for the notebook and tests: jupyter 1.1.1, ipykernel 7.4.0, nbconvert 7.17.2, pytest 9.2.0.

## References

- *Pipe Mania* (The Assembly Line, 1989): routing a flow through pieces under time pressure.
- The tower-defense genre: waves of attackers of rising difficulty against a fixed layout.
- J. Boyan, M. Littman. *Packet routing in dynamically changing networks: a reinforcement learning approach* (Q-routing). NeurIPS 1994.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017.
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016.
- S. Huang, S. Ontañón. *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*. FLAIRS 2022.
- A. Y. Ng, D. Harada, S. Russell. *Policy invariance under reward transformations: theory and application to reward shaping*. ICML 1999.
- A. Raffin et al. *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. JMLR 22(268), 2021; sb3-contrib (MaskablePPO).
- M. Towers et al. *Gymnasium*. 2024; pygame (pygame.org).
- H. B. Mann, D. R. Whitney. *On a test of whether one of two random variables is stochastically larger than the other*. Annals of Mathematical Statistics, 1947.
