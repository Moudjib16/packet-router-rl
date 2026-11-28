# Packet Router: Cyber Defense

RLOC 2026/2027 project. A grid-based network-defense arcade game: green, yellow and red data packets flow from entry nodes through routers to servers.
The player toggles router gates to balance the load across servers, and fires firewall purges to destroy malicious packets.

Two original mechanics:
- **Server overheat:** a server whose buffer fills up crashes for 5 s.
- **Thermal cooldown:** each purge heats the neighbouring routers and slows good traffic down.

We train a **MaskablePPO** agent with a custom weight-sharing network and compare it to a rule-based agent.

## Setup

```bash
uv sync
```

## Usage

| Command | What it does |
|---|---|
| `uv run play.py` | Play the game yourself (left-click a router = toggle gate, right-click = purge) |
| `uv run train.py` | Train the RL agent (headless) → `models/`, `logs/tensorboard/` |
| `uv run tensorboard --logdir logs/tensorboard` | Watch training curves |
| `uv run test.py` | Evaluate the RL vs rule-based agent → `results/evaluation.csv` |
| `uv run observe.py --agent rl --seed 0` | Watch one game played by an agent (`rl` or `rule`) |
| `uv run jupyter notebook evaluate.ipynb` | Plots and tables |

*(Status: scaffolding only. The game and scripts are not written yet.)*
