"""Watch one game played by the trained RL agent or the rule-based agent.

    uv run observe.py --agent rl --seed 0
    uv run observe.py --agent rule --seed 0 --speed 2
    uv run observe.py --agent rl --model models/best_model.zip --seed 42

The agent decides every 2 ticks exactly as in the environment (the action is
applied, then 2 ticks run); the window steps tick by tick so packets glide.
The HUD shows who is playing and the agent's last action.

Controls: Space pause, Up / Down speed, R restart the same seed, M mute, Esc quit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pygame

from packet_router_rl.env import RouterEnv
from packet_router_rl.game import NOOP, apply_index, describe
from packet_router_rl.render import Renderer, Sfx, Window
from packet_router_rl.utils.evaluation import make_agent

ROOT = Path(__file__).resolve().parent
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
LABELS = {"rl": "RL", "rule": "RULE", "random": "RANDOM"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Watch one game played by an agent.")
    p.add_argument("--agent", choices=("rl", "rule", "random"), default="rl")
    p.add_argument("--model", type=Path, default=ROOT / "models" / "best_model.zip")
    p.add_argument("--seed", type=int, default=0, help="traffic seed (evaluation seeds are 0-499)")
    p.add_argument("--speed", type=float, default=1.0, choices=SPEEDS)
    p.add_argument("--mute", action="store_true")
    p.add_argument("--frames", type=int, default=0, help="quit after N frames (0 = run until closed)")
    p.add_argument("--shot", type=Path, help="save the last frame to this PNG")
    return p.parse_args(argv)


class Observer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.window = Window("Packet Router: Cyber Defense (observe)")
        self.env = RouterEnv()
        self.agent = make_agent(args.agent, args.model if args.agent == "rl" else None)
        self.renderer = Renderer(self.env.game, sfx=Sfx(muted=args.mute), shake=0.5)
        self.speed_index = SPEEDS.index(args.speed)
        self.paused = False
        self.restart()

    def restart(self) -> None:
        self.env.reset(options={"game_seed": self.args.seed})
        self.renderer.attach(self.env.game)
        self.accumulator = 0.0
        self.last_action = NOOP
        self._label()
        pygame.display.set_caption(f"Packet Router: observe {self.args.agent} (seed {self.args.seed})")

    def _label(self) -> None:
        self.renderer.mode_label = f"{LABELS[self.args.agent]}: {describe(self.last_action)}"

    def decide(self, now: float) -> None:
        """The agent's decision, applied before the tick like ``env.step`` does."""
        env = self.env
        env.last_obs = env.observation()
        self.last_action = self.agent.act(env)
        if env.action_masks()[self.last_action]:
            apply_index(env.game, self.last_action)
        self.renderer.sync(now)
        self._label()

    def advance(self, dt: float, now: float) -> None:
        game = self.env.game
        if self.paused or game.done:
            return
        tick_seconds = game.config.tick_seconds
        self.accumulator += dt * SPEEDS[self.speed_index]
        steps = 0
        while self.accumulator >= tick_seconds and not game.done and steps < 16:
            if game.tick % self.env.decision_ticks == 0:
                self.decide(now)
            self.renderer.on_tick(game.step(), now)
            self.accumulator -= tick_seconds
            steps += 1

    def on_key(self, key: int) -> bool:
        if key == pygame.K_ESCAPE:
            return False
        if key in (pygame.K_SPACE, pygame.K_p):
            self.paused = not self.paused
        elif key == pygame.K_UP:
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
        elif key == pygame.K_DOWN:
            self.speed_index = max(0, self.speed_index - 1)
        elif key == pygame.K_r:
            self.restart()
        elif key == pygame.K_m and self.renderer.sfx is not None:
            self.renderer.sfx.toggle_mute()
        return True

    def run(self) -> None:
        clock = pygame.time.Clock()
        self.renderer.end_hint = "R: watch again     Esc: quit"
        frame, running = 0, True
        while running:
            dt = min(clock.tick(60) / 1000.0, 0.25)
            now = pygame.time.get_ticks() / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
                    self.window.handle_resize()
                elif event.type == pygame.KEYDOWN:
                    running = self.on_key(event.key) and running
            self.advance(dt, now)
            game = self.env.game
            alpha = 0.0 if game.done else min(1.0, self.accumulator / game.config.tick_seconds)
            self.renderer.draw(self.window.canvas, alpha, now, paused=self.paused, speed=SPEEDS[self.speed_index])
            self.window.present(self.renderer.shake)
            frame += 1
            if self.args.frames and frame >= self.args.frames:
                if self.args.shot:
                    pygame.image.save(self.window.canvas, str(self.args.shot))
                running = False
        pygame.quit()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.agent == "rl" and not args.model.exists():
        raise SystemExit(f"no model at {args.model}: train one with train.py, or use --agent rule")
    Observer(args).run()


if __name__ == "__main__":
    main()
