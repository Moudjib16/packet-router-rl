"""Play Packet Router: Cyber Defense yourself (interactive mode).

    uv run play.py                 # random traffic seed
    uv run play.py --seed 42       # replayable traffic
    uv run play.py --speed 0.5     # start slower
    uv run play.py --mute          # start with sound off
    uv run play.py --no-shake      # no screen shake

Controls
    Left-click a router  / 1-6           toggle its gate
    Right-click a router / Shift + 1-6   purge (firewall)
    Space or P                           pause / resume (you can still act while paused)
    Up / Down                            game speed
    M                                    mute / unmute sound
    H                                    help
    R                                    replay the same seed
    N                                    new game with a new seed
    Esc                                  close help / quit

Number keys are read by physical position, so they also work on AZERTY keyboards.
"""

from __future__ import annotations

import argparse
import random

import pygame

from packet_router_rl.game import Game, GameConfig
from packet_router_rl.render import Renderer, Sfx, Window

SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
MAX_TICKS_PER_FRAME = 8

# Physical number-row keys (layout independent) and keypad keys -> router index.
ROUTER_SCANCODES = {getattr(pygame, f"KSCAN_{i}"): i - 1 for i in range(1, 7)}
ROUTER_KEYPAD = {getattr(pygame, f"K_KP{i}"): i - 1 for i in range(1, 7)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Packet Router: Cyber Defense.")
    parser.add_argument("--seed", type=int, default=None, help="traffic seed (random if omitted)")
    parser.add_argument("--speed", type=float, default=1.0, choices=SPEEDS, help="starting game speed")
    parser.add_argument("--mute", action="store_true", help="start with sound off (M toggles it)")
    parser.add_argument("--no-shake", action="store_true", help="turn screen shake off")
    return parser.parse_args(argv)


class PlaySession:
    def __init__(self, seed: int | None, speed: float, mute: bool = False, shake: bool = True) -> None:
        self.window = Window("Packet Router: Cyber Defense")
        self.sfx = Sfx(muted=mute)
        self.config = GameConfig()
        self.game = Game(self.config, seed=self._seed_or_random(seed))
        self.renderer = Renderer(self.game, sfx=self.sfx, shake=1.0 if shake else 0.0)
        self.speed_index = SPEEDS.index(speed)
        self.paused = False
        self.show_help = True  # start on the help screen
        self.accumulator = 0.0
        self.running = True

    @staticmethod
    def _seed_or_random(seed: int | None) -> int:
        return seed if seed is not None else random.randrange(1_000_000)

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_index]

    def restart(self, seed: int | None) -> None:
        self.game.reset(self._seed_or_random(seed))
        self.renderer.attach(self.game)
        self.accumulator = 0.0
        self.paused = False
        pygame.display.set_caption(f"Packet Router: Cyber Defense (seed {self.game.seed})")

    # ------------------------------------------------------------------ input
    def act(self, router: int, purge: bool) -> None:
        if purge:
            if not self.game.purge(router) and not self.game.done:
                self.renderer.deny(router, pygame.time.get_ticks() / 1000.0)
        else:
            self.game.toggle(router)

    def on_key(self, event: pygame.event.Event) -> None:
        key = event.key
        if key == pygame.K_m:
            self.sfx.toggle_mute()
            return
        if self.show_help:
            if key in (pygame.K_SPACE, pygame.K_h, pygame.K_RETURN, pygame.K_ESCAPE, pygame.K_p):
                self.show_help = False
            return
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_h:
            self.show_help = True
        elif key == pygame.K_r:
            self.restart(self.game.seed)
        elif key == pygame.K_n:
            self.restart(None)
        elif self.game.done:
            return
        elif key in (pygame.K_SPACE, pygame.K_p):
            self.paused = not self.paused
        elif key == pygame.K_UP:
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
        elif key == pygame.K_DOWN:
            self.speed_index = max(0, self.speed_index - 1)
        else:
            router = ROUTER_SCANCODES.get(getattr(event, "scancode", None), ROUTER_KEYPAD.get(key))
            if router is not None:
                self.act(router, purge=bool(event.mod & pygame.KMOD_SHIFT))

    def on_click(self, event: pygame.event.Event) -> None:
        if self.show_help:
            self.show_help = False
            return
        if self.game.done or event.button not in (1, 3):
            return
        router = self.renderer.router_at(self.window.to_canvas(event.pos))
        if router is not None:
            self.act(router, purge=event.button == 3)

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
                self.window.handle_resize()
            elif event.type == pygame.WINDOWFOCUSLOST and not self.game.done:
                self.paused = True
            elif event.type == pygame.KEYDOWN:
                self.on_key(event)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self.on_click(event)

    # ------------------------------------------------------------------- loop
    def advance(self, dt: float, now: float) -> None:
        if self.paused or self.show_help or self.game.done:
            return
        tick_seconds = self.config.tick_seconds
        self.accumulator += dt * self.speed
        steps = 0
        while self.accumulator >= tick_seconds and not self.game.done:
            self.renderer.on_tick(self.game.step(), now)
            self.accumulator -= tick_seconds
            steps += 1
            if steps == MAX_TICKS_PER_FRAME:  # the machine is too slow: drop time, not frames
                self.accumulator = 0.0
                break

    def run(self) -> None:
        clock = pygame.time.Clock()
        pygame.display.set_caption(f"Packet Router: Cyber Defense (seed {self.game.seed})")
        while self.running:
            dt = min(clock.tick(60) / 1000.0, 0.25)
            now = pygame.time.get_ticks() / 1000.0
            self.handle_events()
            self.renderer.sync(now)
            self.advance(dt, now)

            hover = None
            if not self.show_help and pygame.mouse.get_focused():
                hover = self.renderer.router_at(self.window.to_canvas(pygame.mouse.get_pos()))
            alpha = 0.0 if self.game.done else min(1.0, self.accumulator / self.config.tick_seconds)
            self.renderer.draw(
                self.window.canvas,
                alpha,
                now,
                paused=self.paused,
                speed=self.speed,
                hover=hover,
                show_help=self.show_help,
            )
            self.window.present(self.renderer.shake)
        pygame.quit()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    PlaySession(args.seed, args.speed, args.mute, not args.no_shake).run()


if __name__ == "__main__":
    main()
