"""Play Packet Router: Cyber Defense yourself (interactive mode).

    uv run play.py                 # title screen, random traffic seed
    uv run play.py --seed 42       # replayable traffic
    uv run play.py --speed 0.5     # start slower
    uv run play.py --mute          # start with sound off
    uv run play.py --no-shake      # no screen shake
    uv run play.py --baseline --player NAME
                                   # human baseline: seeds 0, 1, 2, ... at x1, logged to
                                   # results/human_scores.csv

Menus
    Up / Down (or W / S), mouse        choose
    Enter, Space or click              select
    Left / Right                       change a setting
    Esc                                back (quits from the title screen)

In game
    Left-click an output link            point its router's gate there
    Left-click a router  / 1-6           gate to the router's next output
    Right-click a router / Shift + 1-6   purge (firewall)
    Space or P                           quick pause (you can still act while paused)
    Esc                                  pause menu (resume, restart, main menu)
    Up / Down                            game speed
    M                                    mute / unmute sound
    H                                    help
    R                                    replay the same seed
    N                                    new game with a new seed

Number keys are read by physical position, so they also work on AZERTY keyboards.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pygame

from packet_router_rl.game import Game, GameConfig, Outcome
from packet_router_rl.utils.human_log import append_row, baseline_row
from packet_router_rl.render import (
    COUNTDOWN_SECONDS,
    COUNTDOWN_STEP,
    AttractMode,
    Menu,
    MenuItem,
    MenuView,
    Renderer,
    Sfx,
    Window,
)

TITLE = "Packet Router: Cyber Defense"
SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
MAX_TICKS_PER_FRAME = 8

# Physical number-row keys (layout independent) and keypad keys -> router index.
ROUTER_SCANCODES = {getattr(pygame, f"KSCAN_{i}"): i - 1 for i in range(1, 7)}
ROUTER_KEYPAD = {getattr(pygame, f"K_KP{i}"): i - 1 for i in range(1, 7)}

MENU_UP = (pygame.K_UP, pygame.K_w)
MENU_DOWN = (pygame.K_DOWN, pygame.K_s)
MENU_SELECT = (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)
HELP_CLOSE = (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE, pygame.K_h, pygame.K_p)

BASELINE_LOG = Path(__file__).resolve().parent / "results" / "human_scores.csv"

PROMPT_START = "Press Space or click to start"
PROMPT_BACK = "Press Esc, Space or click to go back"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Packet Router: Cyber Defense.")
    parser.add_argument("--seed", type=int, default=None, help="traffic seed (random if omitted)")
    parser.add_argument("--speed", type=float, default=1.0, choices=SPEEDS, help="starting game speed")
    parser.add_argument("--mute", action="store_true", help="start with sound off (M toggles it)")
    parser.add_argument("--no-shake", action="store_true", help="turn screen shake off")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="human baseline: seeds 0, 1, 2, ... (or from --seed), speed x1, no actions while paused, "
        "every game logged to results/human_scores.csv",
    )
    parser.add_argument("--player", default="anonymous", help="name written to the baseline log")
    return parser.parse_args(argv)


def _on_off(flag: bool) -> str:
    return "On" if flag else "Off"


class PlaySession:
    """Screens form a stack: only the top one takes input.

    The bottom of the stack is either ``"menu"`` (title screen, with the demo
    network behind it) or ``"game"``. ``"settings"``, ``"help"`` and ``"pause"``
    are pushed on top and popped to go back.
    """

    def __init__(
        self,
        seed: int | None,
        speed: float,
        mute: bool = False,
        shake: bool = True,
        baseline: bool = False,
        player: str = "anonymous",
        log_path: Path = BASELINE_LOG,
    ) -> None:
        self.window = Window(TITLE)
        self.sfx = Sfx(muted=mute)
        self.config = GameConfig()
        self.fixed_seed = seed
        self.game = Game(self.config, seed=self._seed_or_random(seed))
        self.renderer = Renderer(self.game, sfx=self.sfx, shake=1.0 if shake else 0.0)
        self.view = MenuView()
        self.attract = AttractMode()
        # Baseline mode: the same conditions as the agents' evaluation (seeds in
        # order from 0, real-time speed, no thinking time while paused).
        self.baseline = baseline
        self.player = player
        self.log_path = log_path
        self.next_seed = seed if seed is not None else 0
        self.logged = True  # the current game is already in the log (or was never started)
        self.actions_taken = 0
        self.hot_ticks = 0
        self.speed_index = SPEEDS.index(1.0 if baseline else speed)
        self.start_wave = 0  # practice: skip the first waves (never in baseline mode)
        self.paused = False
        self.accumulator = 0.0
        self.running = True
        self.now = 0.0

        self.countdown_left = 0.0  # seconds of "3, 2, 1" still to show
        self.needs_countdown = False  # set by a new game, consumed when the game screen is on top
        self.seen_help = False  # the first game of a session opens on the help panel
        self.result_recorded = False
        self.last_result: str | None = None

        self.main_menu = Menu(
            [
                MenuItem("play", "Play", "10 waves of rising traffic. Keep your integrity above zero."),
                MenuItem("howto", "How to play", "Packets, gates, purges, heat and quarantine on one page."),
                MenuItem("settings", "Settings", "Sound, screen shake, game speed and practice."),
                MenuItem("quit", "Quit", "Close the game."),
            ]
        )
        self.settings_menu = Menu(
            [
                MenuItem("sound", "Sound", "Sound effects (M in game).", value=""),
                MenuItem("shake", "Screen shake", "Shake on leaks, crashes and purges.", value=""),
                MenuItem("speed", "Game speed", "How fast time runs (Up / Down in game).", value=""),
                MenuItem("start_wave", "Start at wave", "Practice the later waves. Scores are not comparable.", value=""),
                MenuItem("back", "Back", "Return to the title screen."),
            ]
        )
        self.pause_menu = Menu(
            [
                MenuItem("resume", "Resume"),
                MenuItem("restart", "Restart (same traffic)"),
                MenuItem("new", "New game"),
                MenuItem("howto", "How to play"),
                MenuItem("menu", "Main menu"),
            ]
        )
        self._sync_settings()
        self.stack: list[str] = ["menu"]
        self.main_menu.open(0.0)
        pygame.display.set_caption(TITLE)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _seed_or_random(seed: int | None) -> int:
        return seed if seed is not None else random.randrange(1_000_000)

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_index]

    @property
    def top(self) -> str:
        return self.stack[-1]

    @property
    def in_game(self) -> bool:
        return self.stack[0] == "game"

    def _menu_for(self, screen: str) -> Menu | None:
        return {"menu": self.main_menu, "settings": self.settings_menu, "pause": self.pause_menu}.get(screen)

    def _sync_settings(self) -> None:
        self.settings_menu.item("sound").value = _on_off(not self.sfx.muted)
        self.settings_menu.item("shake").value = _on_off(self.renderer.shake_strength > 0)
        self.settings_menu.item("speed").value = "x1, locked" if self.baseline else f"x{self.speed:g}"
        self.settings_menu.item("start_wave").value = "1, locked" if self.baseline else str(self.start_wave + 1)

    def push(self, screen: str) -> None:
        self.stack.append(screen)
        menu = self._menu_for(screen)
        if menu is not None:
            menu.focus = 0
            menu.open(self.now)
        if screen == "help":
            self.renderer.help_prompt = PROMPT_BACK
            self.renderer.quick_help = False
            self.seen_help = True

    def pop(self) -> None:
        if len(self.stack) > 1:
            self.stack.pop()
            menu = self._menu_for(self.top)
            if menu is not None:
                menu.open(self.now)

    def go_to_menu(self) -> None:
        self.log_game()
        self.stack = ["menu"]
        self.main_menu.focus = 0
        self.main_menu.open(self.now)
        pygame.display.set_caption(TITLE)

    def log_game(self) -> None:
        """Baseline mode: write the current game to the log once (abandoned if unfinished)."""
        if not self.baseline or self.logged:
            return
        self.logged = True
        row = baseline_row(self.game, self.player, self.actions_taken, self.hot_ticks, abandoned=not self.game.done)
        append_row(self.log_path, row)

    def start_game(self, seed: int | None) -> None:
        """New game (``seed`` None = random), opening on help the first time, then 3, 2, 1.

        In baseline mode the seed always comes from the baseline sequence.
        """
        if self.baseline:
            self.log_game()
            seed = self.next_seed
            self.next_seed += 1
        self.game.reset(self._seed_or_random(seed), start_wave=0 if self.baseline else self.start_wave)
        self.renderer.attach(self.game)
        if self.baseline:
            self.renderer.mode_label = "BASELINE"
        else:
            self.renderer.mode_label = "PRACTICE" if self.start_wave else ""
        self.renderer.end_hint = (
            "R / N: next game     Esc: main menu" if self.baseline else "R: replay this seed     N: new game     Esc: main menu"
        )
        self.logged = False
        self.actions_taken = 0
        self.hot_ticks = 0
        self.accumulator = 0.0
        self.paused = False
        self.result_recorded = False
        self.countdown_left = 0.0
        self.needs_countdown = True
        self.stack = ["game"]
        if not self.seen_help:
            self.push("help")
            self.renderer.help_prompt = PROMPT_START
            self.renderer.quick_help = True  # short version; each wave teaches the rest
        pygame.display.set_caption(f"{TITLE} (seed {self.game.seed})")

    # ------------------------------------------------------------------ input
    def activate(self, key: str) -> None:
        """Run a menu item of the top screen."""
        self.sfx.play("ui_select", self.now)
        if self.top == "menu":
            if key == "play":
                self.start_game(self.fixed_seed)
            elif key == "howto":
                self.push("help")
            elif key == "settings":
                self.push("settings")
            elif key == "quit":
                self.quit()
        elif self.top == "settings":
            if key == "back":
                self.pop()
            else:
                self.change_setting(key, +1)
        elif self.top == "pause":
            if key == "resume":
                self.pop()
            elif key == "restart":
                self.start_game(self.game.seed)
            elif key == "new":
                self.start_game(None)
            elif key == "howto":
                self.push("help")
            elif key == "menu":
                self.go_to_menu()

    def change_setting(self, key: str, step: int) -> None:
        if key == "sound":
            self.sfx.toggle_mute()
        elif key == "shake":
            self.renderer.shake_strength = 0.0 if self.renderer.shake_strength > 0 else 1.0
        elif key == "speed":
            if self.baseline:
                return  # locked at x1
            self.speed_index = (self.speed_index + step) % len(SPEEDS)
        elif key == "start_wave":
            if self.baseline:
                return  # baseline games are always full games
            self.start_wave = (self.start_wave + step) % self.config.n_waves
        else:
            return
        self._sync_settings()

    def can_act(self) -> bool:
        """Baseline mode: no actions while paused, as the agent gets no thinking time."""
        return not (self.baseline and self.paused)

    def act(self, router: int, purge: bool) -> None:
        if not self.can_act():
            return
        if purge:
            if self.game.purge(router):
                self.actions_taken += 1
            elif not self.game.done:
                self.renderer.deny(router, self.now)
        elif self.game.toggle(router):
            self.actions_taken += 1

    def quit(self) -> None:
        self.log_game()
        self.running = False

    def on_key(self, event: pygame.event.Event) -> None:
        key = event.key
        if key == pygame.K_m:
            self.sfx.toggle_mute()
            self._sync_settings()
            return
        top = self.top
        if top == "help":
            if key in HELP_CLOSE:
                self.pop()
            return
        menu = self._menu_for(top)
        if menu is not None:
            self._on_menu_key(menu, event)
            return
        self._on_game_key(event)

    def _on_menu_key(self, menu: Menu, event: pygame.event.Event) -> None:
        key = event.key
        if key in MENU_UP:
            menu.move(-1)
            self.sfx.play("ui_move", self.now)
        elif key in MENU_DOWN:
            menu.move(+1)
            self.sfx.play("ui_move", self.now)
        elif key in MENU_SELECT:
            self.activate(menu.current.key)
        elif key in (pygame.K_LEFT, pygame.K_RIGHT) and menu.current.value is not None:
            self.change_setting(menu.current.key, -1 if key == pygame.K_LEFT else +1)
            self.sfx.play("ui_move", self.now)
        elif key == pygame.K_ESCAPE:
            if self.top == "menu":
                self.quit()
            else:
                self.pop()

    def _on_game_key(self, event: pygame.event.Event) -> None:
        key = event.key
        if key == pygame.K_ESCAPE:
            if self.game.done:
                self.go_to_menu()
            else:
                self.push("pause")
        elif key == pygame.K_h:
            self.push("help")
        elif key == pygame.K_r:
            self.start_game(self.game.seed)
        elif key == pygame.K_n:
            self.start_game(None)
        elif self.game.done:
            return
        elif key in (pygame.K_SPACE, pygame.K_p):
            self.paused = not self.paused
        elif key == pygame.K_UP and not self.baseline:
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
            self._sync_settings()
        elif key == pygame.K_DOWN and not self.baseline:
            self.speed_index = max(0, self.speed_index - 1)
            self._sync_settings()
        else:
            router = ROUTER_SCANCODES.get(getattr(event, "scancode", None), ROUTER_KEYPAD.get(key))
            if router is not None:
                self.act(router, purge=bool(event.mod & pygame.KMOD_SHIFT))

    def on_mouse_move(self, pos: tuple[int, int]) -> None:
        menu = self._menu_for(self.top)
        if menu is None:
            return
        index = menu.index_at(self.window.to_canvas(pos))
        if index is not None and index != menu.focus:
            menu.focus = index
            self.sfx.play("ui_move", self.now)

    def on_click(self, event: pygame.event.Event) -> None:
        top = self.top
        if top == "help":
            self.pop()
            return
        menu = self._menu_for(top)
        if menu is not None:
            index = menu.index_at(self.window.to_canvas(event.pos))
            if index is not None and event.button in (1, 3):
                menu.focus = index
                item = menu.current
                if item.value is not None and event.button == 3:
                    self.change_setting(item.key, -1)
                else:
                    self.activate(item.key)
            return
        if self.game.done or event.button not in (1, 3):
            return
        pos = self.window.to_canvas(event.pos)
        router = self.renderer.router_at(pos)
        if router is not None:
            self.act(router, purge=event.button == 3)
            return
        output = self.renderer.output_at(pos)
        if output is not None and event.button == 1 and self.can_act():
            if self.game.select(*output):
                self.actions_taken += 1

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
                self.window.handle_resize()
            elif event.type == pygame.WINDOWFOCUSLOST and self.top == "game" and not self.game.done:
                self.push("pause")
            elif event.type == pygame.KEYDOWN:
                self.on_key(event)
            elif event.type == pygame.MOUSEMOTION:
                self.on_mouse_move(event.pos)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self.on_click(event)

    # ------------------------------------------------------------------- loop
    def update(self, dt: float, now: float) -> None:
        self.now = now
        if not self.in_game:
            self.attract.update(dt, now)
            return
        self.renderer.sync(now)
        if self.top != "game":
            return
        if self.needs_countdown:
            self.needs_countdown = False
            self.countdown_left = COUNTDOWN_SECONDS
            self.sfx.play("count", now)
        if self.countdown_left > 0:
            before = math.ceil(self.countdown_left / COUNTDOWN_STEP)
            self.countdown_left = max(0.0, self.countdown_left - dt)
            after = math.ceil(self.countdown_left / COUNTDOWN_STEP)
            if after != before:
                self.sfx.play("count" if after > 0 else "go", now)
            return  # time starts after "1"
        self.advance(dt, now)

    def advance(self, dt: float, now: float) -> None:
        if self.paused or self.top != "game" or self.countdown_left > 0 or self.game.done:
            return
        tick_seconds = self.config.tick_seconds
        self.accumulator += dt * self.speed
        steps = 0
        while self.accumulator >= tick_seconds and not self.game.done:
            self.renderer.on_tick(self.game.step(), now)
            self.hot_ticks += sum(self.game.is_hot(r) for r in range(len(self.game.routers)))
            self.accumulator -= tick_seconds
            steps += 1
            if steps == MAX_TICKS_PER_FRAME:  # the machine is too slow: drop time, not frames
                self.accumulator = 0.0
                break
        if self.game.done and not self.result_recorded:
            self.result_recorded = True
            outcome = "secured" if self.game.outcome is Outcome.WON else "breached"
            self.last_result = f"{self.game.score} pts  ·  wave {self.game.wave + 1}  ·  {outcome}"
            if self.game.start_wave:
                self.last_result += "  (practice)"
            self.log_game()

    def draw(self, now: float, hover: int | None = None, hover_output: tuple[int, int] | None = None) -> None:
        canvas = self.window.canvas
        top = self.top
        if not self.in_game:
            self.attract.draw(canvas, now)
            if top == "menu":
                self.view.draw_title(canvas, self.main_menu, now, self.last_result)
            elif top == "settings":
                self.view.draw_settings(canvas, self.settings_menu, now)
            elif top == "help":
                self.view.draw_backdrop(canvas)
                self.renderer.draw_help(canvas)
            return
        alpha = 0.0 if self.game.done else min(1.0, self.accumulator / self.config.tick_seconds)
        self.renderer.draw(
            canvas,
            alpha,
            now,
            paused=self.paused or top == "pause",
            speed=self.speed,
            hover=hover if top == "game" else None,
            hover_output=hover_output if top == "game" else None,
            show_help=top == "help",
        )
        if top == "game":
            self.view.draw_countdown(canvas, self.countdown_left)
        elif top == "pause":
            g = self.game
            subtitle = f"Wave {g.wave + 1} / {g.config.n_waves}   ·   score {g.score}   ·   seed {g.seed}"
            self.view.draw_pause(canvas, self.pause_menu, now, subtitle)

    def _set_cursor(self, clickable: bool) -> None:
        """Hand cursor over routers and links, so it is clear what can be clicked."""
        if clickable == getattr(self, "_hand", False):
            return
        self._hand = clickable
        try:
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND if clickable else pygame.SYSTEM_CURSOR_ARROW)
        except pygame.error:
            pass  # no system cursors (e.g. dummy video driver)

    def run(self) -> None:
        clock = pygame.time.Clock()
        while self.running:
            dt = min(clock.tick(60) / 1000.0, 0.25)
            now = pygame.time.get_ticks() / 1000.0
            self.handle_events()
            self.update(dt, now)
            hover = hover_output = None
            if self.top == "game" and not self.game.done and pygame.mouse.get_focused():
                pos = self.window.to_canvas(pygame.mouse.get_pos())
                hover = self.renderer.router_at(pos)
                if hover is None:
                    hover_output = self.renderer.output_at(pos)
            self._set_cursor(hover is not None or hover_output is not None)
            self.draw(now, hover, hover_output)
            self.window.present(self.renderer.shake if self.in_game else (0, 0))
        self.log_game()  # closing the window mid-game still records it as abandoned
        pygame.quit()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    PlaySession(args.seed, args.speed, args.mute, not args.no_shake, args.baseline, args.player).run()


if __name__ == "__main__":
    main()
