#!/usr/bin/env python3
"""Replay visualizer for space_miners_hard."""

import json
import sys
import pygame

# Colors
WHITE = (255, 255, 255)
GRAY = (160, 160, 160)
DARK_GRAY = (80, 80, 80)
PLAYER_COLORS = [(80, 140, 255), (255, 90, 90)]
PLAYER_BASE_COLORS = [(20, 50, 120), (120, 30, 30)]
ASTEROID_COLOR = (180, 160, 120)
ASTEROID_OUTLINE = (220, 200, 150)
BG_COLOR = (5, 5, 20)
HUD_COLOR = (200, 200, 200)
HINT_COLOR = (80, 80, 80)
UPGRADE_COLORS = {
    "max_speed": (100, 220, 255),
    "max_accel": (255, 200, 80),
    "push_force": (255, 120, 120),
    "energy_efficiency": (120, 255, 120),
}
UPGRADE_SHORT = {
    "max_speed": "SPD",
    "max_accel": "ACC",
    "push_force": "PSH",
    "energy_efficiency": "EFF",
}

# Game constants (mirrors state.py)
GAME_WIDTH = 1280
GAME_HEIGHT = 800
SHIP_RADIUS = 15
ASTEROID_RADIUS = {"small": 5, "medium": 10, "large": 20}
BASE_COLLECTION_RADIUS = 100
PUSH_RANGE_EDGE = 50  # edge-to-edge push range

PUSH_RING_COLORS = [(120, 200, 255), (255, 160, 80)]  # per-player push ring color


def flip_y(y):
    return GAME_HEIGHT - y


def load_replay(path):
    with open(path) as f:
        data = json.load(f)
    # Frame 0 = initial state, then one state per tick
    frames = [data["initialState"]] + [entry["state"] for entry in data["replayData"]]
    # Build push lookup per frame: list of dicts {(player_idx, ship_id): bool}
    # Also track upgrade commands per frame
    # Frame 0 has no preceding actions
    push_states = [{}]
    upgrade_states = [{}]
    for entry in data["replayData"]:
        pstate = {}
        ustate = {}
        for pi, player_actions in enumerate(entry.get("actions", [])):
            if player_actions is None:
                continue
            for cmd in player_actions.get("commands", []):
                if cmd.get("push", False):
                    pstate[(pi, cmd["ship_id"])] = True
                if "upgrade" in cmd and cmd["upgrade"]:
                    ustate[(pi, cmd["ship_id"])] = cmd["upgrade"]
        push_states.append(pstate)
        upgrade_states.append(ustate)
    return frames, push_states, upgrade_states


def load_mpc_debug(path="/tmp/mpc_debug.jsonl"):
    """Load MPC debug trajectories, keyed by (tick, ship_id)."""
    debug = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                key = (entry["tick"], entry["ship"])
                debug[key] = entry
    except FileNotFoundError:
        pass
    except json.JSONDecodeError:
        pass  # skip corrupted lines
    return debug


def draw_stars(screen, stars):
    for x, y, b in stars:
        screen.set_at((x, y), (b, b, b))


def draw_frame(screen, frame, push_state, upgrade_state, frame_idx, total_frames, fps, font, small_font, stars, mpc_debug=None, debug_player=0, all_frames=None):
    screen.fill(BG_COLOR)
    draw_stars(screen, stars)

    players = frame["players"]
    asteroids = frame["asteroids"]
    tick = frame["tick"]

    # Base zones (dashed circle effect via arc segments)
    for i, player in enumerate(players):
        base_x = 0 if i == 0 else GAME_WIDTH
        base_y = flip_y(GAME_HEIGHT // 2)
        pygame.draw.circle(screen, PLAYER_BASE_COLORS[i], (base_x, base_y), BASE_COLLECTION_RADIUS, 1)

    # Asteroids
    for asteroid in asteroids:
        x = int(asteroid["position"]["x"])
        y = int(flip_y(asteroid["position"]["y"]))
        r = ASTEROID_RADIUS[asteroid["size"]]
        pygame.draw.circle(screen, ASTEROID_COLOR, (x, y), r)
        pygame.draw.circle(screen, ASTEROID_OUTLINE, (x, y), r, 1)

    # Ships
    for i, player in enumerate(players):
        color = PLAYER_COLORS[i]
        ring_color = PUSH_RING_COLORS[i]
        for ship in player["ships"]:
            x = int(ship["position"]["x"])
            y = int(flip_y(ship["position"]["y"]))
            # Push range ring (drawn behind ship so ship renders on top)
            if push_state.get((i, ship["id"]), False):
                r = PUSH_RANGE_EDGE + SHIP_RADIUS  # center-to-center for a 0-radius target
                push_surf = pygame.Surface((r * 2 + 4, r * 2 + 4), pygame.SRCALPHA)
                pygame.draw.circle(push_surf, (*ring_color, 160), (r + 2, r + 2), r, 2)
                screen.blit(push_surf, (x - r - 2, y - r - 2))
            pygame.draw.circle(screen, color, (x, y), SHIP_RADIUS)
            pygame.draw.circle(screen, WHITE, (x, y), SHIP_RADIUS, 1)
            label = small_font.render(str(ship["id"]), True, WHITE)
            screen.blit(label, (x - label.get_width() // 2, y - label.get_height() // 2))
            # Energy bar below ship
            if "energy" in ship:
                energy = ship["energy"]
                bar_w, bar_h = 30, 4
                bx = x - bar_w // 2
                by = y + SHIP_RADIUS + 3
                # Color: green->yellow->red
                frac = max(0.0, min(1.0, energy / 100.0))
                if frac > 0.5:
                    r_c = int(255 * (1 - frac) * 2)
                    g_c = 255
                else:
                    r_c = 255
                    g_c = int(255 * frac * 2)
                pygame.draw.rect(screen, DARK_GRAY, (bx, by, bar_w, bar_h))
                pygame.draw.rect(screen, (r_c, g_c, 0), (bx, by, int(bar_w * frac), bar_h))

            # Upgrade indicators above ship
            if "upgrades" in ship:
                upgs = ship["upgrades"]
                icons = []
                for utype, short in UPGRADE_SHORT.items():
                    lvl = upgs.get(utype, 0)
                    if lvl > 0:
                        icons.append((short, lvl, UPGRADE_COLORS[utype]))
                if icons:
                    uy = y - SHIP_RADIUS - 12
                    total_w = sum(small_font.size(f"{s}{l}")[0] + 4 for s, l, _ in icons)
                    ux = x - total_w // 2
                    for short, lvl, ucol in icons:
                        txt = f"{short}{lvl}"
                        surf = small_font.render(txt, True, ucol)
                        screen.blit(surf, (ux, uy))
                        ux += surf.get_width() + 4

            # Upgrade purchase flash
            if upgrade_state.get((i, ship["id"])):
                utype = upgrade_state[(i, ship["id"])]
                ucol = UPGRADE_COLORS.get(utype, WHITE)
                # Draw a bright ring around ship
                pygame.draw.circle(screen, ucol, (x, y), SHIP_RADIUS + 6, 2)

    # MPC predicted trajectories + real future trajectories
    if mpc_debug and all_frames:
        tick = frame["tick"] + 1  # strategy tick_num = frame tick + 1
        for ship in players[debug_player]["ships"]:
            key = (tick, ship["id"])
            if key in mpc_debug:
                entry = mpc_debug[key]
                n_fixed = entry.get("n_fixed", 0)
                ast_id = entry.get("ast", -1)
                horizon = 25
                # Draw predicted ship trajectory (green)
                pts = entry.get("ship_pts", [])
                for i in range(len(pts) - 1):
                    x1, y1 = int(pts[i][0]), int(flip_y(pts[i][1]))
                    x2, y2 = int(pts[i + 1][0]), int(flip_y(pts[i + 1][1]))
                    color = (0, 255, 100) if i < n_fixed else (0, 120, 50)
                    pygame.draw.line(screen, color, (x1, y1), (x2, y2), 1)
                    if i % 3 == 0:
                        pygame.draw.circle(screen, color, (x2, y2), 2)
                # Draw predicted asteroid trajectory (yellow)
                apt = entry.get("ast_pts", [])
                for i in range(len(apt) - 1):
                    x1, y1 = int(apt[i][0]), int(flip_y(apt[i][1]))
                    x2, y2 = int(apt[i + 1][0]), int(flip_y(apt[i + 1][1]))
                    color = (255, 200, 0) if i < n_fixed else (120, 90, 0)
                    pygame.draw.line(screen, color, (x1, y1), (x2, y2), 1)
                # Draw real future ship trajectory (cyan)
                for i in range(min(horizon, len(all_frames) - frame_idx - 1)):
                    fi = frame_idx + i
                    s1 = next((s for s in all_frames[fi]["players"][debug_player]["ships"] if s["id"] == ship["id"]), None)
                    s2 = next((s for s in all_frames[fi + 1]["players"][debug_player]["ships"] if s["id"] == ship["id"]), None)
                    if s1 and s2:
                        x1, y1 = int(s1["position"]["x"]), int(flip_y(s1["position"]["y"]))
                        x2, y2 = int(s2["position"]["x"]), int(flip_y(s2["position"]["y"]))
                        pygame.draw.line(screen, (0, 200, 255), (x1, y1), (x2, y2), 1)
                        if i % 3 == 0:
                            pygame.draw.circle(screen, (0, 200, 255), (x2, y2), 2)
                # Draw real future asteroid trajectory (magenta)
                if ast_id >= 0:
                    for i in range(min(horizon, len(all_frames) - frame_idx - 1)):
                        fi = frame_idx + i
                        a1 = next((a for a in all_frames[fi]["asteroids"] if a["id"] == ast_id), None)
                        a2 = next((a for a in all_frames[fi + 1]["asteroids"] if a["id"] == ast_id), None)
                        if a1 and a2:
                            x1, y1 = int(a1["position"]["x"]), int(flip_y(a1["position"]["y"]))
                            x2, y2 = int(a2["position"]["x"]), int(flip_y(a2["position"]["y"]))
                            pygame.draw.line(screen, (255, 80, 255), (x1, y1), (x2, y2), 1)
                        else:
                            break
                # Draw enemy trajectories: real first (red), then predicted on top (orange)
                enemy_pts_list = entry.get("enemy_pts", [])
                enemy_ids = entry.get("enemy_ids", [])
                opp_player = 1 - debug_player
                for ei, epts in enumerate(enemy_pts_list):
                    # Real future enemy trajectory (red, thin)
                    if ei < len(enemy_ids) and enemy_ids[ei] >= 0:
                        eid = enemy_ids[ei]
                        for i in range(min(horizon, len(all_frames) - frame_idx - 1)):
                            fi = frame_idx + i
                            e1 = next((s for s in all_frames[fi]["players"][opp_player]["ships"] if s["id"] == eid), None)
                            e2 = next((s for s in all_frames[fi + 1]["players"][opp_player]["ships"] if s["id"] == eid), None)
                            if e1 and e2:
                                x1, y1 = int(e1["position"]["x"]), int(flip_y(e1["position"]["y"]))
                                x2, y2 = int(e2["position"]["x"]), int(flip_y(e2["position"]["y"]))
                                pygame.draw.line(screen, (255, 50, 50), (x1, y1), (x2, y2), 1)
                                if i % 3 == 0:
                                    pygame.draw.circle(screen, (255, 50, 50), (x2, y2), 2)
                            else:
                                break
                    # Predicted enemy trajectory (bright orange, thicker so visible over red)
                    for i in range(len(epts) - 1):
                        x1, y1 = int(epts[i][0]), int(flip_y(epts[i][1]))
                        x2, y2 = int(epts[i + 1][0]), int(flip_y(epts[i + 1][1]))
                        pygame.draw.line(screen, (255, 165, 0), (x1, y1), (x2, y2), 2)
                        if i % 3 == 0:
                            pygame.draw.circle(screen, (255, 165, 0), (x2, y2), 3)

    # Scores (top-left and top-right)
    for i, player in enumerate(players):
        score_surf = font.render(f"P{i}  {player['score']}", True, PLAYER_COLORS[i])
        x = 12 if i == 0 else GAME_WIDTH - score_surf.get_width() - 12
        screen.blit(score_surf, (x, 12))

        # Aggregate upgrade levels per player
        total_upg = {"max_speed": 0, "max_accel": 0, "push_force": 0, "energy_efficiency": 0}
        for ship in player["ships"]:
            if "upgrades" in ship:
                for k in total_upg:
                    total_upg[k] += ship["upgrades"].get(k, 0)
        upg_parts = []
        for utype, short in UPGRADE_SHORT.items():
            if total_upg[utype] > 0:
                upg_parts.append((f"{short}:{total_upg[utype]}", UPGRADE_COLORS[utype]))
        if upg_parts:
            uy = 36
            ux = 12 if i == 0 else GAME_WIDTH - 12
            for txt, ucol in (upg_parts if i == 0 else reversed(upg_parts)):
                surf = small_font.render(txt, True, ucol)
                if i == 1:
                    ux -= surf.get_width()
                screen.blit(surf, (ux, uy))
                if i == 0:
                    ux += surf.get_width() + 6
                else:
                    ux -= 6

    # Tick + frame progress (top-center)
    tick_surf = font.render(f"Tick {tick}", True, HUD_COLOR)
    screen.blit(tick_surf, (GAME_WIDTH // 2 - tick_surf.get_width() // 2, 12))

    # Progress bar
    bar_w = 600
    bar_h = 6
    bar_x = GAME_WIDTH // 2 - bar_w // 2
    bar_y = GAME_HEIGHT - 30
    pygame.draw.rect(screen, DARK_GRAY, (bar_x, bar_y, bar_w, bar_h))
    fill_w = int(bar_w * frame_idx / max(total_frames - 1, 1))
    pygame.draw.rect(screen, GRAY, (bar_x, bar_y, fill_w, bar_h))

    # Controls hint
    hint = small_font.render(
        f"SPACE: pause  ←→/F/B: step  ↑↓: speed ({fps}fps)  R: restart  ESC: quit",
        True,
        HINT_COLOR,
    )
    screen.blit(hint, (GAME_WIDTH // 2 - hint.get_width() // 2, GAME_HEIGHT - 18))

    pygame.display.flip()


def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python -m scripts.visualize <replay_file>")
        sys.exit(1)

    frames, push_states, upgrade_states = load_replay(sys.argv[1])
    total_frames = len(frames)
    mpc_debug = load_mpc_debug(sys.argv[2]) if len(sys.argv) > 2 else {}

    pygame.init()
    screen = pygame.display.set_mode((GAME_WIDTH, GAME_HEIGHT))
    pygame.display.set_caption("Space Miners Hard — Replay Visualizer")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 30)
    small_font = pygame.font.SysFont(None, 18)

    # Static star field
    import random
    stars = [(random.randint(0, GAME_WIDTH - 1), random.randint(0, GAME_HEIGHT - 1), random.randint(40, 120))
             for _ in range(200)]

    frame_idx = 0
    playing = False
    fps = 60
    # For held arrow keys: accumulate time and step at a fixed rate
    HOLD_STEP_INTERVAL = 0.05  # seconds between steps when holding
    hold_accum = 0.0

    running = True
    while running:
        dt = clock.get_time() / 1000.0  # seconds since last tick

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    playing = not playing
                elif event.key in (pygame.K_RIGHT, pygame.K_f):
                    frame_idx = min(frame_idx + 1, total_frames - 1)
                elif event.key in (pygame.K_LEFT, pygame.K_b):
                    frame_idx = max(frame_idx - 1, 0)
                elif event.key == pygame.K_UP:
                    fps = min(fps + 10, 200)
                elif event.key == pygame.K_DOWN:
                    fps = max(fps - 10, 5)
                elif event.key == pygame.K_r:
                    frame_idx = 0
                    playing = False
                elif event.key == pygame.K_ESCAPE:
                    running = False

        # Held arrow keys for continuous scrubbing
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT] or keys[pygame.K_RIGHT]:
            hold_accum += dt
            while hold_accum >= HOLD_STEP_INTERVAL:
                hold_accum -= HOLD_STEP_INTERVAL
                if keys[pygame.K_RIGHT]:
                    frame_idx = min(frame_idx + 1, total_frames - 1)
                else:
                    frame_idx = max(frame_idx - 1, 0)
        else:
            hold_accum = 0.0

        if playing:
            frame_idx += 1
            if frame_idx >= total_frames:
                frame_idx = total_frames - 1
                playing = False

        draw_frame(screen, frames[frame_idx], push_states[frame_idx], upgrade_states[frame_idx], frame_idx, total_frames, fps, font, small_font, stars, mpc_debug, all_frames=frames)
        clock.tick(fps)

    pygame.quit()


if __name__ == "__main__":
    main()
