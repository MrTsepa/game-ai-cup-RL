"""Visualize what the agent 'sees' in each observation mode."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(21, 8))

FIELD_W, FIELD_H = 1200, 800

def draw_field(ax, title, mode):
    ax.set_xlim(-50, FIELD_W + 50)
    ax.set_ylim(-50, FIELD_H + 50)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Field border
    ax.add_patch(plt.Rectangle((0, 0), FIELD_W, FIELD_H, fill=False, edgecolor='gray', lw=2))

    # Bases
    ax.add_patch(plt.Rectangle((0, 300), 40, 200, color='#2196F3', alpha=0.3))
    ax.text(20, 400, 'OUR\nBASE', ha='center', va='center', fontsize=7, color='#1565C0', fontweight='bold')
    ax.add_patch(plt.Rectangle((1160, 300), 40, 200, color='#f44336', alpha=0.3))
    ax.text(1180, 400, 'OPP\nBASE', ha='center', va='center', fontsize=7, color='#c62828', fontweight='bold')

    # Our ships
    ship_pos = [(400, 350), (300, 500), (500, 200)]
    ship_labels = ['ship₀\n(me)', 'ship₁', 'ship₂']
    for i, (sx, sy) in enumerate(ship_pos):
        color = '#1E88E5' if i == 0 else '#64B5F6'
        ax.plot(sx, sy, 'o', color=color, markersize=12, zorder=5)
        ax.annotate(ship_labels[i], (sx, sy), textcoords="offset points",
                   xytext=(0, 15), ha='center', fontsize=7, color=color, fontweight='bold')

        # Velocity arrow
        vx, vy = 60, 20
        if i == 1: vx, vy = -30, 40
        if i == 2: vx, vy = 50, -30
        ax.annotate('', xy=(sx + vx, sy + vy), xytext=(sx, sy),
                   arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    # Opponent ships
    opp_pos = [(800, 400), (900, 250), (850, 550)]
    for i, (ox, oy) in enumerate(opp_pos):
        ax.plot(ox, oy, 's', color='#e53935', markersize=10, zorder=5)
        ax.annotate(f'opp_{i}', (ox, oy), textcoords="offset points",
                   xytext=(0, 13), ha='center', fontsize=7, color='#e53935')

    # Asteroids
    ast_pos = [(350, 300), (600, 500), (200, 600), (700, 200), (500, 400)]
    ast_sizes = ['large', 'medium', 'small', 'large', 'medium']
    ast_radii = {'large': 18, 'medium': 13, 'small': 8}
    ast_colors = {'large': '#FF8F00', 'medium': '#FFA726', 'small': '#FFE0B2'}

    for i, ((ax_, ay), sz) in enumerate(zip(ast_pos, ast_sizes)):
        r = ast_radii[sz]
        circle = plt.Circle((ax_, ay), r, color=ast_colors[sz], zorder=4)
        ax.add_patch(circle)
        ax.plot(ax_, ay, '.', color='#E65100', markersize=3, zorder=5)

        # Velocity arrow for asteroid
        avx = -40 + i * 15
        avy = 10 - i * 8
        ax.annotate('', xy=(ax_ + avx, ay + avy), xytext=(ax_, ay),
                   arrowprops=dict(arrowstyle='->', color='#E65100', lw=1.2))

    # Mode-specific annotations
    if mode == 'default':
        _annotate_default(ax, ship_pos, opp_pos, ast_pos)
    elif mode == 'enriched':
        _annotate_enriched(ax, ship_pos, opp_pos, ast_pos)
    elif mode == 'ego':
        _annotate_ego(ax, ship_pos, opp_pos, ast_pos)

    ax.set_xticks([])
    ax.set_yticks([])


def _annotate_default(ax, ships, opps, asts):
    """Show what default obs encodes."""
    # Feature box
    box_text = (
        "FEATURES PER ENTITY:\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "Global: tick, score_diff\n"
        "My ship: x, y, vx, vy\n"
        "Friends: x, y, vx, vy  ×2\n"
        "Opps:    x, y, vx, vy  ×3\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "Asteroid (×20):\n"
        " exists, x, y, vx, vy, size\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "All coords ABSOLUTE\n"
        "normalized to [-1, 1]"
    )
    ax.text(FIELD_W - 10, 10, box_text, fontsize=7.5, fontfamily='monospace',
            va='bottom', ha='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Show absolute coordinate grid hints
    for x in [0, 300, 600, 900, 1200]:
        ax.axvline(x, color='gray', alpha=0.1, lw=0.5)
        ax.text(x, -20, f'{x/FIELD_W*2-1:.1f}', ha='center', fontsize=6, color='gray')
    for y in [0, 200, 400, 600, 800]:
        ax.axhline(y, color='gray', alpha=0.1, lw=0.5)
        ax.text(-30, y, f'{y/FIELD_H*2-1:.1f}', ha='center', fontsize=6, color='gray')


def _annotate_enriched(ax, ships, opps, asts):
    """Show enriched extra features."""
    box_text = (
        "FEATURES PER ENTITY:\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "Same as default, PLUS\n"
        "3 extra per asteroid:\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "Asteroid (×20):\n"
        " exists, x, y, vx, vy, size\n"
        " + am_closest_friendly\n"
        " + dist_to_my_base\n"
        " + baseward_speed\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "All coords ABSOLUTE"
    )
    ax.text(FIELD_W - 10, 10, box_text, fontsize=7.5, fontfamily='monospace',
            va='bottom', ha='right', bbox=dict(boxstyle='round', facecolor='#C8E6C9', alpha=0.8))

    # Draw dist_to_base lines
    base_x, base_y = 20, 400
    for i, (ax_, ay) in enumerate(asts[:3]):
        ax.plot([base_x, ax_], [base_y, ay], '--', color='#4CAF50', alpha=0.4, lw=1)
        mid_x, mid_y = (base_x + ax_) / 2, (base_y + ay) / 2
        dist = np.hypot(ax_ - base_x, ay - base_y)
        ax.text(mid_x, mid_y, f'd={dist/FIELD_W:.2f}', fontsize=6, color='#2E7D32',
               bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7))

    # Show am_closest flag
    me_x, me_y = ships[0]
    closest_idx = min(range(len(asts)), key=lambda i: np.hypot(asts[i][0] - me_x, asts[i][1] - me_y))
    ax_, ay = asts[closest_idx]
    ax.plot([me_x, ax_], [me_y, ay], '-', color='#1E88E5', alpha=0.5, lw=2)
    ax.text((me_x + ax_) / 2, (me_y + ay) / 2 + 15, 'am_closest=1', fontsize=6,
           color='#1565C0', fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7))

    # Baseward speed arrows
    for i, (ax_, ay) in enumerate(asts[:2]):
        ax.annotate('', xy=(ax_ - 50, ay), xytext=(ax_, ay),
                   arrowprops=dict(arrowstyle='->', color='#4CAF50', lw=2.5))
        ax.text(ax_ - 25, ay + 15, 'bw>0', fontsize=6, color='#2E7D32', fontweight='bold')


def _annotate_ego(ax, ships, opps, asts):
    """Show ego-centric issues."""
    me_x, me_y = ships[0]

    box_text = (
        "FEATURES PER ENTITY:\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "Global: tick, score_diff\n"
        "Self:   base_dir, my_vel\n"
        "Friends: dx,dy,dvx,dvy ×2\n"
        "Opps:    dx,dy,dvx,dvy ×3\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "Asteroid (×20):\n"
        " ⚠ NO exists flag!\n"
        " dx, dy, dist (=√dx²+dy²)\n"
        " rel_vx, rel_vy\n"
        " size\n"
        " dist_to_base (absolute!)\n"
        " baseward_spd (absolute!)\n"
        " am_closest\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        "Coords RELATIVE to ship₀\n"
        "⚠ Mixed ref frames!"
    )
    ax.text(FIELD_W - 10, 10, box_text, fontsize=7.5, fontfamily='monospace',
            va='bottom', ha='right', bbox=dict(boxstyle='round', facecolor='#FFCDD2', alpha=0.8))

    # Draw ego-centric relative arrows from ship_0
    for i, (ax_, ay) in enumerate(asts[:3]):
        dx = ax_ - me_x
        dy = ay - me_y
        ax.annotate('', xy=(ax_, ay), xytext=(me_x, me_y),
                   arrowprops=dict(arrowstyle='->', color='#9C27B0', lw=1.5, linestyle='--'))
        mid_x = (me_x + ax_) / 2
        mid_y = (me_y + ay) / 2
        ax.text(mid_x - 20, mid_y + 15, f'dx={dx/FIELD_W:.2f}\ndy={dy/FIELD_H:.2f}',
               fontsize=6, color='#7B1FA2',
               bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7))

    # Highlight the problems
    # Problem 1: empty slot = zeros = looks like asteroid at (0,0,0)
    ax.plot(me_x, me_y, 'x', color='red', markersize=20, markeredgewidth=3, zorder=10)
    ax.text(me_x + 15, me_y - 30, '⚠ empty slots\nlook like asteroid\nat dx=0,dy=0!',
           fontsize=7, color='#D32F2F', fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='#FFEBEE', alpha=0.9))

    # Problem 2: dist is redundant
    ax_, ay = asts[0]
    dist = np.hypot(ax_ - me_x, ay - me_y)
    ax.text(ax_ - 60, ay - 40, f'dist={dist/FIELD_W:.2f}\n(= √dx²+dy²)\nredundant!',
           fontsize=6, color='#BF360C', fontstyle='italic',
           bbox=dict(boxstyle='round', facecolor='#FBE9E7', alpha=0.8))

    # Problem 3: mixed reference frames
    ax.text(600, 750, '⚠ rel_vx/vy but absolute baseward_speed → mixed frames',
           fontsize=8, color='#D32F2F', ha='center', fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='#FFEBEE', alpha=0.9))


# Draw all three
draw_field(axes[0], 'Default Obs (absolute)', 'default')
draw_field(axes[1], 'Enriched Obs (absolute + extras)', 'enriched')
draw_field(axes[2], 'Ego Obs (relative — PROBLEMS)', 'ego')

plt.tight_layout()
plt.savefig('obs_modes.png', dpi=150, bbox_inches='tight')
print("Saved obs_modes.png")
