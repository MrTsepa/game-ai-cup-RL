"""Visualize the transformer architecture for the Space Miners agent."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(1, 1, figsize=(16, 22))
ax.set_xlim(0, 16)
ax.set_ylim(0, 22)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('Transformer Policy Architecture for Space Miners', fontsize=16, fontweight='bold', pad=20)

# Colors
C_OBS = '#E3F2FD'
C_GLOBAL = '#FFF3E0'
C_FRIEND = '#E8F5E9'
C_OPP = '#FFEBEE'
C_AST = '#F3E5F5'
C_EMBED = '#E0F7FA'
C_ATTN = '#FFF9C4'
C_HEAD = '#F1F8E9'
C_BORDER = '#455A64'
C_ARROW = '#37474F'

def box(x, y, w, h, text, color, fontsize=8, bold=False):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                          facecolor=color, edgecolor=C_BORDER, linewidth=1.2)
    ax.add_patch(rect)
    weight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fontsize, fontweight=weight, wrap=True)

def arrow(x1, y1, x2, y2, color=C_ARROW):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
               arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

def brace_text(x, y, text, fontsize=7, color='#666'):
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, color=color, style='italic')

# =====================================================
# Layer 1: Raw Observation (bottom)
# =====================================================
y0 = 0.5
box(0.5, y0, 15, 1.2, 'Flat Observation Vector (212 dims)', C_OBS, fontsize=10, bold=True)

# =====================================================
# Layer 2: Parse into entity groups
# =====================================================
y1 = 3
box(0.3, y1, 2.2, 1.8,
    'Global\n─────\ntick\nscore_diff\nmy_ship(4)\naggregates(6)\n= 12 dims', C_GLOBAL, fontsize=7)

box(3, y1, 2.2, 1.8,
    'Friendly×2\n─────\nship₁(x,y,vx,vy)\nship₂(x,y,vx,vy)\n= 4 dims each', C_FRIEND, fontsize=7)

box(5.7, y1, 2.2, 1.8,
    'Opponent×3\n─────\nopp₀(x,y,vx,vy)\nopp₁(x,y,vx,vy)\nopp₂(x,y,vx,vy)\n= 4 dims each', C_OPP, fontsize=7)

box(8.4, y1, 6.5, 1.8,
    'Asteroids × 20\n─────────────\nexists, x, y, vx, vy, size, am_closest, dist_to_base, baseward_speed\n= 9 dims each (only valid ones used, rest masked)', C_AST, fontsize=7)

# Arrows from obs to parse
for x in [1.4, 4.1, 6.8, 11.5]:
    arrow(8, y0 + 1.2, x, y1)

brace_text(8, y0 + 1.8, 'Parse flat vector into entity groups', fontsize=8)

# =====================================================
# Layer 3: Entity Embedding (per-type MLP)
# =====================================================
y2 = 6.5
box(0.3, y2, 2.2, 1.4,
    'Global MLP\n12 → 192', C_EMBED, fontsize=8)
box(3, y2, 2.2, 1.4,
    'Ship MLP\n4 → 192', C_EMBED, fontsize=8)
box(5.7, y2, 2.2, 1.4,
    'Ship MLP\n4 → 192\n(shared weights)', C_EMBED, fontsize=7)
box(8.4, y2, 6.5, 1.4,
    'Asteroid MLP: 9 → 192   (shared weights across all 20 slots)', C_EMBED, fontsize=8)

# Arrows from parse to embed
for x_from, x_to in [(1.4, 1.4), (4.1, 4.1), (6.8, 6.8), (11.5, 11.5)]:
    arrow(x_from, y1 + 1.8, x_to, y2)

# Type embeddings
box(0.3, y2 + 1.6, 14.6, 0.8,
    '+ Type Embeddings (learnable):  [GLOBAL]  [FRIENDLY]  [OPPONENT]  [ASTEROID]  →  each 192 dims, added to entity vectors',
    '#ECEFF1', fontsize=8)

arrow(8, y2 + 1.4, 8, y2 + 1.6)

# =====================================================
# Layer 4: Token sequence
# =====================================================
y3 = 10
box(0.3, y3, 14.6, 1.2,
    '[CLS]  [friend₁]  [friend₂]  [opp₀]  [opp₁]  [opp₂]  [ast₀]  [ast₁]  ...  [ast₁₉]    ←  26 tokens × 192 dims   +   attention mask (invalid tokens ignored)',
    '#E8EAF6', fontsize=8, bold=True)

arrow(8, y2 + 2.4, 8, y3)

brace_text(8, y3 - 0.3, 'Sequence of 26 entity tokens', fontsize=8)

# =====================================================
# Layer 5: Transformer Encoder
# =====================================================
y4 = 12
box(1, y4, 13, 4.5, '', C_ATTN)
ax.text(8, y4 + 4.1, 'Transformer Encoder (×2 layers)', ha='center', va='center',
        fontsize=11, fontweight='bold')

# Inside transformer - Layer 1
box(1.5, y4 + 2.2, 12, 1.5, '', '#FFF8E1')
ax.text(7.5, y4 + 3.3, 'Layer 1: Multi-Head Self-Attention (4 heads × 48 dim) + FFN (192→384→192)',
        ha='center', va='center', fontsize=8)

# Attention visualization
for i, label in enumerate(['Head 1:\n"nearest\nasteroid"', 'Head 2:\n"opponent\nthreat"',
                           'Head 3:\n"base\nproximity"', 'Head 4:\n"scoring\npotential"']):
    bx = 2.2 + i * 3
    box(bx, y4 + 2.4, 2.2, 1, label, '#FFECB3', fontsize=6.5)

# Layer 2
box(1.5, y4 + 0.3, 12, 1.5, '', '#FFF8E1')
ax.text(7.5, y4 + 1.4, 'Layer 2: Multi-Head Self-Attention (4 heads × 48 dim) + FFN (192→384→192)',
        ha='center', va='center', fontsize=8)
ax.text(7.5, y4 + 0.7, 'Combines entity relationships → "which asteroid should I push, given opponent positions"',
        ha='center', va='center', fontsize=7, style='italic', color='#666')

arrow(8, y3 + 1.2, 8, y4)

# =====================================================
# Layer 6: CLS token output
# =====================================================
y5 = 17.2
box(4, y5, 7, 1, 'CLS Token Output (192 dims)\nSummarizes: "game state from my perspective"', '#E8EAF6', fontsize=8, bold=True)

arrow(8, y4 + 4.5, 7.5, y5)

brace_text(12.5, y5 + 0.5, 'Only CLS token\nused (other tokens\ndiscarded)', fontsize=7)

# =====================================================
# Layer 7: Policy and Value heads
# =====================================================
y6 = 19

box(2, y6, 4.5, 1.5,
    'Policy Head\n─────\n192 → 128 → action(3)\nax, ay, push', C_HEAD, fontsize=8, bold=True)

box(8.5, y6, 4.5, 1.5,
    'Value Head\n─────\n192 → 128 → value(1)\nexpected return', C_HEAD, fontsize=8, bold=True)

arrow(6, y5 + 1, 4.25, y6)
arrow(9, y5 + 1, 10.75, y6)

# =====================================================
# Annotations
# =====================================================
# Param count
ax.text(15.5, 21, '~700K params\n(vs 1.8M MLP)', ha='right', va='top',
        fontsize=9, fontweight='bold', color='#1B5E20',
        bbox=dict(boxstyle='round', facecolor='#C8E6C9', alpha=0.8))

# Key insight
ax.text(15.5, 0.8, 'Key: attention learns\n"which asteroid matters"\ninstead of scanning\nall 20 slots blindly',
        ha='right', va='center', fontsize=8, color='#4A148C',
        bbox=dict(boxstyle='round', facecolor='#E1BEE7', alpha=0.8))

plt.tight_layout()
plt.savefig('transformer_arch.png', dpi=150, bbox_inches='tight')
print("Saved transformer_arch.png")
