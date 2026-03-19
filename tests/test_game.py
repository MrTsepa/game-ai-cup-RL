"""Tests for the Space Miners game logic."""

import logging
import pytest
from gaic_rl.game.space_miners import (
    SpaceMinersHardGameState,
    Ship,
    Player,
    GAME_WIDTH,
    GAME_HEIGHT,
)


@pytest.fixture
def game():
    logger = logging.getLogger("test")
    logger.setLevel(logging.ERROR)
    return SpaceMinersHardGameState(
        game_options={
            "preset": "Round 1",
            "max_ticks": 100,
            "seed": 42,
            "p0_ships": 1,
            "p1_ships": 1,
        },
        logger=logger,
    )


def test_game_initializes(game):
    assert len(game.players) == 2
    assert len(game.players[0].ships) == 1
    assert len(game.players[1].ships) == 1
    assert len(game.asteroids) > 0
    assert game.tick == 0


def test_game_advances(game):
    idle = {"commands": [{"ship_id": 0, "acceleration": {"x": 0, "y": 0}, "push": False}]}
    game.update([idle, idle])
    assert game.tick == 1


def test_game_over_at_max_ticks(game):
    idle = {"commands": [{"ship_id": 0, "acceleration": {"x": 0, "y": 0}, "push": False}]}
    for _ in range(100):
        game.update([idle, idle])
    assert game.is_game_over()


def test_to_dict_structure(game):
    d = game.to_dict()
    assert "width" in d
    assert "height" in d
    assert "tick" in d
    assert "players" in d
    assert "asteroids" in d
    assert len(d["players"]) == 2


def test_scores_start_at_zero(game):
    assert game.players[0].score == 0
    assert game.players[1].score == 0


def test_ship_energy():
    ship = Ship(0)
    assert ship.energy == 100.0
    ship.consume_energy(30)
    assert ship.energy == 70.0
    ship.consume_energy(80)
    assert ship.energy == 0.0  # clamped at 0


def test_ship_upgrades_affect_stats():
    ship = Ship(0)
    base_speed = ship.get_effective_max_speed()
    ship.upgrades["max_speed"] = 2
    upgraded_speed = ship.get_effective_max_speed()
    assert upgraded_speed > base_speed


def test_player_spend_score():
    player = Player(0, 0)
    player.score = 10
    assert player.spend_score(5) is True
    assert player.score == 5
    assert player.spend_score(10) is False
    assert player.score == 5
