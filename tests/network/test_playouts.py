"""Our turns by playouts (pcsa.network.playouts): the worlds made games, the rounds, and lookahead's answer when it fails."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
cg = pytest.importorskip("champions_gym")

from pcsa.common.config import CGConfig  # noqa: E402
from pcsa.network import playouts as po  # noqa: E402
from pcsa.network.scorer.contract import layout  # noqa: E402
from pcsa.network.scorer.model import Net  # noqa: E402


@pytest.fixture(scope="module")
def net():
    return Net(layout()).eval()


def _battle(seed: int = 3):
    """A game's first turn as seat 0 knows it."""
    env = cg.BatchEnv(None, 1, seed=seed, picker="random")
    battle = env.battle(0)
    assert battle.kind == po.KIND_TURN
    return env, battle


def _world(battle) -> dict:
    """Their lead as seen and two of the others, every build left to the game (moves from the species' learnset)."""
    active = battle.opponent_active_pokemon.species
    preview = list(battle.opponent_preview)
    names = [active, *[m for m in preview if m != active][:2]]
    mon = {"moves": ["protect"], "item": "", "ability": "", "nature": "serious", "points": [0] * 6}
    three = [{"mon": m, "shown": i == 0, **mon} for i, m in enumerate(names)]
    theirs = [{"kind": "move", "move": "protect", "mega": False}, {"kind": "switch", "mon": names[1]}]
    return {"three": three, "theirs": theirs, "odds": [0.7, 0.3], "weight": 1.0}


def test_a_world_is_a_game_at_the_request_with_their_replies_as_actions():
    _, battle = _battle()
    world = po.world_of(battle, _world(battle))
    assert world is not None
    assert world.game.turn == battle.turn
    assert world.replies == [0, 9]
    assert world.odds.sum() == pytest.approx(1.0)
    assert world.shown == [True, False, False]


def test_a_world_without_odds_is_left_out():
    _, battle = _battle()
    assert po.world_of(battle, {**_world(battle), "odds": None}) is None


def test_every_action_is_played_and_the_best_mean_is_chosen(net):
    _, battle = _battle()
    world = po.world_of(battle, _world(battle))
    actions = [a for a in range(11) if battle.mask[a]][:4]
    best, notes = po.Playouts(net, po.Options(first=4, then=4, keep=2, turns=6, ms=60000), threads=1).choose([world], actions)
    assert sorted(notes["values"]) == sorted(str(a) for a in actions)
    assert sorted(notes["played"].values()) == [4] * (len(actions) - 2) + [8, 8]
    twice = {a: v for a, v in notes["values"].items() if notes["played"][a] == 8}
    assert notes["values"][str(best)] == max(twice.values())


def test_the_time_limit_stops_the_second_round(net):
    _, battle = _battle()
    world = po.world_of(battle, _world(battle))
    actions = [a for a in range(11) if battle.mask[a]][:3]
    _, notes = po.Playouts(net, po.Options(first=4, then=400, ms=0), threads=1).choose([world], actions)
    assert set(notes["played"].values()) == {4}


def test_their_rows_are_the_active_then_the_seen_then_the_unseen_in_preview_order():
    slots = np.array([[5, 4, 0], [2, 1, 3]])
    seen = np.array([[True, True, False], [True, False, True]])
    assert po.Playouts._rows(slots, seen, np.array([1, 2])).tolist() == [[1, 0, 2], [2, 0, 1]]


class _Lookahead:
    """Lookahead's answers as given."""

    name = "lookahead@depth=1"

    def __init__(self, net, search, action):
        import threading

        self.scorer, self.search, self.action = SimpleNamespace(net=net, lock=threading.Lock()), search, action

    def choose_move(self, battle):
        return self.action

    def search_notes(self):
        return dict(self.search) if self.search else None

    def status(self):
        return {"scorer_errors": 0, "fallback": 0}


def test_the_player_plays_the_playouts_choice_and_notes_it(net):
    _, battle = _battle()
    actions = [a for a in range(11) if battle.mask[a]]
    search = {"actions": [{"action": a, "score": 0.0} for a in actions], "closed": [{"action": actions[0], "rule": "x"}],
              "worlds": [_world(battle)], "chosen": actions[0]}  # fmt: skip
    player = po.PlayoutPlayer(_Lookahead(net, search, actions[0]), {"first": 2, "then": 2, "turns": 4, "ms": 60000})
    chosen = player.choose_move(battle)
    assert chosen in actions[1:]  # the closed action is not played out
    assert player.search_notes()["chosen"] == chosen
    assert player.search_notes()["playouts"]["lookahead"] == actions[0]
    assert player.status()["playouts"]["turns"] == 1


def test_a_failure_leaves_lookaheads_action(net):
    _, battle = _battle()
    action = next(a for a in range(11) if battle.mask[a])
    broken = {"actions": [{"action": a, "score": 0.0} for a in range(11)], "worlds": [{"odds": [1.0], "three": [{}]}]}
    player = po.PlayoutPlayer(_Lookahead(net, broken, action))
    assert player.choose_move(battle) == action
    assert player.status()["playouts"]["failed"] == 1
    assert "error" in player.search_notes()["playouts"]


def test_unknown_options_are_refused(net):
    with pytest.raises(TypeError):
        po.PlayoutPlayer(_Lookahead(net, None, 0), {"frist": 2})


def test_playouts_need_the_subprocess_transport():
    fields = CGConfig.model_fields
    assert fields["playouts"].default is None
