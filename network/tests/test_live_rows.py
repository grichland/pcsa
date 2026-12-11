"""The live rows: what their active did in a turn, its number in a world, and which decisions are clean."""

import json

import numpy as np

import finetune_live
import live_rows


def _move(side, mon, move):
    return {"k": "move", "side": side, "mon": mon, "move": move}


def test_what_their_active_did_in_a_turn():
    act = live_rows.their_action
    assert act([_move("own", "garchomp", "earthquake"), _move("opp", "heatran", "Lava Plume")], "heatran") == {
        "kind": "move", "move": "lavaplume", "mega": False}  # fmt: skip
    mega = [{"k": "mega", "side": "opp", "mon": "charizard"}, _move("opp", "charizardmegay", "solarbeam")]
    assert act(mega, "charizard") == {"kind": "move", "move": "solarbeam", "mega": True}
    switch = [{"k": "withdraw", "side": "opp", "mon": "rillaboom"}, {"k": "enter", "side": "opp", "mon": "heatran"}]
    assert act(switch, "rillaboom") == {"kind": "switch", "mon": "heatran"}
    # it did not choose: knocked out first, dragged out by our move, sent out by its item, or it never moved
    assert act([_move("own", "garchomp", "earthquake"), {"k": "faint", "side": "opp", "mon": "heatran"}], "heatran") is None
    assert act([_move("own", "garchomp", "dragontail"), *switch], "rillaboom") is None
    assert act([{"k": "item", "side": "opp", "mon": "rillaboom", "item": "Eject Button"}, *switch], "rillaboom") is None
    assert act([_move("own", "garchomp", "earthquake")], "heatran") is None
    # a pivot is its move, not the switch that follows it
    assert act([_move("opp", "rillaboom", "uturn"), *switch], "rillaboom")["move"] == "uturn"
    # their Red Card drags our Pokemon, so their move stands; ours drags theirs, so the switch after it is no choice
    card = {"k": "item", "side": "opp", "mon": "archaludon", "item": "redcard", "what": "activated"}
    theirs = [_move("own", "mamoswine", "earthquake"), card, _move("opp", "archaludon", "Stealth Rock")]
    assert act(theirs, "archaludon")["move"] == "stealthrock"
    hit = [_move("opp", "rillaboom", "woodhammer"), {**card, "side": "own"}, *switch]
    assert act(hit, "rillaboom")["move"] == "woodhammer"
    assert act([{**card, "side": "own"}, *switch], "rillaboom") is None


def _log(*turns):
    """Exchanges holding one events message per turn, each begun by its turn marker."""
    events = [[{"k": "turn", "n": i + 1}, *t] for i, t in enumerate(turns)]
    return [{"message": {"type": "events", "events": e}, "reply": None} for e in events]


def _forced(earlier, events, active, move):
    log = live_rows.turns(_log(*earlier, []), len(earlier) + 1)
    return live_rows.forced(log, events, active, {"kind": "move", "move": move})


def test_a_turn_under_encore_is_no_choice():
    """The log shows the move Encore forced, not what they picked: 44 such rows went into the first tuning."""
    encore = {"k": "volatile", "side": "opp", "mon": "golisopod", "effect": "encore"}
    ours, theirs = _move("own", "primarina", "encore"), _move("opp", "golisopod", "suckerpunch")
    first = "our Encore came before their move"
    assert _forced([[theirs]], [ours, encore, theirs], "golisopod", "suckerpunch") == first
    assert _forced([[theirs]], [ours, {"k": "fail"}, theirs], "golisopod", "suckerpunch") is None  # our Encore failed
    assert _forced([[theirs]], [theirs, ours, encore], "golisopod", "suckerpunch") is None  # it had chosen already
    landed_first, landed_after = [[theirs], [ours, encore, theirs]], [[theirs, ours, encore]]
    for earlier, held in ((landed_first, 2), (landed_after, 3)):  # three turns in all, the one it landed in among them
        for later in range(4):
            got = _forced([*earlier, *[[theirs]] * later], [theirs], "golisopod", "suckerpunch")
            assert got == ("their active was under Encore" if later < held else None)
    out, back = ({"k": k, "side": "opp", "mon": "golisopod"} for k in ("withdraw", "enter"))
    gone = [*landed_after, [out], [back]]
    assert _forced(gone, [theirs], "golisopod", "suckerpunch") is None
    ended = [*landed_after, [theirs, {"k": "volatile_end", "side": "opp", "mon": "golisopod", "effect": "encore"}]]
    assert _forced(ended, [theirs], "golisopod", "suckerpunch") is None


def test_a_locked_or_begun_move_is_no_choice():
    outrage = _move("opp", "salamence", "outrage")
    confused = {"k": "volatile", "side": "opp", "mon": "salamence", "effect": "confusion"}
    locked = "their active was locked into its move"
    assert _forced([], [outrage], "salamence", "outrage") is None
    assert _forced([[outrage]], [outrage], "salamence", "outrage") == locked
    assert _forced([[outrage], [outrage]], [outrage], "salamence", "outrage") == locked
    assert _forced([[outrage], [outrage], [outrage]], [outrage], "salamence", "outrage") is None  # three turns at most
    assert _forced([[outrage], [outrage, confused]], [outrage], "salamence", "outrage") is None  # it ended after two
    kept_out = {"k": "protect", "side": "own", "mon": "heatran"}
    assert _forced([[outrage, kept_out]], [outrage], "salamence", "outrage") is None
    assert _forced([[outrage]], [_move("opp", "salamence", "earthquake")], "salamence", "earthquake") is None
    force, begun = _move("opp", "dragapult", "phantomforce"), {"k": "prepare", "side": "opp", "mon": "dragapult"}
    assert _forced([], [force, begun], "dragapult", "phantomforce") is None
    assert _forced([[force, begun]], [force], "dragapult", "phantomforce") == "the second turn of a move"
    assert _forced([[force, begun], [force]], [force, begun], "dragapult", "phantomforce") is None
    assert _forced([[force, begun]], [force, begun], "dragapult", "phantomforce") is None  # fired at once (sun)


def test_the_true_builds_moves_take_an_order_that_tells_nothing(tmp_path):
    """The store lists the moves used in the battle first, and an unshown move's number is its place in the build."""
    top = tmp_path / "truth-top.json"
    used_first = ["Aurora Veil", "Ice Beam", "Freeze-Dry", "Encore"]
    table = {"Ninetales-Alola": [{"species": "Ninetales-Alola", "moves": used_first}],
             "Garchomp": [{"species": "Garchomp", "moves": ["Stealth Rock", "Earthquake"]}]}  # fmt: skip
    top.write_text(json.dumps(table))
    notes = {"ninetalesalola": {"species": "Ninetales-Alola"}, "zoroark": {"kept": "the live file's entry"}}
    live_rows.neutral(top, notes)
    got = json.loads(top.read_text())
    assert got["Ninetales-Alola"][0]["moves"] == ["Aurora Veil", "Encore", "Freeze-Dry", "Ice Beam"]
    assert got["Garchomp"] == table["Garchomp"]  # not a Pokemon of the battle: the live file's entry as it is


def test_an_action_takes_the_worlds_own_number():
    world = {"theirs": [{"kind": "move", "mega": False, "move": "protect"}, {"kind": "move", "mega": True, "move": "protect"},
                        {"kind": "switch", "mon": "dragonite"}], "opp_actions": [1, 5, 9]}  # fmt: skip
    number = live_rows.action_number
    assert number(world, {"kind": "move", "move": "protect", "mega": False}) == 1
    assert number(world, {"kind": "move", "move": "protect", "mega": True}) == 5
    assert number(world, {"kind": "switch", "mon": "dragonite"}) == 9
    assert number(world, {"kind": "move", "move": "facade", "mega": False}) is None


def _battle(tmp_path, records):
    (tmp_path / "decisions").mkdir(parents=True)
    for i, d in enumerate(records):
        (tmp_path / "decisions" / f"{i:04d}-x.json").write_text(json.dumps({"request_id": i, **d}))
    return tmp_path


def _request(seq, kind="turn"):
    return {"message": {"type": "decision_request", "seq": seq, "kind": kind}, "reply": {}}


def test_a_battle_is_used_up_to_its_first_unclean_decision(tmp_path):
    """The owner, 7 Dec 2026: only clean decisions train; after a missed turn the rest of the battle is thrown away."""
    ok = {"degrade": "player", "log_quality": "full", "gaps": []}
    ex = [_request(0), _request(1, "replace"), _request(2), _request(3), _request(4)]
    clean = live_rows.clean_turns(_battle(tmp_path / "a", [ok] * 5), ex)
    assert clean == [0, 2, 3]  # turn requests only, and never the last one: its turn is not on the log
    overruled = [ok, ok, ok, {**ok, "degrade": "builtin"}, ok]
    assert live_rows.clean_turns(_battle(tmp_path / "b", overruled), ex) == [0]  # 2 needs 3 to be clean too
    no_log = [ok, ok, {**ok, "log_quality": "gaps"}, ok, ok]
    assert live_rows.clean_turns(_battle(tmp_path / "c", no_log), ex) == []  # 0 needs the next TURN request, 2, clean
    gap = [*ex[:3], {"message": {"type": "events", "events": [{"k": "gap", "what": "turn", "n": 3}]}, "reply": None}, *ex[3:]]
    assert live_rows.clean_turns(_battle(tmp_path / "d", [ok] * 5), gap) == [0]


def _played(seq, order, *events, turn=None):
    """A turn request CG answered with `order`, then the turn's events and the next turn's marker."""
    reply = {"order": {"kind": "move", "move": order} if isinstance(order, str) else order}
    after = {"type": "events", "events": [*events, {"k": "turn", "n": (turn or seq + 1) + 1}]}
    asked = {"type": "decision_request", "seq": seq, "kind": "turn"}
    return [{"message": asked, "reply": reply}, {"message": after, "reply": None}]


def test_a_turn_the_game_played_otherwise_ends_the_clean_part(tmp_path):
    """The record says "player answer" on such a turn; only the log shows the order did not go through."""
    ok = {"degrade": "player", "log_quality": "full", "gaps": []}
    quake, away = _move("own", "garchomp", "Earthquake"), {"k": "withdraw", "side": "own", "mon": "garchomp"}
    back = {"k": "enter", "side": "own", "mon": "heatran"}
    turns = [quake, quake, quake, quake, quake]

    def clean(name, *exchanges):
        ex = [e for part in exchanges for e in part]
        return [ex[at]["message"]["seq"] for at in live_rows.clean_turns(_battle(tmp_path / name, [ok] * 5), ex)]

    assert clean("a", *[_played(i, "earthquake", t) for i, t in enumerate(turns)]) == [0, 1, 2, 3]
    other = [_played(0, "earthquake", quake), _played(1, "earthquake", quake), _played(2, "outrage", quake),
             _played(3, "earthquake", quake), _played(4, "earthquake", quake)]  # fmt: skip
    assert clean("b", *other) == [0]  # request 2's order was not what the game played: 1 needs 2
    switch = {"kind": "switch", "mon": "heatran"}
    orders = [switch if i == 1 else "earthquake" for i in range(5)]
    assert clean("c", *[_played(i, o, *([away, back] if i == 1 else [quake])) for i, o in enumerate(orders)]) == [0, 1, 2, 3]
    assert clean("d", *[_played(i, o, quake) for i, o in enumerate(orders)]) == []
    flinch = {"k": "cant", "side": "own", "mon": "garchomp", "reason": "flinch"}
    assert clean("e", *[_played(i, "earthquake", flinch if i == 1 else quake) for i in range(5)]) == [0, 1, 2, 3]
    # turn 2 is not on the log
    assert clean("f", *[_played(i, "earthquake", *([] if i == 1 else [quake])) for i in range(5)]) == []
    # a turn with no request ends it too, unless our Pokemon was locked into its move
    rage = _move("own", "garchomp", "Outrage")
    unasked = [_played(0, "earthquake", quake), _played(1, "earthquake", quake, {"k": "turn", "n": 3}, quake, turn=3),
               _played(2, "earthquake", quake, turn=4), _played(3, "earthquake", quake, turn=5)]  # fmt: skip
    assert clean("g", *unasked) == [0]
    locked = [_played(0, "earthquake", quake), _played(1, "outrage", rage, {"k": "turn", "n": 3}, rage, turn=3),
              _played(2, "earthquake", quake, turn=4), _played(3, "earthquake", quake, turn=5)]  # fmt: skip
    assert clean("h", *locked) == [0, 1, 2]


def test_windows_of_one_length_go_through_together():
    n, w = 5, live_rows.WINDOW
    rows = {k: np.arange(n * w * 2, dtype=np.float32).reshape(n, w, 2) for k in live_rows.INPUTS}
    rows["length"], rows["label"] = np.array([3, 1, 3, 16, 1]), np.arange(n)
    seen = {}
    for obs, seq, label in finetune_live.batches(rows, np.arange(n), 8):
        length = seq.shape[1]
        assert obs["mask"].shape == (len(label) * length, 2) and seq.max() == len(label) * length - 1
        seen[length] = label.tolist()
        last = obs["mask"].reshape(len(label), length, 2)[:, -1]
        assert np.array_equal(last, rows["mask"][label, -1])  # the request itself is the window's last entry
    assert seen == {1: [1, 4], 3: [0, 2], 16: [3]}
