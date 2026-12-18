"""A close switch taken once our active has stayed in for several turns."""

from pcsa.cg import standoff

ATTACK = {"kind": "move", "move": "thunderbolt", "mega": False}
PIVOT = {"kind": "move", "move": "flipturn", "mega": False}
SWITCH = {"kind": "switch", "mon": "salamence"}


def reply(order, scores=(0.5, 0.4, 0.1), species="archaludon", kind="turn"):
    orders = zip((ATTACK, SWITCH, PIVOT), scores, strict=True)
    actions = [{"action": i, "order": o, "score": s} for i, (o, s) in enumerate(orders)]
    view = {"own": [{"species": species, "active": True}, {"species": "salamence", "active": False}]}
    return {"order": order, "notes": {"kind": kind, "search": {"actions": actions}, "view": view}}


def test_a_close_switch_is_taken_after_the_turns():
    out = standoff.leave(reply(ATTACK), [reply(ATTACK)] * 5, 5, 0.2)
    assert out["order"] == SWITCH
    assert out["notes"]["standoff"] == {"cg": ATTACK, "played": SWITCH, "turns_in": 5, "behind": 0.1}


def test_not_before_the_turns_and_not_when_off():
    assert standoff.leave(reply(ATTACK), [reply(ATTACK)] * 4, 5, 0.2)["order"] == ATTACK
    assert standoff.leave(reply(ATTACK), [reply(ATTACK)] * 9, None, 0.2)["order"] == ATTACK


def test_a_switch_far_behind_is_not_taken():
    assert standoff.leave(reply(ATTACK, (0.5, 0.2, 0.1)), [reply(ATTACK)] * 5, 5, 0.2)["order"] == ATTACK


def test_the_better_of_switch_and_pivot_is_played():
    assert standoff.leave(reply(ATTACK, (0.5, 0.3, 0.45)), [reply(ATTACK)] * 5, 5, 0.2)["order"] == PIVOT


def test_the_count_starts_again_after_leaving_or_another_active():
    left = [reply(ATTACK)] * 3 + [reply(PIVOT)] + [reply(ATTACK)] * 4
    assert standoff.leave(reply(ATTACK), left, 5, 0.2)["order"] == ATTACK
    other = [reply(ATTACK)] * 3 + [reply(ATTACK, species="primarina")] + [reply(ATTACK)] * 4
    assert standoff.leave(reply(ATTACK), other, 5, 0.2)["order"] == ATTACK
    replaced = [reply(ATTACK)] * 2 + [reply(SWITCH, kind="forced")] + [reply(ATTACK)] * 3
    assert standoff.leave(reply(ATTACK), replaced, 5, 0.2)["order"] == SWITCH  # a replacement is not a turn


def test_an_order_that_already_leaves_and_an_unsearched_switch_stay():
    assert standoff.leave(reply(PIVOT), [reply(ATTACK)] * 5, 5, 0.2)["order"] == PIVOT
    cut = reply(ATTACK)
    cut["notes"]["search"]["worlds"] = [{"kept": [0, None, None]}]
    assert standoff.leave(cut, [reply(ATTACK)] * 5, 5, 0.2)["order"] == ATTACK


def test_an_active_low_on_hp_stays_in():
    def at(hp):
        out = reply(ATTACK)
        out["notes"]["view"]["own"][0]["hp"] = hp
        return out

    assert standoff.leave(at(0.2), [reply(ATTACK)] * 5, 5, 0.2, 0.25)["order"] == ATTACK
    assert standoff.leave(at(0.5), [reply(ATTACK)] * 5, 5, 0.2, 0.25)["order"] == SWITCH


def test_a_drowsy_active_leaves_at_once_when_a_switch_is_close():
    def sleepy(scores=(0.5, 0.3, 0.1)):
        out = reply(ATTACK, scores)
        out["notes"]["view"]["own"][0]["effects"] = ["yawn"]
        return out

    out = standoff.leave(sleepy(), [], 5, 0.1, 0.0, 0.25)
    assert out["order"] == SWITCH
    assert out["notes"]["standoff"] == {"cg": ATTACK, "played": SWITCH, "turns_in": 0, "behind": 0.2, "drowsy": True}
    assert (
        standoff.leave(sleepy((0.5, 0.2, 0.1)), [], 5, 0.1, 0.0, 0.25)["order"] == ATTACK
    )  # the switch is too far behind
    assert standoff.leave(sleepy(), [], 5, 0.1, 0.0, None)["order"] == ATTACK  # the rule is off
    assert standoff.leave(sleepy(), [], None, 0.1, 0.0, 0.25)["order"] == SWITCH  # without the turns rule too
    assert standoff.leave(reply(ATTACK, (0.5, 0.3, 0.1)), [], 5, 0.1, 0.0, 0.25)["order"] == ATTACK  # not drowsy
