import numpy as np

from pcsa.common.types import Flag, Screen
from pcsa.phone.ocr import TextBox
from pcsa.phone.screens import classify, matching_rules


def box(text, x, y, conf=0.95, w=220, h=40):
    return TextBox(text, conf, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))


def frame(level: int = 90) -> np.ndarray:
    return np.full((1080, 2340, 3), level, np.uint8)


def test_lobby_with_rank() -> None:
    boxes = [
        box("Begin Matchmaking", 1600, 930),
        box("Master Ball Tier", 1600, 350),
        box("Rank 4", 1600, 400),
        box("Team 1", 1600, 545),
    ]
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.LOBBY and obs.reason == "Begin Matchmaking"
    assert obs.fields["own_rank"]["tier"] == "Master Ball" and obs.fields["own_rank"]["rank"] == 4
    assert obs.fields["team_label"] == "Team 1"


def test_action_screen_reads_the_hud() -> None:
    boxes = [box("Fight", 2094, 690), box("Pokemon", 2007, 901), box("View Log", 280, 378), box("Garchomp", 400, 990),
             box("150/180", 450, 1045), box("Primarina", 2025, 70), box("27", 2140, 275)]  # fmt: skip
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.ACTION
    assert obs.fields["active_name"] == "Garchomp" and obs.fields["active_hp"] == (150, 180)
    assert obs.fields["move_time"] == 27 and obs.fields["view_log"]


def test_options_with_split_labels() -> None:
    boxes = [box("Continue", 1650, 990, w=160), box("Battling", 1850, 990, w=160), box("Quit Battling", 600, 990)]
    assert classify(boxes, frame(), 0.8).screen == Screen.OPTIONS


def test_comm_error_and_date_change_are_interruptions_with_a_dismiss() -> None:
    boxes = [box("Communication was interrupted.", 1170, 500, w=900), box("OK", 1170, 800, w=120)]
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.COMM_ERROR and Flag.COMM_ERROR in obs.flags
    assert obs.fields["kind"] == "comm_error" and obs.fields["dismiss"]["name"] == "ok"
    obs = classify(
        [box("The date has changed. Returning to the title screen.", 1170, 500, w=1200), box("OK", 1170, 800, w=120)],
        frame(),
        0.8,
    )
    assert obs.screen == Screen.COMM_ERROR and obs.fields["kind"] == "date_changed"


def test_ranked_formats_and_home() -> None:
    boxes = [
        box("Single Battle", 1500, 500),
        box("Double Battle", 1500, 740),
        box("Master Ball Tier | Rank 4", 1500, 600, w=500),
        box("Poke Ball Tier | Rank 1", 1500, 800, w=500),
    ]
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.RANKED_FORMATS and obs.fields["target"]["name"] == "single_battle"
    boxes = [box("Battle", 1400, 300), box("Box", 1700, 300), box("Train", 1900, 300), box("Shop", 2000, 600)]
    assert classify(boxes, frame(), 0.8).screen == Screen.HOME


def test_black_frame_and_sparse_text_are_transitions() -> None:
    assert classify([], frame(5), 0.8).screen == Screen.TRANSITION
    assert classify([box("Garchomp", 400, 990)], frame(), 0.8).screen == Screen.TRANSITION


def test_dialog_needs_exactly_one_safe_control() -> None:
    obs = classify([box("Season M-8 has begun!", 1170, 300, w=800), box("Close", 1170, 800, w=160)], frame(), 0.8)
    assert obs.screen == Screen.DIALOG and obs.fields["dismiss"]["name"] == "close"
    obs = classify(
        [box("Rate this app?", 1170, 300, w=800), box("Submit", 1000, 800), box("Not now", 1400, 800)], frame(), 0.8
    )
    assert obs.screen == Screen.RATING_DIALOG and obs.fields["dismiss"]["name"] == "not now"
    assert obs.fields["unsafe"]


def test_synthetic_frames_match_one_rule_each() -> None:
    cases = [
        [box("Begin Matchmaking", 1600, 930)],
        [box("Fight", 2094, 690), box("Pokemon", 2007, 901), box("View Log", 280, 378)],
        [box("Continue Battling", 1700, 990), box("Quit Battling", 600, 990)],
        [box("Switch in", 600, 600), box("Cancel", 600, 900)],
    ]
    for boxes in cases:
        assert len(matching_rules(boxes, frame(), 0.8)) == 1, [b.text for b in boxes]


def plates(*extra: TextBox) -> list[TextBox]:
    """The opposing plate, an item banner and our plate, no menus (boxes as OCR read them)."""
    boxes = [
        TextBox("Cinderace", 1.0, (1911, 51, 2047, 93)),
        TextBox("50 %", 0.895, (2058, 118, 2158, 173)),
        TextBox("Cinderace's", 1.0, (1920, 394, 2087, 438)),
        TextBox("Life Orb", 1.0, (1960, 438, 2088, 482)),
        TextBox("Golisopod", 1.0, (260, 969, 402, 1016)),
        TextBox("123", 1.0, (365, 1040, 445, 1079)),
        TextBox("/182", 0.994, (440, 1053, 507, 1079)),
    ]
    return boxes + list(extra)


def test_battle_scene_with_hp_plates_is_a_wait() -> None:
    obs = classify(plates(), frame(), 0.8)
    assert obs.screen == Screen.WAIT and obs.reason == "HP plates without menus"
    assert obs.fields["opponent_name"] == "Cinderace" and obs.fields["active_name"] == "Golisopod"
    ours_only = [b for b in plates() if b.center[1] > 900] + [box("Sitrus Berry", 2000, 460), box("x", 100, 100)]
    assert classify(ours_only, frame(), 0.8).screen == Screen.WAIT
    assert not matching_rules(plates(), frame(), 0.8)


def test_hp_plates_never_hide_an_interruption_or_a_control() -> None:
    comm = plates(box("Communication was interrupted.", 1170, 450, w=700))
    assert classify(comm, frame(), 0.8).screen == Screen.COMM_ERROR
    assert classify(plates(box("OK", 1170, 800, w=120)), frame(), 0.8).screen == Screen.DIALOG
    assert classify(plates(box("Communicating...", 1170, 300, w=400)), frame(), 0.8).screen == Screen.WAIT
    many = plates(*(box(f"word{i}", 1170, 300 + 20 * i, w=60) for i in range(8)), box("Forfeit", 1170, 800))
    assert classify(many, frame(), 0.8).screen == Screen.FORFEIT_MSG
    quit_ = plates(*(box(f"word{i}", 600, 300 + 20 * i, w=60) for i in range(8)), box("Quit", 1170, 800))
    assert classify(quit_, frame(), 0.8).screen == Screen.UNKNOWN


def test_trainer_cards_on_a_split_screen_are_a_transition() -> None:
    image = frame()
    image[:, 1155:1185] = 0
    boxes = [box("Gamer", 646, 947), box("Gamer", 1694, 947), box("pcsa", 675, 1010), box("Niji", 1665, 1008)]
    boxes += [box("888", 1946, 1011, w=90), box("L", 1595, 50, w=90)]
    obs = classify(boxes, image, 0.8)
    assert obs.screen == Screen.TRANSITION and obs.reason == "trainer cards split screen"
    assert classify(boxes, frame(), 0.8).screen == Screen.UNKNOWN


def move_rows(mega: str | None) -> list[TextBox]:
    """A move screen as OCR read it (Garchomp, battle 28 of 28 Nov), with the Mega button's label as given."""
    boxes = [
        TextBox("Draco Meteor", 1.0, (1811, 542, 1978, 581)),
        TextBox("/8", 0.992, (2144, 567, 2179, 597)),
        TextBox("12", 1.0, (2103, 650, 2176, 703)),
        TextBox("Earth Power", 0.998, (1813, 671, 1954, 709)),
        TextBox("/12", 0.990, (2138, 694, 2196, 728)),
        TextBox("20", 0.999, (2101, 781, 2174, 832)),
        TextBox("Power Gem", 1.0, (1811, 799, 1950, 840)),
        TextBox("/20", 0.997, (2139, 824, 2195, 857)),
        TextBox("16", 1.0, (2102, 907, 2177, 962)),
        TextBox("Flamethrower", 1.0, (1812, 928, 1973, 971)),
        TextBox("/16", 0.995, (2138, 952, 2196, 986)),
        TextBox("Back", 1.0, (2044, 1038, 2108, 1075)),
    ]
    return boxes + ([TextBox(mega, 0.969, (1372, 903, 1593, 946))] if mega else [])


def test_the_mega_button_reads_with_any_separator() -> None:
    for label in ("MEGA EVOLVE", "MEGA.EVOLVE", "MEGAEVOLVE", "MEGA-EVOLVE."):
        obs = classify(move_rows(label), frame(), 0.8)
        assert obs.screen == Screen.MOVES and obs.fields["mega_available"], label
    assert not classify(move_rows(None), frame(), 0.8).fields["mega_available"]


def test_selection_support_pages_are_not_team_selection() -> None:
    """Version 1.3.0's tutorial over the lobby (new phone, 2 Dec 2026): a picture of team selection inside it."""
    boxes = [box("10,000 VP", 1880, 42, w=160), box("Selection Support", 1170, 151, w=261),
             box("Ranked Bat", 1126, 239, w=50), box("Double Batth", 1212, 239, w=57),
             box("Select 4 Pokémon", 1118, 310, w=80), box("to send into battle", 1124, 328, w=96),
             box("4/4", 990, 560, w=30), box("Done", 1100, 560, w=40),
             box("An upward arrow indicates that you have an advantage over", 1150, 720, w=840),
             box("2/4", 1170, 933, w=66)]  # fmt: skip
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.DIALOG and obs.reason == "tutorial pages"
    assert obs.fields["tutorial"] == "Selection Support" and obs.fields["page"] == [2, 4]
    assert obs.fields["dismiss"]["name"] == "next page" and obs.fields["dismiss"]["center"] == (1310, 933)


def test_the_last_tutorial_page_is_closed() -> None:
    boxes = [box("Ranked Battles", 1170, 148, w=200), box("Check the News for more information", 1170, 740, w=700),
             box("5/5", 1170, 933, w=66), box("Close", 1724, 1025, w=110)]  # fmt: skip
    obs = classify(boxes, frame(), 0.8)
    assert obs.reason == "tutorial pages" and obs.fields["page"] == [5, 5]
    assert obs.fields["dismiss"]["name"] == "close"


def test_the_move_list_skips_the_effectiveness_label_under_a_name() -> None:
    """Version 1.3.0 writes "Super effective" under each move; it outscored the name and was read as one."""
    boxes = [box("Heavy Slam", 1880, 530, w=200, conf=0.91), box("Super effective", 1880, 575, w=200, conf=0.99),
             box("12/12", 2150, 545, w=110), box("Earthquake", 1880, 660, w=200),
             box("Has no effect", 1880, 705, w=200, conf=0.99), box("8/12", 2150, 675, w=110),
             box("Move Info", 2050, 445, w=150), box("Back", 2080, 1040, w=100)]  # fmt: skip
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.MOVES
    assert [m.name for m in obs.fields["moves"]] == ["Heavy Slam", "Earthquake"]


def test_another_app_in_front_is_never_read_as_the_game() -> None:
    """Android's "Security update: Please restart now" opened over a battle (moto g play, 2 Dec 2026), in portrait."""
    from pcsa.common.config import Viewport
    from pcsa.phone.screens import Perception

    class Reader:
        min_confidence = 0.8

        def read(self, frame):
            return [box("will restart automatically on December 2 at 10:23", 1170, 500, w=900)]

        def line(self, crop):
            return None

    perception = Perception(Reader(), None, Viewport(x=22, y=0, w=1560, h=720))  # type: ignore[arg-type]
    obs = perception.observe(np.zeros((1604, 720, 3), np.uint8))
    assert obs.screen == Screen.FOREIGN and "another app" in obs.reason
    perception.game_in_front = lambda: False  # the phone's focused window is not the game's
    assert perception.observe(np.zeros((1604, 720, 3), np.uint8)).screen == Screen.FOREIGN
    assert Flag.AUTO_NOTICE not in classify([box("will restart automatically on December 2", 1170, 500, w=900)],
                                            frame(), 0.8).flags  # fmt: skip
    notice = "The server did not receive your input, so a move was automatically chosen for you."
    assert Flag.AUTO_NOTICE in classify([box(notice, 1170, 120, w=900)], frame(), 0.8).flags


def test_the_games_own_portrait_frame_is_a_transition_when_the_game_is_focused() -> None:
    """Run 20261204-150507-run, frame 00050: Greninja's send-out came as one upright 720x1604 frame mid-battle."""
    from pcsa.common.config import Viewport
    from pcsa.phone.screens import Perception

    asked = []
    perception = Perception(None, None, Viewport(x=22, y=0, w=1560, h=720), lambda: asked.append(1) or True)  # type: ignore[arg-type]
    obs = perception.observe(np.zeros((1604, 720, 3), np.uint8), "00050-poll")
    assert obs.screen == Screen.TRANSITION and obs.frame_id == "00050-poll" and "portrait" in obs.reason
    assert asked == [1]


def test_the_version_1_3_0_title_names_its_start_control() -> None:
    boxes = [box("START", 1170, 885, w=120), box("Ver. 1.3.0", 330, 982, w=110),
             box("Support ID: W44F65TLJF2F38HW", 470, 1025, w=400)]  # fmt: skip
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.TITLE and obs.fields["target"]["name"] == "start"


def test_android_sheets_over_the_game_are_never_the_game() -> None:
    """moto g play, 2 Dec 2026: "Select USB mode" slid up over a battle in landscape; a centre tap changed the mode."""
    boxes = [box("8:04", 170, 30, w=80), box("Select USB mode", 420, 505, w=500), box("File Transfer", 460, 658, w=260),
             box("Photo & video transfer", 560, 815, w=500), box("USB charging is on", 1200, 1008, w=330)]  # fmt: skip
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.FOREIGN and obs.fields["system_text"] == "Select USB mode"


def test_a_fainted_active_row_is_a_forced_replacement_even_with_back_up() -> None:
    """Run 20261202-213827-tower: the forced screen showed Back for a moment, with Drampa at 0/185 on top."""
    from pcsa.common.types import PartyMember
    from pcsa.phone.screens import _refine

    fainted_top = (PartyMember(0, "Drampa", (0, 185), True), PartyMember(1, "Steelix", (182, 182)))
    fainted_bench = (PartyMember(0, "Steelix", (182, 182)), PartyMember(1, "Drampa", (0, 185), True))
    assert _refine(Screen.PARTY, {"party": fainted_top, "no_back": False}) == Screen.FORCED
    assert _refine(Screen.PARTY, {"party": fainted_bench, "no_back": False}) == Screen.PARTY  # a voluntary switch
    assert _refine(Screen.PARTY, {"party": fainted_bench, "no_back": True}) == Screen.FORCED


def test_vs_cards_at_any_ball_tier_are_a_transition() -> None:
    """The VS intro's trainer cards at Ultra Ball tier, their faded ranks unread (run 20261204-201308-run 00545)."""
    boxes = [box("Ranked Battles", 1000, 40), box("Single Battle", 1000, 110), box("Ultra Ball Tier", 80, 960),
             box("Ultra Ball Tier", 2150, 960), box("pcsa", 650, 1000)]  # fmt: skip
    obs = classify(boxes, frame(), 0.8)
    assert obs.screen == Screen.TRANSITION and obs.reason == "VS intro trainer cards"


def test_team_details_with_the_team_number_unread() -> None:
    """Run 20261205-234829-run: live OCR read Team 4's header as "Team" on every frame, and the page went unknown."""
    boxes = [
        TextBox("Team", 1.0, (870, 108, 950, 152)),
        TextBox("pcsa", 0.999, (1434, 112, 1508, 157)),
        TextBox("Moves & More", 0.958, (912, 219, 1090, 266)),
        TextBox("Stats", 1.0, (1307, 224, 1373, 262)),
        TextBox("Heatran", 1.0, (463, 295, 592, 343)),
        TextBox("Magma Storm", 1.0, (884, 301, 1039, 347)),
        TextBox("Rillaboom", 1.0, (1270, 294, 1422, 343)),
    ]
    assert classify(boxes, frame(), 0.8).screen == Screen.TEAM_DETAILS
    assert classify(boxes[1:], frame(), 0.8).screen != Screen.TEAM_DETAILS  # no header at all: not the page


def test_a_communicating_screen_with_a_gold_half_is_not_a_result() -> None:
    """Run 20261206-175238-run battle 15: the split trainer screen under "Communicating..." in an orange arena passed
    as the gold banner, the battle was ended as a loss at turn 4 and three turns timed out."""
    image = frame(60)
    image[:, 1150:1190] = 0  # the divider
    image[520:780, 1420:1960] = (0, 200, 255)  # a gold right half
    assert classify([], image, 0.8).screen == Screen.RESULT
    waiting = classify([TextBox("Communicating...", 0.99, (1078, 300, 1262, 336))], image, 0.8)
    assert waiting.screen == Screen.WAIT and waiting.reason == "Communicating"
