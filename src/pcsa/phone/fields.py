"""Field extractors: what a recognized screen shows (moves, party, HUD, roster, menus). Reference frame."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from pcsa.common.types import MoveInfo, PartyMember
from pcsa.phone.ocr import TextBox
from pcsa.phone.texts import (
    LINE_LETTERS,
    Rect,
    Texts,
    fraction,
    lime_fraction,
    log_header_lit,
    name_in,
    pp_from_crop,
    red_fraction,
)

MOVE_ROW_TOPS = (500, 628, 756, 884)  # move list rows, 128 px apart
PARTY_ROW_CENTERS = (287, 412, 538)
TEAM_ROW_TOP = 150  # team selection rows, 126 px apart
TEAM_ROW_PITCH = 126
TEAM_ROWS = 6
MARKER_CONFIDENCE = 0.8  # a team row's badge read alone (team_marker)
FOCUS_FRACTION = 0.25
ROW_RAISED = 25  # the moto g play's move rows sit this much higher (run 20261203-033051-tower): both are looked at
PARTY_FOCUS_FRACTION = 0.30
RED_BADGE_FRACTION = 0.2
MIN_PP_ROWS = 2
MIN_NAMED_ROWS = 3
MIN_PARTY_HP = 1
TEAM_MENU: Rect = (600, 170, 2100, 1000)


# The move list's Mega Evolve label: measured on the reference phone (1250-1700); reaches right to the move rows'
# start on the moto g play (1745), whose battle controls sit further right (docs/reg-md.md)
MEGA_BUTTON = (1200, 840, 1740, 1040)


def target(name: str, box: TextBox) -> dict:
    return {"name": name, "center": tuple(round(v) for v in box.center), "box": tuple(round(v) for v in box.bounds)}


# Version 1.3.0 writes how the move fares against the opposing active under its name ("Super effective")
EFFECTIVENESS = re.compile(
    r"^\W*(?:\w\s+)?(?:super effective|not very effective|effective|has no effect|no effect)\W*$"
)


LOG_TURN: Rect = (950, 0, 1400, 175)
LOG_BACK: Rect = (1700, 990, 1880, 1075)  # the open log's Back and Battle Info labels; the party screen's Back
LOG_BATTLE_INFO: Rect = (1330, 990, 1600, 1075)  # sits further right


def log_panel(t: Texts, image: np.ndarray) -> dict | None:
    """The battle log: the heading's turn; with the heading misread, the lit header with the log's own Back and
    Battle Info (its rows would otherwise pass for a battle message)."""
    turn = t.find(r"turn\s*(\d+)", LOG_TURN)
    number = re.search(r"\d+", turn[0].norm) if turn else None
    if number:
        return {"turn": int(number[0])}
    if t.has(r"back", LOG_BACK) and t.has(r"battle info", LOG_BATTLE_INFO) and log_header_lit(image):
        return {"turn": None}
    return None


def move_name(t: Texts, region: Rect) -> str | None:
    """A move row's name: the effectiveness label under it is never the name."""
    names = [b for b in t.any_text(region) if LINE_LETTERS.search(b.text) and not EFFECTIVENESS.match(b.norm)]
    return max(names, key=lambda b: b.confidence).text.strip() if names else None


def move_list(t: Texts, image: np.ndarray, line: Callable | None) -> dict | None:
    """The move screen's rows, or None when the frame is not a settled move list."""
    moves = []
    for slot, top in enumerate(MOVE_ROW_TOPS):
        name = move_name(t, (1740, top, 2060, top + 95))
        pp = fraction(t, (2060, top, 2235, top + 115))
        if name or pp:
            lime = max(lime_fraction(image, (1700, y + 15, 2190, y + 100)) for y in (top, top - ROW_RAISED))
            focused = lime > FOCUS_FRACTION
            moves.append(MoveInfo(slot, name, pp, False, focused))
    shell = t.has(r"move info", (1850, 390, 2280, 500)) or t.has(r"back", (1900, 1000, 2280, 1080))
    if not shell or (
        sum(m.pp is not None for m in moves) < MIN_PP_ROWS and sum(m.name is not None for m in moves) < MIN_NAMED_ROWS
    ):
        return None
    moves = [
        replace(m, pp=pp_from_crop(t, image, MOVE_ROW_TOPS[m.slot], line)) if m.pp is None and m.name else m
        for m in moves
    ]
    # No visual marker for a disabled row is known; a row with name and PP read is judged available.
    unknown = tuple(m.slot for m in moves if m.name is None or m.pp is None)
    mega = t.find(r"mega\W*evolve\W*", MEGA_BUTTON)  # OCR reads "MEGA.EVOLVE" too
    return {
        "moves": tuple(moves),
        "disabled_unknown_slots": unknown,
        "focused_row": next((m.slot for m in moves if m.focused), None),
        "info_open": t.has(r"close", (850, 740, 1200, 900)) or t.has(r"category", (250, 180, 1150, 400)),
        "mega_available": bool(mega),
        "mega_target": target("mega", mega[0]) if mega else None,  # tapped where it was read (live/taps.plan_move)
    }


def party(t: Texts, image: np.ndarray) -> dict | None:
    """Party rows on the party / forced-replacement screen, or None."""
    summary = t.has(r"hide summary|show summary") or t.has(r"moves\s*&\s*more", (850, 60, 1750, 200))
    rows, focused_row = [], None
    for row, center in enumerate(PARTY_ROW_CENTERS):
        hp = fraction(t, (290, center - 5, 560, center + 50))
        name = name_in(t, (290, center - 50, 560, center + 2))
        if hp or name:
            red = red_fraction(image, (275, center + 5, 320, center + 40))
            fainted = hp[0] == 0 if hp is not None else red > RED_BADGE_FRACTION  # HP read decides
            rows.append(PartyMember(row, name, hp, fainted))
            if lime_fraction(image, (275, center - 45, 770, center + 45)) > PARTY_FOCUS_FRACTION:
                focused_row = row
    if not summary or sum(p.hp is not None for p in rows) < MIN_PARTY_HP:
        return None
    return {"party": tuple(rows), "focused_row": focused_row, "no_back": not t.has(r"back", (1700, 940, 2280, 1080))}


def action_hud(t: Texts) -> dict:
    timer = t.find(r"\d{1,2}", (2050, 230, 2230, 320))
    return {
        "active_name": name_in(t, (240, 950, 560, 1030)),
        "active_hp": fraction(t, (300, 1010, 600, 1080)),
        "opponent_name": name_in(t, (1850, 30, 2200, 110)),
        "move_time": int(timer[0].norm) if timer else None,
        "view_log": t.has(r"view log", (100, 300, 450, 460)),
    }


def team_marker(t: Texts, image: np.ndarray | None, line: Callable | None, top: int) -> int | None:
    """A team row's order badge (1-3). The detector boxes no badge on the moto g play (italic outlined digits, run
    20261204-162114-run frame 00026), so the badge's crop is read on its own, digits at 0.89+ there and unpicked
    rows a letter or a weak guess."""
    region = (285, top + 25, 345, top + 110)
    digits = t.find(r"[1-3]", region)
    if digits:
        return int(digits[0].norm)
    read = (
        line(image[region[1] : region[3], region[0] : region[2]]) if line is not None and image is not None else None
    )
    if read is None or read[1] < MARKER_CONFIDENCE or not re.fullmatch(r"[1-3]", read[0]):
        return None
    return int(read[0])


def team_select(t: Texts, image: np.ndarray | None = None, line: Callable | None = None) -> dict | None:
    counter = t.find(r"(\d)\s*/\s*3", (300, 880, 520, 1010))
    prompt = t.has(r"select \d pokemon", (800, 180, 1300, 330))
    confirmed = (counter and (t.has(r"done", (480, 880, 780, 1010)) or prompt)) or (
        prompt and t.has(r"to send into battle\.?", (800, 180, 1300, 350))
    )
    if not confirmed:
        return None
    roster, items, markers = [], [], {}
    for row in range(TEAM_ROWS):
        top = TEAM_ROW_TOP + TEAM_ROW_PITCH * row
        roster.append(name_in(t, (320, top + 5, 560, top + 72)))
        items.append(t.joined((380, top + 72, 760, top + 128)) or None)  # the held item under the name
        marker = team_marker(t, image, line, top)
        if marker is not None:
            markers[row] = marker
    timer = t.find(r"\d\d:\d\d", (480, 20, 700, 90))
    return {
        "selected_count": int(counter[0].norm[0]) if counter else None,
        "roster": tuple(roster),
        "items": tuple(items),
        "markers": markers,
        "timer": timer[0].norm if timer else None,
    }


def result_banner(t: Texts) -> dict | None:
    results = [b for b in t.find(r"(won|lost)\W*") if b.bounds[3] - b.bounds[1] > 70]
    if not results:
        return None
    own = [b for b in results if b.center[0] < 1170]
    side = own or [b for b in results if b.center[0] >= 1170]
    word = side[0].norm.rstrip("!.… ")
    if own:
        return {"outcome": "win" if word.startswith("won") else "loss"}
    return {"outcome": "loss" if word.startswith("won") else "win"}  # only the opponent's half was read


NEWS_HEADING: Rect = (900, 0, 1450, 160)
FOOTER_CLOSE: Rect = (500, 930, 1170, 1075)  # a full-screen page's footer pair: Close left of the middle,
FOOTER_BACK: Rect = (1170, 930, 1900, 1075)  # Back right of it


def footer_close(t: Texts) -> TextBox | None:
    """The Close of a full-screen page's Close and Back footer; None unless exactly that pair shows."""
    close, back = t.find(r"close", FOOTER_CLOSE), t.find(r"back", FOOTER_BACK)
    return close[0] if len(close) == 1 and len(back) == 1 else None


def news_page(t: Texts) -> dict | None:
    """The game's News page, which opens by itself over home after the daily reset (run 20261207-190452-run: 86
    frames, no rule matched). Left by its Close; Back is beside it, so the single-safe-control rule never fits."""
    close = footer_close(t)
    if close is None or not t.has(r"news", NEWS_HEADING):
        return None
    return {"page": "news", "dismiss": target("close", close), "unsafe": ()}


def home_menu(t: Texts) -> dict | None:
    if footer_close(t) is not None:  # a page sliding in over home (the News): its cards take a tap meant for a tile
        return None
    battle = t.find(r"battle", (1240, 220, 1530, 360))
    tiles = sum(t.has(p, (1240, 220, 2100, 780)) for p in (r"box", r"train", r"recruit", r"shop"))
    dock = sum(t.has(p, (500, 990, 1750, 1080)) for p in (r"missions", r"mailbox", r"style", r"submenu"))
    if battle and (tiles >= 2 or dock >= 2):
        return {"target": target("home_battle", battle[0])}
    return None


def battle_modes(t: Texts) -> dict | None:
    ranked = t.find(r"ranked(?: battles)?", (1200, 180, 1800, 300))
    if (
        ranked
        and t.has(r"casual(?: battles)?", (1200, 350, 1800, 470))
        and t.has(r"private(?: battles)?", (1200, 520, 1800, 640))
    ):
        return {"target": target("ranked_battles", ranked[0])}
    return None


def ranked_formats(t: Texts) -> dict | None:
    region: Rect = (1180, 420, 1800, 560)
    single = t.find(r"single battle", region)
    if not single:  # OCR can split the label into two boxes on the same row
        names, battles = t.find(r"single", region), t.find(r"battle", region)
        single = [
            n
            for n in names
            if any(0 < b.center[0] - n.center[0] < 240 and abs(b.center[1] - n.center[1]) < 30 for b in battles)
        ]
    tiers = t.find(r".*tier\s*\|?\s*rank\s*\d+")
    if single and t.has(r"double(?: battle)?", (1180, 690, 1800, 800)) and tiers:
        named = {
            "single": [b for b in tiers if b.center[1] < 680],
            "double": [b for b in tiers if b.center[1] >= 680],
        }
        return {
            "target": target("single_battle", single[0]),
            "tiers": {k: v[0].text.strip() for k, v in named.items() if v},
        }
    return None


def team_page(t: Texts) -> str | None:
    """Which pre-match team page is shown: list, menu, details, stats; None for none or an overlay."""
    if t.has(r"view details", TEAM_MENU) and t.has(r"cancel", TEAM_MENU):
        return "menu"
    if t.has(r"view details|edit team|select this team|cancel|yes|no|ok", (600, 170, 1800, 1000)):
        return None
    header = t.has(r"moves\s*&\s*more", (780, 200, 1210, 280)) and t.has(r"stats", (1200, 200, 1560, 280))
    # "Team" alone counts: live OCR dropped the 4 of "Team 4" on every frame of run 20261205-234829-run
    if header and t.has(r"team(?:\s+\d+)?", (600, 70, 1200, 180)):
        return "stats" if len(t.find(r"sp\.?\s*(?:atk|def)", (330, 280, 2000, 960))) >= TEAM_ROWS else "details"
    if len(t.find(r"team\s+\d+", (330, 120, 2100, 210))) >= 2:
        return "list"
    return None


# Android's own sheets and screens over the game (moto g play, 2 Dec 2026: "Select USB mode" in landscape, "System
# update / Please restart now" in portrait). Never tapped: a tap there changes the phone's settings.
SYSTEM_TEXT = (
    r".*(?:select usb mode|usb charging|use usb for|file transfer|photo & video transfer|system update"
    r"|security update|please restart now|restart now|install now|android system).*"
)
SAFE_CONTROL = r"ok|close|cancel|not now|(?:maybe )?later|no,? thanks|back|done"
UNSAFE_CONTROL = r".*(?:rate|submit|post|review|buy|purchase|confirm purchase|forfeit|quit|edit team|delete|double).*"


def safe_control(t: Texts, region: Rect, pattern: str = SAFE_CONTROL) -> dict | None:
    """Exactly one safe dismiss label inside a region, with no unsafe control sharing it."""
    safe = t.find(pattern, region)
    if len(safe) != 1:
        return None
    unsafe = [b for b in t.find(UNSAFE_CONTROL, region) if b is not safe[0]]
    return {
        "dismiss": target(safe[0].norm, safe[0]),
        "unsafe": tuple(tuple(round(v) for v in b.bounds) for b in unsafe),
    }


def battle_message(t: Texts) -> dict | None:
    message = t.any_text((420, 760, 1800, 890))
    if not message or not any(re.search(r"[a-z]{3,}.*[!.]$", b.norm) for b in message):
        return None
    text = " ".join(b.text for b in message)
    return {"message": text, "outcome_hint": battle_message_outcome(" ".join(b.norm for b in message))}


def battle_message_outcome(text: str) -> str | None:
    """ "You defeated X!" is a win and "You lost to X!" a loss; any other message, None."""
    lower = text.lower()
    if re.search(r"\byou defeated\b", lower):
        return "win"
    return "loss" if re.search(r"\byou lost to\b", lower) else None
