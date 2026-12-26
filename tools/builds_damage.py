"""Damage we took: check the automatic records' builds against the hits their Pokémon dealt to ours, and fix them.

    python tools/builds_damage.py validate [--since ID|DATE] [--until ID|DATE] [--reviewed]
    python tools/builds_damage.py apply [--since ...] [--until ...] [--label L] [--out FILE]

Our HP is logged exactly, so each hit's damage is known. Each build's roll range comes from Champions Gym's damage
arithmetic (engine/src/sim/calc.rs: Showdown's integer steps) with CG's modifiers, written out here because the
installed package exposes no damage call. A hit our side changes in a way not modelled is skipped and counted.

validate writes nothing: it counts the records that fit, lose some builds, need a change, or fit nothing
(--reviewed: the agent- and hand-reviewed records instead, by their top build). apply writes a reviewed file for
`builds_store.py merge` (never the store) and damage-for-review.json beside it. Contradicted builds are dropped; when
no build fits, the species' known builds that fit (store, distributions, pool, ladder) replace them, else the nearest
plausible build (no neutral nature, standard or known spreads, a boosting item, no CG coherence warning); else the
record is left for a reviewer. Only records reviewed by "auto" change."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from builds_common import (
    ROOT,
    STATS,
    SWEEP,
    Lex,
    identity,
    json_text,
    ladder_builds,
    legal,
    load_store,
    pool_builds,
    to_id,
    to_teams_set,
    write_text,
)
from builds_events import item_how, prepare
from builds_refresh import speed_fits
from seen_builds import species_key

from pcsa.common.paths import assets_dir
from pcsa.network.builds import Dex
from pcsa.network.evidence import apply_stage, stat_from_points

RUNS = ROOT / "output" / "runs"
REVIEW_SCHEMA = "pcsa-builds-review/1"
STONE_SHARE = 0.05
SHARE_DIGITS = 4
LEVEL = 50
ROLLS = range(16)
BOOSTING = ("Choice Band", "Choice Specs", "Life Orb", "Expert Belt")
KNOWN_CAP = 5  # known or constructed builds kept for a record
MIN_SHARE = 0.02  # a known build under this share of those kept is dropped
MAX_CHANGED = 2  # parts a constructed build may change (points, nature, item)
DIST_WEIGHT = 5.0  # a distribution's shares count as this many records
CG_REPO = Path(os.environ.get("CG_REPO") or ROOT.parent / "cg-publish")  # read only: tools/data/check_team.py

# Moves from CG 1.1.0 (data/handlers.json, engine/src/sim/data/generated.rs)
MULTIHIT = frozenset("bonerush bulletseed doublehit dragondarts dualwingbeat iciclespear pinmissile populationbomb "
                     "rockblast scaleshot tailslap tripleaxel twinbeam watershuriken".split())  # fmt: skip
FIXED = frozenset("nightshade seismictoss fissure guillotine horndrill sheercold futuresight".split())
# a power or type callback, or a power that depends on the battle: not modelled
VARIABLE = frozenset(
    """fling acrobatics assurance aurawheel avalanche barbbarrage beakblast beatup chillyreception comeuppance
    counter crushgrip dragonenergy electrify electroball endeavor eruption expandingforce facade ficklebeam finalgambit
    flail flyingpress focuspunch grassknot gravapple gyroball hardpress heatcrash heavyslam hex infernalparade lashout
    lastrespects lowkick metalburst mirrorcoat mistyexplosion payback powertrip ragefist ragingbull reversal
    risingvoltage round shellsidearm solarbeam solarblade spitup stompingtantrum storedpower struggle superfang
    temperflare terrainpulse tripleaxel venoshock watershuriken waterspout weatherball""".split()
)
RECOIL = frozenset("axekick bravebird doubleedge flareblitz headsmash highjumpkick lightofruin supercellslam volttackle "
                   "wavecrash wildcharge woodhammer".split())  # fmt: skip
SECONDARY = frozenset(
    """acidspray airslash alluringvoice ancientpower appleacid aquastep aurawheel axekick barbbarrage
    bite bittermalice blazekick blizzard bodyslam bounce breakingswipe bugbuzz bulldoze burningjealousy ceaselessedge
    chargebeam chillingwater crosspoison crunch crushclaw darkpulse direclaw discharge dragonrush drumbeating
    dynamicpunch earthpower eeriespell electroweb energyball extrasensory fakeout fierydance fireblast firefang firelash
    firepunch flamecharge flamethrower flareblitz flashcannon focusblast gravapple gunkshot heatwave hurricane icebeam
    icefang icepunch iciclecrash icywind infernalparade inferno ironhead irontail lavaplume liquidation lowsweep
    luminacrash lunge lusterpurge matchagotcha meteormash mistball moonblast mortalspin mountaingale muddywater mudshot
    mudslap mysticalfire nightdaze nuzzle playrough poisonfang poisonjab pounce psychic psychicnoise psyshieldbash
    pyroball rapidspin razorshell rockslide rocktomb saltcure scald scorchingsands shadowball shellsidearm skittersmack
    skyattack sludgebomb sludgewave snarl snore sparklingaria spiritbreak spiritshackle steelwing stoneaxe strugglebug
    syrupbomb throatchop thunder thunderbolt thunderfang thunderpunch torchsong trailblaze triattack triplearrows
    tropkick upperhand volttackle waterfall waterpulse zapcannon zenheadbutt zingzap""".split()
)
IGNORES_DEF_STAGE = frozenset({"darkestlariat", "sacredsword"})
ALWAYS_CRIT = frozenset({"flowertrick", "frostbreath", "stormthrow"})
TYPE_ITEMS = {"blackbelt": "fighting", "blackglasses": "dark", "charcoal": "fire", "dragonfang": "dragon",
              "fairyfeather": "fairy", "hardstone": "rock", "magnet": "electric", "metalcoat": "steel",
              "miracleseed": "grass", "mysticwater": "water", "nevermeltice": "ice", "poisonbarb": "poison",
              "sharpbeak": "flying", "silkscarf": "normal", "silverpowder": "bug", "softsand": "ground",
              "spelltag": "ghost", "twistedspoon": "psychic"}  # fmt: skip
RESIST_BERRIES = {"occaberry": "fire", "passhoberry": "water", "wacanberry": "electric", "rindoberry": "grass",
                  "yacheberry": "ice", "chopleberry": "fighting", "kebiaberry": "poison", "shucaberry": "ground",
                  "cobaberry": "flying", "payapaberry": "psychic", "tangaberry": "bug", "chartiberry": "rock",
                  "kasibberry": "ghost", "habanberry": "dragon", "colburberry": "dark", "babiriberry": "steel",
                  "roseliberry": "fairy", "chilanberry": "normal"}  # fmt: skip
TYPE_CHANGERS = {"aerilate": "flying", "pixilate": "fairy", "refrigerate": "ice", "galvanize": "electric",
                 "dragonize": "dragon"}  # fmt: skip
PINCH = {"blaze": "fire", "torrent": "water", "overgrow": "grass", "swarm": "bug"}
MOLD_BREAKERS = frozenset({"moldbreaker", "teravolt", "turboblaze"})
# their abilities and items with a damage hook not modelled: the build cannot be judged on that hit
UNMODELLED_THEIRS = frozenset({"rivalry", "slowstart", "protosynthesis", "quarkdrive", "orichalcumpulse",
                               "hadronengine", "normalize", "parentalbond", "metronome"})  # fmt: skip
# our abilities that change the damage we take and are modelled below
OURS_MODELLED = frozenset({"thickfat", "heatproof", "waterbubble", "purifyingsalt", "furcoat", "marvelscale", "grasspelt",
                           "dryskin", "filter", "solidrock", "prismarmor", "icescales", "punkrock", "auraguard", "fluffy",
                           "unaware", "multiscale", "shadowshield"})  # fmt: skip
# our abilities that change the damage we take and are not modelled: the hit is skipped
OURS_UNMODELLED = frozenset({"disguise", "iceface", "protosynthesis", "quarkdrive", "ripen", "friendguard", "wonderguard",
                             "tintedlens", "simple", "contrary"})  # fmt: skip
SCREENS = frozenset({"reflect", "lightscreen", "auroraveil"})
RESULT_MOD = {"super": 1, "extreme": 2, "resisted": -1, "mostly_ineffective": -2}
# rows between their move and our HP loss that leave the hit as it was
BEFORE_HP = frozenset({"crit", "result", "hits", "item", "ability", "types", "boost", "boost_limit", "prepare", "once",
                       "volatile"})  # fmt: skip
ENDS_HIT = frozenset({"move", "turn", "enter", "withdraw", "cause"})


# CG's arithmetic (engine/src/sim/calc.rs) --------------------------------------------------------------------------
def modify(value: int, m4096: int) -> int:
    """modify(value, m/4096): round half down."""
    return ((value * m4096 & 0xFFFFFFFF) + 2047) // 4096


def chain(mods: list[int]) -> int:
    """chainModify over the list (each step rounds half up), from 4096."""
    out = 4096
    for m in mods:
        out = (out * m + 2048) >> 12
    return out


def hit_damage(bp: int, atk: int, dfn: int, roll: int, h: dict) -> int:
    """hit_damage for a single target, not Parental Bond's second hit."""
    d = ((2 * LEVEL // 5 + 2) * bp * atk & 0xFFFFFFFF) // max(dfn, 1) // 50 + 2
    d = modify(d, h["weather"])
    if h["crit"]:
        d = d * 3 // 2
    d = d * (100 - roll) // 100
    if h["stab"] is not None:
        d = modify(d, h["stab"])
    tm = max(-6, min(6, h["type_mod"]))
    for _ in range(abs(tm)):
        d = d * 2 if tm > 0 else d // 2
    if h["burn"]:
        d = modify(d, 2048)
    d = modify(d, h["final"])
    return 1 if d == 0 else d % 65536


# Tables -----------------------------------------------------------------------------------------------------------
@dataclass
class Tables:
    """CG's species, moves, type chart and natures (assets/game/cg)."""

    species: dict
    moves: dict
    chart: dict
    dex: Dex

    @classmethod
    def load(cls) -> Tables:
        root = assets_dir() / "game" / "cg"
        read = lambda n: json.loads((root / f"{n}.json").read_text(encoding="utf-8"))[n]  # noqa: E731
        return cls(read("species"), read("moves"), read("typechart"), Dex.load())

    def types(self, sid: str) -> list[str]:
        return [t.lower() for t in (self.species.get(sid) or {}).get("types") or []]

    def stats(self, sid: str, nature: str, points: dict) -> dict[str, int] | None:
        base = (self.species.get(sid) or {}).get("baseStats")
        if not base:
            return None
        nat = self.dex.natures.get(to_id(nature), (None, None))
        return {s: stat_from_points(int(base[s]), int(points.get(s) or 0), s, nat) for s in STATS}

    def mega_ability(self, sid: str) -> str | None:
        """A Mega form's one ability; None when it has several or none."""
        abilities = list(((self.species.get(sid) or {}).get("abilities") or {}).values())
        return to_id(abilities[0]) if len(abilities) == 1 else None

    def is_mega(self, sid: str) -> bool:
        return str((self.species.get(sid) or {}).get("forme") or "").startswith("Mega")

    def type_mod(self, mtype: str, defender: list[str], move: str) -> int | None:
        """Effectiveness as a sum of x2 steps; None when immune."""
        total = 0
        for t in defender:
            m = 2.0 if move == "freezedry" and t == "water" else float(self.chart.get(mtype, {}).get(t, 1.0))
            if m == 0:
                return None
            total += {2.0: 1, 0.5: -1}.get(m, 0)
        return total


# The hits of one battle -------------------------------------------------------------------------------------------
@dataclass
class Hit:
    key: str  # the record their attacker's builds are in
    turn: int
    move: str
    mon: str
    form: str  # their form at the hit (the base species when none)
    our_mon: str
    before: int = 0
    after: int = 0
    max_hp: int = 0
    crit: bool = False
    result: int = 0  # the log's effectiveness, in x2 steps
    hp_rows: int = 0
    berry: bool = False
    skip: str | None = None
    their: dict = field(default_factory=dict)
    ours: dict = field(default_factory=dict)
    weather: str = ""
    terrain: str = ""

    def damage(self) -> int:
        return self.before - self.after

    def text(self) -> str:
        what = f"{self.damage()}+ (KO)" if self.after == 0 else str(self.damage())
        return f"{self.move} did {what} to our {self.our_mon} on turn {self.turn}"


class Watch:
    """One battle's events read for the hits of their Pokémon on ours, with the state each hit needs."""

    def __init__(self, start: dict, preview: list[str], lex: Lex, tab: Tables) -> None:
        self.lex, self.tab, self.preview, self.bid = lex, tab, preview, str(start.get("battle") or "")
        self.own = {to_id(s.get("species")): s for s in start.get("own_team") or []}
        self.item = {sid: to_id(s.get("item")) for sid, s in self.own.items()}
        self.item_changed: set[str] = set()
        self.active: dict[str, str] = {}
        self.form: dict[tuple, str] = {}
        self.stage: dict[str, dict[str, int]] = {"own": {}, "opp": {}}
        self.stage_unknown: dict[str, bool] = {"own": False, "opp": False}
        self.passing: set[str] = set()
        self.status: dict[tuple, str] = {}
        self.types: dict[str, list[str] | None] = {"own": None, "opp": None}
        self.their_item: dict[str, str] = {}
        self.ability_changed: set[tuple] = set()
        self.transformed: set[tuple] = set()
        self.flash_fire: set[str] = set()
        self.busted: set[str] = set()
        self.weather = self.terrain = ""
        self.screens: set[str] = set()
        self.pct: dict[str, int] = {}
        self.faints = 0
        self.faints_in: dict[str, int] = {}  # their mon -> their side's faints when it came in (Supreme Overlord)
        self.first_type: dict[str, str] = {}  # their mon -> its first move's type this stay (Protean, Libero)
        self.charged: set[str] = set()
        self.turn = 0
        self.moved: set[str] = set()  # sides that moved this turn
        self.entered: set[str] = set()  # sides whose Pokémon came in this turn
        self.hits: list[Hit] = []
        self.open: Hit | None = None

    def feed(self, events: list[dict]) -> list[Hit]:
        for e in events:
            if not isinstance(e, dict):
                continue
            k, side = e.get("k"), e.get("side")
            if self.open is not None and not self._continues(e):
                self._close()
            if k == "turn":
                self.turn, self.moved, self.entered = int(e.get("n") or self.turn + 1), set(), set()
                continue
            if k == "hp" and side == "own" and self.open is not None:
                self._hp(e)
            elif k in ("crit", "result", "hits") and self.open is not None:
                self._note(e)
            elif k == "item" and side == "own" and self.open is not None and to_id(e.get("item")).endswith("berry"):
                self.open.berry = True
            self._state(e)
            if k == "move" and side == "opp":
                self._start(e)
            if k == "move" and side in ("own", "opp"):
                self.moved.add(str(side))
        if self.open is not None:
            self._close()
        return self.hits

    def _continues(self, e: dict) -> bool:
        assert self.open is not None
        k = e.get("k")
        if not self.open.hp_rows:
            return k in BEFORE_HP or (k == "hp" and e.get("side") == "own")
        return k not in ENDS_HIT

    def _start(self, e: dict) -> None:
        mon = to_id(e.get("mon"))
        key = f"{self.bid}/{species_key(mon, self.preview, self.lex)}"
        hit = Hit(key=key, turn=self.turn, move=to_id(e.get("move")), mon=mon,
                  form=self.form.get(("opp", mon), mon), our_mon=self.active.get("own", ""))  # fmt: skip
        if e.get("disguised_as"):
            hit.skip = "illusion"
        elif ("opp", mon) in self.transformed:
            hit.skip = "transformed"
        elif ("opp", mon) in self.ability_changed:
            hit.skip = "their ability changed"
        elif self.their_item.get(mon) == "changed":
            hit.skip = "their item changed hands"
        elif self.stage_unknown["opp"]:
            hit.skip = "their stages unknown (Baton Pass or a reset)"
        self.open = hit

    def _note(self, e: dict) -> None:
        assert self.open is not None
        k = e.get("k")
        if k == "crit":
            self.open.crit = True
        elif k == "result":
            self.open.result = RESULT_MOD.get(str(e.get("how")), 0)
        elif k == "hits" and int(e.get("n") or 1) > 1:
            self.open.hp_rows = max(self.open.hp_rows, 2)

    def _hp(self, e: dict) -> None:
        hit = self.open
        assert hit is not None
        if e.get("dir") != "lost" or not isinstance(e.get("before"), int) or not isinstance(e.get("after"), int):
            hit.skip = hit.skip or "our HP not exact"
            hit.hp_rows += 1
            return
        hit.hp_rows += 1
        if hit.hp_rows > 1:
            return
        mon = to_id(e.get("mon"))
        hit.our_mon, hit.before, hit.after = mon, int(e["before"]), int(e["after"])
        hit.form = self.form.get(("opp", hit.mon), hit.mon)
        hit.crit = hit.crit or hit.move in ALWAYS_CRIT
        hit.weather, hit.terrain = self.weather, self.terrain
        hit.their = {"stage": dict(self.stage["opp"]), "status": self.status.get(("opp", hit.mon), ""),
                     "types": self.types["opp"], "pct": self.pct.get(hit.mon, 100),
                     "item_lost": self.their_item.get(hit.mon) == "lost", "faints": self.faints,
                     "flash_fire": hit.mon in self.flash_fire, "we_moved": "own" in self.moved,
                     "faints_in": self.faints_in.get(hit.mon, 0), "first_type": self.first_type.get(hit.mon),
                     "charged": hit.mon in self.charged}  # fmt: skip
        reason = self._ours(hit, mon)
        hit.skip = hit.skip or reason

    def _ours(self, hit: Hit, mon: str) -> str | None:
        """Fill our side of the hit; the reason to skip it, if any."""
        s = self.own.get(mon)
        if s is None or not isinstance(s.get("stats"), dict):
            return "our set unknown"
        form = self.form.get(("own", mon), mon)
        ability = to_id(s.get("ability"))
        stats = {k: int(v) for k, v in s["stats"].items()}
        if form != mon:
            mega = self.tab.stats(form, s.get("nature") or "", s.get("points") or {})
            if mega is None:
                return "our form unknown"
            stats = {**mega, "hp": stats["hp"]}
            ability = self.tab.mega_ability(form) if self.tab.is_mega(form) else None
            if ability is None:
                return "our Mega's ability unknown"
        hit.max_hp = stats["hp"]
        hit.ours = {"stats": stats, "stage": dict(self.stage["own"]), "types": self.types["own"] or self.tab.types(form),
                    "ability": ability, "item": self.item.get(mon, ""), "status": self.status.get(("own", mon), ""),
                    "entered": "own" in self.entered, "species": mon, "busted": mon in self.busted}  # fmt: skip
        if ("own", mon) in self.ability_changed:
            return "our ability changed"
        if mon in self.item_changed:
            return "our item changed hands"
        if self.stage_unknown["own"]:
            return "our stages unknown"
        if self.screens:
            return "screens on our team"
        return None

    def _close(self) -> None:
        hit, self.open = self.open, None
        if hit is None:
            return
        if (self.tab.moves.get(hit.move) or {}).get("type") == "electric":
            self.charged.discard(hit.mon)
        if hit.hp_rows:
            self.hits.append(hit)

    def _state(self, e: dict) -> None:  # noqa: C901, PLR0912
        k, side, mon = e.get("k"), e.get("side"), to_id(e.get("mon"))
        if k == "enter" and side in ("own", "opp"):
            self.active[side] = mon
            self.types[side] = None
            self.entered.add(side)
            if side == "opp":
                self.faints_in[mon] = self.faints
                self.first_type.pop(mon, None)
                self.charged.discard(mon)
            if side in self.passing:
                self.passing.discard(side)
                self.stage_unknown[side] = True  # Baton Pass: the stages come over, unread here
            else:
                self.stage[side], self.stage_unknown[side] = {}, False
        elif k == "move" and side in ("own", "opp") and to_id(e.get("move")) == "batonpass":
            self.passing.add(side)
        elif k == "move" and side == "opp" and not e.get("called_by"):
            self.first_type.setdefault(mon, str((self.tab.moves.get(to_id(e.get("move"))) or {}).get("type") or ""))
        elif k == "fail" and side in self.passing:
            self.passing.discard(side)
        elif k in ("mega", "form") and side in ("own", "opp") and e.get("form"):
            self.form[(side, mon)] = to_id(e["form"])
            if side == "own" and to_id(e["form"]).endswith("busted"):
                self.busted.add(mon)
        elif k == "boost" and side in ("own", "opp"):
            st = self.stage[side]
            for s in e.get("stats") or []:
                st[s] = max(-6, min(6, st.get(s, 0) + int(e.get("by") or 0)))
        elif k == "boost_reset":
            for s in [side] if side in ("own", "opp") else ["own", "opp"]:
                what, st = e.get("what"), self.stage[s]
                if what == "negative":
                    self.stage[s] = {x: max(v, 0) for x, v in st.items()}
                elif what == "positive":
                    self.stage[s] = {x: min(v, 0) for x, v in st.items()}
                elif what in (None, "all", "haze", "clear"):
                    self.stage[s] = {}
                else:
                    self.stage_unknown[s] = True
        elif k == "status" and side in ("own", "opp"):
            self.status[(side, mon)] = str(e.get("status") or "")
        elif k == "cure" and side in ("own", "opp"):
            self.status.pop((side, mon), None)
        elif k == "types" and side in ("own", "opp"):
            now = self.types[side] or self.tab.types(self.form.get((side, mon), mon))
            self.types[side] = [str(e["type"])] if e.get("type") else [t for t in now if t != e.get("lose")]
        elif k == "weather":
            self.weather = to_id(e.get("weather")) if e.get("what") != "end" else ""
        elif k == "field" and "terrain" in to_id(e.get("effect")):
            on = e.get("what") == "start"
            self.terrain = (
                to_id(e.get("effect")) if on else ("" if self.terrain == to_id(e.get("effect")) else self.terrain)
            )
        elif k == "side" and side == "own" and to_id(e.get("effect")) in SCREENS:
            (self.screens.add if e.get("what") == "start" else self.screens.discard)(to_id(e.get("effect")))
        elif k == "item" and side == "own" and e.get("item"):
            if e.get("what") in ("received", "found"):
                self.item[mon] = to_id(e["item"])
                self.item_changed.add(mon)
            elif item_how(to_id(e["item"]), e.get("what")) in ("consumed", "removed"):
                self.item[mon] = ""
        elif k == "item" and side == "opp" and e.get("item"):
            if e.get("what") in ("received", "found"):
                self.their_item[mon] = "changed"
            elif item_how(to_id(e["item"]), e.get("what")) in ("consumed", "removed"):
                self.their_item.setdefault(mon, "lost")
        elif k == "hp" and side == "opp" and isinstance(e.get("after_pct"), int):
            self.pct[mon] = int(e["after_pct"])
        elif k == "faint" and side == "opp":
            self.faints += 1
        elif k == "transform" and side in ("own", "opp"):
            self.transformed.add((side, mon))
        elif k == "ability_change" and side in ("own", "opp"):
            self.ability_changed.add((side, mon))
        elif k == "volatile" and side == "opp" and e.get("effect") == "type_power_rose":
            self.flash_fire.add(mon)
        elif k == "volatile" and side == "opp" and e.get("effect") == "charge":
            self.charged.add(mon)


def hit_skip(hit: Hit, tab: Tables) -> str | None:
    """Why a hit says nothing of their build, or None."""
    move = tab.moves.get(hit.move) or {}
    if move.get("category") not in ("physical", "special"):
        return "not an attack"
    if hit.skip:
        return hit.skip
    if hit.move in FIXED:
        return "fixed damage"
    if hit.move in MULTIHIT or hit.hp_rows > 1:
        return "multi-hit"
    if hit.move in VARIABLE:
        return "move power or type varies"
    ours = hit.ours
    ability = ours["ability"]
    if ability in ("multiscale", "shadowshield") and hit.before >= hit.max_hp:
        return "our Multiscale at full HP"
    if ability in OURS_UNMODELLED and not (ability == "disguise" and ours["busted"]):
        return f"our {ability}"
    if hit.after == 1:
        return "1 HP left (Focus Sash, Sturdy or Endure)"
    mtype = move.get("type")
    tm = tab.type_mod(str(mtype), ours["types"], hit.move)
    berry = RESIST_BERRIES.get(ours["item"])
    if hit.berry or (berry == mtype and (berry == "normal" or (tm or 0) > 0)):
        return "resist berry"
    if (hit.weather == "sandstorm" and "rock" in ours["types"]) or (
        hit.weather == "snowscape" and "ice" in ours["types"]
    ):
        return "sand or snow"
    if tm is None:
        return "immune by our types"
    if tm != hit.result and mtype != "normal":
        return "effectiveness differs from the log"
    return None


# One build on one hit ---------------------------------------------------------------------------------------------
def grounded(types: list[str], ability: str, item: str) -> bool:
    return "flying" not in types and ability != "levitate" and item != "airballoon"


def damage_range(hit: Hit, b: dict, tab: Tables) -> tuple[int, int] | None:  # noqa: C901, PLR0912, PLR0915
    """The build's lowest and highest damage on the hit (the logged crit), or None when it cannot be judged."""
    species = to_id(b["species"])
    form = hit.form if hit.form in tab.species and hit.form != hit.mon else species
    if form == "aegislash" and to_id(b["ability"]) == "stancechange":
        form = "aegislashblade"  # Stance Change: the Blade form attacks
    stats = tab.stats(form, b["nature"], b["points"])
    if stats is None:
        return None
    ability = (tab.mega_ability(form) or "") if tab.is_mega(form) else to_id(b["ability"])
    item = "" if hit.their["item_lost"] else to_id(b["item"])
    if ability in UNMODELLED_THEIRS or item in UNMODELLED_THEIRS:
        return None
    ours, their = hit.ours, hit.their
    move = tab.moves[hit.move]
    physical = move["category"] == "physical"
    flags = set(move.get("flags") or [])
    mtype = str(move["type"])
    if mtype == "normal" and ability in TYPE_CHANGERS:
        mtype, changed = TYPE_CHANGERS[ability], True
    elif ability == "liquidvoice" and "sound" in flags:
        mtype, changed = "water", False
    else:
        changed = False
    tm = tab.type_mod(mtype, ours["types"], hit.move)
    if tm is None or tm != hit.result:
        return None
    our_ab = "" if ability in MOLD_BREAKERS else ours["ability"]
    att_types = their["types"] or tab.types(form)
    if ability in ("protean", "libero") and their["first_type"]:
        att_types = [their["first_type"]]
    pct = int(their["pct"])
    status = their["status"]
    # base power
    bp_mods: list[int] = []
    bp = int(move["basePower"])
    if TYPE_ITEMS.get(item) == mtype:
        bp_mods.append(4915)
    elif (item == "muscleband" and physical) or (item == "wiseglasses" and not physical):
        bp_mods.append(4505)
    if ability == "technician" and modify(bp, chain(bp_mods)) <= 60:
        bp_mods.append(6144)
    ab_bp = {"toughclaws": (5325, "contact" in flags), "sharpness": (6144, "slicing" in flags),
             "megalauncher": (6144, "pulse" in flags), "strongjaw": (6144, "bite" in flags),
             "ironfist": (4915, "punch" in flags), "sheerforce": (5325, hit.move in SECONDARY or hit.move == "electroshot"),
             "punkrock": (5325, "sound" in flags), "reckless": (4915, hit.move in RECOIL),
             "sandforce": (5325, hit.weather == "sandstorm" and mtype in ("rock", "ground", "steel")),
             "analytic": (5325, their["we_moved"]),
             "toxicboost": (8192, physical and status in ("psn", "tox")),
             "flareboost": (6144, not physical and status == "brn"),
             "darkaura": (5448, mtype == "dark"), "fairyaura": (5448, mtype == "fairy")}  # fmt: skip
    if ability in ab_bp and ab_bp[ability][1]:
        bp_mods.append(ab_bp[ability][0])
    if changed:
        bp_mods.append(4915)
    if ability == "supremeoverlord" and their["faints_in"]:
        bp_mods.append([4096, 4506, 4915, 5325, 5734, 6144][min(int(their["faints_in"]), 5)])
    if their["charged"] and mtype == "electric":
        bp_mods.append(8192)
    if hit.move == "knockoff" and ours["item"] and not _own_stone(ours, tab):
        bp_mods.append(6144)
    att_ground = grounded(att_types, ability, item)
    def_ground = grounded(ours["types"], our_ab, ours["item"])
    terrain = hit.terrain
    if terrain == "electricterrain" and mtype == "electric" and att_ground:
        bp_mods.append(5325)
    elif terrain == "grassyterrain" and hit.move in ("earthquake", "bulldoze") and def_ground:
        bp_mods.append(2048)
    elif terrain == "grassyterrain" and mtype == "grass" and att_ground:
        bp_mods.append(5325)
    elif terrain == "mistyterrain" and mtype == "dragon" and def_ground:
        bp_mods.append(2048)
    elif terrain == "psychicterrain" and mtype == "psychic" and att_ground:
        bp_mods.append(5325)
    if our_ab == "dryskin" and mtype == "fire":
        bp_mods.append(5120)
    bp = max(1, modify(bp, chain(bp_mods)))
    # attack
    unaware_ours = our_ab == "unaware"
    if hit.move == "foulplay":
        a_val, a_stage = ours["stats"]["atk"], ours["stage"].get("atk", 0)
    else:
        a_stat = "def" if hit.move == "bodypress" else ("atk" if physical else "spa")
        a_val, a_stage = stats[a_stat], their["stage"].get(a_stat, 0)
    if (hit.crit and a_stage < 0) or unaware_ours:
        a_stage = 0
    atk = apply_stage(a_val, a_stage)
    if ability == "hustle" and physical:
        atk = modify(atk, 6144)
    a_mods: list[int] = []
    if (item == "choiceband" and physical) or (item == "choicespecs" and not physical):
        a_mods.append(6144)
    if ability in PINCH and PINCH[ability] == mtype:
        if pct == 33:  # floored: a third of HP is 33.3%
            return None
        if pct <= 32:
            a_mods.append(6144)
    if ability == "defeatist":
        if pct == 50:
            return None
        if pct < 50:
            a_mods.append(2048)
    ab_atk = {"hugepower": (8192, physical), "purepower": (8192, physical), "gorillatactics": (6144, physical),
              "guts": (6144, physical and bool(status)), "waterbubble": (8192, mtype == "water"),
              "steelworker": (6144, mtype == "steel"), "transistor": (5325, mtype == "electric"),
              "dragonsmaw": (6144, mtype == "dragon"), "rockypayload": (6144, mtype == "rock"),
              "firemane": (6144, mtype == "fire"),
              "solarpower": (6144, not physical and hit.weather == "sunnyday"),
              "stakeout": (8192, ours["entered"])}  # fmt: skip
    if ability in ab_atk and ab_atk[ability][1]:
        a_mods.append(ab_atk[ability][0])
    if their["flash_fire"] and mtype == "fire":
        a_mods.append(6144)
    if (our_ab == "thickfat" and mtype in ("fire", "ice")) or (
        our_ab in ("heatproof", "waterbubble") and mtype == "fire"
    ):
        a_mods.append(2048)
    if our_ab == "purifyingsalt" and mtype == "ghost":
        a_mods.append(2048)
    atk = modify(atk, chain(a_mods))
    # defence
    d_stat = "def" if physical or hit.move == "psyshock" else "spd"
    d_stage = ours["stage"].get(d_stat, 0)
    if (hit.crit and d_stage > 0) or ability == "unaware" or hit.move in IGNORES_DEF_STAGE:
        d_stage = 0
    dfn = apply_stage(ours["stats"][d_stat], d_stage)
    d_mods: list[int] = []
    if d_stat == "spd" and ours["item"] == "assaultvest":
        d_mods.append(6144)
    if d_stat == "def" and (our_ab == "furcoat"):
        d_mods.append(8192)
    if d_stat == "def" and our_ab == "marvelscale" and ours["status"]:
        d_mods.append(6144)
    if d_stat == "def" and our_ab == "grasspelt" and terrain == "grassyterrain":
        d_mods.append(6144)
    if (ability == "swordofruin" and d_stat == "def") or (ability == "beadsofruin" and d_stat == "spd"):
        d_mods.append(3072)
    dfn = modify(dfn, chain(d_mods))
    # the rest
    w = "sunnyday" if ability == "megasol" else ("" if ours["item"] == "utilityumbrella" else hit.weather)
    weather = 4096
    if w in ("sunnyday", "raindance"):
        up, down = ("fire", "water") if w == "sunnyday" else ("water", "fire")
        weather = 6144 if mtype == up else 2048 if mtype == down else 4096
    stab = 8192 if ability == "adaptability" else 6144
    f_mods: list[int] = []
    if item == "lifeorb":
        f_mods.append(5324)
    if item == "expertbelt" and tm > 0:
        f_mods.append(4915)
    ab_final = {"sniper": (6144, hit.crit), "tintedlens": (8192, tm < 0), "neuroforce": (5120, tm > 0)}
    if ability in ab_final and ab_final[ability][1]:
        f_mods.append(ab_final[ability][0])
    our_final = {"filter": (3072, tm > 0), "solidrock": (3072, tm > 0), "prismarmor": (3072, tm > 0),
                 "icescales": (2048, not physical), "punkrock": (2048, "sound" in flags),
                 "auraguard": (2048, "contact" in flags),
                 "fluffy": (8192 if mtype == "fire" and "contact" not in flags else 2048,
                            (mtype == "fire") != ("contact" in flags))}  # fmt: skip
    if our_ab in our_final and our_final[our_ab][1]:
        f_mods.append(our_final[our_ab][0])
    burn = status == "brn" and physical and ability != "guts" and hit.move != "facade"
    h = {"weather": weather, "crit": hit.crit, "stab": stab if mtype in att_types else 4096, "type_mod": tm,
         "burn": burn, "final": chain(f_mods)}  # fmt: skip
    rolls = [hit_damage(bp, atk, dfn, r, h) for r in ROLLS]
    return min(rolls), max(rolls)


def _own_stone(ours: dict, tab: Tables) -> bool:
    """Our item is our species' Mega stone (Knock Off cannot take it)."""
    item = ours["item"]
    return any(to_id(sp.get("requiredItem")) == item and to_id(sp.get("baseSpecies")) == to_id(ours["species"])
               for sp in tab.species.values() if sp.get("requiredItem"))  # fmt: skip


def fits(hit: Hit, b: dict, tab: Tables) -> bool | None:
    """Whether the build's roll range holds the hit's damage (a knock-out: reaches our HP); None: not judged."""
    got = damage_range(hit, b, tab)
    if got is None:
        return None
    lo, hi = got
    return hi >= hit.before if hit.after == 0 else lo <= hit.damage() <= hi


def verdict(hits: list[Hit], b: dict, tab: Tables) -> bool | None:
    """False when a hit contradicts the build, True when one fits and none contradicts, None when none is judged."""
    got = [fits(h, b, tab) for h in hits]
    if False in got:
        return False
    return True if True in got else None


# The nearest change that fits -------------------------------------------------------------------------------------
@dataclass
class Context:
    """What a record's change must respect."""

    confirmed: dict
    taken: set[str]  # items teammates confirmed (Item Clause)
    tab: Tables
    lex: Lex
    used: set[str]  # attacking stats the hits use
    known: list[tuple[dict, dict, float]] = field(
        default_factory=list
    )  # the species' known builds: build, source, weight
    coherence: Callable[[dict], list] = lambda b: []  # CG's coherence warnings on a build

    @property
    def known_builds(self) -> list[dict]:
        return [b for b, _, _ in self.known]


def attack_stats(hits: list[Hit], tab: Tables) -> set[str]:
    out = set()
    for h in hits:
        if h.move == "foulplay":
            continue
        cat = tab.moves[h.move]["category"]
        out.add("def" if h.move == "bodypress" else "atk" if cat == "physical" else "spa")
    return out & {"atk", "spa"}


def move_sides(b: dict, tab: Tables) -> tuple[set[str], bool]:
    """(the attacking stats the build's moves use, whether it has a status move)."""
    cats = [(tab.moves.get(to_id(m)) or {}).get("category") for m in b["moves"]]
    used = {"atk" if c == "physical" else "spa" for c in cats if c in ("physical", "special")}
    return used, "status" in cats


def item_options(b: dict, ctx: Context, others: list[str]) -> list[str]:
    """Boosting items the battle allows (a confirmed item stays), and the record's non-boosting items when the build
    holds a boosting one."""
    if ctx.confirmed.get("item") or ctx.confirmed.get("mega"):
        return []
    used, status = move_sides(b, ctx.tab)
    ruled = {to_id(i) for i in ctx.confirmed.get("ruled_out") or []} | ctx.taken
    out = []
    for item in BOOSTING:
        if to_id(item) in ruled or to_id(item) == to_id(b["item"]):
            continue
        if item.startswith("Choice") and status:
            continue
        if (item == "Choice Band" and "atk" not in used) or (item == "Choice Specs" and "spa" not in used):
            continue
        out.append(item)
    if b["item"] in BOOSTING:
        out += [i for i in dict.fromkeys(others) if i not in BOOSTING and to_id(i) not in ruled]
    return out


def point_patterns(b: dict, used: set[str], known: list[dict]) -> list[tuple[dict, int]]:
    """Spreads a changed build may take, with a cost: the build's own (0), a known spread of the species (1), or a
    standard one (2): two stats at 32, two points in HP or a defence, nothing in an attacking stat no move uses."""
    out: dict[tuple, tuple[dict, int]] = {}

    def add(p: dict, cost: int) -> None:
        if any(p[s] for s in ("atk", "spa") if s not in used):
            return
        k = tuple(p[s] for s in STATS)
        if k not in out or out[k][1] > cost:
            out[k] = ({s: int(p[s]) for s in STATS}, cost)

    add(dict(b["points"]), 0)
    for kb in known:
        add(dict(kb["points"]), 1)
    pool = [s for s in ("atk", "spa") if s in used] + ["spe", "hp", "def", "spd"]
    for i, x in enumerate(pool):
        for y in pool[i + 1 :]:
            p = dict.fromkeys(STATS, 0)
            p[x] = p[y] = 32
            for rest in ("hp", "def", "spd"):
                if p[rest] == 0:
                    add({**p, rest: 2}, 2)
    base = b["points"]
    return [(p, c) for p, c in out.values() if not (base["hp"] >= 16 and p["hp"] < 16)]


def nature_choices(side: set[str], used: set[str], tab: Tables) -> list[str]:
    """Natures a real set runs: never neutral, no plus on an attacking stat no move uses; a one-sided set lowers the
    attacking stat it does not use, a mixed set raises an attacking stat or Speed and lowers a defence."""
    out = []
    for nid, (plus, minus) in sorted(tab.dex.natures.items()):
        if not plus or plus == minus or (plus in ("atk", "spa") and plus not in used):
            continue
        if len(side) == 1 and minus != ({"atk", "spa"} - side).pop():
            continue
        if len(side) == 2 and not (plus in ("atk", "spa", "spe") and minus in ("def", "spd")):
            continue
        out.append(nid)
    return out


def plausible(b: dict, ctx: Context) -> bool:
    """CG's coherence rules give no warning; a Speed nature has 28+ Speed points and a Speed-lowering one under 20;
    a nature raising an attacking stat has 16+ points in it; a set with no attacking points raises a defence."""
    nat = ctx.tab.dex.natures.get(to_id(b["nature"]))
    if not nat or not nat[0]:
        return False
    p = b["points"]
    if (nat[0] == "spe" and p["spe"] < 28) or (nat[1] == "spe" and p["spe"] >= 20):
        return False
    if nat[0] in ("atk", "spa") and p[nat[0]] < 16:
        return False
    used, _ = move_sides(b, ctx.tab)
    if used and all(p[s] < 16 for s in used) and nat[0] not in ("def", "spd"):
        return False
    return not ctx.coherence(b)


def hits_gap(cand: dict, hits: list[Hit], tab: Tables) -> float | None:
    """How far inside the ranges the hits fall (0 at the middles); None when a hit falls outside."""
    gap = 0.0
    for h in hits:
        got = damage_range(h, cand, tab)
        if got is None:
            continue
        lo, hi = got
        if (h.after == 0 and hi < h.before) or (h.after and not lo <= h.damage() <= hi):
            return None
        gap += 0.0 if h.after == 0 else abs(h.damage() - (lo + hi) / 2) / max(hi - lo, 1)
    return gap


def with_confirmed(kb: dict, src: dict, rec: dict, ctx: Context) -> tuple[dict, dict] | None:
    """A known build with the record's confirmed parts put in; None when it cannot hold them."""
    conf = rec["confirmed"]
    ruled = {to_id(i) for i in conf.get("ruled_out") or []} | ctx.taken
    b = {k: kb[k] for k in ("item", "ability", "nature", "points", "moves")}
    b = {**b, "species": rec["species"], "points": dict(b["points"]), "moves": list(b["moves"])}
    src = dict(src)
    item = conf.get("item")
    if item:
        if to_id(b["item"]) != to_id(item):
            b["item"], src["item"] = item, "confirmed"
    elif to_id(b["item"]) in ruled or (is_stone(b["item"], ctx.lex) and not conf.get("mega")):
        return None
    if conf.get("ability") and to_id(b["ability"]) != to_id(conf["ability"]):
        b["ability"], src["ability"] = conf["ability"], "confirmed"
    have = {to_id(m) for m in b["moves"]}
    missing = [m for m in conf.get("moves") or [] if to_id(m) not in have]
    if missing:
        keep = {to_id(m) for m in conf.get("moves") or []}
        free = [i for i, m in enumerate(b["moves"]) if to_id(m) not in keep]
        if len(free) < len(missing):
            return None
        for i, m in zip(reversed(free), missing, strict=False):
            b["moves"][i] = m
        src["moves"] = "confirmed" if len(missing) == len(b["moves"]) else src.get("moves", "authored")
    if not speed_fits(b, conf, ctx.tab.dex):
        return None
    return b, src


def known_fits(rec: dict, hits: list[Hit], ctx: Context) -> list[dict]:
    """The species' known builds (store, distributions, pool, ladder) that fit every judged hit, most common first,
    shares by how common (at most KNOWN_CAP)."""
    found: dict[tuple, tuple[dict, dict, float]] = {}
    for kb, src, weight in ctx.known:
        got = with_confirmed(kb, src, rec, ctx)
        if got is None:
            continue
        b, s = got
        k = identity(b)
        if k in found:
            found[k] = (found[k][0], found[k][1], found[k][2] + weight)
        else:
            found[k] = (b, s, weight)
    out = []
    for b, s, weight in sorted(found.values(), key=lambda t: -t[2]):
        if verdict(hits, b, ctx.tab) is not True or not plausible(b, ctx):
            continue
        out.append({**b, "share": weight, "source": s})
        if len(out) == KNOWN_CAP:
            break
    total = sum(b["share"] for b in out)
    return [b for b in out if b["share"] >= MIN_SHARE * total]


def constructed(b: dict, hits: list[Hit], ctx: Context, others: list[str]) -> tuple[dict, list[str]] | None:
    """The plausible build nearest the record's build (fewest parts changed, known spreads before standard ones,
    Speed changed last) that fits every judged hit and the speed bounds; (build, parts changed) or None."""
    used, _ = move_sides(b, ctx.tab)
    side = (ctx.used | {s for s in ("atk", "spa") if b["points"][s] >= 16}) & used
    if not side:
        return None
    keep = {s for s in ctx.used if b["points"][s] >= 16}  # an invested stat the hits use stays invested
    pts = [(p, c) for p, c in point_patterns(b, used, ctx.known_builds) if all(p[s] >= 16 for s in keep)]
    nats = nature_choices(side, used, ctx.tab)
    items = ["", *item_options(b, ctx, others)]
    best: tuple | None = None
    for (p, pcost), nat, item in product(pts, nats, items):
        name = ctx.lex.lookup("nature", nat) or nat
        changed = [x for x, on in (("points", pcost > 0), ("nature", to_id(name) != to_id(b["nature"])),
                                   ("item", bool(item))) if on]  # fmt: skip
        if not changed or len(changed) > MAX_CHANGED:
            continue
        cand = {**b, "points": p, "nature": name, "item": item or b["item"]}
        spe_moved = p["spe"] != b["points"]["spe"]
        rank0 = (len(changed), ctx.tab.dex.natures[nat][0] in ("def", "spd"), spe_moved, pcost)
        if best is not None and rank0 > best[0][:4]:
            continue
        if not speed_fits(cand, ctx.confirmed, ctx.tab.dex) or not plausible(cand, ctx):
            continue
        gap = hits_gap(cand, hits, ctx.tab)
        if gap is None:
            continue
        rank = (*rank0, gap, tuple(p.values()), name, item)
        if best is None or rank < best[0]:
            best = (rank, cand, changed)
    return None if best is None else (best[1], best[2])


def misses(rec: dict, hits: list[Hit], tab: Tables) -> list[str]:
    """The record's top build against each judged hit, for a reviewer."""
    b = rec["builds"][0]
    out = []
    for h in hits:
        got = damage_range(h, b, tab)
        rng = "not judged" if got is None else f"{got[0]}-{got[1]}"
        out.append(f"{h.text()}: top build {b['item']} {b['nature']} does {rng}")
    return out


# Records ----------------------------------------------------------------------------------------------------------
def in_scope(rec: dict, since: str | None, until: str | None) -> bool:
    def value(x: str) -> str:
        return rec["date"] if re.fullmatch(r"\d{4}-\d\d-\d\d", x) else rec["battle_id"]

    return (since is None or value(since) >= since) and (until is None or value(until) <= until)


def battle_folders(runs: Path) -> dict[str, Path]:
    out = {}
    for found in runs.glob("*-run/battle-*/battle_id.json"):
        bid = json.loads(found.read_text(encoding="utf-8")).get("battle_id")
        if bid and (found.parent / "cg-messages.jsonl").is_file():
            out[bid] = found.parent
    return out


def battle_hits(folder: Path, lex: Lex, tab: Tables) -> list[Hit]:
    """Every hit of theirs on ours in a battle, skip reasons set."""
    sent = []
    for line in (folder / "cg-messages.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("dir") == "sent" and isinstance(row.get("message"), dict):
            sent.append(row["message"])
    start = next((m for m in sent if m.get("type") == "battle_start"), None)
    if start is None:
        return []
    preview = [to_id(s) for s in start.get("opp_preview") or []]
    raw = [e for m in sent if m.get("type") == "events" for e in m["events"] if isinstance(e, dict)]
    events, _ = prepare(raw, preview, lex)
    return hits_of(start, events, preview, lex, tab)


def hits_of(start: dict, events: list[dict], preview: list[str], lex: Lex, tab: Tables) -> list[Hit]:
    hits = Watch(start, preview, lex, tab).feed(events)
    for h in hits:
        h.skip = hit_skip(h, tab)
    return [h for h in hits if h.skip != "not an attack"]


def is_auto(rec: dict) -> bool:
    return str(rec.get("reviewed_by") or "").startswith("auto")


def is_stone(item: str, lex: Lex) -> bool:
    return any(to_id(s.get("requiredItem")) == to_id(item) for s in lex.species.values() if s.get("requiredItem"))


def with_note(reason: str, note: str) -> str:
    """The reason with this pass's note in place of an earlier one."""
    return reason.split(" Damage we took:")[0].rstrip() + " " + note


def rescale(builds: list[dict]) -> list[dict]:
    """Shares summing to 1, rounded, the remainder on the first; same builds merged."""
    merged: dict[str, dict] = {}
    for b in builds:
        k = json.dumps({x: b[x] for x in ("item", "ability", "nature", "points", "moves")}, sort_keys=True)
        if k in merged:
            merged[k]["share"] += b["share"]
        else:
            merged[k] = dict(b)
    out = sorted(merged.values(), key=lambda b: -b["share"])
    total = sum(b["share"] for b in out)
    for b in out:
        b["share"] = round(b["share"] / total, SHARE_DIGITS)
    out[0]["share"] = round(1.0 - sum(b["share"] for b in out[1:]), SHARE_DIGITS)
    return out


@dataclass
class Outcome:
    kind: str  # fit, some contradicted, known build, constructed, fits nothing, not judged
    builds: list[dict] | None = None
    note: str = ""
    stone: str = ""  # kept, needs a boosting item, or ""


def settle(key: str, rec: dict, hits: list[Hit], ctx: Context) -> Outcome:  # noqa: C901
    """What the hits say of a record, and its new builds when they change."""
    tab, lex = ctx.tab, ctx.lex
    verdicts = [verdict(hits, b, tab) for b in rec["builds"]]
    if all(v is None for v in verdicts):
        return Outcome("not judged")
    hit_text = "; ".join(h.text() for h in hits)
    if False not in verdicts:
        return Outcome("fit")
    stones = [b for b in rec["builds"] if is_stone(b["item"], lex) and not rec["confirmed"].get("mega")]
    kept = [b for b, v in zip(rec["builds"], verdicts, strict=True) if v is not False]
    if kept:
        note = f"Damage we took: {hit_text}; the builds it contradicts were dropped."
        new = [{**b, "reason": with_note(b["reason"], note)} for b in kept]
        out = Outcome("some contradicted", note=note)
    else:
        known = known_fits(rec, hits, ctx)
        if known:
            note = (
                f"Damage we took: {hit_text}; no build of the record fits, so known builds of the species that fit."
            )
            new = [{**b, "reason": f"Known build of {rec['species']} that fits the damage. {note}"} for b in known]
            out = Outcome("known build", note=note)
        else:
            others = [b["item"] for b in rec["builds"]]
            note = f"Damage we took: {hit_text}; the attacking side changed to fit."
            new = []
            bases = [b for b in rec["builds"] if b not in stones] or rec["builds"]
            for b in bases:
                got = constructed(b, hits, ctx, others)
                if got is None:
                    continue
                cand, changed = got
                src = {**b["source"], **{p: "authored" for p in changed}}
                new.append({**cand, "source": src, "reason": with_note(b["reason"], note)})
            if not new:
                return Outcome("fits nothing", note=f"Damage we took: {hit_text}.")
            new = sorted(new, key=lambda b: -b["share"])[:KNOWN_CAP]
            out = Outcome("constructed", note=note)
    new = rescale(new)
    if stones and not any(is_stone(b["item"], lex) for b in new):
        top = new[0]
        stone = max(stones, key=lambda b: b["share"])["item"]
        held = {**top, "item": stone, "source": {**top["source"], "item": "authored"},
                "reason": with_note(top["reason"], note) + " The same build holding the stone, kept at a small share: "
                "the damage does not rule it out."}  # fmt: skip
        ruled = {to_id(i) for i in rec["confirmed"].get("ruled_out") or []} | ctx.taken
        if to_id(stone) not in ruled and verdict(hits, held, tab) is not False and not ctx.coherence(held):
            new = [{**b, "share": b["share"] * (1 - STONE_SHARE)} for b in new] + [{**held, "share": STONE_SHARE}]
            new = rescale(new)
            out.stone = "kept"
        else:
            out.stone = "needs a boosting item"
    out.builds = new
    return out


def records_in(store: dict, args: argparse.Namespace, reviewed: bool) -> dict[str, dict]:
    return {k: r for k, r in sorted(store["records"].items())
            if r.get("brought") and r.get("builds") and r.get("reviewed_by")
            and is_auto(r) != reviewed and in_scope(r, args.since, args.until)}  # fmt: skip


def gather(store: dict, recs: dict[str, dict], lex: Lex, tab: Tables) -> tuple[dict[str, list[Hit]], Counter]:
    """The judgeable hits per record key, and the skipped hits by reason."""
    folders = battle_folders(RUNS)
    by_key: dict[str, list[Hit]] = defaultdict(list)
    skipped: Counter = Counter()
    for bid in sorted({r["battle_id"] for r in recs.values()}):
        if bid not in folders:
            skipped["battle not in output/runs"] += 1
            continue
        for h in battle_hits(folders[bid], lex, tab):
            if h.key not in recs:
                continue
            if h.skip:
                skipped[h.skip] += 1
            else:
                by_key[h.key].append(h)
    return by_key, skipped


def coherence_check() -> Callable[[dict], list]:
    """CG's set coherence warnings (tools/data/check_team.py set_warnings, imported read only)."""
    path = CG_REPO / "tools" / "data" / "check_team.py"
    if not path.is_file():
        raise SystemExit(f"{path} not found: set CG_REPO to the Champions Gym checkout")
    spec = importlib.util.spec_from_file_location("cg_check_team", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    moves = mod.read_moves(mod.GENERATED)
    natures = mod.load(mod.DATA / "natures.json")
    return lambda b: mod.set_warnings(moves, natures, to_teams_set(b, gender=False), 4)


def known_index(store: dict, lex: Lex, dist_path: Path | None) -> dict[str, list[tuple[dict, dict, float, str]]]:
    """Per species id, the known builds: (build, source, weight, the store record it came from or ""). The store
    gives its reviewed records only."""
    out: dict[str, list[tuple[dict, dict, float, str]]] = defaultdict(list)
    for key, rec in store["records"].items():
        if is_auto(rec):  # their builds come from the sources below
            continue
        for b in rec.get("builds") or []:
            src = {p: ("ladder" if v == "confirmed" else v) for p, v in (b.get("source") or {}).items()}
            out[to_id(rec["species"])].append((b, src, float(b.get("share") or 0), key))
    if dist_path and dist_path.is_file():
        for name, entry in (json.loads(dist_path.read_text(encoding="utf-8")).get("species") or {}).items():
            for b in entry.get("builds") or []:
                out[to_id(name)].append((b, dict(b.get("source") or {}), DIST_WEIGHT * float(b["share"]), ""))
    for kind, table in (("pool", pool_builds()), ("ladder", ladder_builds(lex))):
        for sid, pairs in table.items():
            for b, n in pairs:
                out[sid].append((b, dict.fromkeys(("item", "ability", "nature", "points", "moves"), kind), n, ""))
    return out


def latest_distributions() -> Path | None:
    found = sorted((SWEEP / "reviewed").glob("*/distributions.json"))
    return found[-1] if found else None


def context(store: dict, key: str, rec: dict, hits: list[Hit], tab: Tables, lex: Lex,
            index: dict | None = None, coherence: Callable[[dict], list] | None = None) -> Context:  # fmt: skip
    bid = rec["battle_id"]
    taken = {to_id(r["confirmed"].get("item")) for k, r in store["records"].items()
             if k != key and r["battle_id"] == bid and r["confirmed"].get("item")}  # fmt: skip
    known = [(b, src, w) for b, src, w, k in (index or {}).get(to_id(rec["species"]), []) if k != key]
    ctx = Context(rec["confirmed"], taken, tab, lex, attack_stats(hits, tab), known)
    if coherence is not None:
        ctx.coherence = coherence
    return ctx


def run(args: argparse.Namespace) -> int:
    lex, tab = Lex(), Tables.load()
    store = load_store(args.store)
    reviewed = bool(getattr(args, "reviewed", False))
    recs = records_in(store, args, reviewed)
    by_key, skipped = gather(store, recs, lex, tab)
    if reviewed:
        return check_reviewed(recs, by_key, skipped, tab)
    index = known_index(store, lex, args.distributions or latest_distributions())
    coherence = coherence_check()
    counts: Counter = Counter()
    fixes: dict[str, dict] = {}
    nothing: list[str] = []
    review: list[dict] = []
    examples: list[str] = []
    stone: Counter = Counter()
    for key, rec in recs.items():
        counts["records"] += 1
        hits = by_key.get(key) or []
        if not hits:
            continue
        out = settle(key, rec, hits, context(store, key, rec, hits, tab, lex, index, coherence))
        if out.kind == "not judged":
            counts["no build judged"] += 1
            continue
        counts["judgeable"] += 1
        counts[out.kind] += 1
        stone[out.stone] += bool(out.stone)
        if out.kind == "fits nothing":
            nothing.append(f"{key}: {out.note}")
            top = rec["builds"][0]
            missed = [m for h, m in zip(hits, misses(rec, hits, tab), strict=True) if fits(h, top, tab) is False]
            review.append(
                {
                    "key": key,
                    "species": rec["species"],
                    "hits": [h.text() for h in hits],
                    "why": "no build of the record, no known build of the species and no plausible constructed build "
                    "fits every hit; the top build misses: " + "; ".join(missed),
                    "top_build": misses(rec, hits, tab),
                }
            )
        elif out.builds is not None:
            who = f"{rec['reviewed_by']}; damage fixes (builds_damage.py, sweep {args.label})"
            fixes[key] = {**rec, "builds": out.builds, "reviewed_by": who}
            examples.append(describe(key, rec, out))
            changed = out.builds if out.kind in ("known build", "constructed") else []
            counts["changed builds"] += len(changed)
            counts["neutral natures"] += sum(
                not tab.dex.natures.get(to_id(b["nature"]), (None,))[0] for b in out.builds
            )
            counts["CG warnings"] += sum(bool(coherence(b)) for b in changed)
    print(json.dumps({"counts": dict(counts), "skipped_hits": dict(skipped.most_common()),
                      "stone": {k: v for k, v in stone.items() if k}}, indent=1))  # fmt: skip
    for line in nothing:
        print(f"fits nothing {line}")
    if args.command == "apply":
        _check(fixes, lex)
        out_path = args.out or SWEEP / "reviewed" / args.label / "batch-damage-fixes.json"
        write_text(out_path, json_text({"schema": REVIEW_SCHEMA, "batch": "damage-fixes", "records": fixes}))
        print(f"wrote {out_path}: {len(fixes)} records")
        review_path = Path(out_path).parent / "damage-for-review.json"
        write_text(review_path, json_text({"note": "Records whose hits no plausible build fits, for a reviewer.",
                                           "records": review}))  # fmt: skip
        print(f"wrote {review_path}: {len(review)} records")
    if args.examples:
        for line in examples[: args.examples]:
            print(line)
    return 0


def _check(fixes: dict[str, dict], lex: Lex) -> None:
    """Drop a fix CG refuses (it would be refused at merge)."""
    for key in list(fixes):
        problems = [p for ps in legal(fixes[key]["builds"]) for p in ps]
        if problems:
            print(f"left out {key}: {problems}")
            del fixes[key]


def describe(key: str, rec: dict, out: Outcome) -> str:
    def short(b: dict) -> str:
        p = b["points"]
        return f"{b['share']:.2f} {b['item']} {b['nature']} {'/'.join(str(p[s]) for s in STATS)}"

    old = ", ".join(short(b) for b in rec["builds"][:3])
    new = ", ".join(short(b) for b in (out.builds or [])[:3])
    return f"{out.kind}: {key} ({rec['species']}) {out.note} | {old} -> {new}"


def check_reviewed(recs: dict, by_key: dict, skipped: Counter, tab: Tables) -> int:
    """Agent- and hand-reviewed records: how often their top build fits, and the misfits."""
    counts: Counter = Counter()
    misfits = []
    for key, rec in recs.items():
        hits = by_key.get(key) or []
        if not hits:
            continue
        top = max(rec["builds"], key=lambda b: b["share"])
        v = verdict(hits, top, tab)
        if v is None:
            continue
        counts["judgeable"] += 1
        counts["top fits" if v else "top contradicted"] += 1
        if not v:
            bad = []
            for h in hits:
                got = damage_range(h, top, tab)
                if got is not None and fits(h, top, tab) is False:
                    bad.append(f"{h.text()} (range {got[0]}-{got[1]}, crit {h.crit})")
            p = top["points"]
            misfits.append(f"{key} [{rec['reviewed_by']}] {top['item']} {top['ability']} {top['nature']} "
                           f"{'/'.join(str(p[s]) for s in STATS)}: " + "; ".join(bad))  # fmt: skip
    rate = counts["top fits"] / counts["judgeable"] if counts["judgeable"] else 0.0
    print(json.dumps({"counts": dict(counts), "top_fit_rate": round(rate, 3),
                      "skipped_hits": dict(skipped.most_common())}, indent=1))  # fmt: skip
    for line in misfits:
        print(f"misfit {line}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--store", type=Path, default=None)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("validate", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--since", help="first battle id or date (YYYY-MM-DD), inclusive")
        p.add_argument("--until", help="last battle id or date, inclusive")
        p.add_argument("--label", default="damage", help="the sweep's label (the reviewed folder)")
        p.add_argument("--out", type=Path, help="the reviewed file (apply)")
        p.add_argument("--examples", type=int, default=0, help="print this many changed records")
        p.add_argument("--distributions", type=Path, help="the sweep's distributions file (default: the latest)")
        if name == "validate":
            p.add_argument("--reviewed", action="store_true", help="check the agent- and hand-reviewed records")
    args = ap.parse_args(argv)
    if args.store is None:
        from builds_common import STORE

        args.store = STORE
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
