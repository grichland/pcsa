"""Shared pieces of the builds sweep (tools/builds_cards.py, builds_store.py, builds_export.py): the files and their
schemas, CG's names and shipped pool, a build's identity and checks, and stable JSON writing.

Not run on its own. A build here is {"species", "item", "ability", "nature", "points": {hp..spe}, "moves": [4],
"level": 50} with CG's display names (as its shipped pool spells them); a teams-file set holds the same with
"evs" for "points"."""

from __future__ import annotations

import gzip
import json
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import champions_gym as cg

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from seen_builds import Names  # noqa: E402

ROOT = TOOLS.parent
SETS = ROOT / "assets" / "sets"
STORE = SETS / "builds_md.json.gz"  # the canonical store, gzipped: one record per opposing Pokémon per battle
CATALOG = SETS / "catalog_unseen.json"  # sets for species no Reg M-D battle showed
LADDER = SETS / "seen_builds_md.json"  # tools/seen_builds.py's sightings since Reg M-D began
SWEEP = ROOT / "output" / "builds_sweep"  # the evidence cards (tools/builds_cards.py)
STORE_SCHEMA = "pcsa-builds-md/1"
CATALOG_SCHEMA = "pcsa-catalog-unseen/1"
CARDS_SCHEMA = "pcsa-builds-cards/1"
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
TEAM = 6
MOVES = 4
LEVEL = 50
# regmd-singles' stat points (CG env/src/ruleset.rs: stat_points total 66, per_stat 32); legal() checks them too
POINTS_TOTAL = 66
POINTS_PER_STAT = 32
STORE_NOTE = ("the opposing builds of every Reg M-D battle, one record per Pokémon of their preview: confirmed "
              "parts from the battle, builds filled by review (tools/builds_store.py); every builds file is "
              "generated from here (tools/builds_export.py)")  # fmt: skip
SOURCES = ("confirmed", "world", "pool", "ladder", "web", "authored")
SOURCE_PARTS = ("moves", "item", "ability", "nature", "points")
SHARE_EPS = 1e-6
# team_problems kinds a team of six copies of one set always has: not the set's problems
COPY_KINDS = ("species clause", "item clause")


def to_id(text: Any) -> str:
    return "".join(c for c in str(text or "").lower() if c.isalnum())


def today() -> str:
    return date.today().isoformat()


def battle_date(battle_id: str) -> str:
    """2026-12-05 from 20261205T013408-5104eb96."""
    return f"{battle_id[:4]}-{battle_id[4:6]}-{battle_id[6:8]}"


def members(team: Any) -> list[dict]:
    """A team's six sets: a plain list, or a dated object's `team`. A member written with build alternatives (CG's
    pool holds pcsa's ladder teams that way) is its highest-share build."""
    out = []
    for m in team["team"] if isinstance(team, dict) else team:
        if "builds" in m:
            best = max(m["builds"], key=lambda b: float(b.get("share") or 0.0))
            m = {k: v for k, v in best.items() if k != "share"}
        out.append(m)
    return out


def pool_teams() -> list:
    """CG's shipped pool (cg.TEAMS), as written."""
    return json.loads(Path(cg.TEAMS).read_text(encoding="utf-8"))


class Lex(Names):
    """CG's names (assets/game/cg), the species spelled as CG's shipped pool spells them."""

    def __init__(self) -> None:
        super().__init__()
        self.pool_names = {to_id(s["species"]): s["species"] for t in pool_teams() for s in members(t)}

    def species_name(self, sid: str) -> str:
        return self.pool_names.get(sid) or self.name(sid)

    def cosmetic_base(self, sid: str) -> str | None:
        """The base species id of a cosmetic form (Vivillon-High Plains: vivillon), else None."""
        sp = self.species.get(sid) or {}
        base = to_id(sp.get("baseSpecies") or sid)
        cosmetic = (self.species.get(base) or {}).get("cosmeticFormes") or []
        return base if base != sid and sp.get("name") in cosmetic else None

    def lookup(self, kind: str, text: Any) -> str | None:
        """The display name of a move, item, ability, nature or species given by id or name; None: unknown."""
        key = to_id(text)
        if kind == "species":
            return self.species_name(key) if key in self.species or key in self.pool_names else None
        table = {"move": self.moves, "item": self.items, "ability": self.abilities, "nature": self.natures}[kind]
        return table.get(key)


def points_dict(p: Any) -> dict[str, int]:
    if isinstance(p, dict):
        return {k: int(p.get(k) or 0) for k in STATS}
    return {k: int(v) for k, v in zip(STATS, p, strict=True)}


def from_teams_set(s: dict) -> dict:
    """A teams-file set as a build."""
    return {"species": s["species"], "item": s.get("item") or "", "ability": s.get("ability") or "",
            "nature": s.get("nature") or "", "points": points_dict(s.get("evs") or {}),
            "moves": list(s.get("moves") or []), "level": int(s.get("level") or LEVEL)}  # fmt: skip


def to_teams_set(b: dict, gender: bool = True) -> dict:
    """A build as a teams-file set (CG's pool carries a gender; a builds file need not)."""
    out = {"species": b["species"], "item": b["item"], "ability": b["ability"], "nature": b["nature"],
           "evs": {k: int(b["points"][k]) for k in STATS}, "moves": list(b["moves"]), "level": LEVEL}  # fmt: skip
    return {**out, "gender": "M"} if gender else out


def plain(b: dict) -> dict:
    """Only a build's set fields."""
    return {"species": b["species"], "item": b["item"], "ability": b["ability"], "nature": b["nature"],
            "points": points_dict(b["points"]), "moves": list(b["moves"]), "level": LEVEL}  # fmt: skip


def identity(b: dict) -> tuple:
    """What makes two builds the same set (move order aside)."""
    pts = points_dict(b.get("points") or {})
    return (to_id(b.get("species")), to_id(b.get("item")), to_id(b.get("ability")), to_id(b.get("nature")),
            tuple(pts[k] for k in STATS), tuple(sorted(to_id(m) for m in b.get("moves") or [])))  # fmt: skip


ONE_MOVE = {"ditto": "transform"}  # species that learn a single move: their complete build holds just that move


def moves_needed(b: dict) -> int:
    """Four, except for a species that learns one move (Ditto: Transform)."""
    return 1 if to_id(b.get("species")) in ONE_MOVE else MOVES


def is_complete(b: dict) -> bool:
    pts = b.get("points") or {}
    return (len(b.get("moves") or []) == moves_needed(b) and all(b.get(k) for k in ("item", "ability", "nature"))
            and set(pts) == set(STATS))  # fmt: skip


def agrees(b: dict, shown: dict) -> bool:
    """The build holds every revealed part: the moves, the item and the ability."""
    moves = {to_id(m) for m in b.get("moves") or []}
    if not {to_id(m) for m in shown.get("moves") or []} <= moves:
        return False
    if shown.get("item") and to_id(shown["item"]) != to_id(b.get("item")):
        return False
    return not shown.get("ability") or to_id(shown["ability"]) == to_id(b.get("ability"))


def agreement(b: dict, shown: dict) -> tuple[int, bool, bool]:
    """How much of the revealed parts the build holds: (moves, item, ability)."""
    moves = {to_id(m) for m in b.get("moves") or []}
    return (sum(to_id(m) in moves for m in shown.get("moves") or []),
            bool(shown.get("item")) and to_id(shown["item"]) == to_id(b.get("item")),
            bool(shown.get("ability")) and to_id(shown["ability"]) == to_id(b.get("ability")))  # fmt: skip


def normalize(b: dict, lex: Lex) -> tuple[dict | None, list[str]]:
    """A build with display names and its problems of form (names, four distinct moves, points, level)."""
    problems: list[str] = []
    names = {}
    for kind in ("species", "item", "ability", "nature"):
        name = lex.lookup(kind, b.get(kind))
        if not name:
            problems.append(f"{kind} {b.get(kind)!r} unknown")
        names[kind] = name or ""
    moves = [lex.lookup("move", m) or "" for m in b.get("moves") or []]
    problems += [f"move {m!r} unknown" for m, n in zip(b.get("moves") or [], moves, strict=True) if not n]
    if len(moves) != moves_needed(b) or len({to_id(m) for m in moves}) != len(moves):
        problems.append(f"needs {moves_needed(b)} distinct moves, has {b.get('moves')}")
    problems += points_problems(b.get("points"))
    if int(b.get("level") or LEVEL) != LEVEL:
        problems.append(f"level {b.get('level')}: must be {LEVEL}")
    if problems:
        return None, problems
    return {**names, "points": points_dict(b["points"]), "moves": moves, "level": LEVEL}, []


def points_problems(p: Any) -> list[str]:
    if not isinstance(p, dict) or set(p) != set(STATS):
        return [f"points {p!r}: needs exactly {', '.join(STATS)}"]
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in p.values()):
        return [f"points {p}: whole numbers from 0"]
    out = [f"points {k}={v} over {POINTS_PER_STAT}" for k, v in p.items() if v > POINTS_PER_STAT]
    if sum(p.values()) > POINTS_TOTAL:
        out.append(f"points total {sum(p.values())} over {POINTS_TOTAL}")
    return out


def legal(builds: list[dict]) -> list[list[str]]:
    """Per build, its problems under CG's singles ruleset (cg.team_problems on a team of six copies; the species
    and item clauses such a team always breaks are not the build's)."""
    if not builds:
        return []
    text = json.dumps([[to_teams_set(b)] * TEAM for b in builds])
    out = []
    for problems in cg.team_problems(text, cg.DEFAULT_SINGLES_RULESET):
        kept = [
            f"{kind}: {what}"
            for kind, what in problems
            if kind not in COPY_KINDS and not str(kind).startswith("warning")
        ]
        out.append(list(dict.fromkeys(kept)))  # each copy repeats its set's problems
    return out


def json_text(obj: Any, indent: int | None = 1) -> str:
    if indent is None:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
    return json.dumps(obj, indent=indent, ensure_ascii=False) + "\n"


def read_text(path: Path) -> str:
    """UTF-8 text; a .gz file is unpacked."""
    data = path.read_bytes()
    return (gzip.decompress(data) if path.suffix == ".gz" else data).decode("utf-8")


def write_text(path: Path, text: str) -> bool:
    """Write UTF-8 (no BOM) when the text changed; True when written. A .gz file is packed, the same bytes for
    the same text."""
    if path.is_file() and read_text(path) == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    path.write_bytes(gzip.compress(data, compresslevel=6, mtime=0) if path.suffix == ".gz" else data)
    return True


def load_store(path: Path = STORE) -> dict:
    if not path.is_file():
        return {"schema": STORE_SCHEMA, "records": {}}
    data = json.loads(read_text(path))
    if data.get("schema") != STORE_SCHEMA:
        raise SystemExit(f"{path}: schema {data.get('schema')!r}, not {STORE_SCHEMA}")
    return data


def store_text(data: dict) -> str:
    records = {k: data["records"][k] for k in sorted(data["records"])}
    return json_text({"schema": STORE_SCHEMA, "note": STORE_NOTE, "records": records})


def load_catalog(path: Path = CATALOG) -> dict:
    if not path.is_file():
        return {"schema": CATALOG_SCHEMA, "species": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != CATALOG_SCHEMA:
        raise SystemExit(f"{path}: schema {data.get('schema')!r}, not {CATALOG_SCHEMA}")
    return data


def load_cards(folder: Path = SWEEP) -> dict[str, dict]:
    """Every card of output/builds_sweep/cards-*.json, by key."""
    cards: dict[str, dict] = {}
    for f in sorted(folder.glob("cards-*.json")):
        cards.update(json.loads(f.read_text(encoding="utf-8")).get("cards") or {})
    return cards


def ladder_builds(lex: Lex) -> dict[str, list[tuple[dict, int]]]:
    """tools/seen_builds.py's complete Reg M-D sightings per species id, with their counts."""
    if not LADDER.is_file():
        return {}
    out: dict[str, list[tuple[dict, int]]] = {}
    for sid, entries in (json.loads(LADDER.read_text(encoding="utf-8")).get("species") or {}).items():
        for e in entries:
            b, problems = normalize({**e, "species": e.get("species") or sid, "level": LEVEL}, lex)
            if b is not None and not problems:
                out.setdefault(to_id(b["species"]), []).append((b, int(e.get("count") or 1)))
    return out


def pool_builds() -> dict[str, list[tuple[dict, int]]]:
    """CG's shipped pool per species id: each distinct set with how many times the pool holds it."""
    counts: dict[str, dict[tuple, list]] = {}
    for team in pool_teams():
        for s in members(team):
            b = from_teams_set(s)
            per = counts.setdefault(to_id(b["species"]), {})
            per.setdefault(identity(b), [b, 0])[1] += 1
    return {sid: [(b, n) for b, n in per.values()] for sid, per in counts.items()}


def ranked(pairs: Iterable[tuple[dict, float]]) -> list[tuple[dict, float]]:
    """Most counted first; ties in a fixed order."""
    return sorted(pairs, key=lambda p: (-p[1], json.dumps(plain(p[0]), sort_keys=True)))
