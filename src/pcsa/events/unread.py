"""The LIVE `unread` event: a row pcsa could not map, with its `category` (the reason; for a row the converter
could not map, the row's label), the log's own label of the row (`label`) and the side it is about (`side`), the
last two only when the row is sure of them. Every maker of `unread` uses `unread` here, so the rule is the same
for rows the reader flagged and rows the converter could not map."""

from __future__ import annotations

import re

from pcsa.battle.log_rows import PRIORITY_RE
from pcsa.phone.log_wording import CATEGORIES

SIDES = ("own", "opp")
# wordings only one side's rows have. Send-outs and recalls have no label, so they count on unlabelled rows only
OWN_ENTRY = re.compile(r"^Go!\s*\S|, come back\b")
OPP_ENTRY = re.compile(r"\bsent out\b|\bwithdrew\b", re.IGNORECASE)
OPPOSING = re.compile(r"^the opposing\b", re.IGNORECASE)
# reasons that list the row's other readings after the prefix, " | " between them
OTHER_READINGS = ("frames disagree: ", "snaps disagree: ")


def label_of(text: str) -> str | None:
    """The log's label before ": " when it reads exactly as one of the game's labels; "Move" for a priority move
    (its "+1 Priority" badge is not part of the label). None for a row with no label or a misread one."""
    head, colon, _ = text.partition(": ")
    head = head.strip()
    if not colon:
        return None
    if head in CATEGORIES:
        return head
    return "Move" if PRIORITY_RE.match(head) else None


def side_of(text: str, pill: str | None = None) -> str | None:
    """"own" or "opp" when the wording or the pill colour says so and nothing says the other; None otherwise."""
    labelled = label_of(text) is not None
    message = (text.partition(": ")[2] if labelled else text).strip()
    signs = {pill} & set(SIDES)
    if not labelled and OWN_ENTRY.search(message):
        signs.add("own")
    if OPPOSING.search(message) or (not labelled and OPP_ENTRY.search(message)):
        signs.add("opp")
    return signs.pop() if len(signs) == 1 else None


def readings(text: str, reason: str | None) -> list[str]:
    """The row's text and, when the reason lists them, its other readings."""
    for prefix in OTHER_READINGS:
        if reason and reason.startswith(prefix):
            return [text, *reason[len(prefix) :].split(" | ")]
    return [text]


def unread(text: str, category: str | None = None, pill: str | None = None) -> dict:
    """{"k": "unread", "text", ["category"], ["label"], ["side"]}. `category` is sent as given; `pill` is the side
    from the row's pill colour ("own"/"opp", anything else is no pill) and counts for every reading of the row.
    `label` and `side` are sent only when every reading gives the same one."""
    out: dict = {"k": "unread", "text": text}
    if category:
        out["category"] = category
    seen = readings(text, category)
    labels = {label_of(t) for t in seen}
    sides = {side_of(t, pill) for t in seen}
    if len(labels) == 1 and (label := labels.pop()):
        out["label"] = label
    if len(sides) == 1 and (side := sides.pop()):
        out["side"] = side
    return out
