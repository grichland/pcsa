"""Hand-mapped LIVE events for Showdown's battle messages of the Reg M-D pool that the game has not shown yet.

Each line is one decision for one battle_text.json template (effect, key), with its text in the comment: `L(...)`
is the exact LIVE event the row becomes (contracts/LIVE.md section 4); `U(reason)` sends the row as `unread` with
that reason, because LIVE has no event for it. `who` names the template's group that is the event's Pokémon when it
is not {POKEMON}; `named=False` sends no Pokémon. Field values with {GROUP} are filled from the row. The wordings are
SW-NNN in assets/game/log_wordings.json; the table for Champions Gym is docs/showdown-wordings.md. Entries of
log_patterns.TEMPLATE_EVENTS take precedence. Worked through by hand on 2 Dec 2026 from
tools/data/showdown_wordings.py's list.
"""

# ruff: noqa: E501  (one decision per line: the mapping and its text side by side)
from __future__ import annotations


def L(k: str, **fields) -> tuple[str, dict]:  # noqa: N802 (reads as a table)
    return "live", {"k": k, **fields}


def U(reason: str) -> tuple[str, dict]:  # noqa: N802
    return "unread", {"category": reason}


# fmt: off
SHOWDOWN_EVENTS: dict[tuple[str, str], tuple[str, dict]] = {
    # Moves ---------------------------------------------------------------------------------------------------
    ("afteryou", "activate"): L("once", effect="afteryou", who="TARGET"),  # {TARGET} took the kind offer!
    ("aquaring", "heal"): L("cause", effect="aquaring"),  # A veil of water restored {POKEMON}'s HP!
    ("aquaring", "start"): L("volatile", effect="aquaring"),  # {POKEMON} surrounded itself with a veil of water!
    ("attract", "end"): L("volatile_end", effect="attract"),  # {POKEMON} got over its infatuation!
    ("attract", "endFromItem"): L("volatile_end", effect="attract"),  # {POKEMON} cured its infatuation using its {ITEM}!
    ("attract", "startFromItem"): L("volatile", effect="attract"),  # {POKEMON} fell in love because of the {ITEM}!
    ("brickbreak", "activate"): L("once", effect="brickbreak"),  # {POKEMON} shattered {TEAM}'s protections!
    ("ragingbull", "activate"): L("once", effect="brickbreak"),  # {POKEMON} shattered {TEAM}'s protections! (Brick Break's sentence)
    ("conversion", "typeChange"): U("type change: the row names no type"),  # Converted type to {SOURCE}'s!
    ("corrosivegas", "fail"): L("fail"),  # But it failed to affect {POKEMON}! (Heal Block's sentence too: no reason)
    ("healblock", "fail"): L("fail"),  # But it failed to affect {POKEMON}! (not in the pool; same sentence)
    ("corrosivegas", "removeItem"): L("item", item="{ITEM}", what="removed", of="{SOURCE}"),  # {SOURCE} corroded {POKEMON}'s {ITEM}!
    ("courtchange", "activate"): L("once", effect="courtchange"),  # {POKEMON} swapped the battle effects affecting each side of the field!
    ("disable", "cant"): L("cant", reason="disable"),  # {POKEMON}'s {MOVE} is disabled!
    ("disable", "end"): L("volatile_end", effect="disable"),  # {POKEMON}'s move is no longer disabled!
    ("dragoncheer", "start"): L("volatile", effect="focusenergy"),  # {POKEMON} is getting pumped! (Focus Energy's sentence)
    ("focusenergy", "start"): L("volatile", effect="focusenergy"),  # {POKEMON} is getting pumped!
    ("gmaxchistrike", "start"): L("volatile", effect="focusenergy"),  # {POKEMON} is getting pumped! (not in the game; same sentence)
    ("focusenergy", "startFromItem"): L("volatile", effect="focusenergy"),  # {POKEMON} used the {ITEM} to get pumped!
    ("eeriespell", "activate"): L("pp", who="TARGET", move="{MOVE}", lost="{NUMBER}"),  # It reduced the PP of {TARGET}'s {MOVE} by {NUMBER}!
    ("spite", "activate"): L("pp", who="TARGET", move="{MOVE}", lost="{NUMBER}"),  # It reduced the PP of {TARGET}'s {MOVE} by {NUMBER}!
    ("electrify", "start"): L("volatile", effect="electrify"),  # {POKEMON}'s moves have been electrified!
    ("encore", "end"): L("volatile_end", effect="encore"),  # {POKEMON}'s encore ended!
    ("fairylock", "activate"): L("once", effect="fairylock"),  # No one will be able to run away during the next turn!
    ("feint", "activate"): L("once", effect="feint", who="TARGET"),  # {TARGET} fell for the feint!
    ("ficklebeam", "activate"): L("once", effect="ficklebeam"),  # {POKEMON} is going all out for this attack!
    ("fling", "removeItem"): L("item", item="{ITEM}", what="used"),  # {POKEMON} flung its {ITEM}!
    ("focuspunch", "cant"): L("cant", reason="focuspunch"),  # {POKEMON} lost its focus and couldn't move!
    ("focuspunch", "start"): L("volatile", effect="focuspunch"),  # {POKEMON} is tightening its focus!
    ("followme", "start"): L("volatile", effect="followme"),  # {POKEMON} became the center of attention!
    ("ragepowder", "start"): L("volatile", effect="followme"),  # {POKEMON} became the center of attention! (Follow Me's sentence)
    ("spotlight", "start"): L("volatile", effect="followme"),  # {POKEMON} became the center of attention! (not in the pool; same sentence)
    ("followme", "startFromZEffect"): L("volatile", effect="followme"),  # {POKEMON} became the center of attention! (Z-Move; same sentence)
    ("ragepowder", "startFromZEffect"): L("volatile", effect="followme"),  # {POKEMON} became the center of attention! (Z-Move; same sentence)
    ("spotlight", "startFromZEffect"): L("volatile", effect="followme"),  # {POKEMON} became the center of attention! (Z-Move; same sentence)
    ("gastroacid", "start"): L("volatile", effect="gastroacid"),  # {POKEMON}'s Ability was suppressed!
    ("healbell", "activate"): L("once", effect="healbell"),  # A bell chimed!
    ("helpinghand", "start"): L("volatile", effect="helpinghand"),  # {SOURCE} is ready to help {POKEMON}!
    ("imprison", "cant"): L("cant", reason="imprison"),  # {POKEMON} can't use its sealed {MOVE}!
    ("imprison", "start"): L("volatile", effect="imprison"),  # {POKEMON} sealed any moves its target shares with it!
    ("ingrain", "block"): L("blocked", effect="ingrain"),  # {POKEMON} is anchored in place with its roots!
    ("ingrain", "heal"): L("cause", effect="ingrain"),  # {POKEMON} absorbed nutrients with its roots!
    ("ingrain", "start"): L("volatile", effect="ingrain"),  # {POKEMON} planted its roots!
    ("instruct", "activate"): L("once", effect="instruct", who="TARGET"),  # {TARGET} followed {POKEMON}'s instructions!
    ("leechseed", "end"): L("volatile_end", effect="leechseed"),  # {POKEMON} was freed from Leech Seed!
    ("lockon", "start"): L("volatile", effect="lockon", who="SOURCE"),  # {SOURCE} took aim at {POKEMON}!
    ("mindreader", "start"): L("volatile", effect="lockon", who="SOURCE"),  # {SOURCE} took aim at {POKEMON}! (not in the pool; same sentence)
    ("magnetrise", "end"): L("volatile_end", effect="magnetrise"),  # {POKEMON}'s electromagnetism wore off!
    ("makeitrain", "activate"): L("once", effect="makeitrain"),  # Coins were scattered everywhere!
    ("payday", "activate"): L("once", effect="makeitrain"),  # Coins were scattered everywhere! (not in the pool; same sentence)
    ("noretreat", "start"): L("volatile", effect="noretreat"),  # {POKEMON} can no longer escape because it used No Retreat!
    ("octolock", "start"): L("volatile", effect="octolock"),  # {POKEMON} can no longer escape because of Octolock!
    ("phantomforce", "activate"): L("once", effect="phantomforce", who="TARGET"),  # It broke through {TARGET}'s protection!
    ("shadowforce", "activate"): L("once", effect="phantomforce", who="TARGET"),  # It broke through {TARGET}'s protection! (not in the pool; same sentence)
    ("hyperspacefury", "activate"): L("once", effect="phantomforce", who="TARGET"),  # It broke through {TARGET}'s protection! (not in the pool; same sentence)
    ("hyperspacehole", "activate"): L("once", effect="phantomforce", who="TARGET"),  # It broke through {TARGET}'s protection! (not in the pool; same sentence)
    ("powershift", "start"): L("volatile", effect="powershift"),  # {POKEMON} swapped its offensive stats with its defensive stats!
    ("powertrick", "start"): L("volatile", effect="powertrick"),  # {POKEMON} switched its Attack and Defense!
    ("quash", "activate"): L("once", effect="quash", who="TARGET"),  # {TARGET}'s move was postponed!
    ("quickguard", "block"): L("blocked", effect="quickguard"),  # Quick Guard protected {POKEMON}!
    ("quickguard", "start"): L("side", team="{TEAM}", effect="quickguard", what="start"),  # Quick Guard protected {TEAM}!
    ("recycle", "addItem"): L("item", item="{ITEM}", what="received"),  # {POKEMON} found one {ITEM}!
    ("reflecttype", "typeChange"): L("once", effect="reflecttype"),  # {POKEMON}'s type became the same as {SOURCE}'s type!
    ("roleplay", "changeAbility"): U("role play: one row gives the target's ability and the user's new one"),  # {POKEMON} copied {SOURCE}'s {ABILITY} Ability!
    ("safeguard", "block"): L("blocked", effect="safeguard"),  # {POKEMON} is protected by Safeguard!
    ("safeguard", "end"): L("side", team="{TEAM}", effect="safeguard", what="end"),  # {TEAM} is no longer protected by Safeguard!
    ("safeguard", "start"): L("side", team="{TEAM}", effect="safeguard", what="start"),  # {TEAM} cloaked itself in a mystical veil!
    ("saltcure", "start"): L("volatile", effect="saltcure"),  # {POKEMON} is being salt cured!
    ("sandtomb", "start"): L("volatile", effect="sandtomb"),  # {POKEMON} became trapped by the quicksand!
    ("shedtail", "fail"): L("fail", reason="substitute"),  # But it does not have enough HP left to make a substitute!
    ("substitute", "fail"): L("fail", reason="substitute"),  # But it does not have enough HP left to make a substitute!
    ("skyattack", "prepare"): L("prepare", move="skyattack"),  # {POKEMON} became cloaked in a harsh light!
    ("spikes", "end"): L("side", team="{TEAM}", effect="spikes", what="end"),  # The spikes disappeared from the ground around {TEAM}!
    ("stealthrock", "end"): L("side", team="{TEAM}", effect="stealthrock", what="end"),  # The pointed stones disappeared from around {TEAM}!
    ("stealthrock", "start"): L("side", team="{TEAM}", effect="stealthrock", what="start"),  # Pointed stones float in the air around {TEAM}!
    ("stickyweb", "end"): L("side", team="{TEAM}", effect="stickyweb", what="end"),  # The sticky web has disappeared from the ground around {TEAM}!
    ("toxicspikes", "end"): L("side", team="{TEAM}", effect="toxicspikes", what="end"),  # The poison spikes disappeared from the ground around {TEAM}!
    ("stockpile", "end"): L("volatile_end", effect="stockpile"),  # {POKEMON}'s stockpiled effect wore off!
    ("stockpile", "start"): L("volatile", effect="stockpile", detail="{NUMBER}"),  # {POKEMON} stockpiled {NUMBER}!
    ("syrupbomb", "start"): L("volatile", effect="syrupbomb"),  # {POKEMON} got covered in sticky candy syrup!
    ("teatime", "activate"): L("once", effect="teatime"),  # It's teatime! Everyone dug in to their Berries!
    ("teatime", "fail"): L("fail"),  # But nothing happened!
    ("splash", "activate"): L("fail"),  # But nothing happened! (Splash's own sentence)
    ("throatchop", "cant"): L("cant", reason="throatchop"),  # The effects of Throat Chop prevent {POKEMON} from using certain moves!
    ("tidyup", "activate"): L("once", effect="tidyup"),  # Tidying up complete!
    ("torment", "end"): L("volatile_end", effect="torment"),  # {POKEMON} is no longer tormented!
    ("uproar", "block"): L("blocked", effect="uproar"),  # But the uproar kept {POKEMON} awake!
    ("uproar", "blockSelf"): L("blocked", effect="uproar"),  # But {POKEMON} can't sleep in an uproar!
    ("uproar", "end"): L("volatile_end", effect="uproar"),  # {POKEMON} calmed down.
    ("uproar", "start"): L("volatile", effect="uproar"),  # {POKEMON} caused an uproar!
    ("uproar", "upkeep"): L("once", effect="uproar"),  # {POKEMON} is making an uproar!
    ("wideguard", "block"): L("blocked", effect="wideguard"),  # Wide Guard protected {POKEMON}!
    ("wideguard", "start"): L("side", team="{TEAM}", effect="wideguard", what="start"),  # Wide Guard protected {TEAM}!
    # Default messages ----------------------------------------------------------------------------------------
    ("brn", "end"): L("cure", status="brn"),  # {POKEMON}'s burn was healed!
    ("brn", "endFromItem"): L("cure", status="brn", item="{ITEM}"),  # {POKEMON}'s {ITEM} healed its burn!
    ("brn", "startFromItem"): L("status", status="brn"),  # {POKEMON} was burned by the {ITEM}!
    ("confusion", "alreadyStarted"): L("fail", reason="confusion"),  # {POKEMON} is already confused!
    ("default", "boostFromItem"): L("boost", stats="{STAT}", by=1),  # The {ITEM} raised {POKEMON}'s {STAT}!
    ("default", "boost2FromItem"): L("boost", stats="{STAT}", by=2),  # The {ITEM} sharply raised {POKEMON}'s {STAT}!
    ("default", "boost3FromItem"): L("boost", stats="{STAT}", by=3),  # The {ITEM} drastically raised {POKEMON}'s {STAT}!
    ("default", "unboostFromItem"): L("boost", stats="{STAT}", by=-1),  # The {ITEM} lowered {POKEMON}'s {STAT}!
    ("default", "unboost2FromItem"): L("boost", stats="{STAT}", by=-2),  # The {ITEM} harshly lowered {POKEMON}'s {STAT}!
    ("default", "unboost3FromItem"): L("boost", stats="{STAT}", by=-3),  # The {ITEM} drastically lowered {POKEMON}'s {STAT}!
    ("default", "cantNoMove"): L("cant", reason="other"),  # {POKEMON} can't move!
    ("default", "changeAbility"): L("ability", ability="{ABILITY}"),  # {POKEMON} acquired {ABILITY}!
    ("default", "damageFromItem"): L("cause", effect="item:{ITEM}"),  # {POKEMON} was hurt by its {ITEM}!
    ("default", "damageFromPokemon"): L("cause", effect="item:{ITEM}", of="{SOURCE}"),  # {POKEMON} was hurt by {SOURCE}'s {ITEM}!
    ("default", "immuneNoPokemon"): L("result", how="immune"),  # But it had no effect!
    ("default", "immuneOHKO"): L("result", how="immune"),  # {POKEMON} is unaffected!
    ("default", "invertBoost"): L("boost_reset", what="invert"),  # All stat changes on {POKEMON} were inverted!
    ("default", "missNoPokemon"): U("the attack missed: the row names the attacker, LIVE's miss the target"),  # {SOURCE}'s attack missed!
    ("default", "noTarget"): L("fail"),  # But there was no target...
    ("default", "removeItem"): L("item", item="{ITEM}", what="removed"),  # {POKEMON} lost its {ITEM}!
    ("default", "transform"): U("form change: the row names no form"),  # {POKEMON} transformed!
    ("default", "useGem"): L("item", item="{ITEM}", what="used", named=False),  # {ITEM} strengthened {MOVE}'s power!
    ("deltastream", "activate"): L("blocked", effect="deltastream"),  # The mysterious strong winds weakened the attack!
    ("deltastream", "block"): L("blocked", effect="deltastream"),  # The mysterious strong winds blow on regardless!
    ("deltastream", "end"): L("weather", weather="deltastream", what="end"),  # The mysterious strong winds have dissipated!
    ("deltastream", "start"): L("weather", weather="deltastream", what="start"),  # Mysterious strong winds are protecting Flying-type Pokémon!
    ("desolateland", "block"): L("blocked", effect="desolateland"),  # The extremely harsh sunlight was not lessened at all!
    ("desolateland", "blockMove"): L("blocked", effect="desolateland"),  # The Water-type attack evaporated in the harsh sunlight!
    ("desolateland", "end"): L("weather", weather="desolateland", what="end"),  # The extremely harsh sunlight faded.
    ("desolateland", "start"): L("weather", weather="desolateland", what="start"),  # The sunlight turned extremely harsh!
    ("primordialsea", "block"): L("blocked", effect="primordialsea"),  # There is no relief from this heavy rain!
    ("primordialsea", "blockMove"): L("blocked", effect="primordialsea"),  # The Fire-type attack fizzled out in the heavy rain!
    ("primordialsea", "end"): L("weather", weather="primordialsea", what="end"),  # The heavy rain has lifted!
    ("primordialsea", "start"): L("weather", weather="primordialsea", what="start"),  # A heavy rain began to fall!
    ("electricterrain", "block"): L("blocked", effect="electricterrain"),  # {POKEMON} is protected by the Electric Terrain!
    ("mistyterrain", "block"): L("blocked", effect="mistyterrain"),  # {POKEMON} surrounds itself with a protective mist!
    ("frz", "alreadyStarted"): L("fail", reason="frz"),  # {POKEMON} is already frozen solid!
    ("frz", "endFromMove"): L("cure", status="frz"),  # {POKEMON}'s {MOVE} melted the ice!
    ("grassyterrain", "heal"): L("cause", effect="grassyterrain"),  # {POKEMON}'s HP was restored.
    ("gravity", "activate"): L("once", effect="gravity"),  # {POKEMON} fell from the sky due to the gravity!
    ("gravity", "cant"): L("cant", reason="gravity"),  # {POKEMON} can't use {MOVE} because of gravity!
    ("gravity", "end"): L("field", effect="gravity", what="end"),  # Gravity returned to normal!
    ("gravity", "start"): L("field", effect="gravity", what="start"),  # Gravity intensified!
    ("magicroom", "end"): L("field", effect="magicroom", what="end"),  # Magic Room wore off, and held items' effects returned to normal!
    ("magicroom", "start"): L("field", effect="magicroom", what="start"),  # It created a bizarre area in which Pokémon's held items lose their effects!
    ("wonderroom", "end"): L("field", effect="wonderroom", what="end"),  # Wonder Room wore off, and Defense and Sp. Def stats returned to normal!
    ("wonderroom", "start"): L("field", effect="wonderroom", what="start"),  # It created a bizarre area in which Defense and Sp. Def stats are swapped!
    ("par", "end"): L("cure", status="par"),  # {POKEMON} was cured of paralysis!
    ("psn", "damage"): L("cause", effect="psn"),  # {POKEMON} was hurt by poison!
    ("tox", "damage"): L("cause", effect="psn"),  # {POKEMON} was hurt by poison! (one sentence for both)
    ("psn", "end"): L("cure", status="psn"),  # {POKEMON} was cured of its poisoning!
    ("tox", "end"): L("cure", status="psn"),  # {POKEMON} was cured of its poisoning! (one sentence: psn, as for a Berry's)
    ("slp", "startFromRest"): L("status", status="slp", effect="slept_and_restored"),  # {POKEMON} slept and became healthy!
    ("tox", "startFromItem"): L("status", status="tox"),  # {POKEMON} was badly poisoned by the {ITEM}!
    # Abilities -----------------------------------------------------------------------------------------------
    ("angerpoint", "boost"): L("boost", stats="Attack", to=6),  # {POKEMON} maxed its Attack! (a stage set: `to`)
    ("anticipation", "activate"): L("ability", ability="Anticipation"),  # {POKEMON} shuddered!
    ("aromaveil", "block"): L("blocked", effect="aromaveil"),  # {POKEMON} is protected by an aromatic veil!
    ("aurabreak", "start"): L("ability", ability="Aura Break"),  # {POKEMON} reversed all other Pokémon's auras!
    ("baddreams", "damage"): L("cause", effect="baddreams"),  # {POKEMON} is tormented!
    ("battlebond", "activate"): L("ability", ability="Battle Bond"),  # {POKEMON} became fully charged due to its bond with its Trainer!
    ("battlebond", "transform"): L("form", form="greninjaash"),  # {POKEMON} became Ash-Greninja!
    ("beadsofruin", "start"): L("ability", ability="Beads of Ruin"),  # {POKEMON}'s Beads of Ruin weakened the Sp. Def of all surrounding Pokémon!
    ("swordofruin", "start"): L("ability", ability="Sword of Ruin"),  # {POKEMON}'s Sword of Ruin weakened the Defense of all surrounding Pokémon!
    ("tabletsofruin", "start"): L("ability", ability="Tablets of Ruin"),  # {POKEMON}'s Tablets of Ruin weakened the Attack of all surrounding Pokémon!
    ("vesselofruin", "start"): L("ability", ability="Vessel of Ruin"),  # {POKEMON}'s Vessel of Ruin weakened the Sp. Atk of all surrounding Pokémon!
    ("comatose", "start"): L("ability", ability="Comatose"),  # {POKEMON} is drowsing!
    ("darkaura", "start"): L("ability", ability="Dark Aura"),  # {POKEMON} is radiating a dark aura!
    ("teravolt", "start"): L("ability", ability="Teravolt"),  # {POKEMON} is radiating a bursting aura!
    ("turboblaze", "start"): L("ability", ability="Turboblaze"),  # {POKEMON} is radiating a blazing aura!
    ("disguise", "block"): L("blocked", effect="disguise"),  # Its disguise served it as a decoy!
    ("electromorphosis", "start"): L("volatile", effect="charge"),  # Being hit by {MOVE} charged {POKEMON} with power!
    ("windpower", "start"): L("volatile", effect="charge"),  # Being hit by {MOVE} charged {POKEMON} with power! (one sentence for both)
    ("embodyaspectcornerstone", "boost"): L("boost", stats="Defense", by=1),  # The Cornerstone Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Defense rose!
    ("embodyaspecthearthflame", "boost"): L("boost", stats="Attack", by=1),  # The Hearthflame Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Attack rose!
    ("embodyaspectteal", "boost"): L("boost", stats="Speed", by=1),  # The Teal Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Speed rose!
    ("embodyaspectwellspring", "boost"): L("boost", stats="Sp. Def", by=1),  # The Wellspring Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Sp. Def rose!
    ("flowerveil", "block"): L("blocked", effect="flowerveil"),  # {POKEMON} surrounded itself with a veil of petals!
    ("forewarn", "activate"): U("forewarn reveals a move: no LIVE event"),  # {TARGET}'s {MOVE} was revealed!
    ("forewarn", "activateNoTarget"): L("ability", ability="Forewarn"),  # {POKEMON}'s Forewarn alerted it to {MOVE}!
    ("frisk", "activateNoTarget"): L("ability", ability="Frisk"),  # {POKEMON} frisked its target and found one {ITEM}!
    ("hadronengine", "activate"): L("ability", ability="Hadron Engine"),  # {POKEMON} used the Electric Terrain to energize its futuristic engine!
    ("hadronengine", "start"): L("ability", ability="Hadron Engine"),  # {POKEMON} turned the ground into Electric Terrain, energizing its futuristic engine!
    ("orichalcumpulse", "activate"): L("ability", ability="Orichalcum Pulse"),  # {POKEMON} basked in the sunlight, sending its ancient pulse into a frenzy!
    ("orichalcumpulse", "start"): L("ability", ability="Orichalcum Pulse"),  # {POKEMON} turned the sunlight harsh, sending its ancient pulse into a frenzy!
    ("hospitality", "heal"): L("cause", effect="hospitality"),  # {POKEMON} drank down all the matcha that {SOURCE} made!
    ("lightningrod", "activate"): U("Lightning Rod or Storm Drain: one sentence for both"),  # {POKEMON} took the attack!
    ("stormdrain", "activate"): U("Lightning Rod or Storm Drain: one sentence for both"),  # {POKEMON} took the attack!
    ("lingeringaroma", "changeAbility"): L("ability", ability="Lingering Aroma", who="TARGET"),  # A lingering aroma clings to {TARGET}!
    ("mummy", "changeAbility"): L("ability", ability="Mummy", who="TARGET"),  # {TARGET}'s Ability became Mummy!
    ("liquidooze", "damage"): L("cause", effect="liquidooze"),  # {POKEMON} sucked up the liquid ooze!
    ("magicbounce", "move"): U("Magic Bounce or Magic Coat: one sentence for both"),  # {POKEMON} bounced the {MOVE} back!
    ("magiccoat", "move"): U("Magic Bounce or Magic Coat: one sentence for both"),  # {POKEMON} bounced the {MOVE} back!
    ("rebound", "move"): U("Magic Bounce or Magic Coat: one sentence for both"),  # {POKEMON} bounced the {MOVE} back! (not in the game)
    ("mimicry", "activate"): L("ability", ability="Mimicry"),  # {POKEMON} returned to its original type!
    ("neutralizinggas", "end"): L("field", effect="neutralizinggas", what="end"),  # The effects of the neutralizing gas wore off!
    ("neutralizinggas", "start"): L("field", effect="neutralizinggas", what="start"),  # Neutralizing gas filled the area!
    ("perishbody", "start"): L("once", effect="perishbody"),  # Both Pokémon will faint in three turns!
    ("pickup", "addItem"): L("item", item="{ITEM}", what="received"),  # {POKEMON} found one {ITEM}! (Recycle's sentence)
    ("powerconstruct", "activate"): L("once", effect="powerconstruct"),  # You sense the presence of many!
    ("powerconstruct", "transform"): L("form", form="zygardecomplete"),  # {POKEMON} transformed into its Complete Forme! (was read as Transform)
    ("protosynthesis", "activate"): L("ability", ability="Protosynthesis"),  # The harsh sunlight activated {POKEMON}'s Protosynthesis!
    ("protosynthesis", "activateFromItem"): L("ability", ability="Protosynthesis"),  # {POKEMON} used its Booster Energy to activate Protosynthesis!
    ("protosynthesis", "end"): L("volatile_end", effect="protosynthesis"),  # The effects of {POKEMON}'s Protosynthesis wore off!
    ("protosynthesis", "start"): U("Protosynthesis or Quark Drive raised a stat: no LIVE event"),  # {POKEMON}'s {STAT} was heightened!
    ("quarkdrive", "activate"): L("ability", ability="Quark Drive"),  # The Electric Terrain activated {POKEMON}'s Quark Drive!
    ("quarkdrive", "activateFromItem"): L("ability", ability="Quark Drive"),  # {POKEMON} used its Booster Energy to activate its Quark Drive!
    ("quarkdrive", "end"): L("volatile_end", effect="quarkdrive"),  # The effects of {POKEMON}'s Quark Drive wore off!
    ("quarkdrive", "start"): U("Protosynthesis or Quark Drive raised a stat: no LIVE event"),  # {POKEMON}'s {STAT} was heightened!
    ("schooling", "transform"): L("form", form="wishiwashischool"),  # {POKEMON} formed a school!
    ("schooling", "transformEnd"): L("form", form="wishiwashi"),  # {POKEMON} stopped schooling!
    ("slowstart", "end"): L("volatile_end", effect="slowstart"),  # {POKEMON} finally got its act together!
    ("slowstart", "start"): L("ability", ability="Slow Start"),  # {POKEMON} can't get it going!
    ("stancechange", "transform"): U("form change: the row names no Pokémon"),  # Changed to Blade Forme!
    ("stancechange", "transformEnd"): U("form change: the row names no Pokémon"),  # Changed to Shield Forme!
    ("zenmode", "transform"): U("form change: the row names no Pokémon"),  # Zen Mode triggered!
    ("zenmode", "transformEnd"): U("form change: the row names no Pokémon"),  # Zen Mode ended!
    ("terashift", "transform"): U("form change: the row names no form"),  # {POKEMON} transformed!
    ("stickyhold", "block"): L("blocked", effect="stickyhold"),  # {POKEMON}'s item cannot be removed!
    ("suctioncups", "block"): L("blocked", effect="suctioncups"),  # {POKEMON} is anchored in place with its suction cups!
    ("supersweetsyrup", "start"): L("ability", ability="Supersweet Syrup"),  # A supersweet aroma is wafting from the syrup covering {POKEMON}!
    ("sweetveil", "block"): L("blocked", effect="sweetveil"),  # {POKEMON} can't fall asleep due to a veil of sweetness!
    ("terashell", "activate"): L("ability", ability="Tera Shell"),  # {POKEMON} made its shell gleam! It's distorting type matchups!
    ("trace", "changeAbility"): L("ability", ability="{ABILITY}", who="SOURCE"),  # {POKEMON} traced {SOURCE}'s {ABILITY}!
    # Items ---------------------------------------------------------------------------------------------------
    ("leftovers", "heal"): L("item", item="Leftovers", what="activated"),  # {POKEMON} restored a little HP using its Leftovers!
    ("shellbell", "heal"): L("item", item="Shell Bell", what="activated"),  # {POKEMON} restored a little HP using its Shell Bell!
    ("leppaberry", "activate"): L("item", item="Leppa Berry", what="used"),  # {POKEMON} restored PP to its move {MOVE} using its Leppa Berry!
    ("mirrorherb", "activate"): L("item", item="Mirror Herb", what="used"),  # {POKEMON} used its Mirror Herb to mirror its opponent's stat changes!
    ("rockyhelmet", "damage"): L("cause", effect="rockyhelmet"),  # {POKEMON} was hurt by the Rocky Helmet!
}
# fmt: on

# Texts of the pool left out: not a battle message in Champions singles (docs/showdown-wordings.md, "Left out").
LEFT_OUT: dict[tuple[str, str], str] = {
    ("bind", "move"): "Gen 1 only", ("firespin", "move"): "Gen 1 only", ("wrap", "move"): "Gen 1 only",
    ("memento", "heal"): "Z-Move", ("partingshot", "heal"): "Z-Move", ("weatherball", "move"): "Z-Move",
    ("default", "zBroken"): "Z-Move", ("default", "zEffect"): "Z-Move", ("default", "zPower"): "Z-Move",
    ("default", "primal"): "Primal Reversion", ("default", "center"): "triples", ("default", "swapCenter"): "triples",
    ("default", "swap"): "doubles", ("default", "combine"): "doubles (Pledge moves)",
    ("default", "critSpread"): "doubles", ("default", "superEffectiveSpread"): "doubles",
    ("default", "extremelyEffectiveSpread"): "doubles", ("default", "resistedSpread"): "doubles",
    ("default", "mostlyIneffectiveSpread"): "doubles", ("telepathy", "block"): "doubles",
    ("symbiosis", "activate"): "doubles", ("commander", "activate"): "doubles",
    ("powerofalchemy", "changeAbility"): "doubles", ("receiver", "changeAbility"): "doubles",
    ("default", "opposingParty"): "a fragment", ("default", "opposingTeam"): "a fragment",
    ("default", "party"): "a fragment", ("default", "team"): "a fragment", ("default", "turn"): "Showdown's turn line",
    ("hail", "start"): "no Hail in Champions", ("hail", "end"): "no Hail in Champions",
    ("hail", "damage"): "no Hail in Champions", ("mudsport", "start"): "not in the pool",
    ("mudsport", "end"): "not in the pool", ("watersport", "start"): "not in the pool",
    ("watersport", "end"): "not in the pool",
}  # fmt: skip
