# Showdown's battle messages, mapped by hand for Reg M-D (2 Dec 2026)

Written for the Champions Gym side: what pcsa sends for each battle message of the Reg M-D pool that the game has not
shown yet. pcsa records these wordings from Showdown (`SW-NNN` in `assets/game/log_wordings.json`, marked "not seen")
so that a row is read the first time it appears instead of ending a clean run. Each line was decided by hand
(`src/pcsa/battle/showdown_events.py`); the list came from `tools/data/showdown_wordings.py`.

The game wins over Showdown: where the game words a message differently, the row stays unread until the game's
wording is recorded (Safeguard: the game writes "became cloaked in a mystical veil", Showdown "cloaked itself").

## What CG needs

**Values LIVE.md does not list yet** (`effect`, `reason`, `weather` of the events below), each marked
in the table: `afteryou`, `aquaring`, `aromaveil`, `baddreams`, `brickbreak`, `courtchange`, `deltastream`, `desolateland`, `electricterrain`, `electrify`, `fairylock`, `feint`, `ficklebeam`, `flowerveil`, `focusenergy`, `focuspunch`, `followme`, `gastroacid`, `grassyterrain`, `healbell`, `helpinghand`, `hospitality`, `ingrain`, `instruct`, `liquidooze`, `lockon`, `magnetrise`, `neutralizinggas`, `noretreat`, `octolock`, `perishbody`, `phantomforce`, `powerconstruct`, `powershift`, `powertrick`, `primordialsea`, `protosynthesis`, `quarkdrive`, `quash`, `quickguard`, `reflecttype`, `sandtomb`, `slowstart`, `stickyhold`, `stockpile`, `suctioncups`, `sweetveil`, `syrupbomb`, `teatime`, `tidyup`, `torment`, `uproar`, `wideguard`, `wonderroom`.

**Sentences shared by several effects**, sent as one event:
- "X is getting pumped!": Focus Energy and Dragon Cheer, sent as `volatile` `focusenergy`; the `move` row above says which.
- "X became the center of attention!": Follow Me, Rage Powder (and Spotlight), sent as `volatile` `followme`.
- "X shattered SIDE's protections!": Brick Break and Raging Bull, sent as `once` `brickbreak`.
- "Coins were scattered everywhere!": Make It Rain (and Pay Day), `once` `makeitrain`.
- "Being hit by MOVE charged X with power!": Electromorphosis and Wind Power, sent as `volatile` `charge`.
- "X was cured of its poisoning!" and "X was hurt by poison!": poison and bad poison alike, sent with `psn`.
- "X found one ITEM!": Recycle and Pickup, `item` `received`.

**Sent as `unread` with a reason**, because LIVE has no event for them or the sentence cannot say which effect it
was: the rows marked `unread` below (Role Play, Forewarn's revealed move, Lightning Rod or Storm Drain, Magic Bounce
or Magic Coat, Protosynthesis or Quark Drive's raised stat, Anger Point's maximum, form changes that name no form or
no Pokémon, an attack that missed named by its attacker, Conversion's type).

**Fixed in pcsa on the way** (they were sent wrong before): "X's BERRY cured its poison!" now carries `status: psn`;
"X transformed into its Complete Forme!" is a `form` change to `zygardecomplete`, not a Transform.

## The table

| Showdown's text | effect / key | LIVE event |
|---|---|---|
| {TARGET} took the kind offer! | afteryou / activate | `once` effect: afteryou (Pokémon from {TARGET}) | **new value**
| A veil of water restored {POKEMON}'s HP! | aquaring / heal | `cause` effect: aquaring | **new value**
| {POKEMON} surrounded itself with a veil of water! | aquaring / start | `volatile` effect: aquaring | **new value**
| {POKEMON} got over its infatuation! | attract / end | `volatile_end` effect: attract |
| {POKEMON} cured its infatuation using its {ITEM}! | attract / endFromItem | `volatile_end` effect: attract |
| {POKEMON} fell in love because of the {ITEM}! | attract / startFromItem | `volatile` effect: attract |
| {POKEMON} shattered {TEAM}'s protections! | brickbreak / activate | `once` effect: brickbreak | **new value**
| {POKEMON} shattered {TEAM}'s protections! (Brick Break's sentence) | ragingbull / activate | `once` effect: brickbreak | **new value**
| Converted type to {SOURCE}'s! | conversion / typeChange | `unread` — type change: the row names no type |
| But it failed to affect {POKEMON}! (Heal Block's sentence too: no reason) | corrosivegas / fail | `fail`  |
| But it failed to affect {POKEMON}! (not in the pool; same sentence) | healblock / fail | `fail`  |
| {SOURCE} corroded {POKEMON}'s {ITEM}! | corrosivegas / removeItem | `item` item: {ITEM}, what: removed, of: {SOURCE} |
| {POKEMON} swapped the battle effects affecting each side of the field! | courtchange / activate | `once` effect: courtchange | **new value**
| {POKEMON}'s {MOVE} is disabled! | disable / cant | `cant` reason: disable |
| {POKEMON}'s move is no longer disabled! | disable / end | `volatile_end` effect: disable |
| {POKEMON} is getting pumped! (Focus Energy's sentence) | dragoncheer / start | `volatile` effect: focusenergy | **new value**
| {POKEMON} is getting pumped! | focusenergy / start | `volatile` effect: focusenergy | **new value**
| {POKEMON} is getting pumped! (not in the game; same sentence) | gmaxchistrike / start | `volatile` effect: focusenergy | **new value**
| {POKEMON} used the {ITEM} to get pumped! | focusenergy / startFromItem | `volatile` effect: focusenergy | **new value**
| It reduced the PP of {TARGET}'s {MOVE} by {NUMBER}! | eeriespell / activate | `pp` move: {MOVE}, lost: {NUMBER} (Pokémon from {TARGET}) |
| It reduced the PP of {TARGET}'s {MOVE} by {NUMBER}! | spite / activate | `pp` move: {MOVE}, lost: {NUMBER} (Pokémon from {TARGET}) |
| {POKEMON}'s moves have been electrified! | electrify / start | `volatile` effect: electrify | **new value**
| {POKEMON}'s encore ended! | encore / end | `volatile_end` effect: encore |
| No one will be able to run away during the next turn! | fairylock / activate | `once` effect: fairylock | **new value**
| {TARGET} fell for the feint! | feint / activate | `once` effect: feint (Pokémon from {TARGET}) | **new value**
| {POKEMON} is going all out for this attack! | ficklebeam / activate | `once` effect: ficklebeam | **new value**
| {POKEMON} flung its {ITEM}! | fling / removeItem | `item` item: {ITEM}, what: used |
| {POKEMON} lost its focus and couldn't move! | focuspunch / cant | `cant` reason: focuspunch | **new value**
| {POKEMON} is tightening its focus! | focuspunch / start | `volatile` effect: focuspunch | **new value**
| {POKEMON} became the center of attention! | followme / start | `volatile` effect: followme | **new value**
| {POKEMON} became the center of attention! (Follow Me's sentence) | ragepowder / start | `volatile` effect: followme | **new value**
| {POKEMON} became the center of attention! (not in the pool; same sentence) | spotlight / start | `volatile` effect: followme | **new value**
| {POKEMON} became the center of attention! (Z-Move; same sentence) | followme / startFromZEffect | `volatile` effect: followme | **new value**
| {POKEMON} became the center of attention! (Z-Move; same sentence) | ragepowder / startFromZEffect | `volatile` effect: followme | **new value**
| {POKEMON} became the center of attention! (Z-Move; same sentence) | spotlight / startFromZEffect | `volatile` effect: followme | **new value**
| {POKEMON}'s Ability was suppressed! | gastroacid / start | `volatile` effect: gastroacid | **new value**
| A bell chimed! | healbell / activate | `once` effect: healbell | **new value**
| {SOURCE} is ready to help {POKEMON}! | helpinghand / start | `volatile` effect: helpinghand | **new value**
| {POKEMON} can't use its sealed {MOVE}! | imprison / cant | `cant` reason: imprison |
| {POKEMON} sealed any moves its target shares with it! | imprison / start | `volatile` effect: imprison |
| {POKEMON} is anchored in place with its roots! | ingrain / block | `blocked` effect: ingrain | **new value**
| {POKEMON} absorbed nutrients with its roots! | ingrain / heal | `cause` effect: ingrain | **new value**
| {POKEMON} planted its roots! | ingrain / start | `volatile` effect: ingrain | **new value**
| {TARGET} followed {POKEMON}'s instructions! | instruct / activate | `once` effect: instruct (Pokémon from {TARGET}) | **new value**
| {POKEMON} was freed from Leech Seed! | leechseed / end | `volatile_end` effect: leechseed |
| {SOURCE} took aim at {POKEMON}! | lockon / start | `volatile` effect: lockon (Pokémon from {SOURCE}) | **new value**
| {SOURCE} took aim at {POKEMON}! (not in the pool; same sentence) | mindreader / start | `volatile` effect: lockon (Pokémon from {SOURCE}) | **new value**
| {POKEMON}'s electromagnetism wore off! | magnetrise / end | `volatile_end` effect: magnetrise | **new value**
| Coins were scattered everywhere! | makeitrain / activate | `once` effect: makeitrain |
| Coins were scattered everywhere! (not in the pool; same sentence) | payday / activate | `once` effect: makeitrain |
| {POKEMON} can no longer escape because it used No Retreat! | noretreat / start | `volatile` effect: noretreat | **new value**
| {POKEMON} can no longer escape because of Octolock! | octolock / start | `volatile` effect: octolock | **new value**
| It broke through {TARGET}'s protection! | phantomforce / activate | `once` effect: phantomforce (Pokémon from {TARGET}) | **new value**
| It broke through {TARGET}'s protection! (not in the pool; same sentence) | shadowforce / activate | `once` effect: phantomforce (Pokémon from {TARGET}) | **new value**
| It broke through {TARGET}'s protection! (not in the pool; same sentence) | hyperspacefury / activate | `once` effect: phantomforce (Pokémon from {TARGET}) | **new value**
| It broke through {TARGET}'s protection! (not in the pool; same sentence) | hyperspacehole / activate | `once` effect: phantomforce (Pokémon from {TARGET}) | **new value**
| {POKEMON} swapped its offensive stats with its defensive stats! | powershift / start | `volatile` effect: powershift | **new value**
| {POKEMON} switched its Attack and Defense! | powertrick / start | `volatile` effect: powertrick | **new value**
| {TARGET}'s move was postponed! | quash / activate | `once` effect: quash (Pokémon from {TARGET}) | **new value**
| Quick Guard protected {POKEMON}! | quickguard / block | `blocked` effect: quickguard | **new value**
| Quick Guard protected {TEAM}! | quickguard / start | `side` team: {TEAM}, effect: quickguard, what: start | **new value**
| {POKEMON} found one {ITEM}! | recycle / addItem | `item` item: {ITEM}, what: received |
| {POKEMON}'s type became the same as {SOURCE}'s type! | reflecttype / typeChange | `once` effect: reflecttype | **new value**
| {POKEMON} copied {SOURCE}'s {ABILITY} Ability! | roleplay / changeAbility | `unread` — role play: one row gives the target's ability and the user's new one |
| {POKEMON} is protected by Safeguard! | safeguard / block | `blocked` effect: safeguard |
| {TEAM} is no longer protected by Safeguard! | safeguard / end | `side` team: {TEAM}, effect: safeguard, what: end |
| {TEAM} cloaked itself in a mystical veil! | safeguard / start | `side` team: {TEAM}, effect: safeguard, what: start |
| {POKEMON} is being salt cured! | saltcure / start | `volatile` effect: saltcure |
| {POKEMON} became trapped by the quicksand! | sandtomb / start | `volatile` effect: sandtomb | **new value**
| But it does not have enough HP left to make a substitute! | shedtail / fail | `fail` reason: substitute |
| But it does not have enough HP left to make a substitute! | substitute / fail | `fail` reason: substitute |
| {POKEMON} became cloaked in a harsh light! | skyattack / prepare | `prepare` move: skyattack |
| The spikes disappeared from the ground around {TEAM}! | spikes / end | `side` team: {TEAM}, effect: spikes, what: end |
| The pointed stones disappeared from around {TEAM}! | stealthrock / end | `side` team: {TEAM}, effect: stealthrock, what: end |
| Pointed stones float in the air around {TEAM}! | stealthrock / start | `side` team: {TEAM}, effect: stealthrock, what: start |
| The sticky web has disappeared from the ground around {TEAM}! | stickyweb / end | `side` team: {TEAM}, effect: stickyweb, what: end |
| The poison spikes disappeared from the ground around {TEAM}! | toxicspikes / end | `side` team: {TEAM}, effect: toxicspikes, what: end |
| {POKEMON}'s stockpiled effect wore off! | stockpile / end | `volatile_end` effect: stockpile | **new value**
| {POKEMON} stockpiled {NUMBER}! | stockpile / start | `volatile` effect: stockpile, detail: {NUMBER} | **new value**
| {POKEMON} got covered in sticky candy syrup! | syrupbomb / start | `volatile` effect: syrupbomb | **new value**
| It's teatime! Everyone dug in to their Berries! | teatime / activate | `once` effect: teatime | **new value**
| But nothing happened! | teatime / fail | `fail`  |
| But nothing happened! (Splash's own sentence) | splash / activate | `fail`  |
| The effects of Throat Chop prevent {POKEMON} from using certain moves! | throatchop / cant | `cant` reason: throatchop |
| Tidying up complete! | tidyup / activate | `once` effect: tidyup | **new value**
| {POKEMON} is no longer tormented! | torment / end | `volatile_end` effect: torment | **new value**
| But the uproar kept {POKEMON} awake! | uproar / block | `blocked` effect: uproar | **new value**
| But {POKEMON} can't sleep in an uproar! | uproar / blockSelf | `blocked` effect: uproar | **new value**
| {POKEMON} calmed down. | uproar / end | `volatile_end` effect: uproar | **new value**
| {POKEMON} caused an uproar! | uproar / start | `volatile` effect: uproar | **new value**
| {POKEMON} is making an uproar! | uproar / upkeep | `once` effect: uproar | **new value**
| Wide Guard protected {POKEMON}! | wideguard / block | `blocked` effect: wideguard | **new value**
| Wide Guard protected {TEAM}! | wideguard / start | `side` team: {TEAM}, effect: wideguard, what: start | **new value**
| {POKEMON}'s burn was healed! | brn / end | `cure` status: brn |
| {POKEMON}'s {ITEM} healed its burn! | brn / endFromItem | `cure` status: brn, item: {ITEM} |
| {POKEMON} was burned by the {ITEM}! | brn / startFromItem | `status` status: brn |
| {POKEMON} is already confused! | confusion / alreadyStarted | `fail` reason: confusion |
| The {ITEM} raised {POKEMON}'s {STAT}! | default / boostFromItem | `boost` stats: {STAT}, by: 1 |
| The {ITEM} sharply raised {POKEMON}'s {STAT}! | default / boost2FromItem | `boost` stats: {STAT}, by: 2 |
| The {ITEM} drastically raised {POKEMON}'s {STAT}! | default / boost3FromItem | `boost` stats: {STAT}, by: 3 |
| The {ITEM} lowered {POKEMON}'s {STAT}! | default / unboostFromItem | `boost` stats: {STAT}, by: -1 |
| The {ITEM} harshly lowered {POKEMON}'s {STAT}! | default / unboost2FromItem | `boost` stats: {STAT}, by: -2 |
| The {ITEM} drastically lowered {POKEMON}'s {STAT}! | default / unboost3FromItem | `boost` stats: {STAT}, by: -3 |
| {POKEMON} can't move! | default / cantNoMove | `cant` reason: other |
| {POKEMON} acquired {ABILITY}! | default / changeAbility | `ability` ability: {ABILITY} |
| {POKEMON} was hurt by its {ITEM}! | default / damageFromItem | `cause` effect: item:{ITEM} |
| {POKEMON} was hurt by {SOURCE}'s {ITEM}! | default / damageFromPokemon | `cause` effect: item:{ITEM}, of: {SOURCE} |
| But it had no effect! | default / immuneNoPokemon | `result` how: immune |
| {POKEMON} is unaffected! | default / immuneOHKO | `result` how: immune |
| All stat changes on {POKEMON} were inverted! | default / invertBoost | `boost_reset` what: invert |
| {SOURCE}'s attack missed! | default / missNoPokemon | `unread` — the attack missed: the row names the attacker, LIVE's miss the target |
| But there was no target... | default / noTarget | `fail`  |
| {POKEMON} lost its {ITEM}! | default / removeItem | `item` item: {ITEM}, what: removed |
| {POKEMON} transformed! | default / transform | `unread` — form change: the row names no form |
| {ITEM} strengthened {MOVE}'s power! | default / useGem | `item` item: {ITEM}, what: used (no Pokémon) |
| The mysterious strong winds weakened the attack! | deltastream / activate | `blocked` effect: deltastream | **new value**
| The mysterious strong winds blow on regardless! | deltastream / block | `blocked` effect: deltastream | **new value**
| The mysterious strong winds have dissipated! | deltastream / end | `weather` weather: deltastream, what: end | **new value**
| Mysterious strong winds are protecting Flying-type Pokémon! | deltastream / start | `weather` weather: deltastream, what: start | **new value**
| The extremely harsh sunlight was not lessened at all! | desolateland / block | `blocked` effect: desolateland | **new value**
| The Water-type attack evaporated in the harsh sunlight! | desolateland / blockMove | `blocked` effect: desolateland | **new value**
| The extremely harsh sunlight faded. | desolateland / end | `weather` weather: desolateland, what: end | **new value**
| The sunlight turned extremely harsh! | desolateland / start | `weather` weather: desolateland, what: start | **new value**
| There is no relief from this heavy rain! | primordialsea / block | `blocked` effect: primordialsea | **new value**
| The Fire-type attack fizzled out in the heavy rain! | primordialsea / blockMove | `blocked` effect: primordialsea | **new value**
| The heavy rain has lifted! | primordialsea / end | `weather` weather: primordialsea, what: end | **new value**
| A heavy rain began to fall! | primordialsea / start | `weather` weather: primordialsea, what: start | **new value**
| {POKEMON} is protected by the Electric Terrain! | electricterrain / block | `blocked` effect: electricterrain | **new value**
| {POKEMON} surrounds itself with a protective mist! | mistyterrain / block | `blocked` effect: mistyterrain |
| {POKEMON} is already frozen solid! | frz / alreadyStarted | `fail` reason: frz |
| {POKEMON}'s {MOVE} melted the ice! | frz / endFromMove | `cure` status: frz |
| {POKEMON}'s HP was restored. | grassyterrain / heal | `cause` effect: grassyterrain | **new value**
| {POKEMON} fell from the sky due to the gravity! | gravity / activate | `once` effect: gravity |
| {POKEMON} can't use {MOVE} because of gravity! | gravity / cant | `cant` reason: gravity |
| Gravity returned to normal! | gravity / end | `field` effect: gravity, what: end |
| Gravity intensified! | gravity / start | `field` effect: gravity, what: start |
| Magic Room wore off, and held items' effects returned to normal! | magicroom / end | `field` effect: magicroom, what: end |
| It created a bizarre area in which Pokémon's held items lose their effects! | magicroom / start | `field` effect: magicroom, what: start |
| Wonder Room wore off, and Defense and Sp. Def stats returned to normal! | wonderroom / end | `field` effect: wonderroom, what: end | **new value**
| It created a bizarre area in which Defense and Sp. Def stats are swapped! | wonderroom / start | `field` effect: wonderroom, what: start | **new value**
| {POKEMON} was cured of paralysis! | par / end | `cure` status: par |
| {POKEMON} was hurt by poison! | psn / damage | `cause` effect: psn |
| {POKEMON} was hurt by poison! (one sentence for both) | tox / damage | `cause` effect: psn |
| {POKEMON} was cured of its poisoning! | psn / end | `cure` status: psn |
| {POKEMON} was cured of its poisoning! (one sentence: psn, as for a Berry's) | tox / end | `cure` status: psn |
| {POKEMON} slept and became healthy! | slp / startFromRest | `status` status: slp, effect: slept_and_restored |
| {POKEMON} was badly poisoned by the {ITEM}! | tox / startFromItem | `status` status: tox |
| {POKEMON} maxed its Attack! | angerpoint / boost | `unread` — stat maximized: no LIVE event |
| {POKEMON} shuddered! | anticipation / activate | `ability` ability: Anticipation |
| {POKEMON} is protected by an aromatic veil! | aromaveil / block | `blocked` effect: aromaveil | **new value**
| {POKEMON} reversed all other Pokémon's auras! | aurabreak / start | `ability` ability: Aura Break |
| {POKEMON} is tormented! | baddreams / damage | `cause` effect: baddreams | **new value**
| {POKEMON} became fully charged due to its bond with its Trainer! | battlebond / activate | `ability` ability: Battle Bond |
| {POKEMON} became Ash-Greninja! | battlebond / transform | `form` form: greninjaash |
| {POKEMON}'s Beads of Ruin weakened the Sp. Def of all surrounding Pokémon! | beadsofruin / start | `ability` ability: Beads of Ruin |
| {POKEMON}'s Sword of Ruin weakened the Defense of all surrounding Pokémon! | swordofruin / start | `ability` ability: Sword of Ruin |
| {POKEMON}'s Tablets of Ruin weakened the Attack of all surrounding Pokémon! | tabletsofruin / start | `ability` ability: Tablets of Ruin |
| {POKEMON}'s Vessel of Ruin weakened the Sp. Atk of all surrounding Pokémon! | vesselofruin / start | `ability` ability: Vessel of Ruin |
| {POKEMON} is drowsing! | comatose / start | `ability` ability: Comatose |
| {POKEMON} is radiating a dark aura! | darkaura / start | `ability` ability: Dark Aura |
| {POKEMON} is radiating a bursting aura! | teravolt / start | `ability` ability: Teravolt |
| {POKEMON} is radiating a blazing aura! | turboblaze / start | `ability` ability: Turboblaze |
| Its disguise served it as a decoy! | disguise / block | `blocked` effect: disguise |
| Being hit by {MOVE} charged {POKEMON} with power! | electromorphosis / start | `volatile` effect: charge |
| Being hit by {MOVE} charged {POKEMON} with power! (one sentence for both) | windpower / start | `volatile` effect: charge |
| The Cornerstone Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Defense rose! | embodyaspectcornerstone / boost | `boost` stats: Defense, by: 1 |
| The Hearthflame Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Attack rose! | embodyaspecthearthflame / boost | `boost` stats: Attack, by: 1 |
| The Teal Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Speed rose! | embodyaspectteal / boost | `boost` stats: Speed, by: 1 |
| The Wellspring Mask worn by {POKEMON} shone brilliantly, and {POKEMON}'s Sp. Def rose! | embodyaspectwellspring / boost | `boost` stats: Sp. Def, by: 1 |
| {POKEMON} surrounded itself with a veil of petals! | flowerveil / block | `blocked` effect: flowerveil | **new value**
| {TARGET}'s {MOVE} was revealed! | forewarn / activate | `unread` — forewarn reveals a move: no LIVE event |
| {POKEMON}'s Forewarn alerted it to {MOVE}! | forewarn / activateNoTarget | `ability` ability: Forewarn |
| {POKEMON} frisked its target and found one {ITEM}! | frisk / activateNoTarget | `ability` ability: Frisk |
| {POKEMON} used the Electric Terrain to energize its futuristic engine! | hadronengine / activate | `ability` ability: Hadron Engine |
| {POKEMON} turned the ground into Electric Terrain, energizing its futuristic engine! | hadronengine / start | `ability` ability: Hadron Engine |
| {POKEMON} basked in the sunlight, sending its ancient pulse into a frenzy! | orichalcumpulse / activate | `ability` ability: Orichalcum Pulse |
| {POKEMON} turned the sunlight harsh, sending its ancient pulse into a frenzy! | orichalcumpulse / start | `ability` ability: Orichalcum Pulse |
| {POKEMON} drank down all the matcha that {SOURCE} made! | hospitality / heal | `cause` effect: hospitality | **new value**
| {POKEMON} took the attack! | lightningrod / activate | `unread` — Lightning Rod or Storm Drain: one sentence for both |
| {POKEMON} took the attack! | stormdrain / activate | `unread` — Lightning Rod or Storm Drain: one sentence for both |
| A lingering aroma clings to {TARGET}! | lingeringaroma / changeAbility | `ability` ability: Lingering Aroma (Pokémon from {TARGET}) |
| {TARGET}'s Ability became Mummy! | mummy / changeAbility | `ability` ability: Mummy (Pokémon from {TARGET}) |
| {POKEMON} sucked up the liquid ooze! | liquidooze / damage | `cause` effect: liquidooze | **new value**
| {POKEMON} bounced the {MOVE} back! | magicbounce / move | `unread` — Magic Bounce or Magic Coat: one sentence for both |
| {POKEMON} bounced the {MOVE} back! | magiccoat / move | `unread` — Magic Bounce or Magic Coat: one sentence for both |
| {POKEMON} bounced the {MOVE} back! (not in the game) | rebound / move | `unread` — Magic Bounce or Magic Coat: one sentence for both |
| {POKEMON} returned to its original type! | mimicry / activate | `ability` ability: Mimicry |
| The effects of the neutralizing gas wore off! | neutralizinggas / end | `field` effect: neutralizinggas, what: end | **new value**
| Neutralizing gas filled the area! | neutralizinggas / start | `field` effect: neutralizinggas, what: start | **new value**
| Both Pokémon will faint in three turns! | perishbody / start | `once` effect: perishbody | **new value**
| {POKEMON} found one {ITEM}! (Recycle's sentence) | pickup / addItem | `item` item: {ITEM}, what: received |
| You sense the presence of many! | powerconstruct / activate | `once` effect: powerconstruct | **new value**
| {POKEMON} transformed into its Complete Forme! (was read as Transform) | powerconstruct / transform | `form` form: zygardecomplete |
| The harsh sunlight activated {POKEMON}'s Protosynthesis! | protosynthesis / activate | `ability` ability: Protosynthesis |
| {POKEMON} used its Booster Energy to activate Protosynthesis! | protosynthesis / activateFromItem | `ability` ability: Protosynthesis |
| The effects of {POKEMON}'s Protosynthesis wore off! | protosynthesis / end | `volatile_end` effect: protosynthesis | **new value**
| {POKEMON}'s {STAT} was heightened! | protosynthesis / start | `unread` — Protosynthesis or Quark Drive raised a stat: no LIVE event |
| The Electric Terrain activated {POKEMON}'s Quark Drive! | quarkdrive / activate | `ability` ability: Quark Drive |
| {POKEMON} used its Booster Energy to activate its Quark Drive! | quarkdrive / activateFromItem | `ability` ability: Quark Drive |
| The effects of {POKEMON}'s Quark Drive wore off! | quarkdrive / end | `volatile_end` effect: quarkdrive | **new value**
| {POKEMON}'s {STAT} was heightened! | quarkdrive / start | `unread` — Protosynthesis or Quark Drive raised a stat: no LIVE event |
| {POKEMON} formed a school! | schooling / transform | `form` form: wishiwashischool |
| {POKEMON} stopped schooling! | schooling / transformEnd | `form` form: wishiwashi |
| {POKEMON} finally got its act together! | slowstart / end | `volatile_end` effect: slowstart | **new value**
| {POKEMON} can't get it going! | slowstart / start | `ability` ability: Slow Start |
| Changed to Blade Forme! | stancechange / transform | `unread` — form change: the row names no Pokémon |
| Changed to Shield Forme! | stancechange / transformEnd | `unread` — form change: the row names no Pokémon |
| Zen Mode triggered! | zenmode / transform | `unread` — form change: the row names no Pokémon |
| Zen Mode ended! | zenmode / transformEnd | `unread` — form change: the row names no Pokémon |
| {POKEMON} transformed! | terashift / transform | `unread` — form change: the row names no form |
| {POKEMON}'s item cannot be removed! | stickyhold / block | `blocked` effect: stickyhold | **new value**
| {POKEMON} is anchored in place with its suction cups! | suctioncups / block | `blocked` effect: suctioncups | **new value**
| A supersweet aroma is wafting from the syrup covering {POKEMON}! | supersweetsyrup / start | `ability` ability: Supersweet Syrup |
| {POKEMON} can't fall asleep due to a veil of sweetness! | sweetveil / block | `blocked` effect: sweetveil | **new value**
| {POKEMON} made its shell gleam! It's distorting type matchups! | terashell / activate | `ability` ability: Tera Shell |
| {POKEMON} traced {SOURCE}'s {ABILITY}! | trace / changeAbility | `ability` ability: {ABILITY} (Pokémon from {SOURCE}) |
| {POKEMON} restored a little HP using its Leftovers! | leftovers / heal | `item` item: Leftovers, what: activated |
| {POKEMON} restored a little HP using its Shell Bell! | shellbell / heal | `item` item: Shell Bell, what: activated |
| {POKEMON} restored PP to its move {MOVE} using its Leppa Berry! | leppaberry / activate | `item` item: Leppa Berry, what: used |
| {POKEMON} used its Mirror Herb to mirror its opponent's stat changes! | mirrorherb / activate | `item` item: Mirror Herb, what: used |
| {POKEMON} was hurt by the Rocky Helmet! | rockyhelmet / damage | `cause` effect: rockyhelmet |

## Left out

Messages of the pool that cannot appear in a Champions singles battle; no wording is recorded for them.

| effect / key | why |
|---|---|
| bind / move | Gen 1 only |
| firespin / move | Gen 1 only |
| wrap / move | Gen 1 only |
| memento / heal | Z-Move |
| partingshot / heal | Z-Move |
| weatherball / move | Z-Move |
| default / zBroken | Z-Move |
| default / zEffect | Z-Move |
| default / zPower | Z-Move |
| default / primal | Primal Reversion |
| default / center | triples |
| default / swapCenter | triples |
| default / swap | doubles |
| default / combine | doubles (Pledge moves) |
| default / critSpread | doubles |
| default / superEffectiveSpread | doubles |
| default / extremelyEffectiveSpread | doubles |
| default / resistedSpread | doubles |
| default / mostlyIneffectiveSpread | doubles |
| telepathy / block | doubles |
| symbiosis / activate | doubles |
| commander / activate | doubles |
| powerofalchemy / changeAbility | doubles |
| receiver / changeAbility | doubles |
| default / opposingParty | a fragment |
| default / opposingTeam | a fragment |
| default / party | a fragment |
| default / team | a fragment |
| default / turn | Showdown's turn line |
| hail / start | no Hail in Champions |
| hail / end | no Hail in Champions |
| hail / damage | no Hail in Champions |
| mudsport / start | not in the pool |
| mudsport / end | not in the pool |
| watersport / start | not in the pool |
| watersport / end | not in the pool |
