# Pokémon Champions Singles Agent (PCSA)

The agent in this repo plays Pokémon Champions ranked singles ladder from the screen of a real Android
phone. It reads every screen from screenshots (text by OCR, Pokémon by a small sprite network, screens by a rule
table), sends each row of the in-game battle log as an event to [Champions Gym](https://github.com/grichland/poke-champions-gym), and taps the
choice of Champions Gym's `lookahead` search, which scores its positions with a network trained by self-play in
Champions Gym. Because Champions Gym tracks the battle on the phone exactly as it does in training, the network
sees the same inputs live as it learned from.

> **Unofficial fan project**, not affiliated with or endorsed by Nintendo, The Pokémon Company, Creatures or
> GAME FREAK. Automated play on the live ranked ladder may break the game's terms of service, affects other
> players' matches and can get an account banned. Prefer the simulator: Champions Gym plays games between its
> players without a phone. Credits and licenses: [NOTICE.md](NOTICE.md).

## Achievement

![Single Battle result after a ranked game: Master Ball tier, rank 1, placement No. 337, rating 2,171.413](docs/images/master-ball-337.jpg)

*The game's result screen after a ranked win on 23 Dec 2026, our best so far: Master Ball tier, rank 1, placement
337, rating 2,171.*

[![Silph Scope's Season 9 singles ladder filtered to North America: pcsa at No. 860, rating 1,950.138, 336 wins, 293 losses, 1 draw](docs/images/ladder-807.gif)](docs/images/ladder-807.mp4)

*Proof from outside the game: Silph Scope's public Season 9 singles ladder (top 1,000 trainers), snapshot of
11 Dec 2026 14:00, filtered to North America: `pcsa` at No. 860 with rating 1,950.138 after 630 battles (336 wins,
293 losses, 1 draw). Click for the video.*

## How it works

```
phone screen ──adb──▶ perception ──log rows──▶ events ──LIVE events──▶ Champions Gym ──▶ lookahead + scorer
     taps   ◀──adb── live play  ◀──────────────────── order ◀──────────────────────────────────┘
```

1. **Perception** (`phone/`): screenshots over adb, OCR, a sprite network for Pokémon, a rule table for screens.
2. **Events** (`battle/`, `events/`): each battle-log row becomes a Champions Gym LIVE event. Nothing the log
   does not show is invented.
3. **Decision** (`cg/`, `network/`): Champions Gym holds the battle, decides what is legal and runs its
   `lookahead` search with pcsa's network as the scorer.
   A late or failed answer falls back to a scripted player, so every turn is played.
4. **Action** (`live/`): taps through a fixed menu map. There is no code path to forfeiting, editing teams,
   purchases or rating dialogs.
5. **Records** (`run/`): every run keeps its frames, log rows, events and one record per decision; `pcsa watch`
   shows a run while it plays or afterwards.

## Quick start

Requirements: Windows 10 or 11 (x64) and an Android phone with Pokémon Champions and USB debugging on. Python,
Champions Gym, adb, scrcpy and the OCR models are installed by `pcsa setup`. The network runs on the CPU.

```
winget install astral-sh.uv
git clone https://github.com/grichland/pcsa.git && cd pcsa
uv run pcsa setup --with torch     # environment, Champions Gym, torch, adb, scrcpy, OCR models
uv run pcsa check                  # connect and name the current screen (no taps)
uv run pcsa run                    # play ranked battles from the lobby
uv run pcsa watch                  # the dashboard of the newest run
```

`scripts\run_agent.ps1` wraps a longer session: it checks the phone, opens a phone mirror and the dashboard,
and starts the run.

## Configuration

Every agent setting lives in [config/agent.yaml](config/agent.yaml), and nowhere else: the number of battles,
the run name and seed, the timeouts, the player, its bring rates and its scorer's checkpoint. Screen geometry is in `config/screen.yaml` and the phone's profile in `config/devices/`.
Change one for a single run with `--set section.key=value`, for example
`uv run pcsa run --set run.battles=25 --set cg.timeout_s=10`. Unknown or missing keys stop the run before
it starts. The full list is in [docs/configuration.md](docs/configuration.md).

[config/agent.yaml](config/agent.yaml) plays with Champions Gym's built-in `lookahead` search and pcsa's network as its scorer (`uv run pcsa run`): it guesses the opponent's three from pcsa's bring rates (`assets/sets/lookahead_brings.json`, written by `tools/lookahead_files.py`) and their builds from Champions Gym's own (its shipped `teams.json`), drops guesses that contradict what the battle showed (Champions Gym's evidence checks: Choice lock, entry announcements, Leftovers, Life Orb, Rocky Helmet, turn order), searches three turns in each guess and scores the positions with the network (`assets/models/ladder-trained-00600-live-03363.pt`), with Champions Gym's port of the rule masks. The dashboard shows what it searched. Its previous player, `lookahead@depth=4,worlds=2,rules=1,onemega=1` with only `brings` in `player_args`, needs no torch.

## Documentation

| Topic | Where |
|---|---|
| Setup, phone commands and the session launcher | [docs/setup.md](docs/setup.md) |
| The dashboard | [docs/dashboard.md](docs/dashboard.md) |
| Every setting | [docs/configuration.md](docs/configuration.md) |
| Packages, import rules, fallbacks, run records | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Sprite recognition and its trainer | [docs/sprites.md](docs/sprites.md) |
| Checks, tests and tools | [docs/development.md](docs/development.md) |
| How the game behaves on the phone; everything its battle log has shown | [docs/reference/](docs/reference/) |
| Regulation M-D, the moto g play, and the plan for the move to Champions Gym's M-D wheel | [docs/reg-md.md](docs/reg-md.md) |

## Scope

- **One device, one game version.** Screen layouts and perception rules were built on one phone
  (`config/devices/`). Another phone needs `pcsa calibrate` and likely fixes; game updates can break screen rules.
- **Singles on Windows.** Champions Gym is released as a Windows x64 wheel for Python 3.12.
- **No simulator of its own.** Games without a phone are played in Champions Gym.

## Acknowledgements

- [Champions Gym](https://github.com/grichland/poke-champions-gym): the battle, the legal choices, the scripted
  players and the engine the network was trained on.
- [championsbattledata.com](https://championsbattledata.com): Pokémon Champions battle data and ranked usage.
- [Pokémon Showdown](https://github.com/smogon/pokemon-showdown): the source of the game data, here and in
  Champions Gym.

MIT License ([LICENSE](LICENSE)); full credits in [NOTICE.md](NOTICE.md).
