# Notices

This project's own code, its trained networks and its documentation are under the MIT License (`LICENSE`).
It builds on the work below.

## Included in this repository

| What | Where | Source and license |
|---|---|---|
| Species, learnsets, battle text and name tables | `assets/game/species.json`, `learnsets.json`, `battle_text.json`, `vocab.json`, `rules.json` | Generated from [Pokémon Showdown](https://github.com/smogon/pokemon-showdown) at the commit named in `tools.lock.json` (the name tables through poke-env's gen 9 data at the time they were made). MIT License, Copyright (c) 2011-2026 Guangcong Luo and other contributors. Neither Showdown nor poke-env is installed, imported or run by this project. |
| Champions Gym's legal tables and id numbering | `assets/game/cg/` | From [Champions Gym](https://github.com/grichland/poke-champions-gym) (MIT), whose game data is generated from Pokémon Showdown's `champions` mod: the id numbering (`vocab.json`) from 0.9.0.dev4; the other tables written out from 0.4.0, with the Regulation M-D rows appended from a later Champions Gym checkout (each table's `_header` names its sources). |
| Champions item effects, move PP and learnable moves (`vocab.json`: Champions items, `champions_moves`) | `assets/game/vocab.json` | From the Pokémon Champions battle data published by [championsbattledata.com](https://championsbattledata.com). |
| The wordings of the game's battle log | `assets/game/log_wordings.json` | Collected from this project's own recorded battles. |
| Usage-ranked builds per species, and the opposing builds this project met on the ladder | `assets/sets/top_builds.json`, `assets/sets/seen_builds.json` | The first is built from the Pokémon Champions ranked-usage statistics published by [championsbattledata.com](https://championsbattledata.com); thanks to its maintainers for collecting and sharing the data. The second is from this project's own recorded battles. The searches read the first for the nature and stat points of guessed sets. |
| Sprite network weights and reference vectors | `assets/sprites/` | Trained by this project (`pcsa train sprites`, `docs/sprites.md`). No sprite images are distributed. |
| Network checkpoints and network code | `assets/models/`, `src/pcsa/network/` | Trained and written by this project's author on Champions Gym. The checkpoint in `assets/models/` and the scorer's network (`src/pcsa/network/scorer/`: `model.py`, `decide.py`, `contract.py`) are from pcsa-modeling, a training repository; the scorer's files are copies of its own (`tests/network/test_scorer_copies.py` checks them). The neural player's network code is shared with pcsa-former, the earlier training repository (`tests/network/test_parity.py` checks both give the same outputs). The team-preview search (`preview_search.py`, `preview_race.py`) is ported from pcsa-former's `tools/preview_search_test.py`; `tests/network/test_preview_race.py` checks it makes the same cuts and choice. |
| A screenshot of this project's live dashboard after a ranked battle (no trainer names on screen; it links to a demo video on YouTube), and one screenshot of its ranked result after a battle (no trainer name or ID on screen) | `docs/images/demo-poster.jpg`, `docs/images/master-ball-2489.jpg` | A screen from Pokémon Champions, © Nintendo / Creatures Inc. / GAME FREAK inc. / The Pokémon Company, shown for illustration only. |

## Downloaded by `pcsa setup`, not redistributed

| Tool | License |
|---|---|
| [scrcpy](https://github.com/Genymobile/scrcpy) | Apache-2.0, Copyright (C) Genymobile |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) PP-OCRv5 models | Apache-2.0 |
| Android SDK Platform-Tools (adb) | Android Software Development Kit License |

## Python dependencies

Installed under their own licenses: [Champions Gym](https://github.com/grichland/poke-champions-gym) (MIT; its
wheel carries its own third-party notices, among them Pokémon Showdown for the game data and the Rust crates it
is built with), [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0), numpy, OpenCV, pydantic, PyYAML,
onnxruntime and, for the network that scores `lookahead`'s search, the neural player and training the sprite
network, PyTorch.

## Trademarks

Pokémon and Pokémon character names are trademarks of Nintendo, Creatures Inc. and GAME FREAK inc. This is
an unofficial fan project, not affiliated with or endorsed by Nintendo, The Pokémon Company, Creatures Inc.
or GAME FREAK inc.
