# spycore

Shared Python library for analysing Team Fortress 2 spy fights from demo files. It turns `.dem` recordings into a per-player track store, models Source-engine ground movement, and runs the circle-strafing study that sorts opponents into strafing "levels".

The [SpyCoach](https://tf2.top) web app and the spy bot are built on top of it.

## Features

- **Demo parser** (`demo/parser_rs`, Rust): `spydump` reads `.dem` files into compact binary dumps (player positions and view angles, the recorder's inputs, events, roster, player state such as weapon, cloak and disguise).
- **Track store** (`demo/ptrack.py`): one dense grid per demo (4-tick blocks) with positions, angles, health, class, ping and decoded movement keys for every player.
- **Demo tooling** (`demo/`): corpus and player indexes, map geometry from `.bsp` files, pair kinematics, key decoding, map blacklist.
- **Movement physics** (`sim/`): a port of the SDK's ground movement and strike geometry, plus the original abstract simulator and its experiments.
- **Circle-strafing study** (`cstrafe/`): fight detection, level rules, per-player level profiles, the tutorial-claim tests and a small movement-family recognizer.

## Requirements

- Python 3.11 or newer (developed on 3.14)
- Rust toolchain (`cargo`) to build the parser
- Disk space for data: the full corpus is about 30 GB

## Installation

```bash
git clone <this repository> spycore
cd spycore
python -m venv .venv && . .venv/bin/activate      # or: uv venv && . .venv/bin/activate
pip install -e '.[dev]'
cargo build --release --manifest-path demo/parser_rs/Cargo.toml
```

### Data location

Data never lives in the repository. By default it is read from a `data/` folder next to this checkout; set `TF2SPY_DATA` to put it elsewhere. All locations are defined in [`spycore/paths.py`](spycore/paths.py):

| Variable | Default | What |
|---|---|---|
| `TF2SPY_DATA` | `../data` | data root; parsed demos and caches go to `$TF2SPY_DATA/demo` |
| `TF2SPY_FINDINGS` | `$TF2SPY_DATA/findings` | generated results (JSON, figures, logs) |
| `TF2SPY_SPYDUMP` | `demo/parser_rs/target/release/spydump` | parser binary |
| `TF2SPY_DEMO_DIRS` | the TF2 install's `tf/demos/` | extra demo globs, `:`-separated |

Optional local settings (extra demo folders, user-confirmed player profiles) go in `$TF2SPY_DATA/settings.json`, which is never committed.

## Usage

Build the data from your demos, in this order:

```bash
python -m demo.dump_full        # parse every demo found into $TF2SPY_DATA/demo/full/
python -m demo.ptrack           # build the track store
python -m demo.mapgeo --all     # map geometry (needs the TF2 maps)
python -m demo.corpus           # demo and player indexes
python -m cstrafe.engage        # fights and levels
python -m cstrafe.episodes      # one row per knife swing
python -m cstrafe.claims        # test the tutorial's claims -> $TF2SPY_FINDINGS/V3/cstrafe.md
```

In code:

```python
from demo.ptrack import PT
pt = PT("2026-06-09_20-51-33")         # a demo stem from the corpus
print(pt.A["x"].shape, len(pt.cols))   # blocks x players
```

## Project layout

```
demo/           demo parsing, track store, indexes, map geometry (parser_rs/: the Rust parser)
sim/            Source movement physics and the abstract simulator (experiments/: E1-E6, P4-P6)
cstrafe/        circle-strafing study: fights, levels, profiles, claims
spycore/        paths.py: the one place that knows where data lives
docs/           architecture, conventions and study summary
```

## Development

```bash
pytest                       # demo/tests, sim/tests, cstrafe/tests
```

Conventions (time in 4-tick blocks, angle and key definitions, dead-row handling, blacklisted maps) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Further documentation:

- [docs/STUDY.md](docs/STUDY.md): circle-strafing study summary

## License

Copyright (C) 2026 mifidyy. Licensed under the [GNU General Public License v3.0](LICENSE).

Third-party code and credits: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
