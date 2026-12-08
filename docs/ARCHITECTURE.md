# Architecture (spycore)

One data layer, several consumers. Everything reads the same per-player track store; nothing reads raw demos except the first step.
This repository holds the data layer and the circle-strafing study. The SpyCoach web app and the bot are separate repositories that build on it.

```
.dem files ──► spydump (Rust) ──► $TF2SPY_DATA/demo/full/<demo>/ ──► demo/ptrack.py ──► $TF2SPY_DATA/demo/ptrack/<demo>.npz
                                                                          │
        ┌───────────────────────────┬────────────────────────────────────┼─────────────────────────────┐
        ▼                           ▼                                    ▼                             ▼
  demo/corpus.py              demo/pairs.py                        cstrafe/ (study)              consumers in other repos:
  demo/mapgeo.py              (pair kinematics)                    engage → episodes → claims    the SpyCoach web app, the bot
  (indexes, map geometry)
```

## Where things live

All locations are defined in one module, `spycore/paths.py`:

| Name | Default | Override |
|---|---|---|
| data root | `../data` next to this checkout | `TF2SPY_DATA` |
| `DATA` (parsed demos, caches, models; the old `demo/data/`) | `$TF2SPY_DATA/demo` | |
| `FINDINGS` (generated results: JSON, figures, logs) | `$TF2SPY_DATA/findings` | `TF2SPY_FINDINGS` |
| `SPYDUMP` (the Rust parser) | `demo/parser_rs/target/release/spydump` | `TF2SPY_SPYDUMP` |
| demo folders searched | the TF2 install's `tf/demos/` | `TF2SPY_DEMO_DIRS` (`:`-separated globs) or `"demo_dirs"` in `$TF2SPY_DATA/settings.json` |

Local settings that must not be committed (extra demo folders, user-confirmed player profiles) go in `$TF2SPY_DATA/settings.json`; see the docstring of `spycore/paths.py`.
In older comments and docstrings, `demo/data/...` means `$TF2SPY_DATA/demo/...` and `findings/...` means `$TF2SPY_FINDINGS/...`.

## Conventions (the things that bite)
* **Time**: a *tick* is 0.015 s (a few demos use 0.01; read `tick_s` from the demo, never hard-code). A **block** = 4 ticks = 0.06 s; the track store and every model work in blocks.
* **Angles**: degrees, yaw 0 = +x, counter-clockwise positive. Game axes: x forward at yaw 0, y left, z up. **Rear angle** = angle between his facing and the line from him to you (0 = he faces you, 180 = dead behind; a backstab needs > 90°, reach ~90 u, your view within 60°).
* **Keys**: `forward`, `side` in {-1, 0, 1} (right = +1). **Real** only for the recording player; everyone else's keys are **decoded** from movement (`demo/decode_keys.py`, 97 % exact where distinguishable, 65 % overall). Absent usercmd fields mean 0, not "unchanged".
* **Dead players**: rows with `state != 0` keep moving with hp = 1 — never use them. The track store contains alive rows only.
* **Identity**: a track column is one *(entity slot, identity segment)* — slots get reused by reconnecting players, so identity comes from the per-tick roster, not the entity id. SteamID64 strings identify players across demos.
* **Real inputs exist only for players who recorded their own (POV) demos.**

## Layers

### 1 · Parsing and the track store (`demo/`, `demo/parser_rs/`)
* `parser_rs/src/main.rs` (`spydump`): Rust, built on `tf-demo-parser`; the only code that touches demo bytes. Writes `players.bin` (every visible player, every update), `usercmds.bin` (recorder only), `events.jsonl` (deaths, damage, spawns), `roster.jsonl` (who occupied which slot when), `meta.json`, and since 2026-11-26 `pstate.bin` + `classes.json` (`src/pstate.rs`: player conditions, active weapon class + item def, disguise, cloak meter, Dead Ringer ready, the knife's `m_bReadyToBackstab`, shield/charge; one 41-byte record per change).
* `pstate.py`: loads `pstate.bin` onto the track grid (`blocks(pt)`: knife, melee, cloaked, disguised, feign, dr_out, backstab = hand raised, charging …). `dump_pstate.py` adds the files to existing dumps without touching `players.bin`; `pstate_check.py` checks them against kills and Dead Ringer deaths.
* `dump_full.py`: runs it over every demo (yours, extra demo folders, `$TF2SPY_DATA/demo/inbox/`). `fulldata.py` loads one dump (`FullDemo`, `exact_track` interpolates on true server ticks).
* `ptrack.py`: the canonical store. One `.npz` per demo: a dense 4-tick grid × player columns with `x y z yaw pitch hp cls team ping`, decoded keys `kf ks`, and for the recorder the real `rkf rks atk duck jump` (aligned to the movement by a per-demo offset search) plus swing press ticks. `PT` is the loader.
* `corpus.py`: demo index (`corpus.json`), player index (`players_index.json`), head-to-head and per-player demo lists (`players_links.json`), and `events_of(stem)` (deaths/damage resolved to columns).
* `mapgeo.py`: wall segments, floors and a triangle mesh from the game's `.bsp` files (`bsp_tool`); `Geo.wall_dist` for wall distance. Static props are not in the BSP.
* `pairs.py`: `pair(pt, a, b)` = every kinematic quantity of two players (distance, rear angle, view errors, closing/tangential speed, orbit rate…); `swings(pt, ev)` = the recorder's real knife swings with outcome.
* `decode_keys.py`: infers the 9 key combinations per block by testing each through the SDK-ported movement (`sim/core.py`).
* The remaining `demo/*.py` (Phase A–D: encounters, press features, value/opponent models, replay engine, fits) are the **legacy** pre-v3 analysis; built on tables that include the dead-row bug. Kept for history; only `spycoach/overlay.py` still uses some.

### 2 · Circle-strafing study (`cstrafe/`)
* `movement.py` (**v4 level rule, 2026-11-26**): the level from how he moves against the enemy's strafe, positions only. `lat` = velocity across the line between them, on the same axis for both. Same sign as the enemy's = level 1 (keeps him in front); opposite sign = level 4 (they rotate around each other); 2+ direction changes in 1.5 s that do not answer the enemy's = level 3; around then away = 4.1; no sideways movement = 0/2; level 1 + turning the strafe = 1 inside. Added the same day: around while moving outward and never close = **4.2**; `corner_cuts` = **4.3** cuts (a tight turn inside the enemy's wider curve, closing in): a per-window flag (6th field of the engage window), shown as '4.3' by `series` while it happens, and a '4.3/' label prefix when a player cuts more often than 80 % of his class (`profiles.CUT_RATE`, set from the corpus in `load_table`). `series(fine=False)` keeps the bot v3's old code set. `window_feats` / `level_of` / `reason_of`, plus the vectorised `series` for the viewer's arrows.
* `levels.py`: the old key/closing-speed rules (`victim_level`, kept for the old bot data and the claims), `stab_type` (matador / circle / glue / backpedal from the spy's keys), `PRESCRIBED` (study), `COUNTER` + `counter_code` (the ONE stab the app shows per level; mirrored by `LV` in common.js).
* `engage.py`: **"he is actually fighting you"**: 1.5 s windows where he tracks an enemy (view within 50°, view turning follows the bearing). Drops: afraid; flinch (damage from a *third* player); wall (touching it on half the window); jump (a real hump); the first second after a real respawn (visibility flicker is not a spawn, D18). Groups windows into *fights* (≥ 2 s) and gives each window its v4 level. Each fight keeps the summed features (`why`). Output `$TF2SPY_DATA/demo/engage4/<demo>.json` (v3 is in `engage/`).
* `movement.exchange_masks` measures sustained mirroring and circling. `mirror_responses` checks which player changed direction first. `retreat_spans` requires a sustained, close orbit before an active retreat and returns the arc start, retreat start and end. `engage.annotate_exchanges` writes the evidence and observed classes for existing fights. Run `python -m cstrafe.engage --refresh-41` to refresh the indexes and withdraw the older repeat-rule admissions. Fight links jump to the arc. Swipe needs the full span within the replay to show a 4.1 verdict.
* `levels.CONFIRMED_PROFILES` contains class-level labels supplied by the user. Players, the archive viewer and Demos use them for profile verdicts. The movement rule uses track observations and the per-fight results remain visible.
* `profiles.py`: per player and class (and optionally per demo) level profile from fights. One vote per fight; confidence by Dirichlet posterior → clear / likely / mixed / unsure; tutorial label structure like `3/1`, `+ 4/4.1` = switches. `explain` gives the plain-language WHY.
* `episodes.py`: one row per real swing (hits and misses) with features of the preceding 1.2 s, including reset (turning the strafe) and inside/outside; → `$TF2SPY_DATA/demo/cstrafe_swings.pkl`.
* `claims.py` + `stats.py`: tests each tutorial claim (range-stratified differences, demo-cluster bootstrap, threshold sweeps, examples) → `$TF2SPY_FINDINGS/V3/cstrafe.json/.md`.

## Changes from the 2026-11-27 merge

* **Block = ~0.06 s at any tick rate**: `demo.decode_keys.block_for(tick_s)` (66 tick → 4 ticks, 100 → 6, 200 → 12); `ptrack` meta `block` says which. Everything downstream counts blocks.
* **Roster**: `FullDemo.identity_segments` maps the sign-on stamp (first roster line, or a tick past the demo's end) to tick 0 (D19, D24).
* **Fights** (`cstrafe/engage.py`, v4 → `$TF2SPY_DATA/demo/engage4`): `d_max_for(cls_a, cls_b)` = 350 u with a spy in it, 600 u for two non-spies (any 1v1).

## Data (never in git)

`full/` raw dumps (incl. `pstate.bin`) · `ptrack/` track store · `maps/` geometry · `engage4/` fights · `corpus.json`, `players_*.json`, `cstrafe_swings.pkl`, all under `$TF2SPY_DATA/demo/`. Generated results under `$TF2SPY_FINDINGS` (`E*/`, `P*/`, `DEMO/`, `V3/`, `V4/`); their written summaries are copied to [`docs/findings/`](findings/).

## Rebuild from scratch

`cargo build --release` in `demo/parser_rs` → `python -m demo.dump_full` (or `demo.dump_pstate` for old dumps) → `demo.ptrack` → `demo.mapgeo --all` → `demo.corpus` → `cstrafe.engage` → `cstrafe.episodes` → `cstrafe.claims` → `cstrafe.textbook`. The web app and the bot have their own steps after this (see their repositories).

## Other documentation

* [`findings/`](findings/): written results (simulator verdicts, demo phases A–M, the circle-strafing claims).

