"""Where things live on disk. The only module that knows locations; every other module imports from here.

Environment variables (all optional):

  TF2SPY_DATA       data root. Default: a `data/` folder next to this checkout (../data).
  TF2SPY_FINDINGS   generated results (JSON, figures, logs). Default: $TF2SPY_DATA/findings
  TF2SPY_SPYDUMP    the Rust parser binary. Default: demo/parser_rs/target/release/spydump in this checkout.
  TF2SPY_DEMO_DIRS  extra demo globs, separated by ':' (e.g. "~/Videos/dem/*.dem:~/demos/*.dem").

Optional local settings file (never committed): $TF2SPY_DATA/settings.json
  {"demo_dirs": ["~/Videos/dem/*.dem"],                      extra demo globs, like TF2SPY_DEMO_DIRS
   "confirmed_profiles": {"<steamid64>": {"8": "3/4.1/4.3"}},  user-confirmed level labels per class
   "confirmed_profile_names": {"<steamid64>": "name"}}
"""
import json
import os
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]          # the spycore source tree


def _env_path(name, default):
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


DATA_ROOT = _env_path('TF2SPY_DATA', CHECKOUT.parent / 'data')
DATA = str(DATA_ROOT / 'demo')                           # parsed demos, caches, models (was tf_sim/demo/data)
FINDINGS = str(_env_path('TF2SPY_FINDINGS', DATA_ROOT / 'findings'))
SPYDUMP = str(_env_path('TF2SPY_SPYDUMP', CHECKOUT / 'demo' / 'parser_rs' / 'target' / 'release' / 'spydump'))


def settings():
    try:
        return json.loads((DATA_ROOT / 'settings.json').read_text())
    except (OSError, ValueError):
        return {}


# where local demos are looked for (globs): the TF2 install's demo folder, plus settings.json "demo_dirs" and TF2SPY_DEMO_DIRS
DEMO_SOURCES = [os.path.expanduser('~/.local/share/Steam/steamapps/common/Team Fortress 2/tf/demos/*.dem')]
DEMO_SOURCES += [os.path.expanduser(g) for g in settings().get('demo_dirs', [])]
DEMO_SOURCES += [os.path.expanduser(g) for g in os.environ.get('TF2SPY_DEMO_DIRS', '').split(':') if g]

# name fragment of one opponent that some analysis scripts report separately (settings.json "reference_player")
REFERENCE_PLAYER = str(settings().get('reference_player') or 'no-reference-player').lower()
