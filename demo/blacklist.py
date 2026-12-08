"""Maps whose demos are never used: not for fights / levels, not for the Swipe queue, not for any training data (bot, models).
They are training / practice maps, not real play: tr_walkway (aim / movement training) and every tr_spy_* map (spy training: bots and arena duels).
itemtest holds only staged TF2 bot runs (bot/export_runs.py in the bot repository).
Prefix match, case-insensitive. To change the rule change it HERE (and rebuild: `cstrafe.engage` and `ai.data3` skip these demos; the web app and the bot loaders
also filter what is already built). Documented in README.md (Rebuild) and docs/ARCHITECTURE.md."""
BLACKLIST_MAPS = ('tr_walkway', 'tr_spy', 'itemtest')


def blocked(map_name):
    return str(map_name or '').lower().startswith(BLACKLIST_MAPS)
