"""train.py going on with a run: its saved settings, the flags named on the command line, and --teams leaving the
pool's file."""

import argparse
from dataclasses import fields

import train
from trainer import league


def _args(**given) -> argparse.Namespace:
    d = league.LeagueConfig()
    return argparse.Namespace(**{f.name: given.get(f.name, getattr(d, f.name)) for f in fields(d)})


def _saved(**changes) -> dict:
    d = league.LeagueConfig()
    return {**{f.name: getattr(d, f.name) for f in fields(d) if f.name != "loss"}, **changes}


def test_a_run_goes_on_with_its_own_settings():
    args = _args()
    assert train.resumed(args, _saved(teams="seen", seen_share=0.5, lr=1e-4), set()) == {}
    assert (args.teams, args.seen_share, args.lr) == ("seen", 0.5, 1e-4)


def test_teams_ladder_moves_an_old_run_onto_the_ladder_teams():
    args = _args(teams="ladder")
    changed = train.resumed(args, _saved(teams="seen", seen_share=0.5), {"teams"})
    assert changed == {"teams": ["seen", "ladder"], "seen_share": [0.5, 0.0]}
    assert league.teams_file(league.LeagueConfig(teams=args.teams, seen_share=args.seen_share)) == str(league.LADDER_TEAMS)
    assert league.team_weights(league.LeagueConfig(teams=args.teams, seen_share=args.seen_share)) is None


def test_a_named_share_is_kept():
    args = _args(teams="seen", seen_share=0.25)
    changed = train.resumed(args, _saved(teams="ladder", seen_share=0.0), {"teams", "seen_share"})
    assert changed == {"teams": ["ladder", "seen"], "seen_share": [0.0, 0.25]}
    args = _args(teams="seen")  # --teams seen, the run's own: its share stays
    assert train.resumed(args, _saved(teams="seen", seen_share=0.5), {"teams"}) == {} and args.seen_share == 0.5
