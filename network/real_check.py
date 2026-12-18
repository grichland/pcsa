"""How well a network calls our real ladder battles: its value head against the real results, and its opponent head
against what they did, on the live rows (our seat's view, their true three and reviewed builds).

    python real_check.py <checkpoint> [<checkpoint>...]

Needs the recorded battles (..\\output\\runs) and their cached rows (live_rows.py), so it runs on the computer that
played them. "said" is the mean win chance the value head gave, "won" the share really won (an opponent's forfeit
counts as a win); a lower brier and log-loss and a higher auc are better. The newest fifth of the battles is shown on
its own. Compare a trained network with the one live play uses."""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import finetune_live as fl  # noqa: E402
import live_rows  # noqa: E402

from pcsa.network.scorer import checkpoint as ckpt  # noqa: E402

torch.set_num_threads(4)
rows, counts = live_rows.build(log=lambda *_: None)
meta = [json.loads(str(m)) for m in rows["meta"]]
out = {}
for f in glob.glob(str(HERE.parent / "output" / "runs" / "*-run" / "battle-*" / "battle.json")):
    try:
        b = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    r = b.get("rank_before"); r = r.get("rating") if isinstance(r, dict) else r
    if b.get("outcome") in ("win", "loss", "opponent_forfeit"):
        out[b.get("battle_id")] = (b["outcome"] != "loss", r)
ok = np.array([m["battle"] in out for m in meta])
won = np.array([out[m["battle"]][0] if m["battle"] in out else False for m in meta], float)
rating = np.array([(out[m["battle"]][1] or 0) if m["battle"] in out else 0 for m in meta], float)
turn = np.array([m["turn"] for m in meta])
battle = np.array([m["battle"] for m in meta])
newest = np.zeros(len(meta), bool)
ids = sorted(set(battle[ok])); cut = ids[int(len(ids) * 0.8)]
newest = battle >= cut
print(f"rows {len(meta)} with a result {int(ok.sum())} battles {len(ids)}; won {won[ok].mean():.3f}")

def stats(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(len(p))
    pos, neg = y > 0.5, y < 0.5
    auc = (ranks[pos].mean() - (pos.sum() - 1) / 2) / max(neg.sum(), 1) if pos.any() and neg.any() else float("nan")
    return f"n {len(y):5d} said {p.mean():.3f} won {y.mean():.3f} brier {((p - y) ** 2).mean():.4f} logloss {-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean():.4f} auc {auc:.3f}"

for path in sys.argv[1:]:
    net, _ = ckpt.load(Path(path), "cpu")
    net.eval()
    vals, hits = np.zeros(len(meta)), np.zeros(len(meta), bool)
    order = np.arange(len(meta))
    with torch.no_grad():
        for length in np.unique(rows["length"]):
            at = order[rows["length"] == length]
            for i in range(0, len(at), 256):
                part = at[i:i + 256]
                obs = {k: rows[k][part][:, live_rows.WINDOW - length:].reshape(-1, *rows[k].shape[2:]) for k in fl.INPUTS}
                seq = torch.arange(len(part) * int(length)).view(len(part), int(length))
                got = fl.forward(net, obs, seq, "cpu")
                vals[part] = got["value"].numpy()
                hits[part] = (got["opp_scores"].argmax(-1).numpy() == rows["label"][part])
    p = 0.5 + 0.5 * vals
    print(f"== {Path(path).name}")
    print("  all rows        ", stats(p[ok], won[ok]), f"| names their move {hits.mean():.3f}")
    hi = ok & (rating >= 1880)
    print("  rating >= 1880  ", stats(p[hi], won[hi]))
    print("  rating <  1880  ", stats(p[ok & (rating < 1880) & (rating > 0)], won[ok & (rating < 1880) & (rating > 0)]))
    print("  newest fifth    ", stats(p[ok & newest], won[ok & newest]), f"| names their move {hits[newest].mean():.3f}")
    print("  turns 1-3       ", stats(p[ok & (turn <= 3)], won[ok & (turn <= 3)]))
    print("  turns 7+        ", stats(p[ok & (turn >= 7)], won[ok & (turn >= 7)]))
