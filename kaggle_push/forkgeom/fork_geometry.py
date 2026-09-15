"""Are ZSNS001's forks real divisions? CPU kernel, internet on.

ZSNS001's crops carry 1 division per 41-45 nodes; ZSNS001_tail (same embryo, same frames,
another field of view) carries 1 per 285, ZSNS003-005 1 per 142-323. This compares the fork
geometry of every film -- sister distance, parent->daughter step, rate over time -- against
the node-table films. Results go to /kaggle/working/fork_geometry.json and .txt. Each film is
recorded, never raised: Kaggle keeps no output from a kernel that errors.
"""
import json
import os
import traceback
import urllib.request

import numpy as np
import pandas as pd

BASE = "https://public.czbiohub.org/royerlab/zebrahub/imaging/single-objective"
TMP = "/tmp/forkgeom"
OUT = "/kaggle/working"
SCALE = (1.24, 0.439, 0.439)
os.makedirs(TMP, exist_ok=True)
RESULTS = {}
LINES = []


def say(text):
    print(text, flush=True)
    LINES.append(text)


def fetch(name):
    dest = os.path.join(TMP, name)
    if not os.path.exists(dest):
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=900) as r, open(dest + ".part", "wb") as h:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                h.write(b)
        os.replace(dest + ".part", dest)
    return dest


def q(v):
    return np.round(np.percentile(v, [10, 25, 50, 75, 90]), 2).tolist() if len(v) else None


def report(film, par, kids, nodes_per_bucket, total_nodes):
    """par: index parent key -> z,y,x,t (um). kids: parent,z,y,x,t (um), one row per child start."""
    n = kids.groupby("parent").size()
    fork = n[n >= 2].index
    single = n[n == 1].index
    k2 = kids[kids.parent.isin(fork)].sort_values("parent").groupby("parent").head(2)
    a = k2.groupby("parent").nth(0).set_index("parent")
    b = k2.groupby("parent").nth(1).set_index("parent").loc[a.index]
    sister = np.linalg.norm(a[["z", "y", "x"]].to_numpy() - b[["z", "y", "x"]].to_numpy(), axis=1)
    p = par.loc[a.index]
    step_a = np.linalg.norm(a[["z", "y", "x"]].to_numpy() - p[["z", "y", "x"]].to_numpy(), axis=1)
    step_b = np.linalg.norm(b[["z", "y", "x"]].to_numpy() - p[["z", "y", "x"]].to_numpy(), axis=1)
    s1 = kids[kids.parent.isin(single)].set_index("parent")
    step_single = np.linalg.norm(s1[["z", "y", "x"]].to_numpy() - par.loc[s1.index, ["z", "y", "x"]].to_numpy(), axis=1)
    ft = par.loc[fork, "t"].floordiv(100).value_counts().sort_index()
    rate = (ft / nodes_per_bucket).dropna()
    res = {
        "nodes": int(total_nodes), "forks": int(len(fork)), "forks_3plus": int((n >= 3).sum()),
        "single_child_starts": int(len(single)),
        "nodes_per_fork": round(total_nodes / max(1, len(fork)), 1),
        "sister_um_p10_25_50_75_90": q(sister),
        "sister_frac_lt2um": round(float(np.mean(sister < 2)), 4),
        "sister_frac_lt4um": round(float(np.mean(sister < 4)), 4),
        "daughter_step_um_p10_25_50_75_90": q(np.concatenate([step_a, step_b])),
        "min_daughter_step_um_p10_25_50_75_90": q(np.minimum(step_a, step_b)),
        "single_child_step_um_p10_25_50_75_90": q(step_single),
        "nodes_per_fork_by_t100": {int(k): round(1 / v) for k, v in rate.items() if v > 0},
    }
    RESULTS[film] = res
    say(f"== {film}")
    for k, v in res.items():
        say(f"   {k}: {v}")


def node_table(name, film):
    d = pd.read_csv(fetch(name), usecols=["t", "z", "y", "x", "id", "parent_id"])
    for c, s in zip("zyx", SCALE):
        d[c] = d[c] * s
    par = d.set_index("id")[["z", "y", "x", "t"]]
    kids = d[d.parent_id >= 0].rename(columns={"parent_id": "parent"})[["parent", "z", "y", "x", "t"]]
    report(film, par, kids, d.t.floordiv(100).value_counts(), len(d))


def track_table(name, film, track, parent):
    d = pd.read_csv(fetch(name), usecols=[track, parent, "t", "z", "y", "x"])  # already microns
    d[parent] = d[parent].fillna(-1).astype(np.int64)
    d = d.sort_values([track, "t"], kind="stable")
    g = d.groupby(track)
    f = g.head(1).set_index(track)
    last = g.tail(1).set_index(track)
    st = f[f[parent] >= 0]
    st = st[st[parent].isin(last.index)]
    st = st[st.t.to_numpy() == last.loc[st[parent], "t"].to_numpy() + 1]
    kids = st.reset_index().rename(columns={parent: "parent"})[["parent", "z", "y", "x", "t"]]
    report(film, last[["z", "y", "x", "t"]], kids, d.t.floordiv(100).value_counts(), len(d))


JOBS = [
    ("ZSNS003 (node table)", lambda: node_table("ZSNS003_tracks.csv", "ZSNS003")),
    ("ZSNS004 (node table)", lambda: node_table("ZSNS004_tracks.csv", "ZSNS004")),
    ("ZSNS005 (node table)", lambda: node_table("ZSNS005_tracks.csv", "ZSNS005")),
    ("ZSNS001_tail", lambda: track_table("ZSNS001_tail_tracks.csv", "ZSNS001_tail", "track_id", "ParentTrackID")),
    ("ZSNS001", lambda: track_table("ZSNS001_tracks.csv", "ZSNS001", "track_id", "parent_track_id")),
]

for label, job in JOBS:
    try:
        job()
    except Exception as exc:
        RESULTS[label] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
        say(f"FAILED {label}: {exc!r}")
    with open(os.path.join(OUT, "fork_geometry.json"), "w") as h:
        json.dump(RESULTS, h, indent=2)
    with open(os.path.join(OUT, "fork_geometry.txt"), "w") as h:
        h.write("\n".join(LINES) + "\n")
say("done")
