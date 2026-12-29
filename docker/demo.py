"""Demo: exact planners of the notebooks against an independent planner, and check of the released sequences.

usage: demo.py [full]     ("full" adds Hubble without constraints, 600 s limit, and all stored baselines)
Raw results go to $OUT_DIR (default: a temporary directory). Criterion: docker/criterion.txt
"""
import json
import os
import subprocess
import sys
import tempfile

import exact
import run_cells

HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = ["3Piece", "4Brick", "4Brick+fig8", "2x3", "2x3+free", "Lattice", "5LongChain+free", "6LongChain+free",
         "7LongChain+free", "9LongChain+free", "10LongChain+free", "11LongChain+free", "10RandomTree", "10LongChain"]
SIZES = {"4Brick": (4, 3), "2x3": (6, 7), "Lattice": (9, 12), "Hubble": (20, 19), "ISS": (32, 31), "JWST": (180, 256)}
STORED = {"3Piece": (8, 12), "2x3+free": (128, 448), "Lattice": (1296, 6048)}


def near(a, b, tol=1e-9):
    return abs(a - b) <= tol


def sizes():
    """Parts and connections, from the text of the scenario cells run by themselves."""
    import networkx as nx
    import runpy
    out = {}
    for name in SIZES:
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "scenario.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(run_cells.scenario_source(name).split("numActions")[0])
            graph = runpy.run_path(script, init_globals={"nx": nx})["H"]
        out[name] = (graph.number_of_nodes(), graph.number_of_edges())
    return out


def main():
    full = "full" in sys.argv[1:]
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="orasp_")
    os.makedirs(out, exist_ok=True)
    checks, runs = {}, {}
    found = sizes()
    checks["C1"] = found == SIZES
    print("[demo] parts, connections:", found)
    for name in SMALL + (["Hubble"] if full else []):
        for which in ("geap", "dqn"):
            path = os.path.join(out, "run_%s_%s.json" % (which, name))
            limit = 600
            subprocess.run([sys.executable, os.path.join(HERE, "run_cells.py"), which, name, path, str(limit)],
                           check=True, timeout=limit + 120)
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
            runs[which + " " + name] = r
            if r["status"] != "ok":
                print("[demo] %-4s %-17s %s (states when stopped: %s)"
                      % (which, name, r["status"], r.get("nodes_when_stopped")), flush=True)
                continue
            own = exact.subsets([tuple(e) for e in r["H"]], r["constraints"], "caz" if which == "geap" else "nocaz")
            r["own"] = own
            print("[demo] %-4s %-17s states %5d (own %5d) actions %5d (own %5d) | optimum %.4f worst %.4f | "
                  "Dijkstra %s | Value Iteration %.4f"
                  % (which, name, r["nodes"], own["states"], r["edges"], own["actions"], own["best"], own["worst"],
                     "%.4f" % r["dijkstra_reward"] if "dijkstra_reward" in r else "-", r["vi_reward"]), flush=True)
    done = {k: r for k, r in runs.items() if r["status"] == "ok"}
    geap = {k: r for k, r in done.items() if k.startswith("geap")}
    dqn = {k: r for k, r in done.items() if k.startswith("dqn")}
    small, plain = runs["geap 4Brick+fig8"], runs["geap 4Brick"]
    checks["C2"] = (all((runs["geap " + n]["nodes"], runs["geap " + n]["edges"]) == v for n, v in STORED.items())
                    and small["nodes"] < plain["nodes"] and small["edges"] < plain["edges"])
    checks["C3"] = all(r["nodes"] == 2 ** r["connections"]
                       and r["edges"] == r["connections"] * 2 ** (r["connections"] - 1)
                       for r in done.values() if not r["constraints"])
    checks["C4"] = all(near(r["dijkstra_reward"], r["own"]["best"]) for r in geap.values())
    checks["C5"] = all(near(r["vi_reward"], r["dijkstra_reward"]) for r in geap.values())
    checks["C6"] = all(near(r["vi_reward"], r["own"]["best"]) for r in dqn.values())
    lat = runs["geap Lattice"]
    checks["C7"] = (lat["generation_s"] > 0.5 * (lat["generation_s"] + lat["vi_s"])
                    and lat["vi_s"] >= lat["dijkstra_s"])
    print("[demo] Lattice: generation %.3f s, Value Iteration %.3f s, Dijkstra %.4f s"
          % (lat["generation_s"], lat["vi_s"], lat["dijkstra_s"]))

    path = os.path.join(out, "released.json")
    subprocess.run([sys.executable, os.path.join(HERE, "released.py"), path] + (["all"] if full else []),
                   check=True, timeout=2400)
    with open(path, encoding="utf-8") as f:
        released = json.load(f)
    c8 = True
    for name, item in released.items():
        rows = [r for r in item["rows"] if "nocaz" in r]
        match = {m: sum(near(r["stored"], r[m], 1e-6) for r in rows) for m in ("nocaz", "cazcl", "caz", "custom")}
        c8 = c8 and max(match.values()) == len(rows)
        base = [r["stored"] for r in item["rows"][1:]]
        text = ""
        if "optimum_nocaz" in item:
            text = "| optimum no-CAZ %.4f, CAZ %.4f" % (item["optimum_nocaz"]["reward"],
                                                       item["optimum_cazcl"]["reward"])
        print("[demo] %-14s DQN stored %9.4f replayed %9.4f | stored R matched, of %d: %s | baselines better: %d of %d %s"
              % (name, rows[0]["stored"], rows[0]["nocaz"], len(rows), match,
                 sum(b > rows[0]["stored"] + 1e-9 for b in base), len(base), text))
    checks["C8"] = c8
    checks["C9"] = all(any(near(released[f]["rows"][0]["nocaz"], released[f]["optimum_nocaz"]["reward"], 1e-6)
                           for f in released if f.startswith(p)) for p in ("Hubble", "ISS"))
    checks["C10"] = all(r["stored"] < item["rows"][0]["stored"] for name, item in released.items()
                        if name.startswith(("Hubble", "ISS", "JWST")) for r in item["rows"][1:])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"checks": checks, "runs": runs}, f)
    core = ("C1", "C2", "C3", "C4")
    for key, ok in checks.items():
        print("[demo] %-3s %-5s %s" % (key, "core" if key in core else "claim", "holds" if ok else "DOES NOT HOLD"))
    print("[demo] note to C9, C10: Fig. 2 of the published paper has another reward scale (Hubble -38, ISS -64, JWST -512) that")
    print("[demo] is not in the repository, so these two claims are about the released files, not about that figure.")
    print("[demo] note to C5, C8, C9: see docker/check_remarks.py")
    good = all(checks[c] for c in core)
    print("[demo] RESULT: %s (core C1-C4; the claims above are reported separately)" % ("PASS" if good else "FAIL"))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
