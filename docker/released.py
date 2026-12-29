"""Check the released sequences (RESULTS/DQN/*.json). Nothing is trained.

usage: released.py <output.json> [all]   ("all" replays also the 70000 extra baselines of Hubble4 and ISS3)
"""
import ast
import contextlib
import glob
import io
import json
import os
import runpy
import sys
import tempfile

import exact
import run_cells

TREES = ("4Brick", "10LongChain", "50LongChain", "100LongChain", "Hubble", "Hubble2", "Hubble3", "Hubble4",
         "500RandomTree", "ISS", "ISS2", "ISS3")


def repository_functions():
    """Reward functions of the DQN notebook, from its unmodified helper cell."""
    sys.path.insert(0, run_cells.REPO)
    head, _ = run_cells.solver_cells("dqn")
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "helper_cell.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write("\n\n".join(head) + "\nRewards = {}\n")
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(script)


def repo_replay(g, name, strategy, keep_location):
    """Sum of the repository's rewards. As in the notebook the graph is rebuilt from the state at every step
    (all parts at CL), unless keep_location is set."""
    nx = g["nx"]
    left = [tuple(e) for e in strategy]
    graph, reward = None, 0
    for step, edge in enumerate([tuple(e) for e in strategy]):
        if graph is None or not keep_location:
            graph = nx.Graph(left)
            nx.set_node_attributes(graph, "CL", "loc")
        r, graph = g[name]("s%d" % step, edge, graph)
        reward += r
        left.remove(edge)
    return reward


def violations(strategy, constraints):
    order = {frozenset(e): i for i, e in enumerate(strategy)}
    return sum(1 for k, first in constraints
               if frozenset(k) in order and frozenset(first) in order
               and order[frozenset(k)] < order[frozenset(first)])


def optimum(g, edges, model):
    best = exact.tree(edges, model)
    best["checked_with_repository"] = repo_replay(g, "RNOcaz" if model == "nocaz" else "Rcaz", best["plan"], False)
    best["worst"] = exact.tree(edges, model, max)["reward"]
    return best


def notebook_plan():
    """Hubble plan and reward printed in the last output of the DQN notebook (tabular Value Iteration)."""
    with open(os.path.join(run_cells.REPO, "AssemblyPlanning-DQN.ipynb"), encoding="utf-8") as f:
        cell = json.load(f)["cells"][37]
    lines = "".join("".join(o.get("text", [])) for o in cell["outputs"]).splitlines()
    printed = next(float(x.split(":")[1]) for x in lines if x.startswith("Reward:"))
    return ast.literal_eval(lines[1]), printed


ACTIVE = [((2, 5), (3, 6)), ((4, 5), (7, 8)), ((5, 8), (6, 9)), ((5, 6), (8, 9))]
WRITTEN = ACTIVE + [((2, 5), (1, 4)), ((4, 5), (1, 2)), ((5, 8), (4, 7)), ((5, 6), (2, 3))]


def main():
    out = sys.argv[1]
    everything = "all" in sys.argv[2:]
    g = repository_functions()
    result, optima = {}, {}
    for path in sorted(glob.glob(os.path.join(run_cells.REPO, "RESULTS", "DQN", "*.json"))):
        name = os.path.basename(path)[:-5]
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        edges = {frozenset(e) for e in data["Base-0"]["Strat"]}
        rows = []
        for i, (key, item) in enumerate(data.items()):
            if i > 5 and not everything:
                break
            strat = item["Strat"]
            row = {"key": key, "stored": item["R"], "own_nocaz": exact.replay(strat, "nocaz"),
                   "permutation": len(strat) == len(edges) and {frozenset(e) for e in strat} == edges}
            if i <= 100:
                row["nocaz"] = repo_replay(g, "RNOcaz", strat, False)
                row["cazcl"] = repo_replay(g, "Rcaz", strat, False)
                row["caz"] = repo_replay(g, "Rcaz", strat, True)
                row["custom"] = repo_replay(g, "Rcustom", strat, False)
                row["own_cazcl"], row["own_caz"] = exact.replay(strat, "cazcl"), exact.replay(strat, "caz")
            if name.startswith(("Lattice", "2x3")):
                row["violated_active"] = violations(strat, ACTIVE)
                row["violated_written"] = violations(strat, WRITTEN)
            rows.append(row)
        entry = {"stored_sequences": len(data), "rows": rows}
        if name in TREES:
            for model in ("nocaz", "cazcl"):
                key = (frozenset(edges), model)      # several files hold the same structure
                if key not in optima:
                    optima[key] = optimum(g, [tuple(e) for e in data["Base-0"]["Strat"]], model)
                entry["optimum_" + model] = optima[key]
        result[name] = entry
        print("[released]", name, "done", flush=True)
    plan, printed = notebook_plan()
    print("[released] notebook Hubble plan: printed reward %.4f, replayed %.4f, replayed without its first action %.4f"
          % (printed, repo_replay(g, "RNOcaz", plan, False),
             repo_replay(g, "RNOcaz", plan, False) + exact.cut(plan, plan[0], "nocaz", 20)))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
