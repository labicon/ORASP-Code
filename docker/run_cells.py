"""Run unmodified cells of the two notebooks for one scenario and store the result as JSON.

usage: run_cells.py <geap|dqn> <scenario> <output.json> [limit_seconds]
The chosen cells are joined, as they are, into a temporary script that is run with runpy.
"""
import contextlib
import io
import json
import os
import runpy
import signal
import sys
import tempfile
import time

import networkx as nx

REPO = os.environ.get("ORASP_REPO", "/opt/orasp")
# scenario cells: all from the DQN notebook (the GEAP notebook repeats 3Piece and Hubble)
CELL = {"Hubble": 7, "ISS": 9, "JWST": 11, "Lattice": 13, "2x3": 15, "3Piece": 17,
        "4Brick": 19, "LongChain": 21, "RandomTree": 23}


def cells(name):
    with open(os.path.join(REPO, name), encoding="utf-8") as f:
        return ["".join(c["source"]) for c in json.load(f)["cells"]]


def scenario_source(name):
    """Scenario cell, plus the documented parameter N or a replaced constraint dictionary."""
    dqn = cells("AssemblyPlanning-DQN.ipynb")
    base, _, option = name.partition("+")
    if base.endswith("LongChain") or base.endswith("RandomTree"):
        kind = "LongChain" if base.endswith("LongChain") else "RandomTree"
        text = dqn[CELL[kind]]
        old = "N = 50 " if kind == "LongChain" else "N = 100 "
        if old not in text:
            raise ValueError("parameter N not found")
        text = "random.seed(0)\n" + text.replace(old, "N = %d " % int(base[:-len(kind)]))
    else:
        text = dqn[CELL[base]]
    if option == "free":
        text += "\nseqConstraint = {}\n"
    elif option == "fig8":
        text += "\nseqConstraint = {(1, 2): (2, 3)}\n"
    return text


def solver_cells(which):
    if which == "geap":
        c = cells("AssemblyPlanning-GEAP.ipynb")
        return [c[2], c[4]], [c[9], c[11], c[12]]
    c = cells("AssemblyPlanning-DQN.ipynb")
    return [c[2].replace("%matplotlib inline", ""), c[4]], [c[31], c[33]]


class Limit(Exception):
    pass


def on_alarm(_signum, _frame):
    raise Limit()


def total(graph, path):
    return sum(graph.edges[a, b]["r"] for a, b in zip(path, path[1:]))


def collect(g, res):
    graph, end = g["G"], g["H"].number_of_edges() + 1
    res["nodes"], res["edges"] = graph.number_of_nodes(), graph.number_of_edges()
    res["parts"], res["connections"] = g["H"].number_of_nodes(), g["H"].number_of_edges()
    res["H"] = [list(e) for e in g["H"].edges()]
    res["constraints"] = [[list(k), list(v)] for k, v in g["seqConstraint"].items()]
    if "V" in g:
        policy = g["π"]
        path = [1]
        while policy[path[-1]][0] != 0:
            path.append(policy[path[-1]][0])
        res["vi_V1"] = g["V"][1]
        res["vi_plan"] = [list(graph.edges[a, b]["a"]) for a, b in zip(path, path[1:])]
        res["vi_reached_end"] = path[-1] == end
        res["vi_reward"] = total(graph, path)
        if path[-1] != end:   # policy stops early: complete it in the best possible way
            for a, b, d in graph.edges(data=True):
                d["w"] = -d["r"]
            rest = nx.dijkstra_path(graph, path[-1], end, weight="w")
            res["vi_reward"] += total(graph, rest)
    if "djPath" in g:
        res["dijkstra_plan"] = [list(e) for e in g["disStrat"]]
        res["dijkstra_reward"] = total(graph, g["djPath"])
        start = time.perf_counter()
        nx.dijkstra_path(graph, 1, end)
        res["dijkstra_s"] = time.perf_counter() - start


def main():
    which, name, out = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    head, tail = solver_cells(which)
    source = "\n\n".join(head + [scenario_source(name)] + tail)
    res = {"notebook": which, "scenario": name, "status": "ok"}
    sys.path.insert(0, REPO)
    text = io.StringIO()
    g = None
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "cells.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(source)
        signal.signal(signal.SIGALRM, on_alarm)
        signal.alarm(limit)
        try:
            with contextlib.redirect_stdout(text):
                g = runpy.run_path(script)
        except Exception as exc:  # the failure itself is a result
            res["status"] = "time limit" if isinstance(exc, Limit) else "%s: %s" % (type(exc).__name__, exc)
            tb = exc.__traceback__
            while tb is not None and g is None:
                if tb.tb_frame.f_code.co_filename == script:
                    g = tb.tb_frame.f_globals
                tb = tb.tb_next
        signal.alarm(0)
    res["wall_s"] = time.perf_counter() - start
    if res["status"] == "ok":
        collect(g, res)
    elif g and "G" in g:
        res["nodes_when_stopped"] = g["G"].number_of_nodes()
    for line in text.getvalue().splitlines():
        for key, tag in (("Assembly Generation Time:", "generation_s"), ("Value Iteration Time:", "vi_s")):
            if line.startswith(key):
                res[tag] = float(line.split(":")[1])
    res["stdout"] = text.getvalue()[-3000:]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
