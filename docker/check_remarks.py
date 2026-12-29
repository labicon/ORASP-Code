"""Checks of the remarks about the notebooks. Nothing is trained and no upstream file is changed.

1. GEAP notebook, cell 11: Value Iteration as released, and with the two lines of the DQN notebook (cell 33).
2. DQN notebook, cell 26: which outputs of the network get a gradient from one call of optimize_model(). The weights
   are never updated (the optimizer is a stand-in that does nothing).
3. RESULTS/DQN: a simple plan (take off one end part after the other) against the released sequences for Hubble, ISS and
   JWST, all replayed with the reward function of the DQN notebook, and the stored reward and number of episodes.
"""
import contextlib
import glob
import io
import json
import os
import random
import runpy
import subprocess
import sys
import tempfile

import exact
import released
import run_cells
from demo import SMALL

VI = [("V = {s: 2 for s in S}", "V = {s: 0.0 for s in S}"),
      ("if(newV < Vnew[s]):", "if(newV > Vnew[s] or Vnew[s] == 0.0):")]
GATHER = ("state_action_values = policy_net(state_batch).gather(0, action_batch)",
          "action_index = torch.tensor([[fullE.index(tuple(a))] for a in action_batch.tolist()], device=device)\n"
          "    state_action_values = policy_net(state_batch).gather(1, action_index)")


def swap(text, old, new):
    if text.count(old) != 1:
        raise ValueError("expected exactly one: " + old)
    return text.replace(old, new)


def value_iteration():
    """Runs all small scenarios with a changed copy of the GEAP notebook; returns True if every finished plan is optimal."""
    good = True
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("helpers.py", "AssemblyPlanning-DQN.ipynb"):
            os.symlink(os.path.join(run_cells.REPO, name), os.path.join(tmp, name))
        with open(os.path.join(run_cells.REPO, "AssemblyPlanning-GEAP.ipynb"), encoding="utf-8") as f:
            book = json.load(f)
        text = "".join(book["cells"][11]["source"])
        for old, new in VI:
            text = swap(text, old, new)
        book["cells"][11]["source"] = [text]
        with open(os.path.join(tmp, "AssemblyPlanning-GEAP.ipynb"), "w", encoding="utf-8") as f:
            json.dump(book, f)
        for name in SMALL:
            got = {}
            for label, repo in (("released", run_cells.REPO), ("changed", tmp)):
                out = os.path.join(tmp, "result.json")
                subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_cells.py"),
                                "geap", name, out, "600"], check=True, timeout=700, env=dict(os.environ, ORASP_REPO=repo))
                with open(out, encoding="utf-8") as f:
                    got[label] = json.load(f)
            if any(r["status"] != "ok" for r in got.values()):
                print("[remarks] %-17s %s" % (name, [r["status"] for r in got.values()]), flush=True)
                continue
            r = got["released"]
            own = exact.subsets([tuple(e) for e in r["H"]], r["constraints"], "caz")
            c = got["changed"]
            good = good and abs(c["vi_reward"] - own["best"]) < 1e-9 and c["vi_reached_end"]
            print("[remarks] %-17s best %8.4f worst %8.4f | Value Iteration released %8.4f (plan has %d of %d removals), "
                  "changed %8.4f (%d of %d)"
                  % (name, own["best"], own["worst"], r["vi_reward"], len(r["vi_plan"]), r["connections"],
                     c["vi_reward"], len(c["vi_plan"]), c["connections"]), flush=True)
    return good


class NoStep:
    """Stand-in for the optimizer: clears gradients, never changes a weight."""

    def __init__(self, params):
        self.params = list(params)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        """Nothing is learnt."""


def gradients():
    """Returns {version: (outputs that get a gradient, connections removed in the batch)} for Hubble."""
    import torch
    import helpers
    head, _ = run_cells.solver_cells("dqn")
    cell = run_cells.cells("AssemblyPlanning-DQN.ipynb")[26]
    body = cell[cell.index("def to_graph"):cell.index("steps_done = 0")]
    body += cell[cell.index("def optimize_model"):cell.index("if torch.cuda.is_available():\n    num_episodes")]
    result = {}
    for label, text in (("released", body), ("changed", swap(body, *GATHER))):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "cell.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write("\n\n".join(head + [run_cells.scenario_source("Hubble"), "fullE = list(H.edges())", text]))
            with contextlib.redirect_stdout(io.StringIO()):
                g = runpy.run_path(script)
        torch.manual_seed(0)
        random.seed(0)
        full, n = g["fullE"], len(g["fullE"])
        net, target = helpers.DQN(n, n), helpers.DQN(n, n)
        memory, used, size = helpers.ReplayMemory(1000), set(), 3 * n
        state = [1] * n
        for _ in range(size):                    # random removals, stored as in the notebook
            i = random.choice([k for k in range(n) if state[k]])
            now = torch.tensor(state, dtype=torch.float32)
            reward, _graph = g["R"](now, full[i], g["to_graph"](state))
            state[i] = 0
            after = torch.tensor(state, dtype=torch.float32) if any(state) else None
            memory.push(now, torch.tensor(full[i]), after, torch.tensor([1.0 + reward]))
            used.add(i)
            if after is None:
                state = [1] * n
        before = [p.detach().clone() for p in net.parameters()]
        # the functions read their globals from the script namespace
        g["optimize_model"].__globals__.update(policy_net=net, target_net=target, memory=memory, BATCH_SIZE=size, GAMMA=1,
                                               device=torch.device("cpu"), optimizer=NoStep(net.parameters()), fullE=full,
                                               helpers=helpers, torch=torch, nn=torch.nn)
        g["optimize_model"]()
        if not all(torch.equal(a, b) for a, b in zip(before, net.parameters())):
            raise RuntimeError("weights changed")
        rows = net.fc3.weight.grad.abs().sum(1)
        result[label] = ([i for i in range(n) if rows[i] > 0], sorted(used))
    return result


def simple_plan(edges):
    """First the connections that free no part (loops), then always a connection of an end part."""
    left, plan = [tuple(e) for e in edges], []
    nodes = {v for e in left for v in e}
    for e in list(left):
        rest = [x for x in left if x != e]
        if len(exact.pieces(rest, nodes)) == len(exact.pieces(left, nodes)):
            left = rest
            plan.append(e)
    while left:
        ends = [v for e in left for v in e]
        e = next(x for x in left if ends.count(x[0]) == 1 or ends.count(x[1]) == 1)
        left.remove(e)
        plan.append(e)
    return plan


def sequences():
    """Prints the released DQN sequences next to the simple plan."""
    g = released.repository_functions()
    for name in ("Hubble", "ISS", "JWST"):
        cell = run_cells.scenario_source(name).split("numActions")[0]
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "scenario.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(cell)
            edges = list(runpy.run_path(script, init_globals={"nx": g["nx"]})["H"].edges())
        plan = simple_plan(edges)
        print("[remarks] %-7s simple plan %9.4f" % (name, released.repo_replay(g, "RNOcaz", plan, False)), flush=True)
        for path in sorted(glob.glob(os.path.join(run_cells.REPO, "RESULTS", "DQN", name + "*.json"))):
            with open(path, encoding="utf-8") as f:
                item = json.load(f)["DQN"]
            print("[remarks]   %-13s same connections as the notebook: %s | episodes %5s | DQN stored %9.4f replayed %9.4f"
                  % (os.path.basename(path), {frozenset(e) for e in item["Strat"]} == {frozenset(e) for e in edges},
                     item["Hyperparameters"]["NumEpisodes"], item["R"],
                     released.repo_replay(g, "RNOcaz", item["Strat"], False)), flush=True)


def main():
    sys.path.insert(0, run_cells.REPO)
    for label, (rows, used) in gradients().items():
        print("[remarks] optimize_model %-8s: outputs with a gradient %s; connections removed in the batch %s"
              % (label, rows, used), flush=True)
    sequences()
    good = value_iteration()
    print("[remarks] changed Value Iteration optimal in every scenario that finishes:", good)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
