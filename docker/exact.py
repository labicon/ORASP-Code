"""Independent planner and reward (standard library only; shares no code with the repository).

Removing a connection may split a component. Each new piece with 1, 2 or 3 parts costs a round
trip; larger pieces cost nothing. The last removal gives +1 and has no cost.
Models: "nocaz" (no assembly zone), "caz" (with zone, part locations tracked),
"cazcl" (zone prices, but every part always taken from the construction location).
"""
import functools

PRICE = {"nocaz": (0.0967, 0.1248, 0.1368), "caz": (0.0967, 0.0722, 0.0782), "cazcl": (0.0967, 0.0722, 0.0782)}
CAZ_SINGLE = 0.0823


def pieces(edges, nodes):
    """Connected components (frozensets) of the given nodes."""
    near = {n: [] for n in nodes}
    for a, b in edges:
        near[a].append(b)
        near[b].append(a)
    todo, out = set(nodes), []
    while todo:
        stack = [todo.pop()]
        comp = set(stack)
        while stack:
            for m in near[stack.pop()]:
                if m not in comp:
                    comp.add(m)
                    stack.append(m)
        todo -= comp
        out.append(frozenset(comp))
    return out


def split_cost(parent_size, sizes, model, whole):
    cost = 0.0
    for n in sizes:
        if n == 1 and model == "caz" and parent_size <= 3 and parent_size != whole:
            cost += CAZ_SINGLE      # the parent was already moved to the zone
        elif n <= 3:
            cost += PRICE[model][n - 1]
    return cost


def cut(edges, edge, model, whole):
    """Cost of removing one edge from a list of edges (not the last one)."""
    nodes = {n for e in edges for n in e}
    comp = next(c for c in pieces(edges, nodes) if edge[0] in c)
    inside = [e for e in edges if e[0] in comp and e != edge]
    new = pieces(inside, comp)
    return split_cost(len(comp), [len(c) for c in new], model, whole) if len(new) > 1 else 0.0


def replay(strategy, model):
    left = [tuple(e) for e in strategy]
    whole = len({n for e in left for n in e})
    reward = 0.0
    for edge in [tuple(e) for e in strategy]:
        if len(left) == 1:
            return reward + 1
        reward -= cut(left, edge, model, whole)
        left.remove(edge)
    return reward


def subsets(edges, constraints, model):
    """Best and worst total reward by dynamic programming over all edge subsets (bit masks)."""
    n = len(edges)
    whole = len({v for e in edges for v in e})
    index = {frozenset(e): i for i, e in enumerate(edges)}
    before = [0] * n
    for key, first in constraints:
        if frozenset(key) in index and frozenset(first) in index:
            before[index[frozenset(key)]] |= 1 << index[frozenset(first)]
    reach = {(1 << n) - 1}
    best, worst = {0: 0.0}, {0: 0.0}
    layers = [reach]
    actions = 0
    for _ in range(n):
        layer = set()
        for mask in layers[-1]:
            for i in range(n):
                if mask >> i & 1 and not mask & before[i]:
                    layer.add(mask ^ (1 << i))
                    actions += 1
        layers.append(layer)
    for layer in reversed(layers[:-1]):
        for mask in layer:
            here = [edges[i] for i in range(n) if mask >> i & 1]
            low, high = [], []
            for i in range(n):
                if mask >> i & 1 and not mask & before[i]:
                    r = 1.0 if len(here) == 1 else -cut(here, edges[i], model, whole)
                    high.append(r + best[mask ^ (1 << i)])
                    low.append(r + worst[mask ^ (1 << i)])
            best[mask], worst[mask] = max(high), min(low)
    full = (1 << n) - 1
    return {"best": best[full], "worst": worst[full], "states": sum(len(s) for s in layers), "actions": actions}


def tree(edges, model, pick=min):
    """Exact optimum for a tree without constraints, by dynamic programming over its subtrees.

    pick=min gives the best plan, pick=max the worst. Returns reward, plan and number of subtrees.
    """
    names = sorted({v for e in edges for v in e})
    bit = {v: 1 << i for i, v in enumerate(names)}
    whole = len(names)
    if len(edges) != whole - 1:
        raise ValueError("not a tree")
    info = []
    for e in edges:
        rest = [x for x in edges if x != e]
        side = next(c for c in pieces(rest, names) if e[0] in c)
        info.append((bit[e[0]] | bit[e[1]], sum(bit[v] for v in side), e))
    bad = float("inf") if pick is min else float("-inf")

    @functools.lru_cache(maxsize=None)
    def solve(comp):
        """(cost paying every cut, its edge), (cost with one free last cut, its edge, side)"""
        size = bin(comp).count("1")
        if size == 1:
            return (0.0, None), (bad, None, 0)
        if size == 2:
            e = next(i for i, x in enumerate(info) if x[0] == comp)
            return (split_cost(2, (1, 1), model, whole), e), (0.0, e, 0)
        paid, free = [], []
        for i, (ends, side, _) in enumerate(info):
            if ends & comp != ends:
                continue
            a, b = comp & side, comp & ~side
            na = bin(a).count("1")
            c = split_cost(size, (na, size - na), model, whole)
            (pa, _), (fa, _, _) = solve(a)
            (pb, _), (fb, _, _) = solve(b)
            paid.append((c + pa + pb, i))
            free.append((c + pa + fb, i, 1))
            free.append((c + fa + pb, i, 0))
        return pick(paid), pick(free)

    def plan(comp, last):
        if bin(comp).count("1") == 1:
            return []
        if not last:
            i = solve(comp)[0][1]
            a, b = comp & info[i][1], comp & ~info[i][1]
            return [info[i][2]] + plan(a, False) + plan(b, False)
        _, i, side = solve(comp)[1]
        if bin(comp).count("1") == 2:
            return [info[i][2]]
        a, b = comp & info[i][1], comp & ~info[i][1]
        if side == 1:
            return [info[i][2]] + plan(a, False) + plan(b, True)
        return [info[i][2]] + plan(b, False) + plan(a, True)

    full = sum(bit.values())
    return {"reward": 1 - solve(full)[1][0], "plan": plan(full, True), "subtrees": solve.cache_info().currsize}
