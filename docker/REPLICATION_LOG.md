---
venue: IROS
year: 2024
repo: labicon__ORASP-Code
url: https://github.com/labicon/ORASP-Code
commit: 47b11ff
paper: "Optimal Robotic Assembly Sequence Planning (ORASP): A Sequential Decision-Making Approach"
languages: Python (Jupyter notebooks)
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo.py, docker/run_cells.py, docker/exact.py, docker/released.py, docker/check_remarks.py, docker/criterion.txt
base_image: python:3.10.18-slim-bookworm
gpu_required: "no"
data: bundled (structures in the notebooks, released sequences in RESULTS/DQN)
demo: runs the unmodified notebook cells of the exact planners on 14 small scenarios, compares them with an independent planner, and replays the released DQN and random sequences (no training)
run_command: docker build -t osrr/labicon__orasp-code:demo . && docker run --rm --init --network none osrr/labicon__orasp-code:demo
result: partial
result_detail: "Core holds: state graphs equal to the stored ones (Lattice 1296 states, 6048 actions) and Dijkstra optimal in 13 of 13 finished scenarios. Claims that fail: GEAP Value Iteration returns the worst plan, not the best (12 of 13; tie in 3Piece); the released DQN sequences for Hubble (best -1.626, optimum -0.990) and ISS (best -3.583, optimum -2.151) are not optimal under the reward in the repository (the published Fig. 2 uses another reward scale); the stored DQN reward does not belong to the stored sequence in 12 of 22 files"
fixes: "pinned CPU torch 1.13.1, networkx 2.8.8 and numpy 1.23.4; notebook cells joined into a script and run with runpy; nothing changed in the upstream files"
image_size: 1.15 GB
build_minutes: 1
work_minutes: 40
date: "2026-12-29"
---

## Summary

ORASP looks for the cheapest order to take a structure apart (reversed: the assembly order). The exact part of the paper
(state graph, Value Iteration, Dijkstra) was run from the unmodified notebook cells and compared with a planner written
independently for this replication. The DQN was **not trained**: only the released sequences and rewards were checked, so
nothing here says how well the learning works when repeated.

- **What holds.** The state graphs have exactly the stored sizes, consolidation gives 2^E states and E 2^(E-1) actions, and
  the repository's Dijkstra plan is optimal in all 13 scenarios that finish. The tabular Value Iteration of the DQN notebook
  is optimal too. On Lattice nearly all the time goes to generating the graph, as the paper says.
- **GEAP Value Iteration finds the worst plan.** The rewards are negative costs, but the cell keeps the smallest value
  (`if(newV < Vnew[s])`). Its plan equals the exact *minimum* reward in 13 of 13 scenarios. The stored example is the triangle,
  where all plans cost the same, so the wrong choice cannot be seen there. The same cell also leaves out the last removal, and
  this can be seen in the stored output (corrected, see "Test of this branch").
- **The released DQN sequences are not optimal** for Hubble and ISS under the reward in the repository. This does not contradict
  Fig. 2 of the published paper, which has another reward scale (corrected, see "Test of this branch").
- **Some released rewards do not belong to their sequences.** The cause cannot be known from the repository.

`partial`: the core of the criterion passes; four of the six claims fail (C5, C8, C9, C10).

## Repository

- `AssemblyPlanning-GEAP.ipynb`: exact planners, reward with assembly zone (`Rcaz`). `AssemblyPlanning-DQN.ipynb`: nine
  structures, DQN training, random baselines, tabular Value Iteration, reward without zone (`RNOcaz`). `helpers.py`: copy of
  the functions. `RESULTS/DQN/*.json`: 22 files with sequences (`Strat`) and rewards (`R`). No weights.
- Not in the repository: ORASP Search and Bellman-Ford (two of the four columns of Table I), the IKEA Table and Furniture
  structures, the limits on unconnected parts, and the constraints of the stored Hubble run (12096 states).

## Steps

1. Read the paper, the notebooks and the stored outputs; wrote `docker/criterion.txt` before the first run. It says that C5
   and part of C10 were expected to fail from reading. It was not changed afterwards.
2. `docker/run_cells.py` joins the cells as they are: GEAP 2, 4, 9, 11, 12; DQN 2, 4, 31, 33, plus one scenario cell of the DQN
   notebook. Only `N` is changed in the chain and random tree cells (the notebook offers it as a parameter), and `+free` /
   `+fig8` replace the constraints. **Skipped:** DQN 26 (training), 28 (needs the trained network), 35 (tabular Q-learning),
   37-38 and GEAP 14-16 (drawing).
3. `docker/exact.py`: own reward and two own planners, over all edge subsets (up to 12 connections) and over the subtrees of
   a tree (Hubble 3510, ISS 792045). Every optimal tree plan was replayed with the repository's reward: same value. The paper
   gives no numbers for the reward, so prices come from the code; own and repository rewards agree within 2e-14 on
   every sequence replayed with both.
4. First demo run stopped in my `released.py` (`No module named 'helpers'`, path missing); corrected.
5. Full run: Hubble without constraints, stopped at the 600 s limit in both notebooks with about 17900 of 524288 states (17897 and 17891). The
   search for an existing state goes through the whole graph each time, so the time grows with the square of its size. The
   paper's 108 s presumably belong to a constrained Hubble, perhaps the stored one with 12096 states.

## Result

Total reward (larger is better), GEAP notebook, `Rcaz`:

| Scenario | States / actions | Optimum (own) | Dijkstra | Value Iteration | Worst (own) |
|---|---|---|---|---|---|
| 3Piece | 8 / 12 | 0.8311 | 0.8311 | 0.8311 | 0.8311 |
| 4Brick | 8 / 12 | 0.6910 | 0.6910 | 0.6706 | 0.6706 |
| 4Brick, constraint of Fig. 8 | 6 / 7 | 0.6910 | 0.6910 | 0.6706 | 0.6706 |
| 2x3 | 96 / 304 | 0.4976 | 0.4976 | 0.3700 | 0.3700 |
| Lattice | 1296 / 6048 | 0.2075 | 0.2075 | -0.0273 | -0.0273 |
| chain of 11 parts, no constraints | 1024 / 5120 | 0.0141 | 0.0141 | -0.2641 | -0.2641 |

Lattice times (load about 2): generation 2.180 s, Value Iteration 0.053 s, Dijkstra 0.0047 s.

Released sequences, `RNOcaz`, replayed (the reward that matches the stored values):

| File | DQN stored | DQN replayed | Optimum | Random sequences in the file | of these better than the replayed DQN | best random |
|---|---|---|---|---|---|---|
| Hubble | -1.1270 | -1.9118 | -0.9902 | 5 | 3 | -1.6262 |
| Hubble2 | -1.6262 | -1.6262 | -0.9902 | 5 | 0 | -1.7630 |
| Hubble3 | -1.7630 | -1.7630 | -0.9902 | 5 | 0 | -1.7750 |
| Hubble4 | -2.1614 | -2.1614 | -0.9902 | 50000 | 45555 | -1.1270 |
| ISS | -3.5481 | -3.5834 | -2.1506 | 5 | 5 | -3.1970 |
| ISS2 | -2.8100 | -3.9818 | -2.1506 | 5 | 5 | -3.3218 |
| ISS3 | -22.3110 | -4.1186 | -2.1506 | 20000 | 19797 | -2.6738 |
| JWST | -25.9206 | -25.9206 | not computed | 5 | 5 | -23.4414 |
| JWST2 | -23.0000 | -23.9406 | not computed | 5 | 0 | -23.9406 |
| JWST3 | -23.1558 | -25.3734 | not computed | 5 | 3 | -24.6774 |
| JWST4 | -22.3110 | -23.9406 | not computed | 5 | 1 | -23.8806 |
| JWST7 | -22.3110 | -25.2486 | not computed | 5 | 4 | -24.7374 |

- No released sequence is better than the own optimum, so nothing contradicts it.
- With the *stored* rewards the DQN is below at least one stored random baseline in Hubble4, ISS3 and JWST (C10).
- Of the first six sequences of every file (125), 91 stored rewards are reproduced by `RNOcaz`; none of the other reward
  functions reproduces the rest. The DQN reward fails in 12 of 22 files (100LongChain, 10LongChain, 50LongChain, Hubble, ISS,
  ISS2, ISS3, JWST2, JWST3, JWST4, JWST7, RandomTree). In ISS2, ISS3, Hubble and those JWST files only the DQN entry is wrong.
- The stored DQN reward of `Hubble.json`, -1.1270, is also the best value among the 50000 random sequences of `Hubble4.json`
  (reached by 1). Rewards take few different values, so this may be chance. It is below the optimum in any case.
- `R` of JWST4, JWST7 and ISS3 is the same number, -22.3110, although the sequences and even the structures differ. A reward
  cache (`Rewards`) that is not emptied between scenarios or reward functions could explain some cases; this was not tested.
- `500RandomTree.json` holds the 19 connections of Hubble, not a tree of 500 parts.
- The Hubble plan printed by the DQN notebook (tabular Value Iteration) is optimal, -0.9902. The notebook prints -0.8935
  because its loop leaves out the reward of the first action.
- The released Lattice DQN sequence breaks one of the four active precedence constraints ((5,8) is removed before
  (6,9)); the training code does not apply constraints when it picks an action.

```
[demo] C1  core  holds
[demo] C2  core  holds
[demo] C3  core  holds
[demo] C4  core  holds
[demo] C5  claim DOES NOT HOLD
[demo] C6  claim holds
[demo] C7  claim holds
[demo] C8  claim DOES NOT HOLD
[demo] C9  claim DOES NOT HOLD
[demo] C10 claim DOES NOT HOLD
[demo] RESULT: PASS (core C1-C4; the claims above are reported separately)
```

Smaller points in the code: the Lattice and 2x3 cells write eight constraints, but repeated dictionary keys leave four;
the `NLongChain` cell builds a set, so `recurGen` stops with `AttributeError: 'set' object has no attribute 'keys'`; `helpers.py`
does not import networkx (`NameError` in its reward functions); the "Potential Subassemblies" formulas give 13 states for
the triangle, which has 8.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/labicon__ORASP-Code.git
cd labicon__ORASP-Code
docker build -t osrr/labicon__orasp-code:demo .
docker run --rm --init --network none osrr/labicon__orasp-code:demo          # about 3.5 minutes
mkdir -m 777 out    # raw results, Hubble (600 s limit per notebook) and all stored baselines: about 25 minutes
docker run --rm --init --network none -v $PWD/out:/out -e OUT_DIR=/out osrr/labicon__orasp-code:demo python docker/demo.py full
```

## Limitations / notes

- Which released file is behind Fig. 2 is not stated; no released Hubble or ISS file reaches the optimum under `RNOcaz`. The
  reward scale of the published Fig. 2 is not the one of `RNOcaz` (see "Test of this branch").
- The paper's Table I compares with a method that is not in the repository; its speed-ups were not checked.
- JWST and the 100-part random tree have no exact optimum here; ISS has one only from the own planner, not from the notebook.
- The chains, the 10-part random tree and the versions without constraints are my choice of sizes, not scenarios of the paper.

## Reviewer note (2026-12-29)

Checked with a second, separately written planner and replay. The optima of Hubble (-0.9902) and ISS (-2.1506), all 22 replayed DQN rewards, the 12 mismatches and the counts of better random sequences are the same. The minimisation in the Value Iteration of the GEAP notebook was confirmed in the source (cell 11). The results of the GEAP scenarios and the times were not recomputed. These findings are about the released files; they do not say what the authors' own runs behind the paper's figures gave.

## Test of this branch

Done on 2026-12-29 on a second computer (CPU only, 3 cores, 24 GB of memory, no GPU given to the container). Nothing was trained.

- **Difference from the tested replication files:** new `docker/check_remarks.py`; `docker/demo.py` prints three more lines of
  notes; the commands in the `Dockerfile` comments use a shorter image name. `docker/criterion.txt` was not changed.
- **Demo, default and `full`:** the `full` run gave the same rewards, state counts and verdicts as above: C1 to C4 hold, C6 and C7 hold,
  C5, C8, C9 and C10 do not hold, `RESULT: PASS`. Hubble without constraints again reached the limit of 600 s, with 20444 and
  20744 states. Lattice: generation 1.861 s, Value Iteration 0.071 s, Dijkstra 0.0041 s. The default demo (2 min 44 s) and
  `docker/check_remarks.py` (47 s) were run again with an image built from a fresh clone of this branch, with the same results.

### Corrections to the text above

- **Fig. 2 cannot be compared with the released files.** In arXiv v2 (same title as the IROS paper; we did not see the IEEE file) the DQN has
  about -38 for Hubble, -64 for ISS and -512 for JWST. The released files have about -1 to -4 and -22 to -26, and a reward function that gives the
  scale of the paper is not in the repository. The first arXiv version (October 2023) has the scale of the repository:
  DQN at -1.115 (Hubble), -2.674 (ISS) and -22.31 (JWST). C9 and C10 are therefore statements about the released files only.
- **Most released DQN files are not from a long training.** The stored `NumEpisodes` is 1 in Hubble, Hubble4, ISS2, ISS3, JWST, JWST2, JWST4
  and JWST7, and 3 in JWST3. The paper trained 5000 (Hubble, ISS) and 20000 iterations (JWST). Only Hubble2, Hubble3 and ISS
  have about 5000. They are not optimal either, but no released JWST file can show how the trained network performs.
- **The stored output of GEAP cell 11 does show a problem:** its plan for the triangle is `[(1, 2), (1, 3), (0, 0)]`, without
  (2, 3). The values start at 2, so the last removal (+1) never looks better. In the table above, the plan of Value Iteration was
  completed with the best remaining removals; this is our choice. All plans get the same +1 at the end.
- Two scenarios did not finish: Hubble without constraints (time limit of 600 s), and the chain with the constraints of the notebook
  (`AttributeError`, because `seqConstraint` is a set there). The latter is the 14th small scenario.

### More checks (`docker/check_remarks.py`, except where stated)

- **Value Iteration.** With the two lines of the DQN notebook (start at 0.0; `newV > Vnew[s] or Vnew[s] == 0.0`) the GEAP cell
  gives the optimum and a complete plan in 13 of 13 scenarios. We found no convention under which the minimum is right: all rewards in the
  notebook are zero or negative costs, except the final +1; Eq. 2 of the paper takes the maximum; the Dijkstra cell of the same
  notebook changes the sign of the rewards.
- **A simple plan** (first the connections that free no part, then always one end part) has a reward of -1.0022 for Hubble, -2.1626
  for ISS and -16.7358 for JWST with `RNOcaz`. This is better than every released DQN sequence of these structures (also than -1.5014 in
  `500RandomTree.json`, which holds the connections of Hubble), and also
  better than the DQN values of the first arXiv version. For Hubble and ISS (trees) it moves one part at a time and keeps one structure, so it also
  respects the limits of the paper (at most 3 parts per piece, at most 3 or 4 construction sites). The scenario cells have no
  precedence constraints for these three structures.
- **Hubble with the limits of the paper:** an own dynamic programming (script not included) gives the same optimum, -0.9902, with pieces of at
  most 3 parts and at most 2, 3 or 4 structures.
- **DQN training step.** `optimize_model` uses `gather(0, action_batch)`, where `action_batch` holds the two part numbers of
  the removed connection. So the part numbers select rows of the batch, and only the outputs 0 and 1 of the network enter the
  loss. In one call with 57 random transitions of Hubble, only 2 of 19 outputs got a gradient, although all 19 connections had been removed in
  the batch. With the index of the connection and `gather(1, ...)` it was all 19. No weight was changed. PyTorch warns about
  the sizes, also in the stored output of the notebook (Lattice). Whether this explains the released sequences, and whether the change makes the
  training better, was **not tested**. The code behind the paper may be different: the paper also describes a curriculum
  that is not in the notebook.
- **Stored DQN reward against stored sequence** (script not included): for the 12 files we tried all combinations of the prices in the
  current and older notebooks, `Rcustom`, the reversed sequence, partial sums, the reward without the final +1, and a constant offset. None explains them, except that the 1 in
  RandomTree is the final reward alone. A discount would
  need another factor in every file, and the files store `Gamma` 1. -22.311, stored in ISS3, JWST4 and JWST7, is the JWST value in Fig. 2 of the first arXiv version;
  JWST2 stores the integer -23. The cause stays unknown.
- Licence: MIT (`LICENSE`, 2022 Kartik Nagpal).

### Not checked

Training of the DQN, the published Fig. 2 with its reward, Table I against the ILP method, ORASP Search and Bellman-Ford (not in the repository), IKEA
Table and Furniture (not in the repository), tabular Q-learning, and Hubble with the repository's own graph search.
