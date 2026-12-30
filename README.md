# AI Lab 3 Viva Preparation — Adversarial Emergency Resource Allocation

This is the primary viva guide for the **actual integrated implementation**. It distinguishes **theory**, **implemented behavior**, **recorded observations**, and **limitations**. The useful original setup/Lab 2 material is preserved at the end. Only this README was changed for this documentation task.

Start with sections 1–3, trace the code in 4–9, study the real comparisons in 11, then practise the **140 questions** in 15. Source line references describe the inspected revision; future edits can move lines.

## Contents

1. [Project overview](#1-project-overview)
2. [Problem formulation](#2-problem-formulation)
3. [Complete architecture](#3-complete-architecture)
4. [Source-code reference](#4-source-code-reference)
5. [Minimax](#5-minimax)
6. [Alpha-Beta pruning](#6-alpha-beta-pruning)
7. [Monte Carlo Tree Search](#7-monte-carlo-tree-search)
8. [Utility and evaluation](#8-utility-and-evaluation)
9. [Episode execution](#9-episode-execution)
10. [Configuration](#10-configuration)
11. [Actual results and fair comparison](#11-actual-results-and-fair-comparison)
12. [Outcomes and statuses](#12-outcomes-and-statuses)
13. [Frontend, API and visual evidence](#13-frontend-api-and-visual-evidence)
14. [Testing and validation](#14-testing-and-validation)
15. [140 viva questions](#15-viva-question-bank)
16. [25 important source fragments](#16-important-source-fragments)
17. [Misconceptions and traps](#17-misconceptions-and-traps)
18. [Final revision sheet](#18-final-revision-sheet)

## 1. Project overview

### Thirty-second answer

“My project tests emergency-resource allocation under adversarial disruption. Lab 2 uses CSP solvers to allocate heterogeneous resources to individual emergency requirement slots. Lab 3 freezes a validated complete or partial allocation, then alternates a MAX defender and MIN attacker. MAX can legally reassign resources or pass; MIN can disable units or deny resource–incident accessibility. Minimax, Alpha-Beta and seeded MCTS choose actions using the same defender-perspective utility. The dashboard shows actual decisions, coverage, search evidence and measured performance.”

### Two-minute technical answer

The fixed environment is the real **Dhaka South City Corporation administrative polygon and cached OpenStreetMap directed road graph**. An incident may have several ambulance/fire/rescue/SWAT requirements. A unit can be reused sequentially but cannot violate type, capability, capacity, availability, scheduling, fixed-deadline or accessibility rules.

Lab 2 produces a complete plan or an independently validated retained subset. Lab 3 creates an immutable snapshot with those original inputs, domains, response policy, constraints, binary accessibility, assignments and missing slots. It does not regenerate the scenario. A state records requested bindings, disabled units, denied pairs, player, turn, disruption budget and action history. Effective coverage comes from rebuilding the shared valid schedule, not merely counting requested bindings.

The exact methods share one depth-limited recursive implementation. Alpha-Beta adds bounds and skips irrelevant remaining child branches. MCTS stores visits and cumulative MAX utility, samples legal continuations and selects the most-visited root child. The same method replans both players on every committed turn. The utility prioritizes authoritative validation errors, then served fraction and bounded non-route operating-cost/workload quality.

FastAPI executes persistent background jobs; React displays saved results, comparison charts, actual search trees and replay. A separate **observational geometric path** view can reconstruct open OSM edge geometry, but it cannot change game accessibility, deadlines, utility or decisions. No ETA or road travel-time model is used.

### Detailed interpretation and scope

**Input:** selected frozen Lab 2 snapshot, 1–4 decision requirements, bounded candidate pools, algorithm, depth, disruption budget, MCTS budget/exploration/seed and recording/execution limits. **Output:** chosen opening action/value, committed episode, final effective allocation/coverage/errors/utility, execution/outcome statuses, native search counters and optional bounded evidence.

**Why adversarial search?** A coordinator must anticipate a disruption agent's best opposing response. This is a deterministic, alternating, perfect-information, two-player antagonistic model with one shared scalar utility; randomness belongs to MCTS exploration, not to an implemented stochastic environment transition. It is an educational robustness model, not operational disaster guidance or a prediction of real attackers.

**Inside scope:** resource allocation and bounded disruption/reallocation experiments. **Outside scope:** globally optimal allocation guarantees, unrestricted city-wide recovery, dispatching moving vehicles, real travel/deadline prediction, physical road attacks not represented by game actions, hidden information, simultaneous players, or a third player.

## 2. Problem formulation

Use the game tuple `(S, s0, Players, A, T, terminal, U)`:

| Element | Actual implementation |
|---|---|
| S | Frozen `State`: bindings tuple; disabled/blocked frozensets; player; turn; remaining; history tuple |
| s0 | `Game.initial(config, baseline['bindings'])`; initially DEFENDER/MAX, no outages |
| Players | Strings `DEFENDER` and `ATTACKER`, displayed MAX and MIN |
| A(s) | `Game.actions`: legality-filtered PASS/ASSIGN or disruption actions |
| T(s,a) | `Game.transition`: `dataclasses.replace` produces a new State |
| Checked action application | `Game.apply` verifies membership in legal actions before transition |
| terminal(s,d) | `d <= 0` or ATTACKER to move with remaining disruptions 0 |
| U(s) | `Game.evaluate`: full original scenario's effective schedule and authoritative error list |

An **incident** is an event such as E024 FIRE. A **slot** such as `E024_AMBULANCE_1` is one mandatory unit demand. A **resource** such as A002 is one physical unit. An **action** changes one decision/outage; a **state** contains all current branch decisions and disruptions. Multiple slots are never collapsed into one incident variable.

MAX's actions:

- `PASS`: retain requested bindings; no guarantee of restored coverage.
- `ASSIGN(resource, requirement)`: use the frozen decision pool, make the target slot effectively served and preserve every currently served slot. The same unit cannot illegally satisfy simultaneous demands. Recovery means assigning an eligible unit; there is no ENABLE_RESOURCE action.

MIN's actions:

- `DISABLE_RESOURCE(resource)`: permanently disable that unit for the bounded episode. Several sequential deployments can disappear together.
- `BLOCK_ACCESS(resource, incident)`: persistently deny that relationship, consuming one budget unit. It does **not** specify a road edge or close a real OSM segment.

**Implementation distinction:** complete baselines retain a legacy MIN rule allowing individually feasible selected candidates, even if not assigned at that slot. Partial baselines restrict MIN to effective assigned relationships. Both validate candidate feasibility with shared rules. Do not tell an examiner the two target policies are identical.

**Small explanatory tree, not a recorded experiment:**

```text
MAX: current bindings
├─ PASS → MIN
│  ├─ DISABLE_RESOURCE A1 → MAX: PASS or legal ASSIGN A2 to X
│  └─ BLOCK_ACCESS A1 / E_X → MAX: PASS or legal ASSIGN A2 to X
└─ ASSIGN A2 to X, if legal → MIN: available legal disruptions
```

This tree uses supported action types. A branch is legal only if `Game.actions` actually generates it. The real `tests/test_lab3_game.py::test_full_two_disruption_sequence` verifies ASSIGN A → DISABLE A → ASSIGN B → BLOCK_ACCESS B/E_X → ASSIGN C, ending with valid coverage. That is a unit fixture, not fabricated city experiment data.

## 3. Complete architecture

```mermaid
flowchart TD
    UI[React configuration and Lab 2 result] --> API[FastAPI Lab 3 snapshot endpoint]
    L2[Existing CSP inputs and validated complete or partial plan] --> API
    API --> SS[SnapshotStore: immutable files and verified identity]
    UI --> REQ[ExperimentRequest validation]
    REQ --> JOB[Lab3Jobs bounded persistent queue]
    SS --> BUILD[make_game: CachedGame and bounded candidate pools]
    JOB --> BUILD
    BUILD --> EXEC[execute_one: alternating committed episode]
    EXEC --> SEARCH[search: exact Minimax or Alpha-Beta or MCTS]
    SEARCH --> GAME[Game actions, transition, materialize, evaluate]
    GAME --> SHARED[Shared schedule and complete validator]
    SEARCH --> EVIDENCE[SearchEvidence nodes events and sampled rollouts]
    EXEC --> SAVE[results.json plus status.json]
    SAVE --> UI2[Charts, tree, timeline, replay and history]
    SS --> PATH[Separate observational OSM path service]
    SAVE --> PATH
    PATH --> MAP[Initial versus selected-turn geometric maps]
```

There is deliberately **no arrow from the path service back to search/game/CSP**.

```text
emergency_lab/
  models.py, csp.py, requirements.py       Lab 2 entities and slots/domains
  generation.py, balanced_generation.py   original/scarcity and supplied profiles
  scheduling.py, constraints.py           shared ordered feasibility and validation
  deadlines.py, evaluation.py             fixed allowances; non-route quality
  solver.py, backjumping.py, min_conflicts.py  four preserved CSP variants
  partial_allocation.py                   valid subset retention/validation
  network.py, study_area.py, accessibility.py  real DSCC/OSM and binary access
  adversarial/
    integration.py  frozen Lab 2 boundary and read-only spatial presentation
    game.py         Action, State, SearchConfig, Game and access overlays
    search.py       Node, ucb, search and local exact recursion/MCTS blocks
    execution.py    API experiment model, cached game, episodes/comparisons
    evidence.py     passive bounded node/event/rollout recorder
    outcomes.py     exact explanatory status catalog
    jobs.py         persistent separate experiment queue/history
    geometric_paths.py  observational OSM edge-chain geometry only
  api/app.py, api/lab3.py                 application factory and endpoints
  final_data.py, serialization.py         plain JSON, canonical identity, files
frontend/src/
  App.jsx, main.jsx, store.jsx            entry, navigation, selected Lab 2 data
  workflow.jsx, preparation.js            prepare/preview/solve workflow
  lab3.jsx                               handoff, dashboard, submission and replay
  lab3-visuals/                          tree, timeline, comparisons, outcomes,
                                         spatial cards and road-path maps
tests/; frontend/tests/                   backend and UI correctness tests
config/; data/                           policies; actual DSCC polygon/OSM cache
output/lab3/snapshots/; experiments/      ordinary frozen inputs and saved runs
output/phase5/; results/                  historical CSP evaluations
docs/; scripts/                          detailed explanations and reproduction
```

**Stack:** Python ≥3.11; FastAPI/Pydantic/Uvicorn; JavaScript with JSX, React, React Router, Vite, Recharts and Lucide icons. Requirements pin FastAPI .116.1, Pydantic 2.11.7 and Uvicorn .35.0; HTTPX .28.1 supports tests. `frontend/package.json` declares React 19.3.1, Router 7.18.7, Recharts 3.11.3, Vite 8.4.1 and Vitest 5.1.2. These are local manifest values, not claims about latest releases. Core algorithms use standard-library dataclasses, collections, math, seeded `random.Random`, time and JSON. Optional matplotlib supports offline CSP plots; it is not the live Lab 3 chart engine.

**Entry points:** `python -m uvicorn emergency_lab.api.app:app ...` serves the existing API; `npm --prefix frontend --script-shell=powershell.exe run dev` starts the existing frontend. `frontend/src/main.jsx` mounts React; `App.jsx` includes `/lab3`. The Lab 2 `python -m emergency_lab` CLI is preserved; the integrated Lab 3's primary workflow is its API/dashboard, not an invented separate Lab 3 CLI.

**Actual call path:** `RoutedLab3Entry.launch` → POST snapshot → `SnapshotStore.create`; dashboard `execute` → POST experiments → `Lab3Jobs.submit` → worker `run` → `execute_experiment` → `execute_one` → `make_game`/`Game.initial` → `search` → `Game` methods → selected `Game.apply` → `state_view` → saved results. UI polls job/results endpoints. Replay reads saved frames; it does not rerun searches.

## 4. Source-code reference

The following inventory is extracted from actual Python definitions. Parameters and returns are supplemented by the deeper source cards in section 16. A local function under `search` or `routes` is **not** a separately importable module-level function.

| File | Function/method and line | Actual parameters | Return | Responsibility | Called by |
|---|---|---|---|---|---|
| emergency_lab/adversarial/game.py | [Game.__init__](emergency_lab/adversarial/game.py#L108) · L108 | `self, scenario, accessibility, response_policy=None, budget=None, decision_requirements=None, candidate_limit=None, csp=None, decision_candidates=None` | Owned Game; initializer returns None | Deep-copy inputs, freeze finite access observations, build slot map and bounded pools | make_game; direct tests |
| emergency_lab/adversarial/game.py | [Game.initial](emergency_lab/adversarial/game.py#L128) · L128 | `self, config, bindings=()` | State | Canonical initial bindings and remaining budget | execute_one |
| emergency_lab/adversarial/game.py | [Game.environment](emergency_lab/adversarial/game.py#L134) · L134 | `self, state` | Scenario | Branch-local disabled resource environment | materialize; actions |
| emergency_lab/adversarial/game.py | [Game.materialize](emergency_lab/adversarial/game.py#L139) · L139 | `self, state` | (environment, assignment dict) | Canonical effective schedule with disrupted bindings omitted | evaluate; actions; CachedGame.materialize |
| emergency_lab/adversarial/game.py | [Game.evaluate](emergency_lab/adversarial/game.py#L157) · L157 | `self, state` | assessment dict | Authoritative full-demand errors and bounded MAX utility | search; ordered; state_view; CachedGame.evaluate |
| emergency_lab/adversarial/game.py | [Game.terminal](emergency_lab/adversarial/game.py#L169) · L169 | `self, state, depth` | bool | Depth cutoff or post-recovery exhausted MIN budget | search exact and MCTS; execute_one |
| emergency_lab/adversarial/game.py | [Game.actions](emergency_lab/adversarial/game.py#L172) · L172 | `self, state` | list[Action] | Generate only supported legal actions | search.moves and rollout; Game.apply; CachedGame.actions |
| emergency_lab/adversarial/game.py | [Game.apply](emergency_lab/adversarial/game.py#L204) · L204 | `self, state, action` | State | Reject illegal public action then transition | execute_one; tests |
| emergency_lab/adversarial/game.py | [Game.transition](emergency_lab/adversarial/game.py#L209) · L209 | `self, state, action` | new State | Apply supported state delta and alternate player | search; ordered; apply |
| emergency_lab/adversarial/game.py | [Game.ordered](emergency_lab/adversarial/game.py#L220) · L220 | `self, state, actions` | sorted list[Action] | Stable one-ply utility move ordering | search.moves |
| emergency_lab/adversarial/search.py | [ucb](emergency_lab/adversarial/search.py#L22) · L22 | `parent, child, exploration` | float | Alternating-perspective UCB score | search MCTS selection |
| emergency_lab/adversarial/search.py | [search.exact](emergency_lab/adversarial/search.py#L49) · L49 | `s, depth, alpha=-inf, beta=inf, parent=None, incoming=None, level=0` | (value, action or None, leaf State, evidence ID) | Local shared depth-first Minimax/Alpha-Beta recursion | search; its recursive call |
| emergency_lab/adversarial/execution.py | [make_game](emergency_lab/adversarial/execution.py#L68) · L68 | `store, request` | (CachedGame, baseline dict, manifest) | Load verified inputs and actual bounded pools | execute_one |
| emergency_lab/adversarial/execution.py | [state_view](emergency_lab/adversarial/execution.py#L84) · L84 | `game, state` | plain dict | Effective recorded state, missing slots, enabled units | execute_one |
| emergency_lab/adversarial/execution.py | [execute_one](emergency_lab/adversarial/execution.py#L93) · L93 | `store, request, algorithm, progress` | per-method episode result dict | One algorithm replans both players through committed episode | execute_experiment |
| emergency_lab/adversarial/execution.py | [execute_experiment](emergency_lab/adversarial/execution.py#L160) · L160 | `store, request, progress` | plain comparison/result dict | Fresh equivalent method runs and opening agreement | Lab3Jobs.run |
| emergency_lab/adversarial/execution.py | [CachedGame.guard](emergency_lab/adversarial/execution.py#L45) · L45 | `self` | None or raises ExecutionLimit | Cooperative episode deadline | CachedGame.materialize/evaluate/actions |
| emergency_lab/adversarial/integration.py | [SnapshotStore.create](emergency_lab/adversarial/integration.py#L68) · L68 | `self, source_id, solver, allow_partial=False` | snapshot view dict | Independent complete/partial handoff with immutable identity | API freeze |
| emergency_lab/adversarial/integration.py | [SnapshotStore.read](emergency_lab/adversarial/integration.py#L49) · L49 | `self, ident` | (folder, raw files dict, manifest) | Validate immutable snapshot bytes and canonical identity | view; game_inputs; create; geometric view; execution |
| emergency_lab/adversarial/evidence.py | [SearchEvidence.node](emergency_lab/adversarial/evidence.py#L41) · L41 | `self, state, depth, parent=None, action=None, *, status='entered', level=0` | node ID or None | Capture actual entered/expanded state or explicit pruned stub | search exact/MCTS |
| emergency_lab/adversarial/evidence.py | [SearchEvidence.finish](emergency_lab/adversarial/evidence.py#L87) · L87 | `self, algorithm, selected_id=None` | capture dict | Finalize actual PV/selected root child and truncation metadata | search |
| emergency_lab/adversarial/jobs.py | [Lab3Jobs.run](emergency_lab/adversarial/jobs.py#L69) · L69 | `self, ident, request` | None; persists status/result | Worker orchestration and honest error recording | ThreadPoolExecutor via submit |
| emergency_lab/adversarial/search.py | [search](emergency_lab/adversarial/search.py#L29) | `game, state, config` | result dict | Exact/MCTS dispatch and final metrics | execute_one; tests |
| emergency_lab/adversarial/search.py | [search.moves](emergency_lab/adversarial/search.py#L45) | `s` | ordered legal actions | Count tree-generated actions then one-ply order | search exact/MCTS |
| emergency_lab/adversarial/evidence.py | [SearchEvidence.state](emergency_lab/adversarial/evidence.py#L35) | `self, state` | summary dict | Immutable state summary and identity | node; rollout |
| emergency_lab/adversarial/evidence.py | [SearchEvidence.event](emergency_lab/adversarial/evidence.py#L67) | `self, kind, **values` | None | Bounded actual process event | search |
| emergency_lab/adversarial/evidence.py | [SearchEvidence.rollout](emergency_lab/adversarial/evidence.py#L78) | `self, ident, iteration, start, path, end, result, reason` | None | Bounded sampled simulation evidence | search MCTS |
| emergency_lab/adversarial/jobs.py | [Lab3Jobs.submit](emergency_lab/adversarial/jobs.py#L38) | `self, request` | deep-copied job dict | Validated/idempotent bounded queue submission | API submit |
| emergency_lab/adversarial/integration.py | [SnapshotStore.game_inputs](emergency_lab/adversarial/integration.py#L163) | `self, ident` | scene/access/response/CSP/baseline/manifest tuple | Rebuild original frozen game inputs without generation | make_game |

Parameter glossary: `state` is an immutable branch state; `config` is SearchConfig; `request` is validated ExperimentRequest; `bindings` maps slot IDs to unit IDs; `store` is SnapshotStore; `progress` is a callback persisting a readable job stage; `depth` counts remaining individual moves; `parent` identifies an actual parent node; `incoming`/`action` identifies the move producing a child; `alpha/beta` are exact-search bounds. `self` is the owning instance. The source cards explain other parameters at their use sites.

State copying is implemented through `deepcopy` for owned initial environment and `replace` for state/record changes, **not** a `clone_state()` function. Resource disabling and pair denial are branches of `transition`, **not** standalone `disable_resource()` functions. MCTS stages are inline blocks of `search`, **not** separate `selection()/rollout()/backpropagate()` functions.

### Classes, fields and supporting interfaces

| Structure | Defined in | Important fields/data and responsibility |
|---|---|---|
| Action, frozen/ordered | `adversarial/game.py` | kind, resource, requirement, incident; supports stable comparison and legal-move identity |
| State, frozen | `adversarial/game.py` | bindings/history tuples, outage frozensets, player/turn/remaining; hashable branch identity |
| SearchConfig, frozen | `adversarial/game.py` | algorithm/depth/budget, iterations/C/seed/rollout and evidence limits; validates direct search inputs |
| ExperimentRequest, Pydantic | `adversarial/execution.py` | snapshot/mode/window/pools/budgets/guard/recording/request_key; stricter integrated API ranges |
| Node, mutable | `adversarial/search.py` | state/depth/action/parent, child list, untried list or None, visits/total/evidence_id |
| CachedGame | `adversarial/execution.py` | deadline plus assessment/action/plan dict caches keyed by full State; calls inherited Game behavior |
| SearchEvidence | `adversarial/evidence.py` | bounded node/event/rollout lists, index dict, observed counts/root ID; passive recording |
| SnapshotStore | `adversarial/integration.py` | root/jobs/RLock; verified file boundary, no scenario generation |
| Lab3Jobs | `adversarial/jobs.py` | records dict/RLock/single-worker ThreadPoolExecutor; persistent independent history |
| BinarySnapshot / AccessSnapshot | integration.py / game.py | Frozen source/destination observations; branch overlays can deny a resource/incident pair |
| Resource/Requirement/Emergency/Assignment | `models.py` | Existing heterogeneous unit and mandatory slot records; validated canonical service schedules |
| GeometricPathViews | `adversarial/geometric_paths.py` | Separate bounded graph/path caches with verified asset identity; display-only geometry |

### API function signatures (locals registered inside routes)

| Local function and exact parameters | Return/call purpose |
|---|---|
| [`translated(call)`](emergency_lab/api/lab3.py#L19) | Invoke callable with HTTP error translation |
| [`freeze(request: SnapshotRequest)`](emergency_lab/api/lab3.py#L32) | Verified snapshot view through SnapshotStore.create |
| [`snapshot(snapshot_id: UUID)`](emergency_lab/api/lab3.py#L36) | Verified existing snapshot view |
| [`presentation(snapshot_id: UUID)`](emergency_lab/api/lab3.py#L40) | Boundary/flag presentation |
| [`outcome_types()`](emergency_lab/api/lab3.py#L44) | Runtime status catalog |
| [`geometric_path(snapshot_id: UUID, resource_id: str=Query(min_length=1, max_length=100), requirement_id: str=Query(min_length=1, max_length=150), experiment_id: UUID \| None=None, algorithm: Literal['minimax', 'alphabeta', 'mcts'] \| None=None, turn: int=Query(0, ge=0))`](emergency_lab/api/lab3.py#L49) | Independent physical-path/status view from verified saved frame |
| [`submit(request: ExperimentRequest)`](emergency_lab/api/lab3.py#L57) | Queued job through Lab3Jobs.submit |
| [`history(snapshot_id: UUID \| None=None, limit: int=Query(100, ge=1, le=200))`](emergency_lab/api/lab3.py#L61) | Saved job list |
| [`job(ident)`](emergency_lab/api/lab3.py#L64) | Existing job or404 |
| [`status(experiment_id: UUID)`](emergency_lab/api/lab3.py#L71) | Job lifecycle/config/stage record |
| [`results(experiment_id: UUID)`](emergency_lab/api/lab3.py#L75) | Saved results only when worker completed |

## 5. Minimax

**Theory:** evaluate alternative moves assuming an opposing player chooses the least favorable continuation for MAX. A game tree contains states connected by legal actions. A backed-up value is the best guaranteed value over the **searched horizon and bounded move set**, not necessarily the entire real emergency problem.

**Code:** `adversarial/search.py::search` defines local `moves`, `event` and `exact`. Both exact methods call `exact(state, config.search_depth)`. It creates a passive evidence node, tests `game.terminal`, handles no legal actions, then recursively visits generated children. MAX starts at −∞ and accepts larger child values; MIN starts at +∞ and accepts smaller ones. `chosen is None` accepts the first child; later equal values do not replace it. Ties therefore follow deterministic one-ply action order and the ordered Action dataclass.

```text
exact(s, d, alpha=-infinity, beta=+infinity):
    record the actual node
    if terminal(s,d): return evaluate(s).utility, None, s, node_id
    actions = ordered legal actions
    if actions empty: return evaluate(s).utility, None, s, node_id
    best = -infinity at MAX, +infinity at MIN
    for action in actions:
        value, _, leaf, child_id = exact(transition(s,action),d-1,alpha,beta)
        if first action or strict improvement:
            retain value, action, leaf, child_id
        if algorithm is Alpha-Beta: update bounds and possibly stop siblings
    return best, chosen action, retained leaf, node_id
```

This mirrors project control flow; it is explanatory pseudocode, not a second implementation. The public `search` returns metrics, actual Action, evaluated_state, assessment, legacy trace and captured tree. `execute_one` applies only the chosen action, not the entire principal variation.

**Numerical teaching example, not a recorded run:** MAX chooses between legal PASS and ASSIGN alternatives. MIN's evaluated responses under PASS have utilities −3 and −1, so PASS backs up −3. ASSIGN's MIN responses are −2 and −4, so it backs up −4. MAX chooses PASS because −3 > −4. A negative result can be the best available action; negative does not mean an implemented defeat enum.

**Bounds and limits:** Game.terminal includes both a depth horizon and budget terminal. An exact no-actions leaf is evaluated too. Core SearchConfig permits depth0 and returns no action there; the integrated API requires depth≥1. The cooperative wall-time limit is enforced by `CachedGame.guard` through game method calls, not a timer inside the recursive function itself.

**Complexity:** textbook full-width Minimax has O(b^d) time for branching factor b and depth d with constant-cost operations. Here legality/materialization/evaluation are not constant-time: they replay shared schedules. Each expanded node also sorts evaluated one-ply children. The textbook recursive DFS working space is O(bd) with sibling action lists, but **this application also retains caches, histories and optional evidence**, so it is inaccurate to claim total memory is only O(d). Larger b or d can sharply increase work; deeper search does not enlarge the legal recovery window.

## 6. Alpha-Beta pruning

Alpha-Beta is the same exact recursion with bounds enabled by `config.algorithm == 'alphabeta'`. Initial alpha=−∞ and beta=+∞. MAX raises alpha when its best child improves it; MIN lowers beta. When alpha≥beta **and unvisited siblings remain**, it records a pruning event and skips those siblings. Bound updates, pruning decisions and stable ties are actual code, not inferred from a diagram.

```text
if MAX and best > alpha: alpha = best
if MIN and best < beta: beta = best
if alpha >= beta and another sibling exists:
    pruning_count += 1
    pruned_branches += number of remaining immediate actions
    record PRUNE plus unvisited action stubs
    break
```

**Teaching example:** MAX has already established alpha=−2. At a later MIN child, the first explored grandchild returns −3. MIN's beta becomes −3; alpha≥beta (−2≥−3). Further children could only keep or lower this MIN choice, which MAX already dislikes compared with −2, so the remaining siblings can be skipped. Their values are unknown; the visualization must not invent them.

The project orders legal children by immediate defender-perspective utility: descending for MAX and ascending for MIN, with stable Action ties (`Game.ordered`). This can expose useful bounds earlier. It also means **one-ply evaluations for sorting occur even for actions whose deeper recursive subtrees are subsequently pruned**. Pruning is not evidence that no work at all touched an alternative action.

`pruning_count` counts cutoff events. `pruned_branches` counts skipped immediate child actions, not hypothetical descendant nodes. The tree shows grey unvisited stubs with no evaluated state/value. Fail-soft values are labelled upper/lower bounds outside the incoming window; a complete root search with infinite bounds yields the exact root horizon result.

**Theory:** worst-case O(b^d); ideally ordered best case approximately O(b^(d/2)), with assumptions about tree shape/order. **Observation:** Alpha-Beta can prune nothing or take longer because comparisons, recording, ordering/evaluation and runtime variability cost time. The result-preservation statement requires the same deterministic legal moves, utility, depth, tie rules and a completed corresponding search—not unlike configurations or interrupted searches.

## 7. Monte Carlo Tree Search

MCTS estimates promising actions from sampled future play rather than exhaustively backing up every reachable leaf. The implementation is UCT-style: it uses an upper-confidence exploration rule at tree nodes. It is still a genuine two-player method: the opponent's preference is represented by a sign change in selection.

### Node and randomness

`search.py::Node` is a mutable dataclass with `state`, remaining `depth`, producing `action`, `parent`, `children`, `untried`, `visits`, `total` and optional evidence ID. State remains immutable; **statistics are intentionally mutable**. Parent pointers permit backpropagation. Children form the actual expanded tree; rollout states are not automatically added as children.

`Random(config.random_seed)` is constructed inside each call to `search`. Replanning therefore starts a dedicated RNG with the same configured seed at each decision, not one global RNG continuing through the whole episode. The changed game state/action lists can still lead to different trajectories. Equivalent completed search calls are reproducible; timing interruption can change how many iterations finish.

### Stage 1: selection

Starting at root, while the node is not terminal, its legal actions are generated once when `untried is None`. If none remain untried but children exist, choose the child maximizing the actual `ucb` formula. This descends the tree until an expandable/no-child/terminal point.

`UCB = sign × total/visits + C × sqrt(log(max(1,parent.visits))/visits)`.

Sign is +1 when the **parent** is DEFENDER, −1 when ATTACKER. Unvisited children return +∞. Rewards are stored from MAX's perspective at every node, so MIN selection negates exploitation; **backpropagation does not alternate reward signs**.

**Numerical teaching example:** parent visits=10; child visits=2,total=1; C=1. Mean=.5, exploration=sqrt(ln10/2)≈1.073. MAX UCB≈1.573; MIN UCB≈.573. At C=0 these become .5 and −.5, which is explicitly tested. A high C explores less-visited actions more; low C emphasizes sampled exploitation. C=0 does not remove the random expansion/rollout policy.

### Stage 2: expansion

If there are untried actions, select one with `rng.randrange`, remove it from that list, create `Node(game.transition(...), depth-1, action, parent)`, append it and break selection for this iteration. Although `moves` initially orders the actions by one-ply utility, expansion selects a **random index**, not always the first/best ordered action. At most one new child is created per iteration.

### Stage 3: simulation

Start from the selected/expanded node with effective rollout depth `min(node.depth, config.rollout_depth)`. Repeatedly obtain legal actions directly from `Game.actions`, choose with `rng.choice`, transition and decrement depth. Stop at budget terminal, depth bound or no legal action. Evaluate the final sampled state using the exact same `Game.evaluate`. A zero-length rollout still evaluates a state and counts as a rollout; more rollouts does not necessarily mean more simulated moves.

### Stage 4: backpropagation

Walk node→parent→...→root, adding one visit and the **same defender utility** to each total. Update recorded visits/mean; increment rollouts and completed iterations. More samples can refine estimates but cannot guarantee a better action in every finite run.

### Final choice and ties

After the configured iterations, choose `max(root.children, key=visits)`. Its average reward becomes the reported sampled selected-child value. It is **not selected by highest average alone**. Visit ties retain the first child in creation order; expansion order is seeded. Selection-score ties likewise follow existing child-list order. With no root children, action is None and root utility is used. The returned evaluated_state for MCTS is the chosen immediate child, not a sampled terminal state or a guaranteed principal variation.

| Quantity | Meaning here |
|---|---|
| Iteration | One selection/possible expansion/simulation/backpropagation cycle |
| Rollout | One sampled evaluation cycle, possibly zero simulated actions |
| Visits | Number of backed-up samples through a node |
| total | Sum of defender utility samples through that node |
| Mean | total/visits; an estimate, not a minimax proof |
| tree_nodes | Root plus actual created children |
| nodes_expanded | Nodes whose untried action list was initialized; not the exact-search work unit |
| Search depth | Maximum remaining tree lookahead in individual moves |
| Rollout depth | Additional sampled continuation bound, capped by remaining node depth |

With I iterations, horizon/rollout costs and branching sizes matter; a rough algorithmic working bound is I selection/rollout paths plus action generation/evaluation and O(I) created nodes. This project scans child lists for UCB and orders/evaluates legal actions, so do not quote a universal constant-time iteration. Caches and recordings add memory. MCTS is useful when full-width exploration is too costly, but a tiny budget can fail to discover rare damaging responses.

## 8. Utility and evaluation

The actual formula in `Game.evaluate` is:

`U(s) = −H + 0.25 × S/max(1,N) − 0.25 × Q/(1+Q)`.

| Component | Formula/implementation | Effect | Purpose |
|---|---|---|---|
| H | `len(validate_plan(...))` on effective materialized plan | Every emitted error subtracts 1 | Hard feasibility dominates soft preferences |
| S/N | Effectively served slots / all original mandatory slots | Adds up to .25 | Reward coverage, including partial baselines |
| Q | `.001 × operating_cost + workload_imbalance + utilization_imbalance` using current default weights | Larger Q subtracts a larger bounded amount | Prefer non-route economical/balanced use |
| Bounded Q term | `.25 × Q/(1+Q)` | Nonnegative, below .25 for finite Q≥0 | Prevent unbounded operating-cost differences overpowering a hard error |

`allocation_quality` in `evaluation.py` calculates cost as **service minutes × cost per minute**. Workload imbalance averages population standard deviations of existing workload+assignment counts within each resource type. Utilization uses assigned occupancy `(end-departure)` over a common schedule horizon including unused resources; utilization imbalance is population SD of mean fractions across types. Fixed response allowance is included in occupied intervals; it is not road travel time.

There is **no additional explicit per-attack penalty, severity multiplier or priority weight in Game.evaluate**. The method calls allocation_quality without a custom weights argument, so it uses AllocationWeights defaults; do not assume a separately customized Lab 2 objective is automatically transferred into Lab 3 utility. Severity indirectly affects generated slots, service and deadlines. Resource reuse influences cost/count/balance and can amplify a unit outage. H counts error records, not a mathematically minimal number of independent constraint failures. Lower H dominates the bounded positive coverage and negative quality terms. MAX seeks larger U; MIN seeks smaller U.

**Actual recorded example:** experiment `23167550-c99f-49ac-9c5a-661017de223a`, initial Minimax frame: H=0,S=N=7,cost=976, workload=.6210567363892149, utilization imbalance=.040110424876610415. Therefore Q=1.6371671612658253 and U≈**.09479869295809124**. MAX's BA003 reassignment keeps 7/7 and improves U to .09662489812686109 through balance. MIN disables BA001: H=2,S=5,cost=784, workload=.5204813536589676, utilization imbalance=.013599034246540173; U≈**−1.963580715373033**. Lower operating cost after losing assignments does not compensate for lost hard coverage.

**Four different values:** direct evaluation describes one state; an exact backed-up value describes opposing continuation over a horizon; MCTS's sampled value is a selected child's mean; realized final episode utility describes the actually committed endpoint. A root chart and a final-utility chart need not match. Negative utility is worse for MAX but there is no WIN/LOSS threshold.

Coverage is requirement-level: `100 × valid served / max(1,total mandatory slots)`. Each slot counts equally. An incident needing three units and receiving two has 2/3 slot coverage but not a fully coordinated complete response. A diagnostic MC binding to an invalid unit does not count as served.

## 9. Episode execution

`execute_one` builds a CachedGame, initializes exactly the baseline bindings, verifies that every retained binding materializes, computes an initial identity and records frame0. Complete baselines must have zero authoritative errors; validated partial baselines may begin with missing demand, but their retained assignments must all survive construction.

It sets the cooperative deadline **after game construction and initial assessment**. Decision mode permits one committed move. Episode mode permits `2 × max_attacker_disruptions + 1`: initial MAX plus each MIN/MAX pair, including final MAX recovery. Every decision calls the configured algorithm afresh, applies only the chosen legal action, computes effective state and records a frame. No-action or ExecutionLimit can stop early. The guard is disabled for final saved-state evaluation, and the snapshot identity is checked again.

Totals sum applicable native metrics from **completed committed decisions only**. Work in an interrupted search is not synthesized as zero. `execution_seconds` is aggregate execution/orchestration time after setup, not simply one root search timer. `setup_and_execution_seconds` additionally covers construction. A single search's `execution_time` has its own scope; recording and finalization costs mean timers are not interchangeable.

**Actual broad-disruption example:** ordinary experiment `1501c300-f561-4bd3-bd26-47ba4a19ca78` starts34/34, targets the three E024 slots, MAX passes, MIN disables A002, and coverage drops27/34. The seven missing slots belong to E002/E003/E004/E008/E016/E020/E022 ambulances, outside MAX's E024 window. MAX passes; final outcome is disrupted incomplete coverage. This is not failure of the original CSP or proof of impossible unrestricted recovery. Disabling one reused unit removes several effective services without deleting their original requested bindings.

Partial support uses `PartialRetainer` and `validate_partial_plan`; original complete validation is unchanged. A retained plan is best observed/extracted/greedily extended under limits, not proven maximum coverage. The frozen baseline preserves missing slots. Existing utility already penalizes them. MAX can fill selected missing slots only with eligible feasible candidates; unused does not mean universally eligible.

## 10. Configuration

The integrated `ExperimentRequest` and dashboard defaults differ from direct `SearchConfig()` defaults. The following are the API/dashboard controls unless stated otherwise.

| Parameter/default | Meaning | Increasing / decreasing | Used by |
|---|---|---|---|
| algorithm=`alphabeta` | Method for both players; `all` runs separate comparisons | Changes strategy, not original problem | All |
| mode=`episode` | Episode or one opening decision | Episode includes actual later replanning; decision does not | Orchestration |
| Target incident | UI selects that incident's first up-to-four slots | Different incident changes selected window; not a location/route generator | UI → requirement_ids |
| requirement_ids:1–4 distinct | Bounded decision window | More slots generally more legal moves/recovery options; all original demand still evaluated | Game |
| candidate_limit=3, range1–4 | Baseline unit plus stable-ID original-domain alternatives; missing baseline gets ordinary candidates | Larger pool increases branch factor/options; smaller can exclude useful recovery | Game |
| search_depth=3, range1–5 | Individual future moves per replan | More exponential exact-search work; shorter is more myopic | All searches |
| max_attacker_disruptions=1, range0–3 | Persistent MIN actions | More rounds/threats and at most2B+1 actual moves; zero still permits MAX | Game and episode |
| mcts_iterations=50, range1–500 | Per-decision cycles/rollouts | More sampling/time; fewer estimates less stable, not guaranteed monotonic quality | MCTS only |
| exploration C=√2, range0–10 | UCB exploration weight | Larger emphasizes under-visited choices; smaller emphasizes sampled means | MCTS only |
| rollout_depth=3, range0–10 | Sample continuation cap | Larger can expose later effects at more cost; zero evaluates current expanded node | MCTS only |
| random_seed=42 | Dedicated per-search RNG | A different number changes trajectories, not “difficulty level” | MCTS |
| max_seconds=20, range1–60 | Cooperative per-algorithm whole-episode guard | More allowed time; not a promised response time or guaranteed completion | CachedGame |
| enable_trace=false | Legacy event recording | Enables up to2,000 legacy events/decision | Recording |
| trace_level=`off` API; `tree` UI | off/detailed/tree evidence | More recording, not more legal actions/depth; overhead affects limited work | Recording |
| trace_node_limit=250, API10–1000 | Captured node records/stubs | Larger tree evidence/memory; detailed mode caps at100 | Recording |
| trace_event_limit=1500, API20–5000 | Captured process events | Larger event storage; no mathematical action change | Recording |
| request_key=UUID | Idempotent submission identity | Reuse identical key/config retrieves existing job; mismatched config rejected | Jobs |

Direct SearchConfig defaults are depth4, budget2, MCTS300 iterations and rollout4; it permits depth/budget0. UI/API defaults are intentionally smaller. Recording has bounded overhead; it must not change ordering/RNG, but can reduce completed work before a wall-clock guard. Bigger depth cannot change a slot excluded from the selected window. Budget, candidate count and window jointly determine branching and natural horizon. Scenario-generation seed and MCTS search seed are different reproducibility controls.

## 11. Actual results and fair comparison

**Actual source files:**

- Normal: `output\lab3_visualization_verification_1fb12e2bd1\lab2_copies\_lab3\experiments\8c828ab3-e8ac-40dc-8355-fa7c31af69ea\results.json`; snapshot `30a22f9d-6b7a-5249-a14e-9752ac79f7ce`; depth 3, MIN budget 1, search seed 42, MCTS 40 iterations per decision, guard 30 s; capture tree, node cap 400.
- Balanced: `output\lab3_visualization_verification_1fb12e2bd1\lab2_copies\_lab3\experiments\82d99242-10c9-4292-8486-dfc6fb8fe2ac\results.json`; snapshot `86672819-eb3f-5a9d-80b4-8bf73f7a41e0`; depth 3, MIN budget 1, search seed 42, MCTS 40 iterations per decision, guard 30 s; capture tree, node cap 400.

| Case | Method | Seconds | Expanded counter* | Pruned direct branches | Iterations/rollouts | Final served/total | Hard errors | Opening value | Final utility |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| Normal | minimax | 0.652413 | 23 | N/A | N/A | 30/34 | 4 | -3.987165660 | -3.987165660 |
| Normal | alphabeta | 0.397998 | 18 | 11 | N/A | 30/34 | 4 | -3.987165660 | -3.987165660 |
| Normal | mcts | 0.498906 | 12 | N/A | 120/120 | 30/34 | 4 | -2.929990279 | -3.987165660 |
| Balanced | minimax | 0.230721 | 16 | N/A | N/A | 29/34 | 5 | -4.990500879 | -4.990500879 |
| Balanced | alphabeta | 0.263407 | 16 | 0 | N/A | 29/34 | 5 | -4.990500879 | -4.990500879 |
| Balanced | mcts | 0.258046 | 10 | N/A | 120/120 | 29/34 | 5 | -4.311314141 | -4.990500879 |

*The shared native field has different exact-search/MCTS counting semantics; the dashboard separates exact expansions from MCTS cycles. These numbers are aggregate completed decisions, not just the opening. All six recorded methods selected opening **PASS**, executed three committed turns, had status **completed**, outcome **DISRUPTED_INCOMPLETE_COVERAGE**, and termination **disruption_budget_exhausted**. The MCTS opening value is sampled; exact values are backed up. This is why its opening mean can differ while final utility matches.

These measurements are historical saved executions, not rerun or invented for this README. Normal and Balanced are **different datasets**; comparisons between algorithms are within the same row group/snapshot. They are small examples, not a universal speed ranking or a multi-seed statistical study.

In Normal, Alpha-Beta expanded18 versus23 exact nonterminal nodes and skipped11 immediate child branches, taking about.398 versus.652 seconds. In Balanced it expanded the same16 nodes and pruned0, taking about.263 versus.231 seconds: **Alpha-Beta was slower there**. MCTS used120 iterations/rollouts across three decisions, not120 exact-search nodes. Its sampled opening means differ from exact horizon values although all methods chose PASS and reached the same final coverage in these cases.

| Metric | Exact meaning and caution |
|---|---|
| nodes_expanded | Exact: nonterminal states with legal children; MCTS: action-list initialization at tree nodes, a different operation |
| actions_generated | Legal tree actions produced; includes alternatives later recursively pruned; excludes separate rollout counter |
| action_evaluations | Exact recursive child returns; does not count every primitive schedule/one-ply evaluation; MCTS N/A |
| terminal_states | Exact includes cutoff/no-actions evaluations; MCTS increments on its terminal predicate at rollout end. Not a count of naturally ended real episodes |
| pruned_branches / pruning_count | Skipped immediate children / cutoff events; only Alpha-Beta |
| alpha_updates / beta_updates | Strict bound improvements, not scores of resource usefulness |
| iterations / rollouts | Completed MCTS cycles/evaluations; rollout length can be0 |
| tree_nodes / root_visits / child_visits | Actual created tree size/sample visits; mean is total/visits |
| branching_factor | actions_generated/max(1,nodes_expanded), a measured ratio, not a fixed theoretical b |
| rollout_actions_generated | Actual legal options generated during simulations, separate from expanded tree |
| chosen_action / final_utility in opening metrics | Actual search choice and backed-up or sampled value, not automatically final episode utility |
| requirements_served / hard errors | Effective accepted slots / emitted authoritative errors at the referenced state |
| execution_seconds | Recorded episode timing; use correct timer scope and disclose capture/limits |

`comparisonFacts` displays expanded-node reduction `(MM−AB)/MM×100` only for completed, matching-identity, identical actual-trajectory runs and nonzero MM denominator. Its direct pruning share is skipped immediate branches / generated AB tree actions; that is not a percentage of all possible descendants. `opening_exact_agreement` compares available completed opening decisions; a later episode limit is a separate issue.

**Which is better?** For small manageable trees requiring reproducible exact horizon decisions, Minimax is a clear baseline and Alpha-Beta often saves recursive work with suitable ordering. For large branching and approximate bounded sampling, MCTS can spend its iteration budget selectively, but may miss rare threats. Strict time constraints require measuring completion and outcome together; the current guard can interrupt a search before it publishes a new decision. No iterative-deepening “always return last completed depth” feature is implemented. More disruptions deepen the effective problem; no method changes the legal recovery window. Larger node counts/iterations are work, faster time may mean early limit/no-actions, and higher utility can reflect different inputs or budgets. None alone proves superiority.

## 12. Outcomes and statuses

| Layer | Actual code | Trigger | Interpretation |
|---|---|---|---|
| episode_outcomes | `COMPLETE_COVERAGE` | execute_one finished without its execution guard firing and final hard_violations == 0. | MAX preserved/restored coverage in this recorded bounded game; not a universal winning strategy. |
| episode_outcomes | `DISRUPTED_INCOMPLETE_COVERAGE` | No execution guard exit, and final hard_violations > 0. | The recorded endpoint has unmet demand. With a partial baseline this may include pre-existing unassigned requirements; inspect initial/final coverage rather than attributing all gaps to MIN. Not proof all possible recovery strategies fail. |
| episode_outcomes | `INCOMPLETE_EPISODE_LIMIT` | ExecutionLimit was caught in execute_one; this classification overrides endpoint coverage. | Inconclusive execution status, not MAX/MIN victory and not proof of infeasibility. |
| episode_terminations | `decision_complete` | mode == decision and no no-action or execution-limit override. | Only one move was committed; future attacks were not necessarily played. |
| episode_terminations | `disruption_budget_exhausted` | Episode terminal check finds ATTACKER to move with remaining == 0, or the 2*budget+1 move loop finishes normally. | A natural finite game endpoint; coverage must be read separately. |
| episode_terminations | `no_legal_action` | execute_one observes result.action is None with positive configured search depth. | A stop reason, not automatically resource exhaustion. Inspect legal targets, budget and coverage. |
| episode_terminations | `execution_limit` | ExecutionLimit raised by CachedGame.guard and caught by execution orchestration. | Timeout is inconclusive; interrupted-search work is N/A. Last committed frames are retained. |
| algorithm_statuses | `completed` | execute_one limit_hit is false. | Read final_outcome separately; completed can mean disrupted coverage. |
| algorithm_statuses | `limit_reached` | execute_one limit_hit is true. | Only committed transitions/completed-decision counters are known. |
| state_assessments | `SUCCESS` | Game.evaluate errors list is empty. | State feasibility, not a terminal/victory flag: MIN may still act. |
| state_assessments | `INCOMPLETE` | Game.evaluate errors list is nonempty. | This state can be temporary and repairable; it is not a solver proof. |
| job_states | `queued` | Lab3Jobs.submit creates the job before the worker starts. | No algorithm result or game outcome yet. |
| job_states | `running` | Lab3Jobs.run sets running before executing the experiment. | The stage identifies progress; do not infer final coverage. |
| job_states | `completed` | execute_experiment returns and results.json is saved. | Not a coverage claim. A contained algorithm can be limited or finish with unmet requirements. |
| job_states | `failed` | Worker exception, or server restart recovery sees a formerly queued/running record. | Execution failure, not a game-theoretic loss and not infeasibility proof. |
| search_stops | `horizon_cutoff` | Existing Game.terminal depth <= 0, without the independent budget terminal taking precedence in the display. | A search leaf, not an episode outcome or proof the game ended. |
| search_stops | `disruption_budget_exhausted` | ATTACKER to move with remaining == 0. | A genuine model terminal, independent of search horizon. |
| search_stops | `no_legal_actions` | Exact search actions list empty; MCTS may also encounter no legal targets. | Action exhaustion, not a separate RESOURCE_EXHAUSTED enum. |
| search_stops | `rollout_or_horizon_cutoff` | Rollout ends at min(remaining tree depth, configured rollout depth), without a budget terminal or no-actions break. | A sampled evaluation, not a guaranteed terminal outcome. |

Recording-only categories: `entered`, `backed_up`, `mcts_node`, `pruned` describe node evidence, not episode outcomes. Value kinds `state_evaluation`, `exact_horizon_value`, `upper_bound`, `lower_bound` and `sampled_mean` describe numeric evidence scope. Orchestration also labels exact opening evidence `exact_backed_up_horizon_utility` and MCTS `sampled_selected_child_mean`. A missing metric/null bound is not another victory or failure enum.

Keep layers separate. A worker can be `completed` while a contained method has `limit_reached`, and an algorithm can be `completed` with `DISRUPTED_INCOMPLETE_COVERAGE`. The latter may include pre-existing missing demand in partial baselines; read initial/final coverage and actual transitions before blaming MIN for every gap.

Lab 2 boundary statuses are also relevant: `solved`, `feasible_limit_reached`, `no_solution_under_policy`, `limit_reached`, MC `best_infeasible`; retained allocation `COMPLETE`, `PARTIAL`, `NO_ALLOCATION`, `TIMEOUT_WITH_PARTIAL`, `TIMEOUT_WITHOUT_ALLOCATION`, or failed job allocation metadata `ERROR`. Complete validation reports `PASS`, `FAIL` or `NO_COMPLETE_PLAN`; subset validation PASS does not waive missing mandatory coverage. The TIMEOUT family includes configured node/depth/local restart-step limits as documented, not only wall-clock timeout.

There is no implemented WIN/LOSS/DRAW category, utility victory threshold, RESOURCE_EXHAUSTED enum or timeout-infeasibility proof. A SUCCESS assessment may still be a nonterminal initial state. “No legal action” means no move in this bounded model at that decision, not that every physical unit in Dhaka disappeared. A complete-coverage example is the actual initial7/7 frame above; `test_reallocation_and_fixed_response` verifies full recovery with a spare eligible unit. That test is not presented as a stored city experiment ending in universal success.

## 13. Frontend, API and visual evidence

| Component | Responsibility / data |
|---|---|
| `lab3.jsx::Lab3Entry`, local `RoutedLab3Entry.launch` | Select validated saved Lab 2 solver result, POST snapshot; explicit `allow_partial:true` for retained subset |
| `Lab3Dashboard`, local `execute` | Load snapshot/history; send actual configuration; poll job/results; reject mismatched snapshot |
| `SpatialRelationships` | Resource→slot→incident cards, original coordinates, binary access, current effective unit and inspected candidate |
| `RoadPathComparison`, `usePath`, `RoadPathMap` | Separate verified geometric-path GET, initial/current comparison, actual frame/inspection, SVG zoom/pan; no search feedback |
| `SearchTree` | Real captured hierarchy, selection/details, expand/collapse, zoom, event navigation, pruned stubs and MCTS rollout evidence |
| `EpisodeTimeline` and `data.js::deltas` | Actual committed turns and lost/restored/reallocated slots, new outages, budget and utility |
| `PerformanceComparison`, `comparisonFacts` | Saved measured comparison bars and guarded derived percentages |
| `UnderstandingOutcomes` | Runtime catalog with exact final outcome/termination/execution/assessment/job distinctions |
| Existing replay/chart block in `lab3.jsx` | Frame state, previous/next/play/pause, effective plan table, served/utility lines and selected cursor |
| `store.jsx` / `api.js::request` | Shared Lab 2 context and fetch/error/timeout handling; Lab 3 has its own snapshot/job IDs |

### Frontend definition index

These signatures are read from the actual JavaScript function declarations. Props are the named inputs used by the component; hook state/effects control loading, replay and rendering. React calls components; button handlers call request, not search directly.

| File / line | Actual declaration |
|---|---|
| [frontend/src/lab3.jsx L17](frontend/src/lab3.jsx#L17) | `function Lab3Entry({data})` |
| [frontend/src/lab3.jsx L18](frontend/src/lab3.jsx#L18) | `function RoutedLab3Entry({data})` |
| [frontend/src/lab3.jsx L31](frontend/src/lab3.jsx#L31) | `function Lab3Dashboard()` |
| [frontend/src/lab3-visuals/search-tree.jsx L10](frontend/src/lab3-visuals/search-tree.jsx#L10) | `function SearchTree({search,algorithm,decisionLabel='Opening decision'})` |
| [frontend/src/lab3-visuals/episode.jsx L5](frontend/src/lab3-visuals/episode.jsx#L5) | `function EpisodeTimeline({run,frame,onSelect,total})` |
| [frontend/src/lab3-visuals/comparison.jsx L8](frontend/src/lab3-visuals/comparison.jsx#L8) | `function PerformanceComparison({result,total})` |
| [frontend/src/lab3-visuals/outcomes.jsx L5](frontend/src/lab3-visuals/outcomes.jsx#L5) | `function UnderstandingOutcomes({run,job})` |
| [frontend/src/lab3-visuals/spatial.jsx L19](frontend/src/lab3-visuals/spatial.jsx#L19) | `function SpatialRelationships({baseline,presentation,current,targets=[],experimentId,algorithm,replayTurn=0})` |
| [frontend/src/lab3-visuals/road-path.jsx L5](frontend/src/lab3-visuals/road-path.jsx#L5) | `function usePath(baseline,resource,requirement,experiment,algorithm,turn)` |
| [frontend/src/lab3-visuals/road-path.jsx L17](frontend/src/lab3-visuals/road-path.jsx#L17) | `function RoadPathMap({data,label,boundary})` |
| [frontend/src/lab3-visuals/road-path.jsx L42](frontend/src/lab3-visuals/road-path.jsx#L42) | `function RoadPathComparison({baseline,requirement,resource,current,experimentId,algorithm,replayTurn=0,boundary})` |
| [frontend/src/lab3-visuals/data.js L5](frontend/src/lab3-visuals/data.js#L5) | `function deltas(before,after)` |
| [frontend/src/lab3-visuals/data.js L16](frontend/src/lab3-visuals/data.js#L16) | `function comparisonFacts(result)` |
| [frontend/src/lab3-visuals/data.js L28](frontend/src/lab3-visuals/data.js#L28) | `function visibleTree(nodes,collapsed,limit=160)` |

Primary API calls:

| Method/path | Actual handler and response |
|---|---|
| POST `/api/lab3/snapshots` | local `freeze` → SnapshotStore.create; source_simulation_id, solver, optional allow_partial; frozen view |
| GET `/api/lab3/snapshots/{id}` | local `snapshot` → verified baseline/scenario |
| GET same + `/presentation` | read-only boundary/initial binary flags; no path in this endpoint |
| GET same + `/geometric-path` | separate geometric path/status for resource_id/requirement_id and optional experiment_id/algorithm/turn |
| GET `/api/lab3/outcomes` | catalog of implemented definitions |
| POST `/api/lab3/experiments` | validated ExperimentRequest → job submission, HTTP202; not a synchronous fake result |
| GET `/api/lab3/experiments` | bounded history, optional snapshot filter |
| GET `/api/lab3/experiments/{id}` | persistent job lifecycle/stage/error/config |
| GET same + `/results` | actual saved result only after worker completed; otherwise409 |

FastAPI validates UUIDs/types/ranges/unknown fields. The route translator maps missing files to404, overflow/full queue to429 and value/identity conflicts to409. Request validation can return422. Jobs allow at most four queued/running records and have one Lab 3 worker; comparison methods run sequentially on fresh equivalent games. Request-key idempotency prevents accidental duplicate submission. This is local-file persistence, not an SQL database or distributed job service.

`SearchEvidence` records actual recursion/expansion IDs, parent/action, state fingerprint, player/depth, observed evaluations, backed-up bounds or visits/means, events and bounded actual rollout samples. It consumes no RNG and generates no extra game transitions. Detailed mode caps nodes100/rollouts12; tree mode has configurable nodes and first30 retained rollout samples. Event caps and display caps are separate; hidden/collapsed evidence is not the same as uncaptured evidence. Legacy logs alone cannot reconstruct a real tree. Old runs without tree capture stay N/A, rather than receiving decorative nodes.

The road display is a recent observational enhancement: minimum-hop BFS over verified frozen open OSM edges, with actual geometry and no ETA/distance/cost optimization. Resource disable retains a grey physical path; pair denial can display game UNAVAILABLE alongside a physical AVAILABLE path. It must not be described as a route-aware utility or a physical road-closing adversarial action. Full details: [route guide](docs/LAB3_ROUTE_VISUALIZATION_GUIDE.md).

## 14. Testing and validation

Recorded verification logs show **211 backend tests passed** (`tmp/route_backend_final.txt`,130.309s), **75 frontend tests passed** (`tmp/route_frontend_final.txt`,67.10s), and production build passed (`tmp/route_build_final.txt`,1.18s) with a non-blocking >500kB bundle advisory. These logs were inspected; tests/build were **not rerun for this README-only task**, avoiding modifications to artifacts or experiment inputs.

| Test group | Evidence checked |
|---|---|
| `test_lab3_game.py` | Frozen state/branch isolation, actual actions, overlays, fixed schedules, feasibility dominance, terminal/final recovery, exact agreement/pruning, MCTS visits/UCB/seed, sequential behavior |
| `test_lab3_api.py` | Snapshot identity and tamper rejection, complete baseline compatibility, all-method identical starts, no source mutation, history/restart, limits/errors |
| `test_lab3_visualization.py` | Passive capture parity and game-call/RNG preservation, actual node/value/pruning/MCTS evidence, caps/catalog, presentation identity |
| `test_partial_allocation.py` | Four-solver subset validation, missing/invalid/timeout cases, immutable partial snapshot, eligible recovery, partial MIN targets, exact agreement/seed |
| `test_geometric_paths.py` | Actual OSM chains, missing mapping/data, disconnected/closed paths, resource outage versus roads, immutable observations and unchanged game choices |
| Phase1–5/DSCC/prepared/balanced/web tests | Existing CSP domain/constraint/solver/config/data/history contracts; normal and supplied generation; API preparation and comparison reuse |
| Frontend Lab3/visuals/partial/road-path tests | Submission/navigation, actual controls, frame updates, evidence details, guarded charts, status/error/missing-state rendering, subset handoff and path replay |

An agreement test checks more than “both returned an action”: it compares exact actions and backed-up utility at the same deterministic horizon, then verifies real pruning where the fixture supports it. MCTS tests verify legal moves, fixed-seed child visit distributions, root visit budget and most-visited choice. Passing tests are evidence, not a proof of arbitrary-scale correctness or universal performance.

Safety against invalid success comes from independent source revalidation, original domains/canonical schedules, `Game.apply` action membership, `materialize` effective acceptance, and authoritative complete `validate_plan`. `transition` is deliberately unchecked for already-generated search actions; callers must not bypass `apply` with arbitrary public input.

## 15. Viva question bank

Every question provides a short spoken answer, a deeper implementation point, a source reference and a possible challenge. Teaching hypotheticals are not claimed as stored experiment results.

### A. General project questions (1–15)



#### Q1. What is the project objective?

**Viva answer:** Compare allocation resilience under legal disruption.

**Deeper:** Lab 2 assigns resources; Lab 3 searches opposing continuations from an immutable allocation.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Does that guarantee city-wide recovery?



#### Q2. Why use adversarial search?

**Viva answer:** The defender must anticipate an opposing disruption choice.

**Deeper:** The same scalar utility is maximized at DEFENDER turns and minimized at ATTACKER turns.

**Source:** `emergency_lab/adversarial/game.py::Game.actions`. **Follow-up:** What if the opponent is not optimal?



#### Q3. What are the inputs?

**Viva answer:** A frozen snapshot plus bounded experiment settings.

**Deeper:** Request validation separates original scenario identity from search depth, candidate pool, budget and seed.

**Source:** `emergency_lab/adversarial/execution.py::ExperimentRequest`. **Follow-up:** Which input changes the game rather than recording?



#### Q4. What are the outputs?

**Viva answer:** Actions, actual episode frames, coverage, utility, evidence and counters.

**Deeper:** A chosen search continuation is hypothetical; timeline contains only committed legal transitions.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Is principal variation the executed episode?



#### Q5. How does Lab 3 reuse Lab 2?

**Viva answer:** It loads verified saved allocation inputs.

**Deeper:** Snapshot construction rechecks original domains, schedule, identity and complete or explicitly partial validation.

**Source:** `emergency_lab/adversarial/integration.py::SnapshotStore.create`. **Follow-up:** Why not simply trust the browser?



#### Q6. Why freeze the baseline?

**Viva answer:** To prevent accidental regeneration or mutation during comparison.

**Deeper:** Manifests and canonical fingerprints identify exact original inputs while each game owns a copy.

**Source:** `emergency_lab/adversarial/integration.py::SnapshotStore.read`. **Follow-up:** Is a hash a signed security guarantee?



#### Q7. Why is this more than a resource database?

**Viva answer:** It makes constrained and adversarial decisions.

**Deeper:** The legal-action generator, transitions and opposing lookahead change effective allocation under disruptions.

**Source:** `emergency_lab/adversarial/game.py::Game.actions`. **Follow-up:** What decision does the search actually return?



#### Q8. Who are MAX and MIN?

**Viva answer:** MAX coordinates coverage; MIN disrupts it.

**Deeper:** Their names are UI labels for DEFENDER and ATTACKER strings in State.

**Source:** `emergency_lab/adversarial/game.py::State`. **Follow-up:** Can both players use the same search method?



#### Q9. Is the game realistic?

**Viva answer:** It is an explicitly bounded educational simulation.

**Deeper:** It lacks live movement, hidden information and road-travel deadlines; disruptions are model actions.

**Source:** `emergency_lab/adversarial/game.py::Game`. **Follow-up:** What assumption most limits recovery?



#### Q10. Is the map the AI problem?

**Viva answer:** No; allocation disruption and recovery are the decision problem.

**Deeper:** Geometric paths are read-only presentation and cannot affect legality, utility or search.

**Source:** `emergency_lab/adversarial/geometric_paths.py::GeometricPathViews.view`. **Follow-up:** Why keep binary access separate?



#### Q11. What is an incident versus a slot?

**Viva answer:** An incident can require several independent mandatory units.

**Deeper:** E024_FIRE_BRIGADE_1 and E024_AMBULANCE_1 belong to one incident but remain separate choices.

**Source:** `emergency_lab/adversarial/game.py::Game.__init__`. **Follow-up:** Can one unit satisfy both at once?



#### Q12. What does resource reuse mean?

**Viva answer:** One unit may serve nonoverlapping incidents sequentially.

**Deeper:** The shared scheduler checks departure after prior completion and accessibility from prior service location.

**Source:** `emergency_lab/adversarial/game.py::Game.materialize`. **Follow-up:** Why can disabling one unit lose seven slots?



#### Q13. Can a partial allocation start Lab 3?

**Viva answer:** Yes, with explicit independent subset validation.

**Deeper:** Missing slots remain missing; construction must still materialize every retained assignment correctly.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Does partial validation mean complete coverage?



#### Q14. What is outside the implemented action set?

**Viva answer:** Re-enabling units, arbitrary road edits and unrestricted recovery.

**Deeper:** Only PASS, ASSIGN, DISABLE_RESOURCE and BLOCK_ACCESS are implemented; do not invent restoration actions.

**Source:** `emergency_lab/adversarial/game.py::Game.transition`. **Follow-up:** How would a road-closing action differ?



#### Q15. What is the main contribution you can defend?

**Viva answer:** A shared validated allocation game and honest algorithm evidence.

**Deeper:** Frozen comparisons, effective coverage, bounded traces and replay make behavior inspectable without fabricating results.

**Source:** `emergency_lab/adversarial/evidence.py::SearchEvidence`. **Follow-up:** Which evidence establishes actual pruning?



### B. Theory and formulation (16–30)



#### Q16. What is a game tree?

**Viva answer:** States connected by legal action edges.

**Deeper:** Exact search recursively generates hypothetical children; only selected moves later enter the committed timeline.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Are sampled rollouts expanded nodes?



#### Q17. What does two-player zero-sum mean here?

**Viva answer:** The players prefer opposite directions of one utility.

**Deeper:** MIN minimizes the defender value rather than maintaining an independently optimized reward function.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Would two unrelated rewards still be Minimax?



#### Q18. What is perfect information?

**Viva answer:** The modeled state and legal actions are available to both searches.

**Deeper:** No hidden incidents or probabilistic observations are represented by State.

**Source:** `emergency_lab/adversarial/game.py::State`. **Follow-up:** Would MCTS randomness imply hidden information?



#### Q19. What is a deterministic transition?

**Viva answer:** The same state and legal action produce the same successor.

**Deeper:** Seeded randomness selects explored actions, not a stochastic outcome inside transition.

**Source:** `emergency_lab/adversarial/game.py::Game.transition`. **Follow-up:** Where does randomness actually enter?



#### Q20. What is a terminal state?

**Viva answer:** A state where the modeled continuation is finished.

**Deeper:** Game.terminal also includes the depth cutoff, so the recorder distinguishes natural budget termination from horizon evaluation.

**Source:** `emergency_lab/adversarial/game.py::Game.terminal`. **Follow-up:** Why is cutoff not victory?



#### Q21. What is a heuristic evaluation?

**Viva answer:** An assessment of a bounded nonterminal future state.

**Deeper:** The utility is used at depth limits as well as natural ends; it is not a proof beyond the horizon.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Could deeper search change the decision?



#### Q22. What is branching factor?

**Viva answer:** The number of legal alternatives at a state.

**Deeper:** It varies with selected slots, candidate resources, effective assignments and remaining disruption budget.

**Source:** `emergency_lab/adversarial/game.py::Game.actions`. **Follow-up:** Does the displayed average equal every node's branching?



#### Q23. What is search depth?

**Viva answer:** Remaining individual player moves in a decision tree.

**Deeper:** Depth three can cover MAX, MIN, MAX; it is not three full rounds.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** How long is the actual episode?



#### Q24. What is a strategy versus a move?

**Viva answer:** A move is one action; a strategy describes contingent decisions.

**Deeper:** The integrated system returns one action and replans, rather than storing a complete solved policy.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Is this full-game optimality?



#### Q25. Why does the opponent minimize?

**Viva answer:** It models the defender's least favorable continuation.

**Deeper:** A shared MAX utility makes the minimizing choice an adversarial rather than cooperative response.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** What if both maximize?



#### Q26. What is a principal variation?

**Viva answer:** The selected hypothetical exact-search continuation.

**Deeper:** It follows returned leaf history or recorded selected-child links, not all explored branches.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Why is MCTS PV None?



#### Q27. What is receding-horizon control?

**Viva answer:** Re-search from the new actual state each turn.

**Deeper:** Each player uses the selected method with the same configured depth after the prior move is committed.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Does the old predicted continuation have to occur?



#### Q28. Why separate legality and evaluation?

**Viva answer:** Illegal allocations must not be accepted because they look cheap.

**Deeper:** Shared feasibility filters actions; evaluation then measures effective hard coverage and bounded quality.

**Source:** `emergency_lab/adversarial/game.py::Game.actions`. **Follow-up:** Can a requested binding still become ineffective?



#### Q29. Is more depth always better?

**Viva answer:** Not under finite computation and restricted action scope.

**Deeper:** It can expose later threats but increases work and cannot add forbidden background recovery actions.

**Source:** `emergency_lab/adversarial/execution.py::ExperimentRequest`. **Follow-up:** What happens when the guard fires?



#### Q30. What does optimal mean in depth-limited search?

**Viva answer:** Best opposing-play value within that horizon and legal move set.

**Deeper:** It does not establish globally optimal resource allocation or a real-world winning policy.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** What conditions invalidate exact-method agreement?



### C. Minimax (31–45)



#### Q31. Where is Minimax implemented?

**Viva answer:** In local exact inside search, not a separate minimax function.

**Deeper:** The non-MCTS dispatch invokes the same recursive function used by Alpha-Beta.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Which flag activates pruning?



#### Q32. Why use recursion?

**Viva answer:** Each child is the same decision problem with one fewer move.

**Deeper:** The call returns value, root-of-subtree action, selected leaf and evidence identity.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Why ignore the returned child action at its parent?



#### Q33. What are Minimax's base cases?

**Viva answer:** Terminal/cutoff predicate or an empty legal-action list.

**Deeper:** Both evaluate the current state and return no further action at that subtree.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Are both naturally terminal games?



#### Q34. How does MAX select?

**Viva answer:** Retain the largest returned child utility.

**Deeper:** The code starts at negative infinity and replaces the incumbent only on strict improvement after the first child.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** What happens with equal utilities?



#### Q35. How does MIN select?

**Viva answer:** Retain the smallest returned child utility.

**Deeper:** Positive infinity initializes its incumbent; lower defender utility is preferred.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Does MIN need a different evaluation function?



#### Q36. How are exact-search ties handled?

**Viva answer:** The first equally valued ordered action remains selected.

**Deeper:** Strict greater/less comparisons preserve the stable immediate-utility then Action ordering.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Could a different ordering change a tied action?



#### Q37. What is backed-up value?

**Viva answer:** A child result propagated through MAX or MIN choices.

**Deeper:** It can differ from direct evaluation of the root and represents hypothetical horizon play.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Why can immediate and future utility differ?



#### Q38. How is the chosen action applied?

**Viva answer:** execute_one passes only that action to Game.apply.

**Deeper:** The returned leaf supplies evidence, not permission to commit all predicted moves at once.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Why replan instead of follow old PV blindly?



#### Q39. What is Minimax time complexity?

**Viva answer:** Textbook O(b^d) under constant-cost operations.

**Deeper:** Here schedule legality, state evaluation and ordering add substantial costs, and branching varies.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** What if b doubles at fixed depth?



#### Q40. What is its space complexity?

**Viva answer:** DFS uses stack and sibling lists, conventionally O(bd).

**Deeper:** Actual memory also includes per-state caches, histories and optional tree evidence; O(d) alone is misleading.

**Source:** `emergency_lab/adversarial/execution.py::CachedGame`. **Follow-up:** Can recording more nodes increase memory without deeper search?



#### Q41. Why assume an optimal opponent?

**Viva answer:** To protect against its most damaging modeled legal response.

**Deeper:** This is a conservative decision assumption, not a prediction that real attackers behave exactly so.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Could that encourage cautious PASS decisions?



#### Q42. What happens at depth zero?

**Viva answer:** Core exact search evaluates the root and returns no action.

**Deeper:** Direct SearchConfig permits zero; the integrated request requires depth at least one.

**Source:** `emergency_lab/adversarial/game.py::SearchConfig.__post_init__`. **Follow-up:** Why might a core test accept a value rejected by API?



#### Q43. How is a time limit checked?

**Viva answer:** CachedGame guards game operations against the episode deadline.

**Deeper:** The recursive function itself has no independent hard-kill timer or iterative-deepening fallback.

**Source:** `emergency_lab/adversarial/execution.py::CachedGame.guard`. **Follow-up:** Can a long operation slightly overrun it?



#### Q44. Does Minimax optimize operational cost globally?

**Viva answer:** No; cost is one bounded term in state utility.

**Deeper:** The search is depth- and move-set-limited and does not enumerate all city allocation plans.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Why not report a global optimum?



#### Q45. What is Minimax's main weakness here?

**Viva answer:** Broad trees and expensive shared schedule evaluation.

**Deeper:** It may time out before a new committed action, even when simpler horizons would finish.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Would increasing only trace limits solve that?



### D. Alpha-Beta pruning (46–60)



#### Q46. Where is Alpha-Beta implemented?

**Viva answer:** In conditional bound-update blocks of local exact.

**Deeper:** The same legal actions, recursion and utility are retained; bounds change exploration, not game rules.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Why not duplicate the whole search?



#### Q47. What is alpha?

**Viva answer:** MAX's established lower alternative bound along this search context.

**Deeper:** At a MAX node the code raises it when best improves; it starts at negative infinity.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Is alpha always the true root value?



#### Q48. What is beta?

**Viva answer:** MIN's established upper alternative bound in context.

**Deeper:** At a MIN node it falls when best is smaller; it starts at positive infinity.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Why can child values be bounds rather than exact?



#### Q49. What is the pruning condition?

**Viva answer:** alpha greater than or equal to beta with remaining siblings.

**Deeper:** The code records skipped immediate actions, creates unvisited evidence stubs and breaks the sibling loop.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Why check that another sibling remains?



#### Q50. Why does pruning preserve the root decision?

**Viva answer:** The omitted alternatives cannot improve an ancestor's established choice.

**Deeper:** This relies on matching deterministic legal actions, evaluation and completed horizon search.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** What if utility changes during search?



#### Q51. What is the best-case complexity?

**Viva answer:** Approximately O(b^(d/2)) with ideal ordering in standard theory.

**Deeper:** The actual scheduler and eager one-ply ordering add costs; this bound is not a measured project guarantee.

**Source:** `emergency_lab/adversarial/game.py::Game.ordered`. **Follow-up:** What if move ordering is poor?



#### Q52. What is the worst case?

**Viva answer:** O(b^d), with little or no useful pruning.

**Deeper:** Additional bounds bookkeeping can make a real run slower than Minimax despite equivalent decisions.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Did that happen in saved data?



#### Q53. Why does move ordering help?

**Viva answer:** Good early children establish tighter bounds sooner.

**Deeper:** Game.ordered evaluates one-ply utility, descending at MAX and ascending at MIN, then stable action order.

**Source:** `emergency_lab/adversarial/game.py::Game.ordered`. **Follow-up:** Does it remove actions from the legal set?



#### Q54. Does pruning avoid every evaluation of a skipped move?

**Viva answer:** No; one-ply ordering already evaluates generated child states.

**Deeper:** Pruning skips deeper recursive exploration, while immediate ordering costs may already have been paid.

**Source:** `emergency_lab/adversarial/game.py::Game.ordered`. **Follow-up:** Why can evaluation overhead dominate saved nodes?



#### Q55. What does pruned_branches count?

**Viva answer:** Remaining immediate child actions skipped at cutoffs.

**Deeper:** It is not the number of all descendant states that would have existed.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** How does pruning_count differ?



#### Q56. What does pruning_count count?

**Viva answer:** The number of cutoff events.

**Deeper:** One cutoff can skip several immediate children, so it need not equal pruned_branches.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** How are skipped branches shown without fake utility?



#### Q57. How are pruned branches visualized?

**Viva answer:** As explicit unvisited action stubs with no evaluated state.

**Deeper:** SearchEvidence records actual pruning events and bounds; unknown descendant trees are not reconstructed.

**Source:** `emergency_lab/adversarial/evidence.py::SearchEvidence.node`. **Follow-up:** Could an old summary trace reconstruct the same tree?



#### Q58. Does Alpha-Beta always choose the same move as Minimax?

**Viva answer:** Under matching completed deterministic settings and tie rules, it should.

**Deeper:** Different limits, horizons or move sets cannot be compared as an equivalence test.

**Source:** `emergency_lab/adversarial/execution.py::execute_experiment`. **Follow-up:** What if both values tie but ordering differs?



#### Q59. Why can pruning be zero?

**Viva answer:** Bounds never cross before relevant sibling lists are exhausted.

**Deeper:** A shallow or narrowly branching tree and its ordering can leave no skippable alternatives.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Is zero pruning evidence of a bug?



#### Q60. What is a fail-soft value?

**Viva answer:** A returned best value can lie outside the incoming window.

**Deeper:** The recorder labels such internal results upper/lower bounds; it does not falsely call every node exact.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Why is the root with infinite bounds different?



### E. MCTS in detail (61–85)



#### Q61. Why is MCTS sampling-based?

**Viva answer:** It estimates actions using a finite set of simulated continuations.

**Deeper:** It does not exhaustively minimize/maximize every horizon leaf as the exact method does.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Can finite samples miss a rare damaging action?



#### Q62. What are its four stages?

**Viva answer:** Selection, expansion, simulation and backpropagation.

**Deeper:** They are inline blocks of search, not four separately named functions in this repository.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Where exactly is UCB called?



#### Q63. What does Node store?

**Viva answer:** State/depth/parent/action, children, untried moves, visits and total.

**Deeper:** Its mutable statistics coexist with immutable State objects; the optional evidence ID links visualization.

**Source:** `emergency_lab/adversarial/search.py::Node`. **Follow-up:** Why is Node not frozen like State?



#### Q64. How does selection work?

**Viva answer:** Descend through fully expanded children using maximum UCB.

**Deeper:** Legal actions are initialized once when untried is None; expansion interrupts selection when options remain.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** What if a node has no legal children?



#### Q65. How is expansion selected?

**Viva answer:** Randomly pop an index from the remaining untried actions.

**Deeper:** It is not necessarily the first one-ply-ordered move; RNG determines expansion order.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** How many new children can one iteration add?



#### Q66. What is a rollout?

**Viva answer:** A sampled legal continuation from the selected node.

**Deeper:** It uses rng.choice on Game.actions, not a second CSP solver or the chosen principal variation.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Can a rollout have zero moves?



#### Q67. How long is a rollout?

**Viva answer:** At most min(node.depth, rollout_depth) additional moves.

**Deeper:** Budget termination or no legal action can stop it sooner; evaluate still produces its reward.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Can rollout depth exceed remaining tree depth?



#### Q68. What gets backpropagated?

**Viva answer:** The same sampled defender utility up every ancestor.

**Deeper:** Each visited node increments visits and total without alternating reward signs.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** How does MIN then seek harmful outcomes?



#### Q69. What is the actual UCB formula?

**Viva answer:** Signed mean plus C times square root of log(parent visits)/child visits.

**Deeper:** The sign comes from the parent player; zero-visit children return positive infinity.

**Source:** `emergency_lab/adversarial/search.py::ucb`. **Follow-up:** Why use the parent's player rather than child's?



#### Q70. What does mean reward represent?

**Viva answer:** total divided by visits at that node.

**Deeper:** It estimates sampled MAX utility; it is not the realized endpoint or a proven minimax guarantee.

**Source:** `emergency_lab/adversarial/search.py::Node`. **Follow-up:** Can a high-mean low-visit child lose final selection?



#### Q71. What does C control?

**Viva answer:** The exploration weight relative to sampled exploitation.

**Deeper:** Larger values encourage less-visited branches but do not change legal actions or utility weights.

**Source:** `emergency_lab/adversarial/search.py::ucb`. **Follow-up:** What happens at C zero?



#### Q72. What if C is zero?

**Viva answer:** UCB selection uses only signed sampled mean for visited children.

**Deeper:** Expansion and rollout remain randomized, so this is not deterministic Minimax.

**Source:** `emergency_lab/adversarial/search.py::ucb`. **Follow-up:** Are unvisited children still infinitely preferred?



#### Q73. Why give unvisited children infinity?

**Viva answer:** To prioritize sampling unexplored available choices during UCB selection.

**Deeper:** The explicit zero-visit branch avoids division by zero and implements exploration priority.

**Source:** `emergency_lab/adversarial/search.py::ucb`. **Follow-up:** Does infinity become a JSON reward value?



#### Q74. How are nonfinite bounds represented in evidence?

**Viva answer:** The recorder converts nonfinite numeric values to null.

**Deeper:** The UI explains null alpha/beta as infinite bounds, rather than inventing finite magnitudes.

**Source:** `emergency_lab/adversarial/evidence.py::finite`. **Follow-up:** Is null necessarily a failed search?



#### Q75. Which child is finally chosen?

**Viva answer:** The most-visited root child.

**Deeper:** Python max preserves first creation-order ties; highest sample mean is not the final selection rule.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Why might visits and means disagree?



#### Q76. What is an iteration versus rollout?

**Viva answer:** One iteration performs one rollout and backup cycle here.

**Deeper:** The rollout may be zero-length, so the same count does not specify simulated action count.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Why keep rollout_actions_generated separately?



#### Q77. How do visits differ from expanded nodes?

**Viva answer:** Visits count samples passing through; expansion records action-list initialization.

**Deeper:** A node can be revisited many times without creating another node or regenerating its tree action list.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** What does tree_nodes add to the picture?



#### Q78. What is tree_nodes?

**Viva answer:** Root plus actual created child Nodes.

**Deeper:** It need not equal iteration count because later iterations can revisit existing descendants.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** What if the root is terminal?



#### Q79. Why is the seed important?

**Viva answer:** It reproduces random expansion and rollout choices under equal conditions.

**Deeper:** Random is instantiated per search call, while different states and time limits still affect outcomes.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Is the scenario seed the same control?



#### Q80. Can MCTS choose a different opening action?

**Viva answer:** Yes; finite sampling and most-visits choice differ from exact minimax backup.

**Deeper:** The same eventual coverage does not prove its sampled opening value equals an exact horizon value.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** What do the saved tables show?



#### Q81. Do more iterations guarantee a better move?

**Viva answer:** No finite-run monotonic improvement is guaranteed.

**Deeper:** More samples can reduce uncertainty but exploration, rare threats and tie behavior can still change selection.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** How would you evaluate quality across seeds fairly?



#### Q82. Why use MCTS on large branching spaces?

**Viva answer:** It allocates samples selectively rather than fully expanding every branch.

**Deeper:** The project's legality/one-ply ordering costs still apply, so it is not universally cheap.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** What if action generation itself dominates runtime?



#### Q83. Does MCTS evaluate a different utility?

**Viva answer:** No; every sampled endpoint uses Game.evaluate.

**Deeper:** Its value interpretation differs because it averages samples rather than backing up exhaustive opposing extrema.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Why reverse the selection sign at MIN?



#### Q84. Does MCTS return a principal variation?

**Viva answer:** No guaranteed exact continuation is reported for it.

**Deeper:** The returned evaluated_state is the immediate selected child; actual rollout samples are separate evidence.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Why not present a rollout as an executed episode?



#### Q85. What if MCTS gets only one iteration?

**Viva answer:** It may expand and sample only one root alternative.

**Deeper:** The chosen action is legal but evidence is extremely limited and should not be called optimal.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** What might another search seed change?



### F. Source, integration and implementation (86–105)



#### Q86. Where is the immutable state defined?

**Viva answer:** State is a frozen dataclass in adversarial/game.py.

**Deeper:** Bindings/history use tuples and outage sets use frozensets so states can be cache keys.

**Source:** `emergency_lab/adversarial/game.py::State`. **Follow-up:** Does its history affect cache identity?



#### Q87. Where are candidate pools created?

**Viva answer:** make_game combines original domains with the baseline-unit inclusion rule.

**Deeper:** Stable-ID truncation is an experimental action bound, not quality or route ranking.

**Source:** `emergency_lab/adversarial/execution.py::make_game`. **Follow-up:** What happens if the baseline slot is unassigned?



#### Q88. Where is action legality enforced?

**Viva answer:** Game.actions generates options and Game.apply checks membership.

**Deeper:** Search uses unchecked transition only for actions already generated within its modeled branch.

**Source:** `emergency_lab/adversarial/game.py::Game.apply`. **Follow-up:** Is transition safe for arbitrary API input?



#### Q89. Where does resource disabling happen?

**Viva answer:** The DISABLE_RESOURCE branch of Game.transition adds a disabled ID.

**Deeper:** Game.environment then replaces enabled Resource records for branch-local feasibility checking.

**Source:** `emergency_lab/adversarial/game.py::Game.environment`. **Follow-up:** Are saved source resources mutated?



#### Q90. Where is accessibility denial applied?

**Viva answer:** Overlay.check rejects a blocked resource/incident pair.

**Deeper:** IncidentAccess.for_incident chooses the correct overlay so equal node locations do not conflate different incidents.

**Source:** `emergency_lab/adversarial/game.py::Overlay.check`. **Follow-up:** Why is incident ID needed beyond road node?



#### Q91. Where does actual validation occur?

**Viva answer:** Game.evaluate calls the authoritative complete-plan validator after materialization.

**Deeper:** The same scheduling primitives enforce compatibility, capabilities, availability, deadlines and nonoverlap.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Can the materializer quietly count an invalid binding?



#### Q92. How is a snapshot verified?

**Viva answer:** SnapshotStore.read checks manifest file hashes and canonical fingerprint.

**Deeper:** create separately revalidates original allocation/domain/schedule identity before freezing.

**Source:** `emergency_lab/adversarial/integration.py::SnapshotStore.read`. **Follow-up:** What happens if the current OSM cache differs?



#### Q93. How are partial snapshots allowed?

**Viva answer:** Snapshot creation requires explicit allow_partial and a nonempty validated subset.

**Deeper:** It checks actual counts, missing-slot partition and canonical schedule rather than trusting labels.

**Source:** `emergency_lab/adversarial/integration.py::SnapshotStore.create`. **Follow-up:** Can zero coverage launch a normal episode?



#### Q94. Which function constructs the real episode?

**Viva answer:** execute_one initializes, searches, applies, records and evaluates one method.

**Deeper:** execute_experiment creates equivalent method runs and compares their initial fingerprints/openings.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Do all methods share a mutable game object?



#### Q95. How are comparisons orchestrated?

**Viva answer:** execute_experiment calls execute_one separately for each requested method.

**Deeper:** Each make_game creates a fresh game from the same snapshot and explicit pools/settings.

**Source:** `emergency_lab/adversarial/execution.py::execute_experiment`. **Follow-up:** What fairness information is saved?



#### Q96. Where are Lab 3 results stored?

**Viva answer:** Separate snapshot and experiment folders under output/lab3 by default.

**Deeper:** Jobs persist status.json and results.json without overwriting Lab 2 histories.

**Source:** `emergency_lab/adversarial/jobs.py::Lab3Jobs.run`. **Follow-up:** What does restarting the worker do to unfinished jobs?



#### Q97. How does the frontend submit an experiment?

**Viva answer:** Lab3Dashboard's local execute sends a validated JSON request to the experiments endpoint.

**Deeper:** The API returns a queued job; polling later obtains actual saved results.

**Source:** `emergency_lab/adversarial/execution.py::ExperimentRequest`. **Follow-up:** Why not render success immediately after POST?



#### Q98. How are dataclasses serialized?

**Viva answer:** plain uses JSON conversion with json_default support for records, sets and datetimes.

**Deeper:** Canonical serialization sorts identities and rejects NaN; unknown infinity bounds are separately normalized for evidence.

**Source:** `emergency_lab/final_data.py::plain; emergency_lab/serialization.py::json_default, canonical, fingerprint`. **Follow-up:** Are source field names recreated manually by the UI?



#### Q99. Where are process traces recorded?

**Viva answer:** SearchEvidence methods record actual nodes, events and sampled rollouts.

**Deeper:** Legacy event recording is separate; neither is permission to reconstruct unknown descendants.

**Source:** `emergency_lab/adversarial/evidence.py::SearchEvidence`. **Follow-up:** How is capture truncation communicated?



#### Q100. How are exact selected paths visualized?

**Viva answer:** finish follows the recorder's actual selected-child IDs.

**Deeper:** It marks a principal variation only through captured evidence; missing descendants remain missing.

**Source:** `emergency_lab/adversarial/evidence.py::SearchEvidence.finish`. **Follow-up:** Does a pruned stub belong to an evaluated PV?



#### Q101. How are MCTS traces visualized?

**Viva answer:** Actual tree visits/means, selection events and bounded rollout samples are shown.

**Deeper:** Expanded nodes and sampled simulation paths are kept distinct in the UI.

**Source:** `emergency_lab/adversarial/evidence.py::SearchEvidence.rollout`. **Follow-up:** Why can final visits differ from a past UCB event?



#### Q102. Where does the time guard live?

**Viva answer:** CachedGame.guard checks a per-method episode deadline.

**Deeper:** Its materialize/evaluate/actions overrides guard even cache hits, then reuse pure cached values.

**Source:** `emergency_lab/adversarial/execution.py::CachedGame.guard`. **Follow-up:** Does memoization eliminate guard checks?



#### Q103. Is there a transposition-value table?

**Viva answer:** No backed-up minimax subtree-value table is implemented.

**Deeper:** CachedGame stores assessments/actions/plans keyed by whole State, including history.

**Source:** `emergency_lab/adversarial/execution.py::CachedGame`. **Follow-up:** Could different histories reduce cache sharing?



#### Q104. How does replay know which state to show?

**Viva answer:** The dashboard selects an actual saved timeline frame.

**Deeper:** Graphical state, allocations, chart cursor and per-decision evidence follow that index rather than rerunning search.

**Source:** `emergency_lab/adversarial/execution.py::state_view`. **Follow-up:** What happens if an episode has fewer committed turns?



#### Q105. Where is road geometry calculated?

**Viva answer:** Only in the separate observational geometric_paths service.

**Deeper:** It uses verified open directed OSM edges and saved frames, not a new game mechanic.

**Source:** `emergency_lab/adversarial/geometric_paths.py::road_path`. **Follow-up:** Can it override BLOCK_ACCESS?



### G. Results and interpretation (106–120)



#### Q106. Which algorithm performed best?

**Viva answer:** It depends on the measured task, limits and required decision accuracy.

**Deeper:** Normal example favors Alpha-Beta runtime; Balanced example has zero pruning and Minimax is faster.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Why not name one universal winner?



#### Q107. Why did exact methods agree?

**Viva answer:** They searched the same deterministic horizon and move set.

**Deeper:** Opening agreement compares actual chosen_action and final_utility; later execution status remains separate.

**Source:** `emergency_lab/adversarial/execution.py::execute_experiment`. **Follow-up:** Can equal opening decisions lead to different later outcomes?



#### Q108. Why was Alpha-Beta slower in Balanced?

**Viva answer:** It pruned no branches in that recorded example.

**Deeper:** The same expanded count plus bounds/bookkeeping and runtime variability can cost more elapsed time.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Does that invalidate its mathematical correctness?



#### Q109. Why are MCTS opening and final values different?

**Viva answer:** The opening value is a sampled mean; final utility evaluates committed play.

**Deeper:** A finite sample estimate is not the exact opponent minimum or the realized terminal episode state.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Can the same opening action have different reported value kinds?



#### Q110. What does incomplete coverage mean?

**Viva answer:** Some original mandatory slots are not effectively served.

**Deeper:** Read retained baseline gaps, current outages, eligible recovery window and actual errors before diagnosing the cause.

**Source:** `emergency_lab/adversarial/game.py::Game.materialize`. **Follow-up:** Does it prove no unrestricted recovery exists?



#### Q111. Why can the job be completed but coverage incomplete?

**Viva answer:** The execution lifecycle finished, not necessarily all emergency requirements.

**Deeper:** Outcome and authoritative state errors are separate recorded fields.

**Source:** `emergency_lab/adversarial/jobs.py::Lab3Jobs.run`. **Follow-up:** Can a completed job contain a limited method?



#### Q112. How is success determined for a game state?

**Viva answer:** An empty authoritative validation error list gives SUCCESS.

**Deeper:** That state can be initial/nonterminal; MIN may still legally disrupt it later.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Is SUCCESS a victory enum?



#### Q113. What does negative utility mean?

**Viva answer:** A lower defender-perspective value, usually reflecting missing/error demand.

**Deeper:** The code implements no negative-value threshold that declares a win or loss.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Could PASS be best despite a negative backed-up value?



#### Q114. How should algorithms be compared fairly?

**Viva answer:** Use the same frozen identity, state, move set, utility and meaningful budgets.

**Deeper:** Disclose horizon, MCTS iterations/seed, guard and capture; do not equate iterations with expanded exact nodes.

**Source:** `emergency_lab/adversarial/execution.py::execute_experiment`. **Follow-up:** How would you study stochastic variability?



#### Q115. What is expanded-node reduction?

**Viva answer:** Percentage (Minimax expanded minus Alpha-Beta expanded) divided by Minimax expanded.

**Deeper:** The frontend guards this derived metric by completion, matching initial fingerprints and identical actual trajectories.

**Source:** `frontend/src/lab3-visuals/data.js::comparisonFacts`. **Follow-up:** Why is its denominator required nonzero?



#### Q116. What does a faster limited run prove?

**Viva answer:** Only that it stopped sooner under its actual exit conditions.

**Deeper:** It is censored execution time, not a completed-solution speed advantage or proof of quality.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** What work may be missing from aggregate counters?



#### Q117. Why do nearly all ordinary Lab 3 runs look incomplete?

**Viva answer:** Observed unit outages damage background demand outside bounded recovery windows.

**Deeper:** The saved34-to27 episode loses seven ambulance slots outside the selected E024 slots.

**Source:** `emergency_lab/adversarial/game.py::Game.actions`. **Follow-up:** Would more depth alone allow editing those slots?



#### Q118. Does Balanced guarantee complete adversarial recovery?

**Viva answer:** No; supplied baseline feasibility is not resilience against persistent unit disruption.

**Deeper:** Even initially complete supplied examples lose coverage when bounded recovery cannot replace damaged services.

**Source:** `emergency_lab/adversarial/game.py::Game.materialize`. **Follow-up:** Does more supply automatically enter the truncated candidate pool?



#### Q119. What makes a partial score valid?

**Viva answer:** Every retained assignment passes original applicable constraints and subset validation.

**Deeper:** An invalid complete candidate state's populated IDs cannot be counted as valid served requirements.

**Source:** `emergency_lab/partial_allocation.py::validate_partial_plan; emergency_lab/adversarial/game.py::Game.materialize`. **Follow-up:** Why keep best_state separate from allocation?



#### Q120. What do the historical results not establish?

**Viva answer:** Universal superiority, broad statistical significance or unlimited recovery optimality.

**Deeper:** The reported comparisons are specific frozen snapshots and mostly single MCTS seeds with bounded settings.

**Source:** `emergency_lab/adversarial/execution.py::execute_experiment`. **Follow-up:** What additional experiment design would strengthen claims?



### H. Challenging follow-ups and proposed extensions (121–140)



#### Q121. What if both MAX and MIN maximize?

**Viva answer:** That would model cooperation, not the implemented adversarial objective.

**Deeper:** Exact-node choice and UCB exploitation sign currently encode opposite preferences over the same utility.

**Source:** `emergency_lab/adversarial/search.py::ucb`. **Follow-up:** Would backpropagating negative rewards repair both changes automatically?



#### Q122. What if the branching factor doubles?

**Viva answer:** Full-width depth-d exploration can grow by roughly2^d under textbook assumptions.

**Deeper:** Actual legality costs, pruning and caches change measured scaling, so profile the real implementation.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Would MCTS automatically inspect twice as many actions?



#### Q123. What if depth is increased substantially?

**Viva answer:** Exact work and cache/evidence memory may rise rapidly.

**Deeper:** Lookahead remains bounded to the same selected legal slots/pools and the cooperative guard may interrupt it.

**Source:** `emergency_lab/adversarial/execution.py::ExperimentRequest`. **Follow-up:** What would iterative deepening add that is not present now?



#### Q124. What if MIN has more budget?

**Viva answer:** There are more possible persistent disruptions and permitted alternating rounds.

**Deeper:** The full episode allows at most2B+1 moves, but a fixed search depth may not see every future attack.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Can the horizon be shorter than the natural game?



#### Q125. What if all candidates are unavailable?

**Viva answer:** MAX may only pass, and its selected missing slots stay unserved.

**Deeper:** MIN can have no legal effective/feasible target; no_legal_action is not proof all physical inventory vanished.

**Source:** `emergency_lab/adversarial/game.py::Game.actions`. **Follow-up:** How is this distinct from resource exhaustion as an enum?



#### Q126. What if all evaluated actions tie?

**Viva answer:** Exact search keeps the first deterministic ordered action.

**Deeper:** MCTS uses its actual UCB/visit creation-order ties; random expansion makes that order seed-dependent.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Is it correct to claim all ties are randomly broken?



#### Q127. What if C is extremely high?

**Viva answer:** Exploration can dominate sampled exploitation.

**Deeper:** Within API bounds it may spend more samples on poorly estimated alternatives; no utility/legality weight changes.

**Source:** `emergency_lab/adversarial/search.py::ucb`. **Follow-up:** Would infinite C be a valid API request?



#### Q128. What if the random seed changes?

**Viva answer:** MCTS expansion/rollout trajectories may change.

**Deeper:** Original scenario data remain frozen; exact searches do not consume the MCTS RNG.

**Source:** `emergency_lab/adversarial/search.py::search`. **Follow-up:** Why must scenario seed and search seed be reported separately?



#### Q129. What if the baseline is already incomplete?

**Viva answer:** The explicit partial mode starts with known missing demand.

**Deeper:** Construction verifies retained assignments, utility counts unfilled demand and MAX may repair selected eligible slots.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Are all unassigned slots necessarily recoverable?



#### Q130. What if one unit serves many requirements?

**Viva answer:** A persistent unit disable can remove several sequential accepted services.

**Deeper:** The requested bindings remain in State while materialize omits their now-invalid effective assignments.

**Source:** `emergency_lab/adversarial/game.py::Game.environment`. **Follow-up:** Why could just one disruption cause a large coverage drop?



#### Q131. What if Alpha-Beta prunes nothing?

**Viva answer:** It remains a valid exact horizon search if it completes.

**Deeper:** The experiment may show equal expanded nodes and slightly worse runtime; do not fake a pruning benefit.

**Source:** `emergency_lab/adversarial/search.py::search.exact`. **Follow-up:** Does a pruning event at the last sibling save anything?



#### Q132. What if the guard interrupts before the first action?

**Viva answer:** No new committed frame or completed-search counter is fabricated.

**Deeper:** The initial valid/partial baseline remains, with execution_limit and INCOMPLETE_EPISODE_LIMIT explaining the inconclusive exit.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** Would initial complete coverage change the limit outcome label?



#### Q133. What if execution completes with incomplete final coverage?

**Viva answer:** That is a supported endpoint, not a contradiction.

**Deeper:** Budget exhaustion/no-actions can end the bounded episode while authoritative missing-slot errors remain.

**Source:** `emergency_lab/adversarial/execution.py::execute_one`. **Follow-up:** How do you distinguish it from an execution exception?



#### Q134. What if the utility weights are changed?

**Viva answer:** It would define a different preference/evaluation experiment.

**Deeper:** Current defaults preserve hard-error dominance through bounding; proposed weights need justification and new comparisons.

**Source:** `emergency_lab/adversarial/game.py::Game.evaluate`. **Follow-up:** Would direct priority weights already exist?



#### Q135. What if we add a third player?

**Viva answer:** The current binary player switch and opposite-scalar objective are insufficient.

**Deeper:** A proposed extension needs player-specific legal actions/transitions and a suitable multi-agent value model, not only another string.

**Source:** `emergency_lab/adversarial/game.py::Game.transition`. **Follow-up:** Would two-player Minimax/UCB signs remain valid unchanged?



#### Q136. How could scalability be improved?

**Viva answer:** First profile branching, shared schedule cost, cache reuse and recording overhead.

**Deeper:** Iterative deepening, improved state identity or alternative caching are proposals requiring correctness tests, not current advertised features.

**Source:** `emergency_lab/adversarial/execution.py::CachedGame`. **Follow-up:** Could dropping history from a cache key change semantics?



#### Q137. What if the display cap hides most nodes?

**Viva answer:** It changes evidence visibility, not the mathematical search budget.

**Deeper:** Capture limits and browser display collapse are separately reported; unknown branches must not be reconstructed.

**Source:** `emergency_lab/adversarial/evidence.py::SearchEvidence.finish`. **Follow-up:** Why can recording overhead still affect a timed run?



#### Q138. What if the map shows a path for a disabled unit?

**Viva answer:** The roads can be connected while the unit cannot operate.

**Deeper:** The observational map keeps its chain grey; the game rejects the disabled resource regardless of physical geometry.

**Source:** `emergency_lab/adversarial/geometric_paths.py::GeometricPathViews.view`. **Follow-up:** Does a pair denial require a fabricated closed-edge location?



#### Q139. What if a physical OSM edge is blocked?

**Viva answer:** Observational BFS respects the saved open-edge predicate.

**Deeper:** The existing game's frozen binary observations remain their own source; the visualization never silently changes search inputs.

**Source:** `emergency_lab/adversarial/geometric_paths.py::road_path`. **Follow-up:** What if the local graph no longer matches the snapshot hash?



#### Q140. What if two paths or units share the same map geometry?

**Viva answer:** That can be a truthful shared-node/road-chain observation.

**Deeper:** Markers and resource IDs still distinguish allocations; the feature must not invent detours to look dynamic.

**Source:** `emergency_lab/adversarial/geometric_paths.py::road_path`. **Follow-up:** Does a path imply a particular travel time?



## 16. Important source fragments

These **25 source cards** contain actual excerpts, not replacement implementations. Their signatures and line references are extracted from the inspected files. Excerpts may omit the rest of a large function; read the linked source to follow every branch. Parameters use the glossary in section4 plus the per-card descriptions. Practise explaining control flow rather than memorizing punctuation.

### Source card 1: `Game.__init__`

**Source:** [Game.__init__](emergency_lab/adversarial/game.py#L108) in `emergency_lab/adversarial/game.py`, definition line 108; excerpt starts line 109.

**Signature:** `__init__(self, scenario, accessibility, response_policy=None, budget=None, decision_requirements=None, candidate_limit=None, csp=None, decision_candidates=None)`.

**Parameters:** `self` = owning instance; `scenario` = original incident/resource data; `accessibility` = binary reachability service; `response_policy` = fixed allowance policy; `budget` = optional service operating-cost cap; `decision_requirements` = editable/targeted slot IDs; `candidate_limit` = optional per-slot pool cap; `csp` = frozen original variables/domains; `decision_candidates` = explicit validated bounded pools.

**Steps:** Own inputs; validate selected IDs/pool bounds; retain immutable candidate tuples. **Returns:** Owned Game; initializer returns None. **Why it matters:** Deep-copy inputs, freeze finite access observations, build slot map and bounded pools.

**Called by:** make_game; direct tests. **Calls:** deepcopy, AccessSnapshot, build_csp. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        self.scenario = deepcopy(scenario)
        self.accessibility = AccessSnapshot(self.scenario, accessibility)
        self.response = deepcopy(response_policy or ResponsePolicy())
        self.budget = budget
        self.csp = deepcopy(csp) if csp is not None else build_csp(self.scenario, self.accessibility, self.response)
```

**Examiner:** Why copy the environment rather than share mutable lists?

### Source card 2: `Game.initial`

**Source:** [Game.initial](emergency_lab/adversarial/game.py#L128) in `emergency_lab/adversarial/game.py`, definition line 128; excerpt starts line 129.

**Signature:** `initial(self, config, bindings=())`.

**Parameters:** `self` = owning instance; `config` = SearchConfig; `bindings` = slot-to-resource mapping or pairs.

**Steps:** Sort binding pairs; set budget; reject unknown IDs. **Returns:** State. **Why it matters:** Canonical initial bindings and remaining budget.

**Called by:** execute_one. **Calls:** State. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        state = State(tuple(sorted(dict(bindings).items())), remaining=config.max_attacker_disruptions)
        if any(v not in self.slots or r not in {x.id for x in self.scenario.resources} for v, r in state.bindings):
            raise ValueError('Unknown initial binding')
        return state
```

**Examiner:** Does this method alone prove complete plan validity?

### Source card 3: `Game.environment`

**Source:** [Game.environment](emergency_lab/adversarial/game.py#L134) in `emergency_lab/adversarial/game.py`, definition line 134; excerpt starts line 135.

**Signature:** `environment(self, state)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub).

**Steps:** Keep incidents; replace only disabled enabled unit records. **Returns:** Scenario. **Why it matters:** Branch-local disabled resource environment.

**Called by:** materialize; actions. **Calls:** replace, Scenario. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        return Scenario(list(self.scenario.incidents),
                        [replace(r, available=False) if r.available and r.id in state.disabled else r
                         for r in self.scenario.resources])
```

**Examiner:** Does disabling remove the original unit from the snapshot?

### Source card 4: `Game.materialize`

**Source:** [Game.materialize](emergency_lab/adversarial/game.py#L139) in `emergency_lab/adversarial/game.py`, definition line 139; excerpt starts line 146.

**Signature:** `materialize(self, state)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub).

**Steps:** Order requested slots; test consistent extensions; retain accepted schedules. **Returns:** (environment, assignment dict). **Why it matters:** Canonical effective schedule with disrupted bindings omitted.

**Called by:** evaluate; actions; CachedGame.materialize. **Calls:** environment, ScheduleConstraints, IncidentAccess. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        env = self.environment(state)
        accepted, assignments = {}, {}
        checker = ScheduleConstraints(env, IncidentAccess(self.accessibility, state.blocked),
                                      self.csp.domains, self.budget, self.response)
        for v, rid in sorted(state.bindings, key=lambda p: (self.slots[p[0]][1].timestamp, self.slots[p[0]][1].id, p[0])):
```

**Examiner:** Why can a requested binding disappear from effective coverage?

### Source card 5: `Game.evaluate`

**Source:** [Game.evaluate](emergency_lab/adversarial/game.py#L157) in `emergency_lab/adversarial/game.py`, definition line 157; excerpt starts line 158.

**Signature:** `evaluate(self, state)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub).

**Steps:** Materialize; validate; compute quality; combine H/S/Q; report assignments/status. **Returns:** assessment dict. **Why it matters:** Authoritative full-demand errors and bounded MAX utility.

**Called by:** search; ordered; state_view; CachedGame.evaluate. **Calls:** materialize, validate_plan, allocation_quality. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        env, assignments = self.materialize(state)
        errors = sorted(validate_plan(env, list(assignments.values()), IncidentAccess(self.accessibility, state.blocked), self.budget, self.response))
        quality = allocation_quality(env, list(assignments.values()))
        soft = quality['objective_score']
        # Bounded quality guarantees one fewer violation beats ANY soft score.
```

**Examiner:** Why is cost lower after a disruption not necessarily better?

### Source card 6: `Game.terminal`

**Source:** [Game.terminal](emergency_lab/adversarial/game.py#L169) in `emergency_lab/adversarial/game.py`, definition line 169; excerpt starts line 170.

**Signature:** `terminal(self, state, depth)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub); `depth` = remaining individual search moves.

**Steps:** Test depth; independently test player and remaining budget. **Returns:** bool. **Why it matters:** Depth cutoff or post-recovery exhausted MIN budget.

**Called by:** search exact and MCTS; execute_one. **Calls:** No helper search. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        return depth <= 0 or (state.player == 'ATTACKER' and state.remaining == 0)
```

**Examiner:** Why does zero budget still allow a MAX recovery turn?

### Source card 7: `Game.actions`

**Source:** [Game.actions](emergency_lab/adversarial/game.py#L172) in `emergency_lab/adversarial/game.py`, definition line 172; excerpt starts line 173.

**Signature:** `actions(self, state)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub).

**Steps:** MAX keeps PASS and non-evicting eligible assignments; MIN checks feasible disruptions with partial-mode restriction. **Returns:** list[Action]. **Why it matters:** Generate only supported legal actions.

**Called by:** search.moves and rollout; Game.apply; CachedGame.actions. **Calls:** materialize, replace, ScheduleConstraints.check. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        if state.player == 'DEFENDER':
            result = [Action('PASS')]
            _, current = self.materialize(state)
            for v in self.decision_requirements:
                for rid in self.decision_candidates[v]:
```

**Examiner:** Why can complete and partial baselines have different MIN target sets?

### Source card 8: `Game.apply`

**Source:** [Game.apply](emergency_lab/adversarial/game.py#L204) in `emergency_lab/adversarial/game.py`, definition line 204; excerpt starts line 205.

**Signature:** `apply(self, state, action)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub); `action` = supported move / incoming evidence action.

**Steps:** Generate allowed set; reject nonmembers; delegate state replacement. **Returns:** State. **Why it matters:** Reject illegal public action then transition.

**Called by:** execute_one; tests. **Calls:** actions, transition. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        if action not in self.actions(state):
            raise ValueError('Illegal action')
        return self.transition(state, action)
```

**Examiner:** Why does search call transition directly?

### Source card 9: `Game.transition`

**Source:** [Game.transition](emergency_lab/adversarial/game.py#L209) in `emergency_lab/adversarial/game.py`, definition line 209; excerpt starts line 210.

**Signature:** `transition(self, state, action)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub); `action` = supported move / incoming evidence action.

**Steps:** Advance turn/player/history; replace binding or add persistent outage; decrement MIN budget. **Returns:** new State. **Why it matters:** Apply supported state delta and alternate player.

**Called by:** search; ordered; apply. **Calls:** replace. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        changes = dict(player='ATTACKER' if state.player == 'DEFENDER' else 'DEFENDER',
                       turn=state.turn + 1, history=state.history + (action,))
        if action.kind == 'ASSIGN':
            changes['bindings'] = tuple(sorted((dict(state.bindings) | {action.requirement: action.resource}).items()))
        elif action.kind == 'DISABLE_RESOURCE':
```

**Examiner:** Which action re-enables a disabled resource?

### Source card 10: `Game.ordered`

**Source:** [Game.ordered](emergency_lab/adversarial/game.py#L220) in `emergency_lab/adversarial/game.py`, definition line 220; excerpt starts line 222.

**Signature:** `ordered(self, state, actions)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub); `actions` = already generated legal Action list.

**Steps:** Evaluate generated children; sort descending MAX or ascending MIN then Action. **Returns:** sorted list[Action]. **Why it matters:** Stable one-ply utility move ordering.

**Called by:** search.moves. **Calls:** evaluate, transition, sorted. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        return sorted(actions, key=lambda a: ((-1 if state.player == 'DEFENDER' else 1) *
                      self.evaluate(self.transition(state, a))['utility'], a))
```

**Examiner:** Can ordering evaluate an action whose deeper subtree is later pruned?

### Source card 11: `ucb`

**Source:** [ucb](emergency_lab/adversarial/search.py#L22) in `emergency_lab/adversarial/search.py`, definition line 22; excerpt starts line 23.

**Signature:** `ucb(parent, child, exploration)`.

**Parameters:** `parent` = parent Node for ucb; parent evidence ID for exact/node recording; `child` = candidate MCTS child Node; `exploration` = UCB exploration constant C.

**Steps:** Return infinity for zero visits; sign mean by parent player; add exploration. **Returns:** float. **Why it matters:** Alternating-perspective UCB score.

**Called by:** search MCTS selection. **Calls:** log, sqrt. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
    if not child.visits:
        return inf
    sign = 1 if parent.state.player == 'DEFENDER' else -1
    return sign * child.total / child.visits + exploration * sqrt(log(max(1, parent.visits)) / child.visits)
```

**Examiner:** Why is the sign changed here rather than during backpropagation?

### Source card 12: `search.exact`

**Source:** [search.exact](emergency_lab/adversarial/search.py#L49) in `emergency_lab/adversarial/search.py`, definition line 49; excerpt starts line 50.

**Signature:** `exact(s, depth, alpha=-inf, beta=inf, parent=None, incoming=None, level=0)`.

**Parameters:** `s` = recursive branch State; `depth` = remaining individual search moves; `alpha` = MAX established lower alternative bound; `beta` = MIN established upper alternative bound; `parent` = parent Node for ucb; parent evidence ID for exact/node recording; `incoming` = action producing this exact-search child; `level` = root-relative visualization depth.

**Steps:** Evaluate stop/no-actions; recurse; retain strict best; optionally update/prune bounds; back up evidence. **Returns:** (value, action or None, leaf State, evidence ID). **Why it matters:** Local shared depth-first Minimax/Alpha-Beta recursion.

**Called by:** search; its recursive call. **Calls:** terminal, evaluate, moves, transition, recorder methods. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        node_id = recorder.node(s, depth, parent, incoming, level=level)
        if parent is None:
            recorder.observed(node_id, initial_assessment)
        alpha_in, beta_in = alpha, beta
        recorder.update(node_id, alpha_in=finite(alpha), beta_in=finite(beta))
```

**Examiner:** Where is the separate Alpha-Beta function?

### Source card 13: `make_game`

**Source:** [make_game](emergency_lab/adversarial/execution.py#L68) in `emergency_lab/adversarial/execution.py`, definition line 68; excerpt starts line 69.

**Signature:** `make_game(store, request)`.

**Parameters:** `store` = SnapshotStore instance; `request` = validated ExperimentRequest.

**Steps:** Validate selected IDs; include assigned baseline unit if present; build fresh game; set partial flag. **Returns:** (CachedGame, baseline dict, manifest). **Why it matters:** Load verified inputs and actual bounded pools.

**Called by:** execute_one. **Calls:** store.game_inputs, CachedGame. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
    scene, access, response, csp, baseline, manifest = store.game_inputs(request.snapshot_id)
    if len(set(request.requirement_ids)) != len(request.requirement_ids) or not set(request.requirement_ids) <= csp.variables.keys():
        raise ValueError('Select distinct requirement IDs from this frozen snapshot')
    # Stable IDs are a bounded experimental move set, not route ranking. Include
    # the baseline unit so candidate truncation cannot exclude its own start.
```

**Examiner:** How do empty partial-baseline slots avoid a missing-key error?

### Source card 14: `state_view`

**Source:** [state_view](emergency_lab/adversarial/execution.py#L84) in `emergency_lab/adversarial/execution.py`, definition line 84; excerpt starts line 85.

**Signature:** `state_view(game, state)`.

**Parameters:** `game` = Game/CachedGame instance; `state` = immutable branch State (None only for an unvisited evidence stub).

**Steps:** Evaluate; serialize State; derive effective bindings and missing IDs. **Returns:** plain dict. **Why it matters:** Effective recorded state, missing slots, enabled units.

**Called by:** execute_one. **Calls:** game.evaluate, plain. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
    assessment = game.evaluate(state)
    return plain({'state': state, 'assessment': assessment,
                  'effective_bindings': {a.requirement_id: a.resource_id for a in assessment['assignments']},
                  'unserved_requirements': sorted(game.slots.keys() - {a.requirement_id for a in assessment['assignments']}),
                  'available_resources': [r.id for r in game.scenario.resources if r.available and r.id not in state.disabled],
```

**Examiner:** Are available_resources automatically legal for every slot?

### Source card 15: `execute_one`

**Source:** [execute_one](emergency_lab/adversarial/execution.py#L93) in `emergency_lab/adversarial/execution.py`, definition line 93; excerpt starts line 94.

**Signature:** `execute_one(store, request, algorithm, progress)`.

**Parameters:** `store` = SnapshotStore instance; `request` = validated ExperimentRequest; `algorithm` = selected method string; `progress` = job-stage callback.

**Steps:** Initialize/verify baseline; guard repeated searches; commit moves; handle guard; final evaluate and identity check; aggregate completed decisions. **Returns:** per-method episode result dict. **Why it matters:** One algorithm replans both players through committed episode.

**Called by:** execute_experiment. **Calls:** make_game, search, game.apply, state_view, fingerprint. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
    start = perf_counter()
    game, baseline, manifest = make_game(store, request)
    cfg = SearchConfig(algorithm, request.search_depth, request.max_attacker_disruptions,
                       request.mcts_iterations, request.mcts_exploration_constant, request.random_seed,
                       request.rollout_depth, request.enable_trace)
```

**Examiner:** Is search_depth the same as executed_turns?

### Source card 16: `execute_experiment`

**Source:** [execute_experiment](emergency_lab/adversarial/execution.py#L160) in `emergency_lab/adversarial/execution.py`, definition line 160; excerpt starts line 161.

**Signature:** `execute_experiment(store, request, progress)`.

**Parameters:** `store` = SnapshotStore instance; `request` = validated ExperimentRequest; `progress` = job-stage callback.

**Steps:** Run requested modes; verify equal initial identities; compare available exact openings; serialize. **Returns:** plain comparison/result dict. **Why it matters:** Fresh equivalent method runs and opening agreement.

**Called by:** Lab3Jobs.run. **Calls:** execute_one, plain. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
    modes = ('minimax', 'alphabeta', 'mcts') if request.algorithm == 'all' else (request.algorithm,)
    results = {mode: execute_one(store, request, mode, progress) for mode in modes}
    fingerprints = {r['initial_state_fingerprint'] for r in results.values()}
    if len(fingerprints) != 1:
        raise ValueError('Algorithm comparison did not use the same initial game')
```

**Examiner:** Does agreement alone prove final episodes were identical?

### Source card 17: `CachedGame.guard`

**Source:** [CachedGame.guard](emergency_lab/adversarial/execution.py#L45) in `emergency_lab/adversarial/execution.py`, definition line 45; excerpt starts line 46.

**Signature:** `guard(self)`.

**Parameters:** `self` = owning instance.

**Steps:** Compare deadline if enabled; raise when exhausted. **Returns:** None or raises ExecutionLimit. **Why it matters:** Cooperative episode deadline.

**Called by:** CachedGame.materialize/evaluate/actions. **Calls:** perf_counter. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        if self.deadline is not None and perf_counter() >= self.deadline:
            raise ExecutionLimit('Cooperative Lab 3 execution limit reached')
```

**Examiner:** Can one expensive operation overrun the guard?

### Source card 18: `SnapshotStore.create`

**Source:** [SnapshotStore.create](emergency_lab/adversarial/integration.py#L68) in `emergency_lab/adversarial/integration.py`, definition line 68; excerpt starts line 69.

**Signature:** `create(self, source_id, solver, allow_partial=False)`.

**Parameters:** `self` = owning instance; `source_id` = saved Lab 2 simulation UUID; `solver` = source CSP solver ID; `allow_partial` = explicit valid-subset handoff opt-in.

**Steps:** Load saved source; verify identities; validate actual retained schedule/partition; write once or retrieve existing. **Returns:** snapshot view dict. **Why it matters:** Independent complete/partial handoff with immutable identity.

**Called by:** API freeze. **Calls:** prepared.load_inputs or historical loaders; validators; read/write_json; view. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        from ..api import runner
        from ..api.prepared import load_inputs
        source_id = str(source_id)
        with self.lock:
            record = self.jobs.get(source_id)
```

**Examiner:** Why not trust the frontend success flag?

### Source card 19: `SnapshotStore.read`

**Source:** [SnapshotStore.read](emergency_lab/adversarial/integration.py#L49) in `emergency_lab/adversarial/integration.py`, definition line 49; excerpt starts line 50.

**Signature:** `read(self, ident)`.

**Parameters:** `self` = owning instance; `ident` = snapshot or job UUID in this method context.

**Steps:** Resolve UUID; check manifest version/files; verify byte hashes and canonical fingerprint. **Returns:** (folder, raw files dict, manifest). **Why it matters:** Validate immutable snapshot bytes and canonical identity.

**Called by:** view; game_inputs; create; geometric view; execution. **Calls:** UUID, file_hash, fingerprint. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        folder = self.root / str(UUID(str(ident)))
        if not (folder / 'manifest.json').is_file():
            raise FileNotFoundError('Lab 3 frozen snapshot not found')
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('version') != 1 or set(manifest.get('files', {})) != set(self.FILES):
```

**Examiner:** Does a fingerprint make this an authenticated security system?

### Source card 20: `SearchEvidence.node`

**Source:** [SearchEvidence.node](emergency_lab/adversarial/evidence.py#L41) in `emergency_lab/adversarial/evidence.py`, definition line 41; excerpt starts line 42.

**Signature:** `node(self, state, depth, parent=None, action=None, *, status='entered', level=0)`.

**Parameters:** `self` = owning instance; `state` = immutable branch State (None only for an unvisited evidence stub); `depth` = remaining individual search moves; `parent` = parent Node for ucb; parent evidence ID for exact/node recording; `action` = supported move / incoming evidence action; `status` = evidence node state/category label; `level` = root-relative visualization depth.

**Steps:** Respect enabled/cap; allocate ID; record parent/action/depth; retain state only if observed. **Returns:** node ID or None. **Why it matters:** Capture actual entered/expanded state or explicit pruned stub.

**Called by:** search exact/MCTS. **Calls:** state, asdict. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        if not self.enabled:
            return None
        self.seen_nodes += 1
        if len(self.nodes) >= self.node_limit:
            return None
```

**Examiner:** Does a pruned stub contain an evaluated descendant state?

### Source card 21: `SearchEvidence.finish`

**Source:** [SearchEvidence.finish](emergency_lab/adversarial/evidence.py#L87) in `emergency_lab/adversarial/evidence.py`, definition line 87; excerpt starts line 88.

**Signature:** `finish(self, algorithm, selected_id=None)`.

**Parameters:** `self` = owning instance; `algorithm` = selected method string; `selected_id` = actual chosen MCTS root-child evidence ID.

**Steps:** Off returns empty capture; exact follows selected children; MCTS marks selected node; report limits. **Returns:** capture dict. **Why it matters:** Finalize actual PV/selected root child and truncation metadata.

**Called by:** search. **Calls:** Existing recorder index only. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        if not self.enabled:
            return {'schema_version': 1, 'level': 'off', 'nodes': [], 'events': [], 'rollouts': [],
                    'note': 'Tree capture was disabled; summary metrics remain available.'}
        if algorithm != 'mcts':
            current = self.root_id
```

**Examiner:** Does finishing create missing branches or rerun the game?

### Source card 22: `Lab3Jobs.run`

**Source:** [Lab3Jobs.run](emergency_lab/adversarial/jobs.py#L69) in `emergency_lab/adversarial/jobs.py`, definition line 69; excerpt starts line 70.

**Signature:** `run(self, ident, request)`.

**Parameters:** `self` = owning instance; `ident` = snapshot or job UUID in this method context; `request` = validated ExperimentRequest.

**Steps:** Mark running; execute; save real results; mark completed or catch/log failure. **Returns:** None; persists status/result. **Why it matters:** Worker orchestration and honest error recording.

**Called by:** ThreadPoolExecutor via submit. **Calls:** update, execute_experiment, write_json. These are direct helpers or the stated indirect caller path, not imagined algorithm-stage functions.

```python
        self.update(ident, state='running', started_at=now(), stage='Loading frozen baseline')
        try:
            result = execute_experiment(self.snapshots, request, lambda stage: self.update(ident, stage=stage))
            write_json(self.root / ident / 'results.json', result)
            self.update(ident, state='completed', completed_at=now(), stage='Lab 3 experiment recorded',
```

**Examiner:** Can the worker complete while an algorithm result is limited?


### Source card 23: MCTS selection and expansion

**Source:** inline MCTS branch of [search](emergency_lab/adversarial/search.py#L29); excerpt starts at actual line 120. There is no separate function/signature for this stage. Enclosing signature is `search(game, state, config)`.

**Variables:** node is the traversed Node; root is the current-search root; rng is the dedicated seeded generator; config supplies horizon/exploration; metrics/recorder observe actual operations.

**Steps and importance:** Root traversal initializes legal moves once, expands a random untried action or selects an existing child with alternating-perspective UCB. At most one new child is added per iteration. The surrounding search returns the common result dictionary; the stage itself is an inline block, not a separately returned API result. Called as part of `execute_one → search`.

```python
        for iteration in range(config.mcts_iterations):
            node = root
            while not game.terminal(node.state, node.depth):
                if node.untried is None:
                    node.untried = moves(node.state)
                    recorder.actions(node.evidence_id, node.untried)
                    metrics['nodes_expanded'] += 1
                if node.untried:
                    action = node.untried.pop(rng.randrange(len(node.untried)))
                    child = Node(game.transition(node.state, action), node.depth-1, action, node)
                    child.evidence_id = recorder.node(child.state, child.depth, node.evidence_id, action, status='mcts_node', level=config.search_depth-child.depth)
                    node.children.append(child)
                    node = child
                    metrics['tree_nodes'] += 1
                    event('EXPAND', iteration=iteration, action=asdict(action))
                    recorder.event('EXPAND', iteration=iteration, node_id=child.evidence_id, parent_id=child.parent.evidence_id, action=asdict(action))
                    break
                if not node.children:
                    break
                parent = node
                node = max(parent.children, key=lambda c: ucb(parent, c, config.mcts_exploration_constant))
                selection_score = ucb(parent, node, config.mcts_exploration_constant)
                event('SELECT', iteration=iteration, action=asdict(node.action), ucb1=selection_score)
                recorder.event('SELECT', iteration=iteration, node_id=node.evidence_id, parent_id=parent.evidence_id,
                               ucb1=finite(selection_score), visits=node.visits, total=node.total, parent_visits=parent.visits,
                               exploitation_sign=1 if parent.state.player == 'DEFENDER' else -1,
                               exploration_constant=config.mcts_exploration_constant)
```

**Examiner:** Why is expansion random even though moves originally returns an ordered list?

### Source card 24: MCTS sampled rollout

**Source:** inline MCTS branch of [search](emergency_lab/adversarial/search.py#L29); excerpt starts at actual line 147. There is no separate function/signature for this stage. Enclosing signature is `search(game, state, config)`.

**Variables:** rollout is a temporary immutable State; depth is the smaller of node remaining depth and configured rollout cap; rollout_path is recorded evidence, not expanded children.

**Steps and importance:** Run actual randomly chosen legal transitions from the selected node, stop at the effective bound/no actions, and evaluate exactly that sampled state. The surrounding search returns the common result dictionary; the stage itself is an inline block, not a separately returned API result. Called as part of `execute_one → search`.

```python
            rollout, depth = node.state, min(node.depth, config.rollout_depth)
            rollout_start, rollout_node = rollout, node.evidence_id
            rollout_path = []
            rollout_reason = None
            while not game.terminal(rollout, depth):
                actions = game.actions(rollout)
                metrics['rollout_actions_generated'] += len(actions)
                if not actions:
                    rollout_reason = 'no_legal_actions'
                    break
                rollout_action = rng.choice(actions)
                if recorder.enabled:
                    rollout_path.append(rollout_action)
                rollout = game.transition(rollout, rollout_action)
                depth -= 1
            result = game.evaluate(rollout)['utility']
```

**Examiner:** Why can this count as a rollout even when no simulated move occurs?

### Source card 25: MCTS backup and root decision

**Source:** inline MCTS branch of [search](emergency_lab/adversarial/search.py#L29); excerpt starts at actual line 169. There is no separate function/signature for this stage. Enclosing signature is `search(game, state, config)`.

**Variables:** result is one sampled MAX utility; parent pointers identify ancestors; visits/total are cumulative statistics; selected is the chosen root child, or None.

**Steps and importance:** Add the same defender reward and one visit to each ancestor, then choose the most-visited root child and report its sampled mean. No alternating reward negation occurs here. The surrounding search returns the common result dictionary; the stage itself is an inline block, not a separately returned API result. Called as part of `execute_one → search`.

```python
            while node is not None:
                node.visits += 1
                node.total += result
                recorder.update(node.evidence_id, visits=node.visits, total=node.total, value=node.total/node.visits, value_kind='sampled_mean',
                                stop_reason=stop_kind(node.state, node.depth))
                node = node.parent
            event('BACK-PROPAGATE', iteration=iteration, utility=result, root_visits=root.visits)
            recorder.event('BACKPROPAGATE', iteration=iteration, node_id=rollout_node, utility=result, root_visits=root.visits)
            metrics['iterations'] += 1
        selected = max(root.children, key=lambda c: c.visits) if root.children else None
        action = selected.action if selected else None
        value = selected.total / selected.visits if selected else game.evaluate(state)['utility']
        # A sampled estimate is NOT a final allocation or a guaranteed variation.
        leaf = selected.state if selected else state
        metrics.update(root_visits=root.visits, average_root_value=root.total/root.visits,
                       child_visits=[dict(action=asdict(c.action), visits=c.visits, average_value=c.total/c.visits)
                                     for c in root.children])
```

**Examiner:** Why is this final decision based on visits rather than highest mean?

## 17. Misconceptions and traps

| Do not say | Accurate answer |
|---|---|
| “There is a separate minimax() and alphabeta() implementation.” | Both use local `search.exact`; algorithm flag enables bounds. |
| “Alpha-Beta is always faster.” | It can prune0 and carry overhead; measured Balanced example is slower. |
| “MCTS flips reward at every backpropagation level.” | Rewards stay MAX-perspective; MIN changes exploitation sign during UCB selection. |
| “MCTS returns the highest-mean child.” | Final choice is most visits, with creation-order ties. |
| “Same seed means identical whole episodes regardless of settings.” | Each search recreates its RNG; state/moves/settings/guards affect trajectories. |
| “Depth3 is three complete MAX/MIN rounds.” | It is three individual future moves per search. |
| “More recorded nodes means more search.” | Capture/display caps are observational; search budgets are separate. |
| “Pruned11 means exactly11 descendant states avoided.” | Eleven immediate actions skipped; descendant count unknown. |
| “Expanded nodes and MCTS iterations are interchangeable.” | They count different operations and need separate chart interpretation. |
| “A completed job has full coverage.” | Lifecycle completion is not allocation or outcome validity. |
| “Negative utility proves MAX lost.” | No victory threshold/LOSS enum exists. |
| “Missing coverage proves no repair exists.” | Recovery window, candidates, horizon, sampling and guards are bounded. |
| “PASS means recovery succeeded.” | It retains current requested bindings, possibly still incomplete. |
| “One incident receives one resource.” | Each mandatory resource requirement is a separate slot. |
| “One unit can only serve one incident.” | Sequential feasible reuse is allowed and magnifies unit-outage effects. |
| “All scenario requirements are editable by MAX.” | Only selected slots; all original slots still affect utility. |
| “Complete and partial MIN target rules are identical.” | Partial mode requires effective assignments; complete mode preserves legacy feasible-candidate targeting. |
| “BLOCK_ACCESS is an OSM edge closure.” | It denies a resource/incident pair; no physical edge is identified. |
| “A displayed road path makes a resource operationally eligible.” | Geometry, enabled/busy state, domain compatibility and game denial are distinct. |
| “Balanced is identical Normal data with extra units.” | It changes prospective severity/readiness/equipment and geographic supply assumptions. |
| “Best retained partial is maximum possible coverage.” | It is best observed/extracted/greedily extended valid coverage, without optimality proof. |
| “CachedGame is a minimax transposition table.” | It caches state assessments/plans/actions; it does not cache backed-up subtree values. State history also participates in identity. |
| “All old docs describe current gates.” | Older complete-only/routing-retired descriptions need the explicit modern partial/observational qualifications. |

## 18. Final revision sheet

**Opening:** “Lab2 creates a constrained emergency allocation. Lab3 freezes it and compares exact Minimax, bound-pruned Alpha-Beta and seeded MCTS under legal persistent disruptions and bounded reallocation. Every method shares the state, legality and MAX-perspective utility. I report actual coverage, errors, decisions and method-appropriate search effort.”

**Formulas:** U=−H+.25S/max(1,N)−.25Q/(1+Q); Q=.001cost+workloadSD+typeUtilizationSD. UCB=sign×mean+C√(ln(parent visits)/child visits). Coverage=100×effective served/total slots. At most2B+1 actual episode moves; lookahead depth is per decision.

| Method | Core choice | Main cost/limitation |
|---|---|---|
| Minimax | MAX max, MIN min over depth-limited legal tree | Full-width combinatorial work, expensive shared evaluation |
| Alpha-Beta | Same backed-up choice, alpha≥beta sibling pruning | Ordering-dependent savings; can prune0, still has overhead |
| MCTS | UCB selection, seeded expansion/rollout, visit-based root choice | Finite noisy estimates, can miss rare threats; budget not comparable to exact depth |

**Know these names:** `Game.actions`, `transition`, `apply`, `materialize`, `evaluate`, `terminal`, `ordered`; `search`, local `exact`, `ucb`, `Node`; `make_game`, `execute_one`, `execute_experiment`; `SnapshotStore.create/read`; `Lab3Jobs.submit/run`; `SearchEvidence`; `Lab3Dashboard`.

**Control priorities:** requirement window and candidate pool define legal scope; disruption budget defines threats/rounds; depth and MCTS iterations/rollout/C/seed define computation; max_seconds guards the episode; trace settings only record evidence with overhead.

**Observed findings:** Normal comparison23→18 exact expansions with AB pruning; Balanced16→16 and AB slower; MCTS120 total rollout cycles, different opening mean but same final coverage in those cases. Ordinary34→27 example loses7 background assignments outside MAX's selected E024 window. Do not turn these examples into a universal winner claim.

**Ten essentials to answer aloud:** objective; state fields; legal actions; apply versus transition; utility terms; Minimax recursion; alpha≥beta; MCTS four stages/sign; snapshot immutability; completed versus complete coverage.

**Ten difficult challenges:** Why not globally optimal? Why can Alpha-Beta be slower? What exactly is counted as expanded? What if the guard fires mid-search? What does changing C=0 do? Why can unused candidates be attacked in complete mode? Why is a background slot lost but unrecoverable? Why can geometric path AVAILABLE coexist with game UNAVAILABLE? Why might cache entries for equivalent bindings differ? What changes are conceptually needed for a third player? See questions121–140 for defensible answers.

### Source/documentation discrepancies and unknowns

Current code supports validated partial opt-in even though older integration prose says complete-only. The new path service supplies geometry only; older “no routing” descriptions remain correct for game/CSP decisions but no longer describe every visualization endpoint. Default standalone SearchConfig budgets differ from the API/dashboard. Utility includes no direct priority/severity/disruption-count multiplier. Some historic result schemas lack tree/baseline metadata and remain N/A rather than being reconstructed.

No general scalability claim, mathematically minimal conflict explanation, global recovery optimum, live travel guarantee or universal statistical algorithm winner is established. Comparison timings are single recorded runs with instrumentation; no new benchmark was executed for this document. Historical/standalone code mentioned in provenance is not silently treated as the current integrated source. Future extensions discussed in questions are proposals, not existing features.

### Documentation verification

This README-only task checked 140 consecutive questions with answer/deeper/source/follow-up fields, 25 source cards, actual definition-line links, stored comparison timings and the worked utility arithmetic. All local link targets exist; fenced code and the preserved details block are balanced. The 180-file protected source/config/test/doc/data baseline showed no changes outside README. Historical results were read, not regenerated; no servers, test suites or benchmarks were executed for this writing task.

### Starting the existing application

From the repository root, in separate terminals (dependencies already installed):

```powershell
python -m uvicorn emergency_lab.api.app:app --host 127.0.0.1 --port 8000
```

```powershell
npm --prefix frontend --script-shell=powershell.exe run dev
```

Open http://127.0.0.1:5173/, run/select a Lab2 allocation, then **Implement LAB 3**. Direct route `/lab3?snapshot=<UUID>` opens that baseline; add `&experiment=<UUID>` for saved replay. No servers were started for this documentation task.

Further detailed evidence: [complete project explanation](docs/COMPLETE_PROJECT_EXPLANATION.md), [integration guide](docs/LAB3_INTEGRATION_GUIDE.md), [outcome types](docs/LAB3_OUTCOME_TYPES.md), [visualization guide](docs/LAB3_VISUALIZATION_GUIDE.md), [partial allocation](docs/PARTIAL_ALLOCATION_GUIDE.md), [observational path guide](docs/LAB3_ROUTE_VISUALIZATION_GUIDE.md).

## Preserved operational and Lab 2 reference

The following original README content is retained for useful setup, CLI, policy, dataset attribution and Lab2 history. Earlier phase statements describe their original scope; the viva guide above explains current partial-baseline and observational-map qualifications. Commands that regenerate benchmarks are **not required for viva reading** and were not executed in this task.

<details>
<summary>Expand the preserved original project README</summary>

# Emergency Resource Allocation and Dispatch — Phase 5 (DSCC)

## Lab 3 — adversarial allocation dashboard

Lab 2 now retains independently validated partial allocations when complete search is unsuccessful. Coverage, missing requirements and subset exports are separate from complete-plan success. **Implement LAB 3** supports an explicitly labelled partial baseline as well as the original complete baseline; original constraints, profiles and histories are preserved.

[Partial allocation audit](docs/PARTIAL_ALLOCATION_AUDIT.md) · [Partial allocation guide](docs/PARTIAL_ALLOCATION_GUIDE.md) · [Tests, examples and files changed](docs/PARTIAL_ALLOCATION_VERIFICATION.md)

The existing application now extends a **complete independently validated Lab 2 allocation** into an immutable Lab 3 baseline. Click **Implement LAB 3** near solver outcomes or allocation results, then configure and run the reused **Minimax, Alpha-Beta or MCTS** algorithms at `/lab3`. MAX reallocates resources; MIN disables units or denies resource–incident binary accessibility. Compare all three, inspect real decision evidence, replay episodes and reopen separate persistent Lab 3 history. Original CSP scenarios, Normal/Balanced profiles and reports remain intact; no routing or ETA model is added.

[Integration audit](docs/LAB3_INTEGRATION_AUDIT.md) · [Workflow, API and model guide](docs/LAB3_INTEGRATION_GUIDE.md) · [Verification and changed files](docs/LAB3_INTEGRATION_VERIFICATION.md)

Use the same backend/frontend startup commands below. Open `http://127.0.0.1:5173/`, run Lab 2, then continue. Direct `http://127.0.0.1:5173/lab3` access explains how to select a frozen baseline; it never silently generates another scenario. Lab 3 records live under `output/lab3/`, separate from Lab 2 history and Phase 5 evidence.

## Interactive web application — React + FastAPI

Lab 3 also includes real-coordinate resource/requirement relationships, bounded actual Minimax/Alpha-Beta/MCTS search trees, synchronized graphical replay, performance comparison charts and exact outcome explanations. Enable tree capture for new runs; historical runs without that evidence remain N/A.

[Visualization audit](docs/LAB3_VISUALIZATION_AUDIT.md) · [Visualization guide](docs/LAB3_VISUALIZATION_GUIDE.md) · [Outcome types](docs/LAB3_OUTCOME_TYPES.md) · [Visualization tests, real runs and file inventory](docs/LAB3_VISUALIZATION_VERIFICATION.md)

Open the browser application to configure a scenario, run the existing FC/MAC/CBJ/Min-Conflicts algorithms, monitor status, inspect real allocations, compare charts, and view DSCC accessibility and persistent history. No CSP solver or routing logic is reimplemented. New outputs live in `output/web_runs`; Phase 5 outputs remain unchanged.

**PowerShell terminal 1, from this repository root:**

```powershell
python -m pip install -r requirements-web.txt
python -m uvicorn emergency_lab.api.app:app --host 127.0.0.1 --port 8000
```

**PowerShell terminal 2, from this repository root:**

```powershell
Set-Location frontend
npm install
npm --script-shell=powershell.exe run dev
```

Open **http://127.0.0.1:5173/**. Start with Small / normal / seed 42 / Compare All. A completed computation can still have an incomplete allocation; the UI shows independent validation separately.

[Complete web setup, architecture and API guide](docs/WEB_APPLICATION.md) · [Web verification results](docs/WEB_VERIFICATION.md)


## Final integration and experimental evaluation

The four existing solvers are preserved. The final runner compares frozen DSCC/OSM datasets with binary accessibility, authoritative validation and ten separate Min-Conflicts search seeds. No route planning or physical travel metrics are used.

```powershell
python -m unittest discover -v
python -m emergency_lab.final_lab --resume --output output/phase5
python -m emergency_lab.final_lab --report-only --output output/phase5
python -m emergency_lab.final_lab --plots-only --output output/phase5
```

Open `output/phase5/index.html`. Full commands, project structure, resource ratios, experiment methodology and limitations: [Final project guide](docs/PHASE5_FINAL.md). Measured results: [Phase 5 results](docs/PHASE5_RESULTS.md). Presentation: [Final viva](docs/VIVA_FINAL.md). Raw and aggregate CSV/JSON, dispatch views and PNG/SVG graphs are retained in `output/phase5`. The following Phase 1–4 instructions remain available for individual inspection and historical context.


This revision modifies the existing project into a **CSP allocation foundation**. Each mandatory incident requirement is a variable; its domain is the set of compatible, available, capable, road-accessible resources whose configured response allowance can meet the deadline. A domain is not a ranked list. Phase 2 adds optimized backtracking with MRV, Degree, LCV, Forward Checking and optional MAC. Inspection without `--solve` still runs no search.

## Phase 4 — Min-Conflicts + Random Restart

```powershell
python -m emergency_lab --scenario output/dscc_phase2/scenario.json --solve all --mc-seeds 1 2 3 4 5 --output output/dscc_phase4_city
python -m emergency_lab --case restart --solve mc --mc-config config/min_conflicts_restart.json --trace --output output/dscc_phase4_restart
python -m emergency_lab.phase4_experiments --trace --output output/dscc_phase4_experiments
python -m unittest discover -v
```

Min-Conflicts uses complete random assignments, randomly selected conflicted requirement variables, minimum-conflict candidate evaluation, seeded random ties and real complete-state restarts. Static candidate domains are never forward-pruned. It does not call FC, MAC, CBJ, MRV or tree search for repair. Hard-violation count dominates weighted hard penalties; soft allocation quality is considered only for independently validated feasible states.

`--solve mc` selects local search; `--solve all` now includes all four strategies. `--solve systematic` selects the original FC/MAC/CBJ three, and `fc`, `mac`, `both`, `cbj` retain their meanings. `--seed` is the scenario-generation seed; `--mc-seeds` are separate local-search seeds. `config/min_conflicts.json` centralizes steps, additional restarts, RNG seed, stagnation, optional feasible quality steps, history/trace bounds and hard penalties. For `--solve all`, common weights/budget/time come from the systematic configuration so comparison conditions match; standalone MC uses its own configuration.

Open the run's `index.html` for the existing dispatch/map report plus a conflict trajectory chart and restart marks. The experiment directory contains per-seed results, `metrics.json`, `aggregate.json` with mean/sample-SD/n, and `SUMMARY.md`. Unsupported tree metrics are N/A for local search. Failed local search returns a labelled best incomplete/infeasible state, never a successful dispatch; soft scores/cost are unavailable for an invalid plan. Original model validation is required before success, and no global optimality is claimed.

These are bounded Phase 4 trials, not the final evaluation phase. Actual fixed-DSCC small/medium/large trials and limitations are documented in [Phase 4 implementation and results](docs/PHASE4_MIN_CONFLICTS.md).

## Phase 3 — Conflict-Directed Backjumping (preserved)

```powershell
python -m emergency_lab --scale small --profile normal --seed 42 --solve all --trace --output output/dscc_phase3_city
python -m emergency_lab --case recoverable --solve cbj --trace --output output/dscc_phase3_recoverable
python -m emergency_lab.phase3_experiments --trace --output output/dscc_phase3_cases
python -m unittest discover -v
```

CBJ is a third independent recursive search strategy that reuses Phase 2 MRV/Degree/LCV, FC, the reversible trail, schedule validation and scoring. It derives actual decision causes by rechecking failed bindings with irrelevant decisions removed. A returned conflict that excludes the current decision causes that frame's remaining values to be skipped. It does not merely count chronological backtracking as a jump. `--solve fc`, `mac` and `both` retain their existing meanings; `cbj` selects CBJ and `systematic` compares the three systematic solvers; `all` now also includes Min-Conflicts. CBJ uses FC explanations; MAC remains separate. Phase 4 adds Min-Conflicts; routing remains retired.

Open `output/dscc_phase3_cases/index.html` for the deterministic reports, or the city run's `index.html`. `metrics.json` and `COMPARISON.md` contain comparisons. The scarcity/recoverable cases are explicitly constructed dependency stress cases on real DSCC nodes, not a replacement geographic graph or claims about citywide demand. Full instructions, conflict-set logic, jump conventions, limits, file inventory and actual results are in [Phase 3 documentation](docs/PHASE3_BACKJUMPING.md).

## Phase 2 solver demonstration (preserved)

```powershell
python -m emergency_lab --scale small --profile normal --seed 42 --solve both --trace --verify-access-filter --max-seconds 60 --output output/dscc_phase2
python -m unittest discover -v
```

Open `output/dscc_phase2/index.html` for both coordinated dispatch plans, binary accessibility, search statistics, allocation-only quality, domain snapshots and collapsible traces. Use `--solve fc` or `--solve mac` for one mode. Without `--trace`, normal output stays concise. Both modes use the same generated dataset and overlay; neither produces routes or ETAs.

`config/solver.json` centralizes mode defaults, limits, history bounds, optional service budget and non-route quality weights. `--max-seconds`, `--max-nodes` and `--solutions` override search limits. Default search stops at the first independently validated feasible solution. With `--solutions N`, it retains the best allocation score among up to N feasible solutions visited; this is not a global optimality guarantee. A time/node/depth limit without a solution is explicitly inconclusive. Hard feasibility always precedes scoring.

Exports add `solver_fc.json`, `solver_mac.json`, `solver_settings.json` and optional `trace_fc.txt` / `trace_mac.txt`. Each result separates search statistics, validated allocation-quality metrics and violation counts. No-plan quality and final violation metrics are null, not fabricated zeroes. JSON assignment timestamps are internal fixed-allowance schedule fields reused from Phase 1, not road-derived response times or ETAs; no elapsed response-time metric is reported. See [Phase 2 implementation and results](docs/PHASE2_BACKTRACKING.md) for the algorithm, full file inventory and reproduction details.

## Foundation inspection (Phase 1 preserved)

Use Python 3.11+ from this repository directory. The active foundation uses the standard library only; no package installation, API key or map tiles are required with the saved datasets.

```powershell
python -m emergency_lab --scale small --profile normal --seed 42 --verify-access-filter --output output/dscc_phase1
python -m unittest discover -v
```

Open `output/dscc_phase1/index.html`. It shows the DSCC boundary, emergency/resource markers, inaccessible road segments, incident attributes, requirement variables, candidate domains and rejection reasons. It does not display routes. JSON files beside it support inspection and replay.

```powershell
python -m emergency_lab --scale medium --profile normal --seed 42 --output output/dscc_medium
python -m emergency_lab --scale large --profile mixed --seed 42 --output output/dscc_large
python -m emergency_lab --scenario output/dscc_phase1/scenario.json --output output/replay
```

Replay automatically loads the sibling `road_conditions.json`; `--road-conditions FILE` explicitly replaces that overlay. `--incidents N`, `--resources N` and `--horizon-minutes N` override generation counts. Custom counts can intentionally fall outside the named scale ranges. `--policy FILE` changes scenario/fleet assumptions; `--response-policy FILE` changes the deadline allowance; `--study-config FILE` selects the administrative environment.

## Real geographic environment

`config/study_area.json` selects the **Dhaka South City Corporation administrative polygon, BD30262000**, from [BBS/OCHA COD-AB Bangladesh administrative boundaries](https://data.humdata.org/dataset/cod-ab-bgd). The saved feature is version **v03**, valid-on **2023-05-21**, with published area **98.9366749 km²**. Source URL, retrieval timestamp, licence and source ZIP SHA-256 are recorded in `data/dscc_boundary_source.json`; the catalogue snapshot is retained. This is the published dataset version used for reproducibility, not a claim that later legal boundary revisions do not exist.

`data/dscc_osm.json` contains real [OpenStreetMap](https://www.openstreetmap.org/copyright) road data (ODbL). Roads are downloaded over a grid spanning the polygon's bounding box, then clipped to the **polygon itself**, including holes/concave sections. Only in-boundary nodes and segments are admitted; movement leaving DSCC is excluded. One-way directions, vehicle-access restrictions, road tags and segment geometry are preserved. There is no synthetic production graph or old-area fallback. The cache carries the polygon SHA-256, so the old `data/dhaka_osm.json` cannot masquerade as DSCC.

All scales use this exact same polygon and OSM cache. Incident coordinates are sampled inside it and snapped to the nearest admitted road node. Snap offsets are metadata, not road access from a building entrance; off-road last-metre access is outside this foundation model.

Refresh data only when needed (requires Internet; Overpass may be temporarily unavailable):

```powershell
python -m emergency_lab.study_area --download-boundary
python -m emergency_lab.study_area --download-roads
# Optional alternate acquisition for uncached tiles if Overpass is unavailable:
python -m emergency_lab.study_area --download-roads --osm-api
```

The road downloader resumes sixteen cached tiles in `data/dscc_download_tiles/`, subdividing failed requests or OSM API node-limit responses when needed. The optional read-only [OSM map API](https://wiki.openstreetmap.org/wiki/API_v0.6#Retrieving_map_data_by_bounding_box:_GET_/api/0.6/map) returns the same underlying real OSM objects; it introduces no routing service. It validates the merged graph before replacing the main cache. Refreshing the boundary may invalidate the existing road cache. A failed/incomplete download is never substituted with a random graph. Cache coordinates and OSM source timestamps are preserved for reproducibility.

## Scope and architecture

```text
DSCC administrative polygon + real OSM roads
                    ↓
        Directed Road Accessibility
                    ↓
     Emergency + Resource Generation
                    ↓
   Multi-resource Incident Requirements
                    ↓
           CSP Variables / Domains
                    ↓
      Shared Constraint / Schedule Checks
                    ↓
       FC / MAC / CBJ / Min-Conflicts allocation search
                    ↓
          Validated dispatch + metrics
```

`OSMRoadAccessibility.can_reach(source, destination)` returns a boolean. `check(resource, destination)` returns only availability and a reason. It explores directed open connections and caches reachable sets, with invalidation when conditions change. There is no predecessor tree, selected path, shortest/fastest path, route ranking or route metric.

Road states `blocked`, `flooded`, `accident`, `unavailable` and `inaccessible` close the affected directed edges. `congested` is an annotation and leaves access open; it does not change response allowances. `set_conditions()` normally changes both directions of the same physical segment; callers may request directed-only changes. Dynamic overlays are saved separately. A single blocked edge excludes a candidate only if **all** available directed connections are lost.

### Deadlines and resource usage

Deadlines deliberately use a simple **fixed response allowance**, not a calculated road travel time:

```text
earliest departure = max(incident release, unit busy-until, previous completion)
earliest response  = earliest departure + configured allowance for resource type
potentially eligible if access exists AND earliest response <= deadline
unit occupied until response + incident service duration
```

Defaults in `config/response_policy.json`: ambulance 8, fire brigade 10, rescue 12, SWAT 12 minutes. These are configurable lab assumptions, not real ETA guarantees. Tight deadlines can correctly leave empty domains. Resource speed and cost-per-km fields remain in the unchanged data model for compatibility but do not influence domains or select routes. A proposed dispatch's service operating cost is service minutes × resource cost-per-minute; no distance or route cost is calculated or optimized.

`build_csp()` performs unary potential-feasibility filtering. It does **not** reserve a unit independently for each variable or prove a whole allocation feasible. `ScheduleConstraints` checks proposed partial bindings, permits sequential reuse from the previous incident location, rejects same-incident reuse of one physical unit, and validates complete coverage. It contains no branching search.

### Scales and scarcity

Central defaults in `emergency_lab/config.py`:

| Scale | Default incidents | Intended range |
|---|---:|---:|
| small | 25 | 20–30 |
| medium | 125 | 100–150 |
| large | 275 | 200–350 |

Live fleet counts are derived in `generation.derive_fleet()` from **generated requirement demand**, service duration, a planning response allowance, horizon, utilization target, reserve, scenario supply/disabled fraction and type ratios. This implicitly accounts for type and severity distributions. Counts are capped proportionately by `maximum_units_per_incident` (default 0.75); every requirement does not get a dedicated unit. The legacy second number in each `SCALES` tuple is retained for archived fixtures and is not the active fleet-sizing rule.

`config/scenario_policy.json` documents the editable numeric assumptions: target utilization 0.60, reserve 1.10, minimum demanded-type count 2, per-type ratios, service/deadline tables and scenario mixes. The ten-minute fleet planning allowance is a sizing assumption, separate from the type-specific deadline policy. Resources are prepositioned at sampled demand locations in this lab generator. Availability/capability differences and the fleet cap create contention; no global feasibility is promised by generation.

Available profiles: `normal`, `rush_hour`, `heavy_traffic`, `major_fire`, `flood`, `earthquake`, `security`, `mixed`. Incident mix, severity, burst timing, clustering, disabled/busy units, supply and closures vary by profile. All runs accept reproducible seeds. Congestion has no routing/ETA objective.

## Output and verification

Each output directory contains:

- `scenario.json`: incidents, multiple requirement slots, inventory and generation policy.
- `csp.json`: variables, feasible candidate sets, constraint names and every rejection reason.
- `summary.json`: environment identity, graph/domain counts and potential feasibility; `solver_run` is false for inspection and true when `--solve` is used.
- `study_area.json`: exact boundary used.
- `road_conditions.json`: directed overlay for reproducible replay.
- `index.html`: offline foundation and optional Phase 2 dispatch report.
- `accessibility_demo.json` with `--verify-access-filter`: before/after domain for one initially eligible real resource. All outgoing real OSM edges at its source are temporarily closed, loss of access removes it, and original conditions are restored. This is an explicit diagnostic closure, separate from the generated scenario.

The active tests cover polygon inclusion, directed connectivity, closure/cache invalidation, multi-resource domains, compatibility/capability/capacity, availability, fixed deadlines, sequential reuse and disabled out-of-scope entry points. DSCC integration tests additionally exercise the saved real environment and all scales. Tiny hand-made graphs in unit tests are isolated fixtures, never a production fallback.

## Preserved history and next phase

The workspace already contained later-phase solvers and evaluation code. Optimized backtracking has now been adapted to the Phase 1 accessibility contract. Backjumping has been adapted in Phase 3 to the current interfaces. Min-Conflicts has now been adapted in Phase 4 to the current shared constraints. Historical route-based evaluation remains **disabled**; use the current Phase 4 experiments instead. The former route-witness engine, route-quality scorer and route-drawing UI are retired. `routing.FeasibilityRouter` raises an explanatory error. Earlier reports under `results/`, old configs and `docs/PHASE_HISTORY.md`, `DEMO.md`, `METHODOLOGY.md`, `VIVA.md` are **historical**, use the old study area/semantics, and are not evidence for this revision. Their associated tests are preserved under `tests/legacy/` and excluded from default discovery.

Phase 2 uses `CSP.variables`, `CSP.domains`, `candidate_checks` and `ScheduleConstraints`. Binary/global scheduling consistency is rechecked during propagation, because initial domains only express potential feasibility. Requirement IDs remain independent even for the same incident. Phase 3 now derives reduced failed-check decision causes and uses them for genuine backjumping. Live reversible records and bounded histories remain shared with Phase 2. Minimum-cardinality conflict sets are not claimed.

See `docs/DSCC_PHASE1_CHANGES.md` for the Phase 1 environment-migration inventory and `docs/PHASE2_BACKTRACKING.md` for the current solver changes and results.


</details>
