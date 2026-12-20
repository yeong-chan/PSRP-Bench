"""
SearchSolver: A*, WA* and GBFS search for PSRP plans.
The obstacle-relaxation heuristic h (code name h_d) also serves as the RL potential.
"""
import heapq
import time
from collections import deque
from typing import List, Optional
from .block import Block
from .game_state import GameState

# hd_impl choices: "dom" (default; dominance pruning + inner A*) or "legacy" (plain Dijkstra).
HD_IMPLS = ("dom", "legacy")
# heuristic_mode choices:
#   "hd"  : h (default)
#   "h0"  : h_0(s) = M + (W - t_w - x_t) if the target is not at the exit, else 0 (ignores all blocks)
#   "zero": h = 0, so A* becomes uniform-cost search
# All three are admissible and consistent, with zero <= h_0 <= h_d.
H_MODES = ("hd", "h0", "zero")


def _moves_non_target(state) -> bool:
    """True if the move producing state relocated or retrieved (TR) a non-target block.
    Then h_d(state) >= h_d(parent) - 100, since the lost path cost is at most one blocker.
    For modes "h0" and "zero" h is unchanged, so the bound h(p) - M still holds."""
    if state.move_type == "TR":
        return True
    i = state.last_moved_block_index
    return i is not None and 0 <= i < len(state.blocks) and not state.blocks[i].is_target


class HeuristicTimeout(Exception):
    """heuristic() ran past the time_limit deadline in solve().

    partial_lb is a valid lower bound on h_d of the state; solve() records it as lb_raw.
    legacy: minimum cost on the Dijkstra frontier + M. dom: minimum f on the inner A* frontier + M
    (or the column-cut bound + M if the deadline had already passed at the call start).
    """
    def __init__(self, partial_lb: float):
        super().__init__(f"heuristic() deadline exceeded (partial_lb={partial_lb})")
        self.partial_lb = partial_lb


class SearchSolver:
    def __init__(self, w: int, h: int, hd_pop_budget: Optional[int] = None,
                 profile_hd: bool = False, residual=None, residual_a: float = 0.0,
                 bound: Optional[float] = None, res_lazy: str = "hd", lazy_proxy: str = "lb",
                 M: float = 100, hd_impl: str = "dom", heuristic_mode: str = "hd", yard=None):
        """
        yard: Yard or None. None keeps the plain rectangular yard with an east exit; otherwise the general
            path (blocked cells, several exits, polyomino blocks) is used.
        heuristic_mode: "hd" (default), "h0" or "zero"; see H_MODES. "h0" is h_0(s) = M + (W - t_w - x_t),
            0 at the goal; it is admissible, consistent and <= h_d. "zero" is h = 0 (uniform-cost search);
            the early exit in solve() never fires for it.
        hd_impl: "dom" (default; dominance pruning + inner A* with a column-cut bound) or "legacy" (Dijkstra).
            Both give identical h_d values, hence identical expansions and solutions; only time differs.
        hd_pop_budget: cap K on inner-search pops per heuristic() call; when exceeded the frontier minimum + M
            is returned. This stays admissible but is not consistent, so optimality is no longer guaranteed.
            Pop counts differ between the two implementations. None = unlimited.
        profile_hd: if True, append the time of each uncached heuristic() call to self.hd_call_times.
        """
        if hd_impl not in HD_IMPLS:
            raise ValueError(f"hd_impl must be one of {HD_IMPLS}: {hd_impl!r}")
        if heuristic_mode not in H_MODES:
            raise ValueError(f"heuristic_mode must be one of {H_MODES}: {heuristic_mode!r}")
        self.hd_impl = hd_impl
        self.heuristic_mode = heuristic_mode
        self.w, self.h = w, h
        self.yard = yard
        # Move cost constant: J = M * moves + total distance (lexicographic when M is large).
        self.M = float(M)
        self.hd_pop_budget = hd_pop_budget
        # Optional residual: h = h_d + a * r(state), r from a lookup table of structural features. With bound=B,
        # w*h is capped at B*h_d. The lazy lower bound uses h_d only (valid since r >= 0).
        self.residual = residual
        self.residual_a = float(residual_a)
        self.res_bound = bound
        # res_lazy: "hd" = lazy bound from pure h_d (valid, more requeues); "parent" = parent's combined h
        # (not a bound, fewer requeues).
        self.res_lazy = res_lazy
        # lazy_proxy: "parent" = child's lazy key taken from the parent's h (edge cost not subtracted); not a bound.
        self.lazy_proxy = lazy_proxy
        self.profile_hd = profile_hd
        self.hd_call_times: List[float] = []
        self._deadline: Optional[float] = None  # set by solve(); checked by heuristic()
        self._tb_sign = 1  # set by solve(tiebreak=)
        self._pmode, self._pw, self._dwa_N = "wa", 1.0, 1.0
        # access="last": closed-list dominance pruning; if False, only identical reachable sets count as duplicates.
        self.access_dominance = True
        # Blocks pushed by the relaxed optimal path in the last heuristic() call (bitmask over state.blocks indices).
        # Updated only when an exit label is popped. With several optimal relaxed paths, dom and legacy may differ.
        self._last_pushed = None
        self.stats = self._fresh_stats()
        self._h_cache = {}  # reset per solve(); memoizes _h()
        self._hd_cache = {}

    @staticmethod
    def _fresh_stats() -> dict:
        """Per-solve() statistics.
        nodes: expansions; expanded/hd_calls: real heuristic() calls; generated: successors passing visited;
        requeued: lazy re-insertions; hd_time: seconds in heuristic(); hd_budget_hits: budget-capped returns;
        lb/lb_raw: lower bound on C* if unsolved; status: solved/unsolved/root_hd_timeout/hd_timeout/node_limit."""
        return {"nodes": 0, "expanded": 0, "hd_calls": 0, "generated": 0, "requeued": 0,
                "hd_time": 0.0, "hd_budget_hits": 0,
                "time": "0s", "len": 0, "lb": None, "lb_raw": None, "status": None}

    def _is_physically_possible(self, blocks: List[Block], transporter_limit) -> bool:
        """
        Check by BFS whether the target can reach the exit when only immovable blocks are walls.
        """
        if self.yard is not None:
            from .geometry import relaxed_exit_reachable
            target = next((b for b in blocks if b.is_target), None)
            if not target:
                return False
            lim = transporter_limit if isinstance(transporter_limit, (int, float)) else float("inf")
            walls = set()
            for b in blocks:
                if not b.is_target and b.weight > lim:
                    walls |= b.cells()
            return relaxed_exit_reachable(self.yard, target, walls)
        target = next((b for b in blocks if b.is_target), None)
        if not target:
            return False
        limit = (
            transporter_limit
            if isinstance(transporter_limit, (int, float))
            else float("inf")
        )
        static_obstacles = set()
        for b in blocks:
            if b.is_target:
                continue
            if b.weight > limit:
                for r in range(b.h):
                    for c in range(b.w):
                        static_obstacles.add((b.x + c, b.y + r))

        queue = deque([(target.x, target.y)])
        visited = {(target.x, target.y)}
        while queue:
            cx, cy = queue.popleft()
            if cx + target.w == self.w:
                return True
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx <= self.w - target.w and 0 <= ny <= self.h - target.h):
                    continue
                is_collided = False
                for r in range(target.h):
                    for c in range(target.w):
                        if (nx + c, ny + r) in static_obstacles:
                            is_collided = True
                            break
                    if is_collided:
                        break
                if not is_collided and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))
        return False

    def _h(self, state: GameState) -> float:
        """Memoized heuristic() (per solve()).

        Keyed by place_key; safe because the transporter is fixed within a solve(). Forces h = 0 at goal
        states: heuristic() returns M there, which would inflate the goal's f and delay finding it.
        """
        k = state.place_key()
        v = self._h_cache.get(k)
        if v is None:
            if state.is_solved():
                v = 0.0; hd = 0.0
            else:
                t0 = time.perf_counter()
                v = hd = self.heuristic(state)
                if self.residual is not None and self.residual_a > 0 and self._last_pushed is not None:
                    v = hd + self.residual_a * self.residual(state, self._last_pushed)
                    if self.res_bound is not None:
                        v = min(v, (self.res_bound / self._pw) * hd)
                dt = time.perf_counter() - t0
                self.stats["hd_time"] += dt
                if self.profile_hd:
                    self.hd_call_times.append(dt)
            self._h_cache[k] = v
            self._hd_cache[k] = hd
        return v

    def _hd_of(self, state) -> float:
        """Cached pure h_d (for lazy bounds); _h must have been called on the state first."""
        return self._hd_cache.get(state.place_key(), 0.0)

    def heuristic(self, state: GameState) -> float:
        """
        Relaxation-based admissible heuristic h (h_d): the target may pass through movable blocks.
        Cost: M per target move, M per movable obstacle crossed, +1 per cell of distance,
        i.e. h_d = M + D, D = min over paths rho of (|rho| + M * #movable blocks overlapped by rho).
        Returns 999999 if the exit is unreachable. The value does not depend on hd_impl.
        Also used as the potential for RL reward shaping.
        For heuristic_mode "h0"/"zero" that mode's value is returned instead.
        """
        mode = self.heuristic_mode
        if mode != "hd":
            self.stats["expanded"] += 1  # counted like h_d calls (hd_calls)
            self.stats["hd_calls"] += 1
            return self._heuristic_h0(state) if mode == "h0" else 0.0
        if state.yard is not None:
            return self._heuristic_dom_general(state) if self.hd_impl == "dom" else self._heuristic_legacy_general(state)
        if self.hd_impl == "dom":
            return self._heuristic_dom(state)
        return self._heuristic_legacy(state)

    def _heuristic_h0(self, state: GameState) -> float:
        """h_0(s) = M + (W - t_w - x_t) if the target is not at the exit, else 0 (also 0 with no target).

        Ignores all blocks, so it further relaxes h_d: h_d >= M + |rho| >= h_0. States whose exit is
        unreachable also get this value (admissibility is unaffected).
        General yards: M + geodesic distance from the target origin to an exit origin in the empty yard.
        """
        if state.yard is not None:
            t = next((b for b in state.blocks if b.is_target), None)
            if t is None or state.is_solved():
                return 0.0
            d = state.yard.origin_dist(t.offsets()).get((t.x, t.y))
            return self.M + (d if d is not None else 0)
        t = next((b for b in state.blocks if b.is_target), None)
        if t is None:
            return 0.0
        dx = self.w - t.w - t.x
        return 0.0 if dx <= 0 else self.M + dx

    def _heuristic_dom(self, state: GameState) -> float:
        """h (h_d) via dominance pruning + inner A*; same value as the legacy implementation.

        Label (o, P, c): o = target origin, P = bitmask of movable blocks overlapped so far, c = distance + M*|P|.
        1. Dominance: drop (o, P, d) if a settled label (P', d') at the same origin has P' subset of P and d' <= d.
        2. Inner A* with h_in(o, P) = (max_x - o_x) + M * LB, where LB sums, over a chain of columns that share
           no blocks, the minimum number of new blocks each column must overlap (admissible). The bound is
           not consistent, so labels are reopened on cheaper costs; the first exit label popped is optimal.
        Ties on f pop the larger c first. Returns the exit label's c + M, 999999 if unreachable, 0 if no target.

        Deadline: checked once at call start and every 256 pops; raises HeuristicTimeout with a lower bound
        (frontier minimum f + M). hd_pop_budget returns the same bound when pops exceed K.
        """
        self.stats["expanded"] += 1  # legacy name (= number of real heuristic() calls)
        self.stats["hd_calls"] += 1

        blocks = state.blocks
        target = next((b for b in blocks if b.is_target), None)
        if not target:
            return 0
        limit = (
            state.transporter
            if isinstance(state.transporter, (int, float))
            else float("inf")
        )
        W, H = self.w, self.h
        tw, th = target.w, target.h
        max_x, max_y = W - tw, H - th
        if max_x < 0 or max_y < 0:
            return 999999
        W1, H1 = max_x + 1, max_y + 1
        assert W1 * H1 < 1024, "grid too large; increase SHIFT"
        M = self.M
        INF = float("inf")

        # Cell map and per-column block sets.
        # cell: 0 empty, -1 over-payload block (wall; takes precedence), else 1 << block index.
        # colmask[x]: movable blocks whose origin-column span contains x (rows and walls ignored); spans are contiguous.
        cell = [0] * (W * H)
        colmask = [0] * W1
        for i, b in enumerate(blocks):
            if b.is_target:
                continue
            r0, r1 = max(b.y, 0), min(b.y + b.h, H)
            c0, c1 = max(b.x, 0), min(b.x + b.w, W)
            if b.weight > limit:
                for r in range(r0, r1):
                    base = r * W
                    for c in range(c0 + base, c1 + base):
                        cell[c] = -1
            else:
                bit = 1 << i
                for r in range(r0, r1):
                    base = r * W
                    for c in range(c0 + base, c1 + base):
                        if cell[c] != -1:
                            cell[c] = bit
                for x in range(max(0, b.x - tw + 1), min(max_x, b.x + b.w - 1) + 1):
                    colmask[x] |= bit

        # Per-origin overlap bitmask (same as legacy; -1 = blocked by a wall). OR-ing footprint cells row-wise
        # then column-wise propagates -1 automatically.
        hwin = []
        for y in range(H):
            row = cell[y * W:(y + 1) * W]
            acc = row[:W1]
            for c in range(1, tw):
                acc = [a | b for a, b in zip(acc, row[c:])]
            hwin.append(acc)
        overlap = []
        for oy in range(H1):
            acc = hwin[oy]
            for r in range(1, th):
                acc = [a | b for a, b in zip(acc, hwin[oy + r])]
            overlap.extend(acc)

        # Column-cut bound (chain chosen at P = empty). cm0[x] = min over y of |overlap| at non-wall origins
        # (INF if the whole column is wall). chain[s] = (cm0, B_x) of columns s..max_x sharing no blocks, maximizing
        # the cm0 sum (DP from the right); None if a column in s..max_x is all wall (exit unreachable).
        cm0 = [INF] * W1
        for oy in range(H1):
            base = oy * W1
            for x in range(W1):
                ov = overlap[base + x]
                if ov >= 0:
                    k = ov.bit_count()
                    if k < cm0[x]:
                        cm0[x] = k
        T = [0] * (W1 + 1)
        chain = [()] * (W1 + 1)
        for x in range(W1 - 1, -1, -1):
            c0 = cm0[x]
            if c0 == INF:
                T[x], chain[x] = INF, None
                continue
            nx, bx = x + 1, colmask[x]
            if bx:
                while nx < W1 and (colmask[nx] & bx):
                    nx += 1
            take = c0 + T[nx]
            if c0 > 0 and take > T[x + 1]:
                T[x] = take
                chain[x] = None if chain[nx] is None else ((c0, bx),) + chain[nx]
            else:
                T[x], chain[x] = T[x + 1], chain[x + 1]

        # Inner A* with dominance pruning
        sx, sy = target.x, target.y
        if sx >= max_x:  # target already in the exit column
            self._last_pushed = 0
            return 0 + M
        ch = chain[sx + 1]
        if ch is None:  # a wall-only column blocks the way to the exit
            return 999999
        h0 = (max_x - sx) + M * sum(c for c, _ in ch)
        deadline = self._deadline
        if deadline is not None and time.time() > deadline:
            raise HeuristicTimeout(h0 + M)
        SHIFT = 10
        budget = self.hd_pop_budget
        # heap entry: (f, -c, x, y, P); ties on f pop the larger c first
        pq = [(h0, -0.0, sx, sy, 0)]
        vis = {}  # (P << SHIFT) | origin -> lowest c found
        dom = {}  # origin -> settled [(P, d)] for dominance
        _pop, _push = heapq.heappop, heapq.heappush
        pops = 0

        while pq:
            f, negc, cx, cy, pushed = _pop(pq)
            cost = -negc
            if cx == max_x:
                self._last_pushed = pushed  # blocks pushed by the relaxed optimal path
                return cost + M
            pops += 1
            if budget is not None and pops > budget:
                self.stats["hd_budget_hits"] += 1
                return f + M
            if deadline is not None and (pops & 255) == 0 and time.time() > deadline:
                raise HeuristicTimeout(f + M)
            idx = cy * W1 + cx
            key = (pushed << SHIFT) | idx
            if cost > vis.get(key, INF):
                continue  # a cheaper copy of this label was already pushed
            vis[key] = cost
            # Dominance: drop if a settled (P', d') at this origin has P' subset of P and d' <= d
            d = cost - M * pushed.bit_count()
            lst = dom.get(idx)
            if lst is None:
                dom[idx] = [(pushed, d)]
            else:
                dominated = False
                for pp, dd in lst:
                    if dd <= d and not (pp & ~pushed):
                        dominated = True
                        break
                if dominated:
                    continue
                lst.append((pushed, d))

            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if nx < 0 or nx > max_x or ny < 0 or ny > max_y:
                    continue
                nidx = ny * W1 + nx
                ov = overlap[nidx]
                if ov < 0:  # blocked by an immovable block
                    continue
                newly = ov & ~pushed
                if newly:
                    nc = cost + 1 + M * newly.bit_count()
                    npd = pushed | newly
                else:
                    nc = cost + 1
                    npd = pushed
                nk = (npd << SHIFT) | nidx
                if nc < vis.get(nk, INF):
                    vis[nk] = nc
                    if nx == max_x:
                        hn = 0.0
                    else:
                        ch = chain[nx + 1]
                        if ch is None:
                            continue
                        t = 0
                        for c, bx in ch:
                            r = c - (npd & bx).bit_count()
                            if r > 0:
                                t += r
                        hn = (max_x - nx) + M * t
                    _push(pq, (nc + hn, -nc, nx, ny, npd))

        return 999999

    def _heuristic_legacy(self, state: GameState) -> float:
        """h (h_d) via plain Dijkstra over labels (origin, pushed-block set); same value as _heuristic_dom."""
        self.stats["expanded"] += 1  # legacy name (= number of real heuristic() calls)
        self.stats["hd_calls"] += 1  # same value; name matches NeuralSolver.stats["hd_calls"]

        target = next((b for b in state.blocks if b.is_target), None)
        if not target:
            return 0
        limit = (
            state.transporter
            if isinstance(state.transporter, (int, float))
            else float("inf")
        )

        # cell map
        grid_map = {}
        immobile_cells = set()
        for i, b in enumerate(state.blocks):
            if b.is_target:
                continue
            if b.weight > limit:
                for r in range(b.h):
                    for c in range(b.w):
                        immobile_cells.add((b.x + c, b.y + r))
            else:
                for r in range(b.h):
                    for c in range(b.w):
                        grid_map[(b.x + c, b.y + r)] = i

        # Per-origin precompute: footprint collisions and overlapped blocks depend only on the origin,
        # so compute them once per call instead of at every Dijkstra pop.
        tw, th = target.w, target.h
        max_x, max_y = self.w - tw, self.h - th
        if max_x < 0 or max_y < 0:
            return 999999

        # The pushed set is an integer bitmask (cheaper hashing/union than frozenset); origins use flat
        # indices (oy*W1+ox) in lists instead of dicts.
        W1, H1 = max_x + 1, max_y + 1
        overlap = [-1] * (W1 * H1)  # -1 = blocked by an immovable block, else bitmask
        for ox in range(W1):
            for oy in range(H1):
                hit_wall = False
                mask = 0
                for r in range(th):
                    yy = oy + r
                    for c in range(tw):
                        pos = (ox + c, yy)
                        if pos in immobile_cells:
                            hit_wall = True
                            break
                        i = grid_map.get(pos)
                        if i is not None:
                            mask |= 1 << i
                    if hit_wall:
                        break
                if not hit_wall:
                    overlap[oy * W1 + ox] = mask

        # Dijkstra; visited key packed as (pushed << 10) | flat_index (safe while flat_index < 1024).
        assert W1 * H1 < 1024, "grid too large; increase SHIFT"
        SHIFT = 10
        pq = [(0, target.x, target.y, 0)]
        visited_states = {}
        exit_x = max_x            # cx + tw == self.w  <=>  cx == self.w - tw
        INF = float("inf")
        _pop, _push = heapq.heappop, heapq.heappush
        budget = self.hd_pop_budget
        deadline = self._deadline
        pops = 0

        while pq:
            cost, cx, cy, pushed = _pop(pq)
            if cx == exit_x:
                self._last_pushed = pushed  # blocks pushed by the relaxed optimal path (bitmask over state.blocks)
                return cost + self.M
            pops += 1
            # Budget/deadline: the popped cost lower-bounds every unpopped state (the exit included),
            # so cost + M is an admissible lower bound on h_d.
            if budget is not None and pops > budget:
                self.stats["hd_budget_hits"] += 1
                return cost + self.M
            if deadline is not None and (pops & 255) == 0 and time.time() > deadline:
                raise HeuristicTimeout(cost + self.M)
            idx = cy * W1 + cx
            key = (pushed << SHIFT) | idx
            if cost > visited_states.get(key, INF):
                continue
            visited_states[key] = cost

            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if nx < 0 or nx > max_x or ny < 0 or ny > max_y:
                    continue
                nidx = ny * W1 + nx
                ov = overlap[nidx]
                if ov < 0:  # blocked by an immovable block
                    continue

                newly = ov & ~pushed
                if newly:
                    new_cost = cost + 1 + self.M * newly.bit_count()
                    new_pushed = pushed | newly
                else:
                    new_cost = cost + 1
                    new_pushed = pushed
                new_key = (new_pushed << SHIFT) | nidx
                if new_cost < visited_states.get(new_key, INF):
                    visited_states[new_key] = new_cost
                    _push(pq, (new_cost, nx, ny, new_pushed))

        return 999999

    # General path (state.yard is set): labels (origin o, overlapped movable blocks P, cost c); a step costs
    # c + 1 + M*(new blocks). At each exit origin a virtual terminal label c + M*min over lanes |lane blocks - P| is
    # pushed; the first terminal popped gives its value + M (the target's own move). If the target is already at an
    # exit origin, a terminal M*k that only clears a lane is added (no +M; k = 0 means solved, value 0).
    # Blocked cells and over-payload blocks are walls; exit origins whose lane contains a wall are unused.
    def _general_maps(self, state, target, limit):
        """Precompute shared by the general h_d: (W, H, overlap, maxa, maxb, offs, term).
        cell: 0 empty, -1 wall (over-payload block or blocked cell), else 1 << block index. overlap[o]: OR of the
        footprint at origin o = oy*W+ox (-1 = wall or outside). term[o]: lane masks of exit origin o (lanes with walls dropped)."""
        yard = state.yard
        W, H = yard.w, yard.h
        cell = [0] * (W * H)
        for (x, y) in yard.blocked:
            cell[y * W + x] = -1
        for i, b in enumerate(state.blocks):
            if b.is_target:
                continue
            if b.weight > limit:
                for (x, y) in b.cells():
                    cell[y * W + x] = -1
            else:
                bit = 1 << i
                for (x, y) in b.cells():
                    k = y * W + x
                    if cell[k] != -1:
                        cell[k] = bit
        offs = target.offsets()
        maxa = max(a for a, _ in offs)
        maxb = max(b for _, b in offs)
        flat = [b * W + a for a, b in offs]
        overlap = [-1] * (W * H)
        for oy in range(H - maxb):
            base = oy * W
            for ox in range(W - maxa):
                o = base + ox
                m = 0
                for f in flat:
                    m |= cell[o + f]
                overlap[o] = m
        term = {}
        for (ox, oy), opts in yard.exit_table(offs).items():
            o = oy * W + ox
            if overlap[o] < 0:
                continue
            lanes = []
            for _, lane in opts:
                m = 0
                for (x, y) in lane:
                    m |= cell[y * W + x]
                if m >= 0:
                    lanes.append(m)
            if lanes:
                term[o] = tuple(lanes)
        return W, H, overlap, maxa, maxb, offs, term

    @staticmethod
    def _best_lane(lanes, pushed):
        """(number of new lane blocks, lane mask), minimized."""
        best = None
        for lm in lanes:
            k = (lm & ~pushed).bit_count()
            if best is None or k < best[0]:
                best = (k, lm)
        return best

    def _heuristic_legacy_general(self, state: GameState) -> float:
        """General-yard h_d, legacy (Dijkstra) implementation; same value as _heuristic_dom_general."""
        self.stats["expanded"] += 1
        self.stats["hd_calls"] += 1
        target = next((b for b in state.blocks if b.is_target), None)
        if not target:
            return 0
        limit = state.transporter if isinstance(state.transporter, (int, float)) else float("inf")
        W, H, overlap, _, _, _, term = self._general_maps(state, target, limit)
        if not term:
            return 999999
        M = self.M
        INF = float("inf")
        SHIFT = (W * H).bit_length()
        s0 = target.y * W + target.x
        _pop, _push = heapq.heappop, heapq.heappush
        pq = [(0, 0, s0, 0)]  # (cost, kind: 0 origin label / 1 virtual exit label, origin, P)
        if s0 in term:  # target already at an exit origin: terminal that only clears the lane (no +M)
            k, lm = self._best_lane(term[s0], 0)
            if k == 0:
                self._last_pushed = 0
                return 0.0
            _push(pq, (M * k - M, 1, s0, lm))
        visited = {}
        budget, deadline, pops = self.hd_pop_budget, self._deadline, 0
        while pq:
            cost, kind, idx, pushed = _pop(pq)
            if kind:
                self._last_pushed = pushed
                return cost + M
            pops += 1
            if budget is not None and pops > budget:
                self.stats["hd_budget_hits"] += 1
                return cost + M
            if deadline is not None and (pops & 255) == 0 and time.time() > deadline:
                raise HeuristicTimeout(cost + M)
            key = (pushed << SHIFT) | idx
            if cost > visited.get(key, INF):
                continue
            visited[key] = cost
            lanes = term.get(idx)
            if lanes is not None:
                k, lm = self._best_lane(lanes, pushed)
                if k == 0:
                    self._last_pushed = pushed
                    return cost + M
                _push(pq, (cost + M * k, 1, idx, pushed | lm))
            cx, cy = idx % W, idx // W
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if nx < 0 or nx >= W or ny < 0 or ny >= H:
                    continue
                nidx = ny * W + nx
                ov = overlap[nidx]
                if ov < 0:
                    continue
                newly = ov & ~pushed
                if newly:
                    new_cost = cost + 1 + M * newly.bit_count()
                    new_pushed = pushed | newly
                else:
                    new_cost = cost + 1
                    new_pushed = pushed
                new_key = (new_pushed << SHIFT) | nidx
                if new_cost < visited.get(new_key, INF):
                    visited[new_key] = new_cost
                    _push(pq, (new_cost, 0, nidx, new_pushed))
        return 999999

    def _gate_cuts(self, state, offs, maxa, maxb, W, H, overlap, limit):
        """Per exit: (axis, terminal line T, up chain, down chain). Axis 0 = column (E/W exits), 1 = row (N/S).
        up[s] covers lines s..T (s <= T) sharing no blocks, down[s] lines s..T (s >= T); None if a line has no
        fitting origin. Exits without exit origins are skipped. The minimum over exits is an admissible bound."""
        yard = state.yard
        tab = yard.exit_table(offs)
        INF = float("inf")
        cuts = []
        for gi, g in enumerate(yard.gates):
            axis = 0 if g.d in ("E", "W") else 1
            Ts = {o[axis] for o, opts in tab.items() if any(k == gi for k, _ in opts)}
            if not Ts:
                continue
            assert len(Ts) == 1, f"exit {g.name}: exit origins are not on one line: {sorted(Ts)}"
            T = Ts.pop()
            ext = maxa if axis == 0 else maxb
            last = (W if axis == 0 else H) - 1 - ext  # max origin coordinate
            cm0 = [INF] * (last + 1)
            for o, ov in enumerate(overlap):
                if ov >= 0:
                    u = (o % W) if axis == 0 else (o // W)
                    k = ov.bit_count()
                    if k < cm0[u]:
                        cm0[u] = k
            mask = [0] * (last + 1)
            for i, b in enumerate(state.blocks):
                if b.is_target or b.weight > limit:
                    continue
                lo, hi = (b.x, b.x + b.w - 1) if axis == 0 else (b.y, b.y + b.h - 1)
                for u in range(max(0, lo - ext), min(last, hi) + 1):
                    mask[u] |= 1 << i
            up, Tup = {T + 1: ()}, {T + 1: 0}
            for x in range(T, -1, -1):
                c0 = cm0[x]
                if c0 == INF:
                    up[x], Tup[x] = None, INF
                    continue
                nx, bx = x + 1, mask[x]
                if bx:
                    while nx <= T and (mask[nx] & bx):
                        nx += 1
                take = c0 + Tup[nx]
                if c0 > 0 and take > Tup[x + 1]:
                    Tup[x] = take
                    up[x] = None if up[nx] is None else ((c0, bx),) + up[nx]
                else:
                    up[x], Tup[x] = up[x + 1], Tup[x + 1]
            down, Tdn = {T - 1: ()}, {T - 1: 0}
            for x in range(T, last + 1):
                c0 = cm0[x]
                if c0 == INF:
                    down[x], Tdn[x] = None, INF
                    continue
                nx, bx = x - 1, mask[x]
                if bx:
                    while nx >= T and (mask[nx] & bx):
                        nx -= 1
                take = c0 + Tdn[nx]
                if c0 > 0 and take > Tdn[x - 1]:
                    Tdn[x] = take
                    down[x] = None if down[nx] is None else ((c0, bx),) + down[nx]
                else:
                    down[x], Tdn[x] = down[x - 1], Tdn[x - 1]
            cuts.append((axis, T, up, down))
        return cuts

    def _heuristic_dom_general(self, state: GameState) -> float:
        """General-yard h_d via dominance pruning + inner A* (eta = min over exits of the cut bound); same value as legacy.
        eta is not consistent, so labels are reopened on cheaper costs."""
        self.stats["expanded"] += 1
        self.stats["hd_calls"] += 1
        target = next((b for b in state.blocks if b.is_target), None)
        if not target:
            return 0
        limit = state.transporter if isinstance(state.transporter, (int, float)) else float("inf")
        W, H, overlap, maxa, maxb, offs, term = self._general_maps(state, target, limit)
        if not term:
            return 999999
        M = self.M
        INF = float("inf")
        cuts = self._gate_cuts(state, offs, maxa, maxb, W, H, overlap, limit)

        def eta(x, y, P):
            best = INF
            for axis, T, up, down in cuts:
                u = x if axis == 0 else y
                if u == T:
                    return 0.0
                ch = up.get(u + 1) if u < T else down.get(u - 1)
                if ch is None:
                    continue
                t = 0
                for c, bx in ch:
                    r = c - (P & bx).bit_count()
                    if r > 0:
                        t += r
                v = abs(T - u) + M * t
                if v < best:
                    best = v
            return best

        sx, sy = target.x, target.y
        s0 = sy * W + sx
        _pop, _push = heapq.heappop, heapq.heappush
        pq = []  # heap entry: (f, -c, kind: 0 origin / 1 virtual exit, origin, P)
        if s0 in term:  # target already at an exit origin (same convention as legacy)
            k, lm = self._best_lane(term[s0], 0)
            if k == 0:
                self._last_pushed = 0
                return 0.0
            v0 = M * k - M
            _push(pq, (v0, -v0, 1, s0, lm))
        h0 = eta(sx, sy, 0)
        if h0 == INF and not pq:
            return 999999
        deadline = self._deadline
        if deadline is not None and time.time() > deadline:
            raise HeuristicTimeout(min(h0, pq[0][0] if pq else INF) + M)
        if h0 < INF:
            _push(pq, (h0, -0.0, 0, s0, 0))
        SHIFT = (W * H).bit_length()
        budget = self.hd_pop_budget
        vis, dom = {}, {}
        pops = 0
        while pq:
            f, negc, kind, idx, pushed = _pop(pq)
            cost = -negc
            if kind:
                self._last_pushed = pushed
                return cost + M
            pops += 1
            if budget is not None and pops > budget:
                self.stats["hd_budget_hits"] += 1
                return f + M
            if deadline is not None and (pops & 255) == 0 and time.time() > deadline:
                raise HeuristicTimeout(f + M)
            key = (pushed << SHIFT) | idx
            if cost > vis.get(key, INF):
                continue
            vis[key] = cost
            d = cost - M * pushed.bit_count()
            lst = dom.get(idx)
            if lst is None:
                dom[idx] = [(pushed, d)]
            else:
                if any(dd <= d and not (pp & ~pushed) for pp, dd in lst):
                    continue
                lst.append((pushed, d))
            lanes = term.get(idx)
            if lanes is not None:
                k, lm = self._best_lane(lanes, pushed)
                if k == 0:
                    self._last_pushed = pushed
                    return cost + M
                tc = cost + M * k
                _push(pq, (tc, -tc, 1, idx, pushed | lm))
            cx, cy = idx % W, idx // W
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if nx < 0 or nx >= W or ny < 0 or ny >= H:
                    continue
                nidx = ny * W + nx
                ov = overlap[nidx]
                if ov < 0:
                    continue
                newly = ov & ~pushed
                if newly:
                    nc = cost + 1 + M * newly.bit_count()
                    npd = pushed | newly
                else:
                    nc = cost + 1
                    npd = pushed
                nk = (npd << SHIFT) | nidx
                if nc < vis.get(nk, INF):
                    vis[nk] = nc
                    hn = eta(nx, ny, npd)
                    if hn == INF:
                        continue
                    _push(pq, (nc + hn, -nc, 0, nidx, npd))
        return 999999

    def solve(
        self,
        blocks: List[Block],
        algo: str = "astar",
        transporter=False,
        temp_retrieve: bool = False,
        ti_enabled: bool = True,
        node_limit: int = 70000,
        time_limit: float = None,
        lazy: bool = True,
        tiebreak: str = "g",
        checkpoints: Optional[List[float]] = None,
        access: str = "exit",
    ) -> List[GameState]:
        """Run the search; return the path of GameStates ([] if unsolved; see self.stats["status"]).

        checkpoints: elapsed-second marks; at the first pop after each, {t, elapsed, nodes, hd_calls, generated,
            open_min_key} is appended to self.stats["checkpoints"]. open_min_key lower-bounds C* when w = 1.
        stop_request: set externally to a reason string to stop at the next pop with that status and a lower bound.
        tiebreak: "g" (smaller g first) or "deep" (larger g first on equal f); changes expansion order only.
        lazy: lazy heuristic evaluation. Children are pushed with the lower bound max(0, h(parent) - edge cost),
            valid because h_d is consistent; the real h is computed at pop and the node is requeued if its key grew.
            lazy=False evaluates h eagerly for every generated child.
        access: access rule, "exit" (default) or "last". Under "last" the closed list is keyed by state_key()
            (layout + reachable blocks). h ignores the access rule, so the h cache uses the layout key.
        """
        start_time = time.time()
        self.stats = self._fresh_stats()
        self._h_cache = {}
        self._hd_cache = {}
        self.hd_call_times = []
        # Internal heuristic() deadline, so a long-running inner search can be interrupted.
        self._deadline = (start_time + time_limit) if time_limit else None
        self._cps = sorted(float(c) for c in checkpoints) if checkpoints else []
        if checkpoints:
            self.stats["checkpoints"] = []
        self.stop_request = None
        try:
            self._tb_sign = -1 if tiebreak == "deep" else 1
            return self._solve_impl(blocks, algo, transporter, temp_retrieve, ti_enabled,
                                    node_limit, time_limit, lazy, start_time, access)
        finally:
            self._deadline = None

    def _solve_impl(self, blocks, algo, transporter, temp_retrieve, ti_enabled,
                    node_limit, time_limit, lazy, start_time, access="exit"):

        if isinstance(transporter, (int, float)):
            target = next((b for b in blocks if b.is_target), None)
            if target and target.weight > transporter:
                self.stats["status"] = "infeasible"
                return []
            if not self._is_physically_possible(blocks, transporter):
                self.stats["time"] = f"{time.time() - start_time:.4f}s"
                self.stats["status"] = "infeasible"
                return []

        initial = GameState(
            blocks,
            self.w,
            self.h,
            transporter=transporter,
            temp_retrieve=temp_retrieve,
            ti_enabled=ti_enabled,
            move_type="Initial",
            yard=self.yard,
            access=access,
        )

        # Priority: astar/wa_W: g + W*h (WA*); xdp_W/xup_W: Chen-Sturtevant convex priorities (W*C* bound);
        # dwa_W: dynamic weighting g + (1 + (W-1)*max(0, 1 - d/N))*h, N = 2*ceil(h(root)/M); gbfs: h.
        # All are monotone in h, so lazy lower-bound keys stay valid.
        if algo == "gbfs":
            weight = 1.0; self._pmode = "gbfs"
        elif algo == "astar":
            weight = 1.0; self._pmode = "wa"
        else:
            kind, _, wstr = algo.rpartition("_")
            weight = float(wstr)
            self._pmode = {"wa": "wa", "xdp": "xdp", "xup": "xup", "dwa": "dwa"}[kind]
        self._pw = weight
        self._dwa_N = 1.0

        try:
            h_init = self._h(initial)
        except HeuristicTimeout as e:
            # time ran out at the root h; partial_lb still lower-bounds C*
            self._finish(start_time, "root_hd_timeout", e.partial_lb)
            return []
        initial.h_val = h_init
        initial.g_val = 0

        if self._pmode == "dwa":
            import math as _m
            self._dwa_N = max(1.0, 2.0 * _m.ceil(h_init / self.M))
        initial_f = self._priority(0, h_init, 0)
        # heap entry: (key, g, state, h_exact)
        open_list = [(initial_f, 0, initial, True)]
        visited = {}
        last_rule = initial.access != "exit"

        while open_list:
            if self.stats["nodes"] >= node_limit:
                # Keep the raw min f as the bound (flooring to moves would lose information; lb kept for old consumers).
                self._finish(start_time, "node_limit", open_list[0][0])
                return []

            if self._cps or self.stop_request:
                _el = time.time() - start_time
                while self._cps and _el >= self._cps[0]:
                    s = self.stats
                    s["checkpoints"].append({
                        "t": self._cps.pop(0), "elapsed": round(_el, 3), "nodes": s["nodes"],
                        "hd_calls": s["hd_calls"], "generated": s["generated"],
                        "open_min_key": open_list[0][0]})
                if self.stop_request:
                    self._finish(start_time, str(self.stop_request), open_list[0][0])
                    return []

            if time_limit and (time.time() - start_time) > time_limit:
                # Record a lower bound on the time_limit path too.
                self._finish(start_time, "time_limit", open_list[0][0] if open_list else 0.0)
                return []

            key, _tb, curr, h_exact = heapq.heappop(open_list)
            g_cur = curr.g_val

            if not h_exact:
                # lazy evaluation: compute the real h now
                try:
                    h_true = self._h(curr)
                except HeuristicTimeout as e:
                    # This node's true f >= g_cur + partial_lb*w; the rest are >= the frontier minimum.
                    # Their min lower-bounds C* (the exact A* bound when weight = 1).
                    lb = g_cur + e.partial_lb * weight
                    if open_list:
                        lb = min(lb, open_list[0][0])
                    self._finish(start_time, "hd_timeout", lb)
                    return []
                curr.h_val = h_true
                true_key = self._priority(g_cur, h_true, curr.move_count)
                if true_key > key:
                    self.stats["requeued"] += 1
                    heapq.heappush(open_list, (true_key, self._tb_sign * g_cur, curr, True))
                    continue

            h_val = curr.place_key()  # layout key (closed list and h cache)

            if last_rule:
                # closed list: layout -> [(reachable-block mask, moves, distance)]
                ents = visited.get(h_val)
                acc = curr.access_mask()
                if ents is not None and self._acc_dominated(ents, acc, curr.move_count, curr.total_distance):
                    continue
                self._acc_close(visited, h_val, acc, curr.move_count, curr.total_distance)
            else:
                if h_val in visited:
                    pm, pd = visited[h_val]
                    if curr.move_count > pm or (
                        curr.move_count == pm and curr.total_distance >= pd
                    ):
                        continue
                visited[h_val] = (curr.move_count, curr.total_distance)
            self.stats["nodes"] += 1

            if curr.is_solved():
                path = []
                while curr:
                    path.append(curr)
                    curr = curr.parent
                self.stats["time"] = f"{time.time() - start_time:.4f}s"
                self.stats["len"] = path[0].move_count
                self.stats["dist"] = path[0].total_distance
                # C2: if total distance < M, the order of J is lexicographic (moves, distance); the runner checks this.
                self.stats["dist_lt_M"] = path[0].total_distance < self.M
                self.stats["status"] = "solved"
                return path[::-1]

            # check whether the target can leave immediately
            tgt_idx = curr.get_target_index()
            if self.heuristic_mode == "zero":
                # h = 0 cannot satisfy the C3 condition h(curr) = M + d_min (> 0), so skip the exit search
                reachable = ()
            else:
                reachable = curr._get_reachable_positions(tgt_idx)
            if curr.yard is None:
                exit_candidates = [
                    item
                    for item in reachable
                    if item[0] + curr.blocks[tgt_idx].w == self.w
                ]
            else:
                # only exit positions whose lane cells are free; legality holds for 4-connected footprints
                exit_candidates = curr.exit_items(tgt_idx, reachable)
            # Pick the minimum-distance exit: _get_reachable_positions is an SPFA, so insertion order is not
            # distance order. (The TR branch already uses min(exits).)
            exit_move = min(exit_candidates, key=lambda it: it[2]) if exit_candidates else None
            # access "last": even if free cells lead to the exit, the transporter may not be able to reach the target
            # (not checked under "exit", where it is always legal).
            if exit_move is not None and curr.access != "exit" and tgt_idx not in curr.movable_block_indices():
                exit_move = None
            # C3: early exit is exact only when h(curr) = M + d_min (returned cost = f(curr) <= C*); otherwise fall
            # through to normal expansion, which still generates the goal child. The argument needs only that h is
            # admissible, 0 at the goal, and curr was popped with f(curr) <= C*, so comparing with the active mode's h
            # in _hd_cache is exact for every mode. h0: applies only when the target can move straight to the exit.
            # zero: skipped above.
            if exit_move is not None:
                hd_cur = self._hd_cache.get(h_val)
                if hd_cur is None or abs(hd_cur - (self.M + exit_move[2])) > 1e-9:
                    exit_move = None
            if exit_move:
                nb = list(curr.blocks)  # copy the block list; only the moved block is new
                ob = nb[tgt_idx]
                nb[tgt_idx] = Block(exit_move[0], exit_move[1], ob.w, ob.h, ob.is_target, ob.weight, ob.shape)
                final_g = (curr.move_count + 1) * self.M + (
                    curr.total_distance + exit_move[2]
                )
                final = GameState(
                    nb,
                    self.w,
                    self.h,
                    curr.move_count + 1,
                    curr.total_distance + exit_move[2],
                    curr,
                    # pass these flags through; the defaults would mislabel the final state
                    transporter=curr.transporter,
                    last_moved=tgt_idx,
                    temp_retrieve=curr.temp_retrieve,
                    ti_enabled=curr.ti_enabled,
                    h_val=0,
                    g_val=final_g,
                    move_type="Move",
                    own_blocks=True,
                    yard=curr.yard,
                    access=curr.access,
                )
                path = []
                while final:
                    path.append(final)
                    final = final.parent
                self.stats["time"] = f"{time.time() - start_time:.4f}s"
                self.stats["len"] = path[0].move_count
                self.stats["dist"] = path[0].total_distance
                # C2: if total distance < M, the order of J is lexicographic (moves, distance); the runner checks this.
                self.stats["dist_lt_M"] = path[0].total_distance < self.M
                self.stats["status"] = "solved"
                return path[::-1]

            # Lazy bound uses pure h_d (the residual is >= 0, so h_d also bounds the combined h)
            h_parent = (self._hd_cache.get(h_val, curr.h_val)
                        if (self.residual is not None and self.res_lazy == "hd") else curr.h_val)
            for nxt in curr.get_possible_moves():
                n_hash = nxt.place_key()
                if last_rule:
                    # compute the reachable set only when the same layout is closed (skips most successors)
                    ents = visited.get(n_hash)
                    if ents is not None and self._acc_dominated(ents, nxt.access_mask(), nxt.move_count,
                                                                nxt.total_distance):
                        continue
                elif n_hash in visited:
                    pm, pd = visited[n_hash]
                    if nxt.move_count > pm:
                        continue
                    if nxt.move_count == pm and nxt.total_distance >= pd:
                        continue

                self.stats["generated"] += 1
                g = nxt.move_count * self.M + nxt.total_distance
                nxt.g_val = g

                cached = self._h_cache.get(n_hash)
                if cached is not None:
                    # use the exact key when h is already known
                    h, h_exact_child = cached, True
                elif not lazy:
                    try:
                        h, h_exact_child = self._h(nxt), True
                    except HeuristicTimeout:
                        lb = open_list[0][0] if open_list else key
                        self._finish(start_time, "hd_timeout", min(lb, key))
                        return []
                else:
                    # bound from consistency; defer the h_d computation to pop time
                    if self.lazy_proxy == "parent":
                        h = h_parent
                    elif self.lazy_proxy == "tight" and _moves_non_target(nxt):
                        # non-target move/retrieval lowers h_d by at most M (valid, tighter than the edge cost)
                        h = max(0.0, h_parent - self.M)
                    else:
                        h = max(0.0, h_parent - (g - g_cur))
                    h_exact_child = False

                nxt.h_val = h
                priority = self._priority(g, h, nxt.move_count)
                heapq.heappush(open_list, (priority, self._tb_sign * g, nxt, h_exact_child))

        self.stats["time"] = f"{time.time() - start_time:.4f}s"
        self.stats["status"] = "exhausted"  # open list exhausted: no solution
        return []

    def _acc_dominated(self, ents, acc, m, d) -> bool:
        """Access rule "last": is there a closed entry for the same layout whose reachable set contains acc (equals,
        if pruning is off) with (moves, distance) lexicographically <= (m, d)? Its successors then cover this state's."""
        dom = self.access_dominance
        for a, pm, pd in ents:  # a, acc: GameState.access_mask bits
            if ((a & acc) == acc if dom else a == acc) and (pm < m or (pm == m and pd <= d)):
                return True
        return False

    def _acc_close(self, visited, key, acc, m, d):
        """Add a closed entry, dropping old entries it dominates."""
        dom = self.access_dominance
        ents = [(a, pm, pd) for a, pm, pd in visited.get(key, ())
                if not (((acc & a) == a if dom else acc == a) and (m < pm or (m == pm and d <= pd)))]
        ents.append((acc, m, d))
        visited[key] = ents

    def _priority(self, g: float, h: float, depth: int) -> float:
        m, w = self._pmode, self._pw
        if m == "wa":
            return g + w * h
        if m == "gbfs":
            return h
        if m == "xdp":  # convex priority, scaled by w
            return 0.5 * (g + (2 * w - 1) * h + ((g - h) ** 2 + 4 * w * g * h) ** 0.5)
        if m == "xup":  # convex priority, scaled by w
            return 0.5 * (g + h + ((g + h) ** 2 + 4 * w * (w - 1) * h * h) ** 0.5)
        if m == "dwa":
            return g + (1.0 + (w - 1.0) * max(0.0, 1.0 - depth / self._dwa_N)) * h
        raise ValueError(m)

    def _finish(self, start_time: float, status: str, lb_raw: float):
        """Common handling for unsolved exits; lb_raw lower-bounds C*."""
        self.stats["time"] = f"{time.time() - start_time:.4f}s"
        self.stats["len"] = -1
        self.stats["status"] = status
        self.stats["lb"] = int(lb_raw // self.M)
        self.stats["lb_raw"] = float(lb_raw)

    def get_performance_info(self):
        return self.stats
