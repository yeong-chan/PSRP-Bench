"""MBP-R: route-first rule-based baseline adapted from a published shipyard retrieval method (MBP) to
rectangular blocks. Pure Python, no torch.

  1) Route: Dijkstra over target origins to an origin at the exit column. A step costs
     M * (movable blocks newly overlapped by the new footprint) + 1; no memory of blocks passed; unmovable blocks
     are walls. Ties are broken deterministically by (cost, origin).
  2) Order: obstacles overlapped by the route footprints (path[1:]), starting from the exit side; within one
     footprint the block closer to the exit first (larger x + w, then smaller y).
  3) For each obstacle, among the children that move only that block (TI and payload respected):
     - if a position outside the route area (sweep) exists, use the buffer rule: sort by distance and take the first
       position after which every remaining obstacle still has a position outside the area or an exit; else the
       minimum distance one;
     - otherwise a TR child;
     - otherwise fail: stuck_no_space if the block had any child, stuck_no_move if none.
  4) Retrieve the target in one move (minimum distance among the child states that solve). The route is not replanned.

stats["status"]
  solved
  no_route          no target route to the exit column avoiding unmovable blocks (walls)
  stuck_no_space    an obstacle can move but has no position outside the area and no TR
  stuck_no_move     an obstacle has no legal Move or TR; stats["stuck_ti_reachable"] separates
                    transporter cannot reach it (False) from reachable but stuck (True)
  target_not_out    all obstacles handled but the target cannot leave in one move
  time_limit        time_limit exceeded (checked between obstacles)
  (on an external stop, the reason string of self.stop_request)
"""
import heapq
import time
from typing import List, Optional, Set, Tuple

from .block import Block
from .game_state import GameState


def _sig(b: Block) -> tuple:
    """Block identifier including position; polyominoes append the shape."""
    return (b.x, b.y, b.w, b.h, round(b.weight, 2)) + (() if b.shape is None else (b.shape,))


def _in_sweep(nb: tuple, sweep: Set[Tuple[int, int]]) -> bool:
    """True if block nb = (x, y, w, h, weight[, shape]) overlaps any cell of the route area sweep."""
    offs = nb[5] if len(nb) > 5 else ((c, r) for r in range(nb[3]) for c in range(nb[2]))
    return any((nb[0] + c, nb[1] + r) in sweep for c, r in offs)


def _weight_limit(transporter) -> float:
    """Payload limit as in GameState.movable_block_indices; transporter=False means no limit."""
    if transporter is False:
        return float("inf")
    return transporter if isinstance(transporter, (int, float)) else float("inf")


class MBPRSolver:
    def __init__(self, w: int, h: int, M: float = 10000, yard=None):
        """M: cost of one move, used for the route penalty and for J = M * moves + total distance (as in
        SearchSolver). yard: psrp.yard.Yard (None = rectangle, east exit)."""
        self.w, self.h = w, h
        self.yard = yard
        self.M = float(M)
        self.stop_request = None
        self.stats = self._fresh_stats()

    @staticmethod
    def _fresh_stats() -> dict:
        """Statistics of one solve(). On failure moves, dist and J are None; cleared = index of the obstacle where it stopped."""
        return {"status": None, "moves": None, "dist": None, "J": None, "dist_lt_M": None,
                "n_reloc": 0, "n_tr": 0, "n_obs": None, "cleared": None, "stuck_ti_reachable": None,
                "time": 0.0}

    # --- 1) route ---
    def route(self, state: GameState) -> Optional[List[Tuple[int, int]]]:
        """Target origin path [(x, y), ...] from the current origin to an exit-column origin; None if none."""
        W, H, M = state.w, state.h, self.M
        t = state.get_target_block()
        lim = _weight_limit(state.transporter)
        owner, wall = {}, set()
        for i, b in enumerate(state.blocks):
            if b.is_target:
                continue
            for r in range(b.h):
                for c in range(b.w):
                    if b.weight > lim:
                        wall.add((b.x + c, b.y + r))
                    else:
                        owner[(b.x + c, b.y + r)] = i
        tw, th = t.w, t.h
        max_x, max_y = W - tw, H - th
        # per origin: set of movable blocks overlapped by the footprint (absent = out of range or wall)
        blk = {}
        for ox in range(max_x + 1):
            for oy in range(max_y + 1):
                cells = [(ox + c, oy + r) for r in range(th) for c in range(tw)]
                if not any(p in wall for p in cells):
                    blk[(ox, oy)] = {owner[p] for p in cells if p in owner}
        start = (t.x, t.y)
        dist, prev, pq = {start: 0}, {}, [(0, start)]
        while pq:
            d, (x, y) = heapq.heappop(pq)
            if d > dist[(x, y)]:
                continue
            if x == max_x:
                path = [(x, y)]
                while path[-1] != start:
                    path.append(prev[path[-1]])
                return path[::-1]
            bp = blk[(x, y)]      # includes the start origin
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                bn = blk.get((nx, ny))
                if bn is None:
                    continue
                nd = d + 1 + M * len(bn - bp)
                if nd < dist.get((nx, ny), float("inf")):
                    dist[(nx, ny)] = nd
                    prev[(nx, ny)] = (x, y)
                    heapq.heappush(pq, (nd, (nx, ny)))
        return None

    # --- 2) route area and order ---
    def plan(self, state: GameState):
        """(path, sweep = union of path[1:] footprints, order = obstacle _sig list); None if there is no route."""
        if state.yard is not None:
            return self._plan_general(state)
        path = self.route(state)
        if path is None:
            return None
        t = state.get_target_block()
        sweep = set()
        for (x, y) in path[1:]:
            sweep |= {(x + c, y + r) for r in range(t.h) for c in range(t.w)}
        order, seen = [], set()
        for (x, y) in reversed(path[1:]):
            cells = {(x + c, y + r) for r in range(t.h) for c in range(t.w)}
            new = [b for b in state.blocks
                   if not b.is_target and _sig(b) not in seen
                   and any((b.x + c, b.y + r) in cells for r in range(b.h) for c in range(b.w))]
            new.sort(key=lambda b: (-(b.x + b.w), b.y))       # same footprint: closer to the exit first
            for b in new:
                seen.add(_sig(b))
                order.append(_sig(b))
        return path, sweep, order

    def _route_general(self, state: GameState):
        """General-yard route -> (target origin path, lane cells, gate index) or None. Same memoryless DP as route();
        the terminal is a virtual label at an exit origin (lane blocks not in the previous footprint, times M)."""
        yard, M = state.yard, self.M
        t = state.get_target_block()
        offs = t.offsets()
        lim = _weight_limit(state.transporter)
        owner, wall = {}, set()
        for i, b in enumerate(state.blocks):
            if b.is_target:
                continue
            for p in b.cells():
                if b.weight > lim:
                    wall.add(p)
                else:
                    owner[p] = i
        blk = {}
        for oy in range(yard.h):
            for ox in range(yard.w):
                if yard.fits(offs, ox, oy):
                    cells = [(ox + a, oy + b) for a, b in offs]
                    if not any(p in wall for p in cells):
                        blk[(ox, oy)] = {owner[p] for p in cells if p in owner}
        tab = yard.exit_table(offs)
        start = (t.x, t.y)
        INF = float("inf")
        dist, prev, best_t = {start: 0}, {}, {}
        pq = [(0, 0, start[0], start[1], -1)]       # (cost, kind: 0 origin / 1 exit virtual, x, y, lane index)
        while pq:
            d, kind, x, y, li = heapq.heappop(pq)
            if kind == 1:
                if d > best_t.get((x, y, li), INF):
                    continue
                path = [(x, y)]
                while path[-1] != start:
                    path.append(prev[path[-1]])
                gi, lane = tab[(x, y)][li]
                return path[::-1], lane, gi
            if d > dist[(x, y)]:
                continue
            bp = blk[(x, y)]
            opts = tab.get((x, y))
            if opts is not None:
                for k, (_, lane) in enumerate(opts):
                    if any(p in wall for p in lane):
                        continue
                    lo = {owner[p] for p in lane if p in owner}
                    nd = d + M * len(lo - bp)
                    if nd < best_t.get((x, y, k), INF):
                        best_t[(x, y, k)] = nd
                        heapq.heappush(pq, (nd, 1, x, y, k))
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                bn = blk.get((nx, ny))
                if bn is None:
                    continue
                nd = d + 1 + M * len(bn - bp)
                if nd < dist.get((nx, ny), INF):
                    dist[(nx, ny)] = nd
                    prev[(nx, ny)] = (x, y)
                    heapq.heappush(pq, (nd, 0, nx, ny, -1))
        return None

    def _plan_general(self, state: GameState):
        """General version of plan(): area = lane + path[1:] footprints; order = lane blocks, then footprints from the
        exit side; ties within a footprint by (distance to the chosen gate, y, x)."""
        rt = self._route_general(state)
        if rt is None:
            return None
        path, lane, gi = rt
        t = state.get_target_block()
        offs = t.offsets()
        gd = state.yard.cell_dist_to_gate(gi)
        sweep = set(lane)
        for (x, y) in path[1:]:
            sweep |= {(x + a, y + b) for a, b in offs}
        groups = [set(lane)] + [{(x + a, y + b) for a, b in offs} for (x, y) in reversed(path[1:])]
        order, seen = [], set()
        for cells in groups:
            new = [b for b in state.blocks
                   if not b.is_target and _sig(b) not in seen and not cells.isdisjoint(b.cells())]
            new.sort(key=lambda b: (min(gd[c] for c in b.cells()), b.y, b.x))
            for b in new:
                seen.add(_sig(b))
                order.append(_sig(b))
        return path, sweep, order

    # --- 3) obstacle handling ---
    @staticmethod
    def _options(s: GameState, bs: tuple, sweep):
        """Children moving only bs: (Move children outside the area in generation order, TR child, whether it could move)."""
        ps = {_sig(b) for b in s.blocks if not b.is_target}
        cand, trk, movable = [], None, False
        for k in s.get_possible_moves():
            ks = {_sig(b) for b in k.blocks if not b.is_target}
            if bs in ks or ps - ks != {bs}:
                continue
            movable = True
            if k.move_type == "TR":
                trk = k
                continue
            nb = (ks - ps).pop()
            if not _in_sweep(nb, sweep):
                cand.append(k)
        return cand, trk, movable

    @staticmethod
    def _lookahead_ok(k: GameState, remaining, sweep) -> bool:
        """Buffer rule: does every remaining obstacle still have a position outside the area or an exit?
        TI access is ignored (assumed to open once earlier blocks are cleared); exits count only with TR on."""
        idx = {_sig(b): i for i, b in enumerate(k.blocks)}
        for bs in remaining:
            i = idx.get(bs)
            if i is None:
                continue
            b = k.blocks[i]
            good = False
            tail = () if b.shape is None else (b.shape,)
            for (x, y, _) in k._get_reachable_positions(i):
                if (k.temp_retrieve and k.is_exit_at(i, x, y)) or not _in_sweep((x, y, b.w, b.h, 0) + tail, sweep):
                    good = True
                    break
            if not good:
                return False
        return True

    # --- solve ---
    def solve(
        self,
        blocks: List[Block],
        transporter=float("inf"),
        temp_retrieve: bool = True,
        ti_enabled: bool = True,
        time_limit: Optional[float] = None,
    ) -> List[GameState]:
        """Run MBP-R; returns the state path [initial, ..., solved], or [] on failure (reason in self.stats["status"]).
        Each state carries move_count, total_distance and g_val (= M * moves + distance). Deterministic."""
        t0 = time.perf_counter()
        self.stats = st = self._fresh_stats()
        self.stop_request = None
        M = self.M
        deadline = (t0 + time_limit) if time_limit else None

        def finish(status, **kw):
            st["status"] = status
            st.update(kw)
            st["time"] = time.perf_counter() - t0
            return []

        s = GameState(blocks, self.w, self.h, transporter=transporter, temp_retrieve=temp_retrieve,
                      ti_enabled=ti_enabled, move_type="Initial", yard=self.yard)
        s.g_val = 0
        states = [s]
        if s.is_solved():      # target already at the exit
            st.update({"moves": 0, "dist": 0, "J": 0.0, "dist_lt_M": True, "n_obs": 0})
            finish("solved")
            return states
        pl = self.plan(s)
        if pl is None:
            return finish("no_route")
        _, sweep, order = pl
        st["n_obs"] = len(order)
        for i, bs in enumerate(order):
            if self.stop_request:
                return finish(str(self.stop_request), cleared=i)
            if deadline is not None and time.perf_counter() > deadline:
                return finish("time_limit", cleared=i)
            if bs not in {_sig(b) for b in s.blocks}:        # already retrieved
                continue
            cand, trk, movable = self._options(s, bs, sweep)
            if cand:
                cand.sort(key=lambda k: k.total_distance)    # stable sort: ties in generation order
                s = next((k for k in cand if self._lookahead_ok(k, order[i + 1:], sweep)), cand[0])
                st["n_reloc"] += 1
            elif trk is not None:
                s = trk
                st["n_tr"] += 1
            else:
                bi = next(j for j, b in enumerate(s.blocks) if _sig(b) == bs)
                return finish("stuck_no_space" if movable else "stuck_no_move", cleared=i,
                              stuck_ti_reachable=bi in s.movable_block_indices())
            s.g_val = M * s.move_count + s.total_distance
            states.append(s)
        fin = [k for k in s.get_possible_moves() if k.is_solved()]
        if not fin:
            return finish("target_not_out")
        f = min(fin, key=lambda k: k.total_distance)
        f.g_val = M * f.move_count + f.total_distance
        states.append(f)
        st.update({"moves": f.move_count, "dist": f.total_distance, "J": f.g_val,
                   "dist_lt_M": f.total_distance < M})
        finish("solved")
        return states

    def get_performance_info(self):
        return self.stats
