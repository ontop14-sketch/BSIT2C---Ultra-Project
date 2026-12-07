"""TODO: select one public action from each immutable world observation."""
"""TODO: select one public action from each immutable world observation."""
import heapq
from src.api import Position, WorldAction, WorldActionType, WorldSnapshot


class PatrolTracker:
    """Tracks patrol schedules, phases, and action-start occupancy."""

    SCHEDULE_ATTRS = ("patrol_positions", "repeating_positions", "positions", "schedule", "waypoints", "route", "path")

    def __init__(self) -> None:
        self._history: dict[str, dict[int, Position]] = {}
        self._moved_ids: set[str] = set()

    def record(self, state: WorldSnapshot) -> None:
        """Record observed enemy positions per turn and flag patrolling enemies."""
        defeated = set(state.defeated_enemy_ids)
        obs_map = {obs.enemy_id: obs for obs in state.enemy_observations}
        for e in state.level.enemies:
            if e.enemy_id in defeated:
                continue
            obs = obs_map.get(e.enemy_id)
            pos = obs.position if obs is not None else e.position
            hist = self._history.setdefault(e.enemy_id, {})
            if any(seen != pos for seen in hist.values()):
                self._moved_ids.add(e.enemy_id)
            hist[state.turn] = pos

    def is_patrol(self, enemy: object, obs: object | None) -> bool:
        """Return True if an enemy exhibits patrol movement, phase, or schedule."""
        return (
            enemy.enemy_id in self._moved_ids
            or bool(getattr(enemy, "is_patrol", False) or getattr(enemy, "patrol", False))
            or (obs is not None and getattr(obs, "phase", None) not in (None, 0))
            or self._extract_schedule(enemy) is not None
        )

    def patrol_ids(self, state: WorldSnapshot) -> set[str]:
        """Return IDs of enemies identified as patrols."""
        obs_map = {obs.enemy_id: obs for obs in state.enemy_observations}
        return {e.enemy_id for e in state.level.enemies if self.is_patrol(e, obs_map.get(e.enemy_id))}

    def has_active_patrols(self, state: WorldSnapshot) -> bool:
        """Return True if any non-defeated enemy is a patrol."""
        return bool(self.patrol_ids(state) - set(state.defeated_enemy_ids))

    def _extract_schedule(self, enemy: object) -> tuple[Position, ...] | None:
        for attr in self.SCHEDULE_ATTRS:
            val = getattr(enemy, attr, None)
            if isinstance(val, (list, tuple)) and val:
                parsed = [
                    it if isinstance(it, Position) else Position(int(it[0]), int(it[1]))
                    for it in val
                    if isinstance(it, Position) or (isinstance(it, (list, tuple)) and len(it) == 2)
                ]
                if parsed:
                    return tuple(parsed)
        return None

    def position_at_turn(self, state: WorldSnapshot, enemy: object, obs: object | None, target_turn: int) -> Position:
        """Predict or retrieve a patrolling enemy's position at target_turn."""
        hist = self._history.get(enemy.enemy_id, {})
        if target_turn in hist:
            return hist[target_turn]

        curr = obs.position if obs is not None else enemy.position
        sched = self._extract_schedule(enemy)
        if sched:
            phase = getattr(obs, "phase", None) if obs is not None else None
            if phase is None:
                phase = getattr(enemy, "phase", None)
            if isinstance(phase, int):
                return sched[(phase + max(0, target_turn)) % len(sched)]
            if target_turn >= state.turn and curr in sched:
                return sched[(sched.index(curr) + target_turn - state.turn) % len(sched)]

        if target_turn <= state.turn:
            return hist.get(state.turn, curr)

        turns = sorted(hist.keys())
        seq = [hist[t] for t in turns]
        for p in range(1, len(seq) // 2 + 1):
            if seq[-p:] == seq[-2 * p : -p]:
                idx = len(seq) - p + ((target_turn - turns[-1] - 1) % p + 1)
                if 0 <= idx < len(seq):
                    return seq[idx]
        return hist.get(state.turn, curr)

    def occupied_at_action_start(self, state: WorldSnapshot, action_turn: int) -> set[Position]:
        """Return positions occupied by active patrols at the start of action_turn."""
        active = self.patrol_ids(state) - set(state.defeated_enemy_ids)
        obs_map = {obs.enemy_id: obs for obs in state.enemy_observations}
        return {self.position_at_turn(state, e, obs_map.get(e.enemy_id), action_turn) for e in state.level.enemies if e.enemy_id in active}


class RoutePlanner:
    """Maximizes net score across static or patrolling worlds with co-located blockers."""

    CARDINAL_MOVES = (
        (WorldActionType.MOVE_NORTH, -1, 0),
        (WorldActionType.MOVE_SOUTH, 1, 0),
        (WorldActionType.MOVE_EAST, 0, 1),
        (WorldActionType.MOVE_WEST, 0, -1),
    )

    def __init__(self, patrol_tracker: PatrolTracker) -> None:
        self._patrol_tracker = patrol_tracker

    def plan(self, state: WorldSnapshot, start_pos: Position, exit_pos: Position, static_enemies: list[tuple[str, Position, int]], allow_engage: bool, allow_wait: bool) -> list[tuple[WorldActionType, str | None]] | None:
        """Choose spatial or time-expanded Dijkstra/UCS route planning."""
        if self._patrol_tracker.has_active_patrols(state):
            return self._search(state, start_pos, exit_pos, static_enemies, allow_engage, allow_wait, timed=True)
        return self._search(state, start_pos, exit_pos, static_enemies, allow_engage, allow_wait, timed=False)

    def _build_artifact_map(self, state: WorldSnapshot) -> dict[Position, list[tuple[int, str, int]]]:
        collected = set(state.collected_artifact_ids)
        art_map: dict[Position, list[tuple[int, str, int]]] = {}
        idx = 0
        for art in state.level.artifacts:
            if art.artifact_id not in collected:
                val = int(getattr(art, "value", getattr(art, "points", 0)) or 0)
                art_map.setdefault(art.position, []).append((idx, art.artifact_id, val))
                idx += 1
        return art_map

    @staticmethod
    def _build_enemy_map(static_enemies: list[tuple[str, Position, int]]) -> dict[Position, list[tuple[int, str, int]]]:
        enemies_at: dict[Position, list[tuple[int, str, int]]] = {}
        for i, (eid, pos, pen) in enumerate(static_enemies):
            enemies_at.setdefault(pos, []).append((i, eid, pen))
        return enemies_at

    @staticmethod
    def _has_undefeated_enemy(pos: Position, enemies_at: dict[Position, list[tuple[int, str, int]]], def_mask: int) -> bool:
        return any(not (def_mask & (1 << i)) for i, _, _ in enemies_at.get(pos, ()))

    def _search(self, state: WorldSnapshot, start_pos: Position, exit_pos: Position, static_enemies: list[tuple[str, Position, int]], allow_engage: bool, allow_wait: bool, timed: bool) -> list[tuple[WorldActionType, str | None]] | None:
        art_map = self._build_artifact_map(state)
        enemies_at = self._build_enemy_map(static_enemies)
        allowed = set(state.allowed_actions)
        moves = [(act, dr, dc) for act, dr, dc in self.CARDINAL_MOVES if act in allowed]
        can_collect = WorldActionType.COLLECT in allowed

        limit = (state.deadline_turn if state.deadline_turn is not None else state.max_turns) - state.turn
        max_horizon = min(90, max(0, limit)) if timed else 10**9
        max_exp = 50000 if timed else 60000

        pq = [(0, 0, start_pos.row, start_pos.column, 0, 0, [])]
        best_cost = {(0, start_pos.row, start_pos.column, 0, 0): 0}
        best_exit_cost: int | None = None
        best_exit_plan: list[tuple[WorldActionType, str | None]] | None = None
        exp = 0

        def push(nc: int, nt: int, nr: int, ncol: int, na: int, nd: int, nplan: list[tuple[WorldActionType, str | None]]) -> None:
            key = (nt if timed else 0, nr, ncol, na, nd)
            if nc < best_cost.get(key, 10**9):
                best_cost[key] = nc
                heapq.heappush(pq, (nc, nt, nr, ncol, na, nd, nplan))

        while pq and exp < max_exp:
            cost, rel_t, r, c, art_mask, def_mask, plan = heapq.heappop(pq)
            if best_exit_cost is not None and cost > best_exit_cost:
                break
            s_key = (rel_t if timed else 0, r, c, art_mask, def_mask)
            if cost > best_cost.get(s_key, 10**9):
                continue
            exp += 1
            curr = Position(r, c)
            if curr == exit_pos and (best_exit_cost is None or cost < best_exit_cost):
                best_exit_cost, best_exit_plan = cost, plan
                continue
            if timed and rel_t >= max_horizon:
                continue

            blocked_start = self._patrol_tracker.occupied_at_action_start(state, state.turn + rel_t) if timed else set()
            blocked_next = self._patrol_tracker.occupied_at_action_start(state, state.turn + rel_t + 1) if timed else set()

            if can_collect and curr in art_map and curr not in blocked_start:
                for idx, aid, aval in art_map[curr]:
                    if not (art_mask & (1 << idx)):
                        push(cost + 1 - max(0, aval), rel_t + 1, r, c, art_mask | (1 << idx), def_mask, plan + [(WorldActionType.COLLECT, aid)])

            if allow_engage:
                for _, dr, dc in moves:
                    adj = Position(r + dr, c + dc)
                    for idx, eid, pen in enemies_at.get(adj, ()):
                        if not (def_mask & (1 << idx)):
                            push(cost + 1 + pen, rel_t + 1, r, c, art_mask, def_mask | (1 << idx), plan + [(WorldActionType.ENGAGE, eid)])

            for act, dr, dc in moves:
                nxt = Position(r + dr, c + dc)
                if state.is_traversable(nxt) and nxt not in blocked_start and nxt not in blocked_next and not self._has_undefeated_enemy(nxt, enemies_at, def_mask):
                    push(cost + 1, rel_t + 1, nxt.row, nxt.column, art_mask, def_mask, plan + [(act, None)])

            if timed and allow_wait and curr not in blocked_next:
                push(cost + 1, rel_t + 1, r, c, art_mask, def_mask, plan + [(WorldActionType.WAIT, None)])

        return best_exit_plan


class AgentController:
    """A new controller is constructed for each run; arrival still needs EXIT."""

    def __init__(self) -> None:
        self._patrol_tracker = PatrolTracker()
        self._planner = RoutePlanner(self._patrol_tracker)
        self._last_pos: Position | None = None

    def choose_action(self, state: WorldSnapshot, agent_id: str) -> WorldAction:
        """Select the next action for the current snapshot."""
        self._patrol_tracker.record(state)
        curr, exit_pos, allowed = state.agent_position, state.level.exit, set(state.allowed_actions)
        self._last_pos = curr

        if WorldActionType.COLLECT in allowed:
            collected = set(state.collected_artifact_ids)
            for art in state.level.artifacts:
                if art.position == curr and art.artifact_id not in collected:
                    return WorldAction(WorldActionType.COLLECT, target_id=art.artifact_id)

        defeated, patrols = set(state.defeated_enemy_ids), self._patrol_tracker.patrol_ids(state)
        static_enemies = [
            (e.enemy_id, e.position, int(getattr(e, "encounter_penalty", 0) or 0))
            for e in state.level.enemies if e.enemy_id not in defeated and e.enemy_id not in patrols
        ]
        static_pos = {pos for _, pos, _ in static_enemies}
        allow_engage, allow_wait = WorldActionType.ENGAGE in allowed, WorldActionType.WAIT in allowed

        plan = self._planner.plan(state, curr, exit_pos, static_enemies, allow_engage, allow_wait)
        if plan:
            act_type, target_id = plan[0]
            return WorldAction(act_type, target_id=target_id) if target_id is not None else WorldAction(act_type)
        if curr == exit_pos and WorldActionType.EXIT in allowed:
            return WorldAction(WorldActionType.EXIT)

        blocked = self._patrol_tracker.occupied_at_action_start(state, state.turn) | self._patrol_tracker.occupied_at_action_start(state, state.turn + 1)
        candidates = [
            (act, nxt) for act, dr, dc in RoutePlanner.CARDINAL_MOVES
            if act in allowed and state.is_traversable(nxt := Position(curr.row + dr, curr.column + dc)) and nxt not in blocked
        ]
        for act, nxt in candidates:
            if nxt != self._last_pos and nxt not in static_pos:
                return WorldAction(act)
        if allow_wait:
            return WorldAction(WorldActionType.WAIT)
        return WorldAction(candidates[0][0]) if candidates else WorldAction(WorldActionType.EXIT)