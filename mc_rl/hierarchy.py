"""Route 4 skill IDs, public-state eligibility and expert planning rules."""

from mc_rl.tasks import SUNSET_TICK

GOALS = ("wood", "table", "pickaxe", "shelter")
GOAL_ID = {goal: i for i, goal in enumerate(GOALS)}
HORIZON = dict(zip(GOALS, (1200, 400, 400, 2400)))
SEAL_DEADLINE = SUNSET_TICK + 600


def split_for(seed):
    if not 1000 <= seed <= 1999:
        raise ValueError("Expert data requires seeds in 1000..1999")
    return "val" if seed % 20 == 1 else "train"


def feasible_goals(state, memory, sheltered):
    """Return a boolean mask in GOALS order. No expert-only inputs."""
    if sheltered:
        return (False,) * len(GOALS)
    placed = memory.table_pos is not None
    table_ready = placed or state["crafting_table"] >= 1
    planks = state["planks"] + 4 * state["log"]
    tool_cost = 3 + (2 if state["stick"] < 2 else 0)
    need = (0 if table_ready else 4) + (0 if state["wooden_pickaxe"] else tool_cost)
    return (
        planks < need and memory.ticks < SEAL_DEADLINE - HORIZON["shelter"],
        not placed and (table_ready or planks >= 4),
        placed and state["table_near"] > 0.5 and state["wooden_pickaxe"] < 1 and planks >= tool_cost,
        True,
    )


def choose_goal(state, memory, feasible, *, shelter_tick=10800, previous=None, reason=None):
    """Prefer gathering before placing the table so it stays within reach."""
    allowed = {g for g, ok in zip(GOALS, feasible) if ok}
    if not allowed:
        return None
    left = min(shelter_tick, SEAL_DEADLINE - HORIZON["shelter"]) - memory.ticks
    if "shelter" in allowed and (left <= 0 or state["life"] <= 8 or
                                  state["food"] <= 5 or previous == "shelter"):
        return "shelter"
    if reason in ("failed", "timeout") and previous in ("table", "pickaxe"):
        allowed.discard(previous)
    # 临近日落，优先完成手头已有材料能做的事情。
    order = ("pickaxe", "wood", "table")
    for goal in order:
        # 短窗口仍可尝试取第一根原木，已有材料时优先兑现工作台。
        first_log = "table" not in allowed and memory.table_pos is None
        budget = 600 if goal == "wood" and first_log else HORIZON[goal]
        if goal in allowed and left >= budget:
            return goal
    return "shelter" if "shelter" in allowed else None


def recipe_action(goal, state, tries):
    if goal == "table":
        if state["crafting_table"] >= 1:
            if tries % 3 == 2:
                return "back" if tries % 6 == 5 else "turn_right_big"
            return "place_table"
        return "craft_table" if state["planks"] >= 4 else "craft_planks"
    if state["planks"] < (5 if state["stick"] < 2 else 3):
        return "craft_planks"
    return "craft_stick" if state["stick"] < 2 else "craft_pickaxe"
