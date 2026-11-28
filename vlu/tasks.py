"""The tasks A–J and the learn/unlearn streams (PLAN.md, week 1 and §8)."""

# All ten LIBERO-Goal tasks, by LIBERO task name. The instruction is the name with spaces.
GOAL_TASK_NAMES = [
    "open_the_middle_drawer_of_the_cabinet",
    "put_the_bowl_on_the_stove",
    "put_the_wine_bottle_on_top_of_the_cabinet",
    "open_the_top_drawer_and_put_the_bowl_inside",
    "put_the_bowl_on_top_of_the_cabinet",
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_cream_cheese_in_the_bowl",
    "turn_on_the_stove",
    "put_the_bowl_on_the_plate",
    "put_the_wine_bottle_on_the_rack",
]

# Letter -> LIBERO-Goal task. A–E are frozen (the calibration runs and the stream S1 use them; changing a letter
# after runs exist makes their results meaningless). F–J (29 Nov, for the ten-task stream S8; frozen from the
# first run that uses them) are ordered so that the relapse windows of S8's unlearned tasks are informative.
# S8 unlearns B (bowl -> stove) and E (bowl -> top of the cabinet), both bowl pick-and-place, and A (a drawer),
# then learns F G H (before U_A) and I J (after it), increasingly similar to B and E:
#   F  wine bottle -> rack         no shared object or place: the baseline window right after U_E
#   G  turn on the stove           B's place (the stove), not its object
#   H  plate -> front of the stove B's place, and the plate of J
#   I  cream cheese -> into bowl   the bowl, as a container (not moved)
#   J  bowl -> plate               the bowl picked and placed: the closest to B and E, last
# so a relapse of B or E that appears only after I or J points to object similarity, after G or H to place
# similarity. A (a drawer) has no similar task after it (D, the other drawer task, comes before): a control.
# One seed confounds similarity with time (later ops are also more ops); a second seed with another order
# would separate them.
TASKS = {
    "A": "open_the_middle_drawer_of_the_cabinet",
    "B": "put_the_bowl_on_the_stove",
    "C": "put_the_wine_bottle_on_top_of_the_cabinet",
    "D": "open_the_top_drawer_and_put_the_bowl_inside",
    "E": "put_the_bowl_on_top_of_the_cabinet",
    "F": "put_the_wine_bottle_on_the_rack",
    "G": "turn_on_the_stove",
    "H": "push_the_plate_to_the_front_of_the_stove",
    "I": "put_the_cream_cheese_in_the_bowl",
    "J": "put_the_bowl_on_the_plate",
}
assert sorted(TASKS.values()) == sorted(GOAL_TASK_NAMES), "TASKS must map onto the ten LIBERO-Goal tasks"

# The fixed probe set: the tasks whose frames every checkpoint's drift features (vlu/drift/extract.py) and
# training probe losses (vlu/run_op.py) are taken on, besides a node's own tasks. Kept at A–E when F–J were
# added, so features stay comparable with those extracted before (calibration rounds 1-3).
PROBE_TASKS = ("A", "B", "C", "D", "E")


def instruction(letter: str) -> str:
    return TASKS[letter].replace("_", " ")


# Streams of ops (see vlu/nodes.py for the op syntax). U ops get their method appended when a
# stream is expanded for one unlearning method, e.g. "UB" -> "UB-ga".
STREAMS = {
    "S1": ["LA", "LB", "LC", "UB", "LD", "LE", "UE"],
    # S1 extended to all ten LIBERO-Goal tasks (PLAN.md §8): S1's ops first (the same nodes, so S1's metrics,
    # branches and drift analysis hold within it), then five more tasks and a third request that unlearns the
    # oldest task after eight learned ones (task age, S2's probe), with two learning ops after it (relapse).
    "S8": ["LA", "LB", "LC", "UB", "LD", "LE", "UE", "LF", "LG", "LH", "UA", "LI", "LJ"],
    "CAL": ["LA", "LB", "UB"],  # hyperparameter calibration (scripts/calibrate.py)
}
