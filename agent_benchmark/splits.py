"""In-distribution / out-of-distribution split.

Following the mentor advice "start narrow, validate in-distribution first,
then test out-of-distribution":

    dev       a few propranolol cases. The ONLY cases you may look at while
              writing or checking the agent's prompt. Never reported as results.
    in_dist   the remaining propranolol cases (same drug family, beta blocker,
              and same evidence graph as dev). Includes the historical replay.
    out_dist  sildenafil and xanomeline: different drugs, diseases and graphs
              never seen while checking the prompt. Tests whether the agent generalizes.

The split is defined by case id, so it is stable across reruns and also
applies to runs saved before this file existed.
"""

IN_DIST_SCENARIO = "propranolol"
DEV_TRUTHS = 4  # propranolol semisynthetic truths syn00..syn03 (x every noise level)
SPLITS = ("dev", "in_dist", "out_dist")


def truth_index(case_id):
    """'propranolol-syn07-noise1' -> 7; historical cases -> None."""
    for part in case_id.split("-"):
        if part.startswith("syn") and part[3:].isdigit():
            return int(part[3:])

    return None


def split_of(scenario_key, case_id):
    if scenario_key != IN_DIST_SCENARIO:
        return "out_dist"

    index = truth_index(case_id)

    if index is not None and index < DEV_TRUTHS:
        return "dev"

    return "in_dist"


def select_split(cases, split):
    """split: dev, in_dist, out_dist, or test (= in_dist + out_dist)."""
    wanted = {"in_dist", "out_dist"} if split == "test" else {split}
    return [case for case in cases if split_of(case["scenario_key"], case["case_id"]) in wanted]
