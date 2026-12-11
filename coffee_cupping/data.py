"""Built-in cupping dataset and synthetic ballot engine (standard library only).

Design
------
42 cups: 36 stable cups whose flavor does not move between the two rulers,
plus 6 control cups whose bitterness genuinely rises round by round.

Two rulers:
  s5  : 1.00..5.00 in 0.25 ticks (17 levels)
  s100: 0..100 in 1-point ticks (101 levels), physical mapping s100 = 25*(s5-1)

Main component: 8 judges x 38 cups, including 12 sealed anchor cups whose
independent blind-calibration values pin the ruler. Two island judges each
own an unbridged cross-ruler pair (4 cups); those contrasts are not
identifiable until the bridge round is added.
"""
from __future__ import annotations

import random

# ---------------------------------------------------------------- constants
S5, S100 = "s5", "s100"
ROUNDS = 6
MAIN_JUDGES = 8
ISLAND_JUDGES = 2
JUDGE_COUNT = MAIN_JUDGES + ISLAND_JUDGES
CUPS = 46
ANCHOR_CUPS = 12
STABLE_CUPS = 36
CONTROL_CUPS = 6

# ruler geometry in raw ticks
S5_MIN_T, S5_MAX_T, S5_STEP = 0, 16, 0.25          # raw = (s5 - 1)/0.25
S100_MIN_T, S100_MAX_T = 0, 100                    # raw = s100
# physical ruler relation: canonical 5-pt value x  ->  25*(x-1) on the 100 ruler
S100_SLOPE, S100_INTERCEPT = 25.0, -25.0
FLAVOR_NOISE = 0.09
BITTER_NOISE = 0.07


def _cup_ids():
    return [f"C{i+1:02d}" for i in range(CUPS)]


def _judge_ids():
    return [f"J{i+1}" for i in range(JUDGE_COUNT)]


CUPS_ALL = _cup_ids()
JUDGES_ALL = _judge_ids()
STABLE_IDS = CUPS_ALL[:STABLE_CUPS]
CONTROL_IDS = [f"C{i:02d}" for i in range(STABLE_CUPS + 1,
                                          STABLE_CUPS + CONTROL_CUPS + 1)]
ANCHOR_IDS = [f"C{i:02d}" for i in (1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34)]

# the two cross-ruler pairs with no shared calibration cup before bridging
ISLAND_PAIRS = [("C43", "C44"), ("C45", "C46")]
ISLAND_CUPS = [c for pair in ISLAND_PAIRS for c in pair]
ISLAND_JUDGE_OF = {"J9": ("C43", "C44"), "J10": ("C45", "C46")}
# 36 stable + 6 control cups form the anchored main component; C41/C42 are
# sealed same-flavor references used to re-verify the bridge.
MAIN_CUPS = [c for c in CUPS_ALL if c not in ISLAND_CUPS]


# ---------------------------------------------------------------- truth
def build_truth(rng: random.Random) -> dict:
    """Latent physical values of every cup, canonicalized on the 5-pt ruler."""
    truth = {}
    # stable cups: 36 fixed flavor levels covering roughly 3.0 .. 4.5
    for i, cid in enumerate(STABLE_IDS):
        q = 3.00 + 1.48 * i / (STABLE_CUPS - 1)
        truth[cid] = {
            "kind": "stable",
            "flavor": round(q, 4),
            "bitter_base": round(rng.uniform(2.4, 3.4), 4),
            "bitter_drift": 0.0,
        }
    # control cups: flavor fixed, bitterness genuinely rises every round
    for k, cid in enumerate(CONTROL_IDS):
        base = rng.uniform(2.5, 3.1)
        drift = 0.16 + 0.02 * k                      # +0.16 .. +0.26 / round
        truth[cid] = {
            "kind": "control",
            "flavor": round(3.55 + 0.13 * k, 4),
            "bitter_base": round(base, 4),
            "bitter_drift": round(drift, 4),
        }
    # island cups: deliberately close pairs so the missing contrast matters
    truth["C43"] = {"kind": "stable", "flavor": 3.92,
                    "bitter_base": 3.0, "bitter_drift": 0.0}
    truth["C44"] = {"kind": "stable", "flavor": 3.84,
                    "bitter_base": 3.0, "bitter_drift": 0.0}
    truth["C45"] = {"kind": "stable", "flavor": 3.68,
                    "bitter_base": 3.0, "bitter_drift": 0.0}
    truth["C46"] = {"kind": "stable", "flavor": 3.74,
                    "bitter_base": 3.0, "bitter_drift": 0.0}
    return truth


def bitterness_truth(truth: dict, cid: str, rnd: int) -> float:
    t = truth[cid]
    return t["bitter_base"] + t["bitter_drift"] * rnd


# ---------------------------------------------------------------- judges
def build_judges() -> dict:
    judges = {}
    # main judges: idiosyncratic offsets on the canonical 5-pt ruler
    flavor_bias = [0.0, 0.05, -0.08, 0.10, -0.04, 0.03, -0.10, 0.06]
    bitter_bias = [0.0, -0.05, 0.06, 0.04, -0.03, 0.02, 0.07, -0.06]
    for i, jid in enumerate(JUDGES_ALL[:MAIN_JUDGES]):
        judges[jid] = {
            "name": f"评委 {i+1}",
            "flavor_bias": flavor_bias[i],
            "bitter_bias": bitter_bias[i],
            "generous": jid == "J4",     # J4 = 爱给高分的评委
        }
    judges["J9"] = {"name": "孤岛评委甲", "flavor_bias": 0.02,
                    "bitter_bias": 0.0, "generous": False}
    judges["J10"] = {"name": "孤岛评委乙", "flavor_bias": -0.03,
                     "bitter_bias": 0.0, "generous": False}
    return judges


def flavor_scale(judge: str, rnd: int, bridged: bool) -> str:
    """Which ruler a main judge uses in a given round.

    J4 (the generous one) stays on s5 all campaign and only switches to s100
    in the final round. J2 switches mid-campaign. J7/J8 always use s100 so
    the anchor cups identify that ruler; the rest stay on s5.
    """
    if judge == "J4":
        return S5 if rnd < ROUNDS - 1 else S100
    if judge == "J2":
        return S5 if rnd < 3 else S100
    if judge in ("J7", "J8"):
        return S100
    return S5


def island_schedule(judge: str) -> dict:
    """Island judges taste their two cups on different rulers, no anchors."""
    pair = ISLAND_JUDGE_OF[judge]
    return {pair[0]: S5, pair[1]: S100}


def island_cups_of(judge: str):
    return ISLAND_JUDGE_OF[judge]


# ---------------------------------------------------------------- ordering
def build_order(rng: random.Random) -> dict:
    """Physical serving order of the cups in each round (batch sequence)."""
    order = {}
    base = list(CUPS_ALL)
    for rnd in range(ROUNDS):
        seq = base[:]
        rng.shuffle(seq)
        order[rnd] = seq
    return order


# ---------------------------------------------------------------- ticking
def to_raw_tick(canonical_value: float, scale: str) -> int:
    """Quantize a latent canonical (5-pt) value onto a ruler's raw ticks."""
    if scale == S5:
        t = int(round((canonical_value - 1.0) / S5_STEP))
        return max(S5_MIN_T, min(S5_MAX_T, t))
    y = S100_SLOPE * canonical_value + S100_INTERCEPT
    t = int(round(y))
    return max(S100_MIN_T, min(S100_MAX_T, t))


def raw_tick_to_canonical(tick: int, scale: str) -> float:
    if scale == S5:
        return 1.0 + tick * S5_STEP
    return (tick - S100_INTERCEPT) / S100_SLOPE


def display_score(tick: int, scale: str) -> float:
    """Human-readable score on the requested ruler."""
    if scale == S5:
        return round(1.0 + tick * S5_STEP, 2)
    return float(tick)


# ---------------------------------------------------------------- ballots
def generate_ballots(truth: dict, judges: dict, order: dict,
                     sessions: int, seed: int, bridged: bool) -> list[dict]:
    """Generate the full ballot stream.

    A ballot is one (round, judge, cup, ruler, dimension) observation.
    Flavor is round-invariant; bitterness drifts only for the control cups.
    The bridge retest (round == ROUNDS, bridged=True) makes each island judge
    re-taste anchor cups on BOTH rulers and re-taste their island cups,
    connecting their evidence to the anchored main component.
    """
    rng = random.Random(seed)
    ballots = []
    rounds = ROUNDS + 1 if bridged else ROUNDS

    def emit(jid, cid, scale, rnd):
        jb = judges[jid]
        latent_f = (truth[cid]["flavor"] + jb["flavor_bias"]
                    + rng.gauss(0.0, FLAVOR_NOISE))
        b_rnd = min(rnd, ROUNDS - 1)
        latent_b = (bitterness_truth(truth, cid, b_rnd) + jb["bitter_bias"]
                    + rng.gauss(0.0, BITTER_NOISE))
        ballots.append({
            "rnd": rnd, "judge": jid, "cup": cid, "scale": scale,
            "flavor_tick": to_raw_tick(latent_f, scale),
            "bitter_tick": to_raw_tick(latent_b, scale),
        })

    for _s in range(sessions):
        for rnd in range(rounds):
            # main judges: every non-island cup, one ruler for the round
            main_cups = [c for c in order[min(rnd, ROUNDS - 1)]
                         if c not in ISLAND_CUPS]
            for jid in JUDGES_ALL[:MAIN_JUDGES]:
                scale = flavor_scale(jid, min(rnd, ROUNDS - 1), bridged)
                for cid in main_cups:
                    emit(jid, cid, scale, rnd)
            # island judges
            for jid in JUDGES_ALL[MAIN_JUDGES:]:
                sched = island_schedule(jid)
                for cid, scale in sched.items():
                    emit(jid, cid, scale, rnd)
                if rnd == ROUNDS:
                    # anchor cups on both rulers calibrate the island judge's
                    # personal s100 intercept; the retasted island cups then
                    # become contrastable with the main component
                    for cid in ANCHOR_IDS[:2]:
                        emit(jid, cid, S5, rnd)
                        emit(jid, cid, S100, rnd)
    return ballots


def new_dataset(seed: int = 20261211) -> dict:
    rng = random.Random(seed)
    truth = build_truth(rng)
    judges = build_judges()
    order = build_order(rng)
    return {"truth": truth, "judges": judges, "order": order, "seed": seed}
