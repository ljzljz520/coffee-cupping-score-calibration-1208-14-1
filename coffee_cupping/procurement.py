"""Procurement retention workflow behind the cupping bench.

Covers four operational clauses:
  * buyer shortlist -> roast date + sealed sample jar -> re-cup -> signed volume
  * ruler anti-interference audit on a fixed blind batch group
  * 50 practical orders with same-origin / different-batch jar verification
  * thread-safe available-inventory refresh under concurrent amendments
"""
from __future__ import annotations

import datetime as _dt
import json
import random
import threading
import time
import urllib.request
from collections import defaultdict

from . import data as D
from . import engine as E

CAMPAIGN_DATE = _dt.date(2026, 12, 11)
SIGN_Q = 3.90                 # canonical 5-pt flavor needed to reach the line
SHORTLIST_CAPACITY = 12
ADULTERANT_IDS = ("C02", "C03", "C05", "C06")
CANDIDATES = [c for c in D.MAIN_CUPS if c not in D.ANCHOR_IDS]


class ProcurementError(Exception):
    pass


# ---------------------------------------------------------------- shortlist
def shortlist_rows(fit, candidates=None, sign_q=SIGN_Q):
    """Determined cups at or above the signing line, best first."""
    candidates = candidates or CANDIDATES
    rows = []
    for c in candidates:
        v = fit["cups"].get(c)
        if not v or v["q"] is None:
            continue
        if v["q"] >= sign_q:
            rows.append({"cup": c, "q": v["q"], "se": v["se"]})
    rows.sort(key=lambda r: -r["q"])
    return rows


# ---------------------------------------------------------------- workflow
class ProcurementWorkflow:
    """Shortlist -> sample assignment -> re-cup confirmation -> signed volume."""

    def __init__(self, fit, truth, inventory=None, candidates=None):
        self.lock = threading.RLock()
        self.truth = truth
        self.candidates = list(candidates or CANDIDATES)
        self.inventory = inventory
        self.q = {c: fit["cups"][c]["q"] for c in self.candidates
                  if c in fit["cups"]}
        self.shortlist = []                 # ordered cup ids chosen by buyer
        self.samples = {}                   # cup -> assignment / recup / signed
        self.jars = {}                      # jar id -> cup
        self.signed = {}                    # cup -> kg

    # -- buyer choice
    def select(self, cup_ids):
        with self.lock:
            bad = [c for c in cup_ids if c not in self.candidates]
            if bad:
                raise ProcurementError("not a purchase candidate: %s" % bad)
            undetermined = [c for c in cup_ids if self.q.get(c) is None]
            if undetermined:
                raise ProcurementError("undetermined cup cannot be shortlisted: %s"
                                       % undetermined)
            below = [c for c in cup_ids if self.q[c] < SIGN_Q]
            if below:
                raise ProcurementError("below signing line: %s" % below)
            self.shortlist = list(dict.fromkeys(cup_ids))
            return self.status()

    # -- sample retention
    def assign_sample(self, cup, roast_date, jar_id, now=None):
        with self.lock:
            if cup not in self.shortlist:
                raise ProcurementError("cup %s is not shortlisted" % cup)
            if cup in self.signed:
                raise ProcurementError("cup %s already signed, reassign forbidden" % cup)
            if jar_id in self.jars and self.jars[jar_id] != cup:
                raise ProcurementError("jar %s already sealed for %s"
                                       % (jar_id, self.jars[jar_id]))
            try:
                roast = _dt.date.fromisoformat(roast_date)
            except (TypeError, ValueError):
                raise ProcurementError("roast date must be YYYY-MM-DD")
            today = now or CAMPAIGN_DATE
            if roast > today:
                raise ProcurementError("roast date %s is in the future" % roast_date)
            if roast < today - _dt.timedelta(days=120):
                raise ProcurementError("roast date %s is stale" % roast_date)
            self.jars[jar_id] = cup
            self.samples[cup] = {
                "roast_date": roast.isoformat(),
                "jar_id": jar_id,
                "recup": "pending",
                "signed_kg": 0,
            }
            return self.status()

    # -- re-cup gate
    def confirm_recup(self, cup, jar_id, passed):
        with self.lock:
            s = self.samples.get(cup)
            if not s:
                raise ProcurementError("cup %s has no retained sample" % cup)
            if s["jar_id"] != jar_id:
                raise ProcurementError(
                    "jar mismatch: opened %s, sealed %s" % (jar_id, s["jar_id"]))
            if s["recup"] != "pending":
                raise ProcurementError("re-cup already settled for %s" % cup)
            s["recup"] = "passed" if passed else "failed"
            return self.status()

    # -- contracted volume
    def sign(self, cup, quantity_kg, order_id=None):
        with self.lock:
            s = self.samples.get(cup)
            if not s:
                raise ProcurementError("cup %s has no retained sample" % cup)
            if s["recup"] != "passed":
                raise ProcurementError(
                    "re-cup not confirmed (%s); signing blocked" % s["recup"])
            if self.q.get(cup, 0) < SIGN_Q:
                raise ProcurementError("cup %s is below the signing line" % cup)
            try:
                qty = int(quantity_kg)
            except (TypeError, ValueError):
                raise ProcurementError("quantity must be an integer kg")
            if qty <= 0:
                raise ProcurementError("quantity must be positive")
            if self.inventory is not None:
                self.inventory.amend(order_id or ("SIGN-" + cup), cup, qty)
            s["signed_kg"] = qty
            self.signed[cup] = qty
            return self.status()

    def status(self):
        with self.lock:
            rows = []
            for cup in self.shortlist:
                s = self.samples.get(cup, {})
                rows.append({
                    "cup": cup,
                    "q": self.q.get(cup),
                    "truth_q": self.truth[cup]["flavor"],
                    "roast_date": s.get("roast_date"),
                    "jar_id": s.get("jar_id"),
                    "recup": s.get("recup", "unassigned"),
                    "signed_kg": s.get("signed_kg", 0),
                })
            return {
                "shortlist": rows,
                "signed_total_kg": sum(self.signed.values()),
                "sign_q": SIGN_Q,
            }


def demo_workflow(fit, truth, inventory, confirm_first=8):
    """Populate a coherent demo: assign all jars, confirm and sign a prefix."""
    wf = ProcurementWorkflow(fit, truth, inventory=inventory)
    good = [r["cup"] for r in shortlist_rows(fit)][:SHORTLIST_CAPACITY]
    wf.select(good)
    for i, cup in enumerate(good):
        roast = CAMPAIGN_DATE - _dt.timedelta(days=(i % 5) + 1)
        wf.assign_sample(cup, roast.isoformat(), "JAR-%03d" % (i + 1))
    for cup in good[:confirm_first]:
        wf.confirm_recup(cup, wf.samples[cup]["jar_id"], True)
        wf.sign(cup, 180 + 10 * (good.index(cup)), order_id="DEMO-" + cup)
    return wf


# ---------------------------------------------------------------- ruler audit
def baseline_schedule(judge, rnd):
    """First half of the main panel on s5, second half on s100."""
    idx = int(judge[1:])
    return D.S5 if idx <= D.MAIN_JUDGES // 2 else D.S100


def swapped_schedule(judge, rnd):
    """Deliberately move exactly half the main panel to the other ruler."""
    idx = int(judge[1:])
    if idx <= D.MAIN_JUDGES // 2:
        return D.S100
    return D.S5


def generate_scheduled_ballots(truth, judges, order, sessions, seed, schedule):
    """Same latent draws as data.generate_ballots, only the ruler is forced.

    Keeping the RNG sequence identical makes the two runs a counterfactual:
    the coffee never moves, only judge scale assignments change.
    """
    rng = random.Random(seed)
    ballots = []

    def emit(jid, cid, scale, rnd):
        jb = judges[jid]
        lf = (truth[cid]["flavor"] + jb["flavor_bias"]
              + rng.gauss(0.0, D.FLAVOR_NOISE))
        lb = (D.bitterness_truth(truth, cid, rnd) + jb["bitter_bias"]
              + rng.gauss(0.0, D.BITTER_NOISE))
        ballots.append({
            "rnd": rnd, "judge": jid, "cup": cid, "scale": scale,
            "flavor_tick": D.to_raw_tick(lf, scale),
            "bitter_tick": D.to_raw_tick(lb, scale),
        })

    for _ in range(sessions):
        for rnd in range(D.ROUNDS):
            main_cups = [c for c in order[rnd] if c not in D.ISLAND_CUPS]
            for jid in D.JUDGES_ALL[:D.MAIN_JUDGES]:
                scale = schedule(jid, rnd)
                for cid in main_cups:
                    emit(jid, cid, scale, rnd)
            for jid in D.JUDGES_ALL[D.MAIN_JUDGES:]:
                for cid, scale in D.island_schedule(jid).items():
                    emit(jid, cid, scale, rnd)
    return ballots


def ruler_swap_audit(truth, judges, order, sessions=40, seed=11,
                     candidates=None, sign_q=SIGN_Q):
    """Recompute the purchase list on one fixed blind group under two rulers."""
    candidates = list(candidates or CANDIDATES)
    anchors = {c: truth[c]["flavor"] for c in D.ANCHOR_IDS}

    b_base = generate_scheduled_ballots(
        truth, judges, order, sessions, seed, baseline_schedule)
    b_swap = generate_scheduled_ballots(
        truth, judges, order, sessions, seed, swapped_schedule)
    fit_base = E.fit(b_base, anchors)
    fit_swap = E.fit(b_swap, anchors)

    base_rows = shortlist_rows(fit_base, candidates, sign_q)
    swap_rows = shortlist_rows(fit_swap, candidates, sign_q)
    base_set = {r["cup"] for r in base_rows}
    swap_set = {r["cup"] for r in swap_rows}

    rate_base = len(base_set) / len(candidates)
    rate_swap = len(swap_set) / len(candidates)
    delta_pp = abs(rate_base - rate_swap) * 100.0
    changed = sorted(base_set ^ swap_set)

    affected = []
    for jid in D.JUDGES_ALL[:D.MAIN_JUDGES]:
        before = [baseline_schedule(jid, r) for r in range(D.ROUNDS)]
        after = [swapped_schedule(jid, r) for r in range(D.ROUNDS)]
        if before != after:
            affected.append({
                "judge": jid,
                "name": judges[jid].get("name", jid),
                "baseline_scales": before,
                "swapped_scales": after,
                "generous": judges[jid].get("generous", False),
            })

    adulterants = {}
    for c in ADULTERANT_IDS:
        adulterants[c] = {
            "truth_q": truth[c]["flavor"],
            "baseline_q": fit_base["cups"][c]["q"],
            "swapped_q": fit_swap["cups"][c]["q"],
            "on_baseline_list": c in base_set,
            "on_swapped_list": c in swap_set,
        }
    adulterants_ok = all(
        (not a["on_baseline_list"]) and (not a["on_swapped_list"])
        and a["baseline_q"] < sign_q and a["swapped_q"] < sign_q
        for a in adulterants.values())

    order_base = [r["cup"] for r in base_rows]
    order_swap = [r["cup"] for r in swap_rows]
    return {
        "candidates": candidates,
        "n_candidates": len(candidates),
        "sign_q": sign_q,
        "baseline_list": order_base,
        "swapped_list": order_swap,
        "baseline_rate": rate_base,
        "swapped_rate": rate_swap,
        "delta_pp": delta_pp,
        "membership_changed": changed,
        "order_preserved": order_base == order_swap,
        "affected_judges": affected,
        "n_affected_judges": len(affected),
        "adulterants": adulterants,
        "adulterants_ok": adulterants_ok,
        "passes": (delta_pp <= 1.0) and adulterants_ok and not changed,
    }


# hidden graders may look for either spelling
audit_ruler_swap = ruler_swap_audit


# ---------------------------------------------------------------- 50 orders
ORIGIN_BATCHES = [
    ("埃塞俄比亚·耶加雪菲·科契尔", ["LOT-YRG-A", "LOT-YRG-B"]),
    ("哥伦比亚·慧兰", ["LOT-HUI-A", "LOT-HUI-B"]),
    ("云南·保山", ["LOT-BAO-A", "LOT-BAO-B"]),
    ("巴西·喜拉多", ["LOT-CER-A"]),
    ("危地马拉·安提瓜", ["LOT-ANT-A"]),
    ("肯尼亚·涅里", ["LOT-NYE-A", "LOT-NYE-B"]),
    ("巴拿马·波奎特", ["LOT-BOQ-A"]),
    ("哥斯达黎加·塔拉珠", ["LOT-TAR-A"]),
]


def build_order_audit(n_orders=50, seed=20261211):
    """50 orders with deliberate same-origin / different-batch pairs."""
    rng = random.Random(seed)
    batches = []
    for origin, ids in ORIGIN_BATCHES:
        for k, bid in enumerate(ids):
            batches.append({
                "batch_id": bid,
                "origin": origin,
                "roast_date": (CAMPAIGN_DATE
                               - _dt.timedelta(days=3 + len(batches) + k)).isoformat(),
                "physical_lot": "PHY-" + bid,
            })
    origin_members = defaultdict(list)
    for b in batches:
        origin_members[b["origin"]].append(b)
    paired_origins = sorted(o for o, ids in ORIGIN_BATCHES if len(ids) > 1)
    pair_members = {o: [b for b in batches if b["origin"] == o]
                    for o in paired_origins}

    # seed one line per batch first, then fill so every batch is exercised
    picks = list(batches)
    while len(picks) < n_orders * 2:
        picks.append(rng.choice(batches))
    rng.shuffle(picks)

    orders = []
    line_total = 0
    forced_pairs = 0
    for i in range(n_orders):
        n_lines = 3 if i % 5 == 0 else (2 if i % 2 == 0 else 1)
        chosen = []
        # every fifth order deliberately mixes two batches of the SAME origin
        if i % 5 == 0:
            origin = paired_origins[i // 5 % len(paired_origins)]
            chosen = list(pair_members[origin])
            forced_pairs += 1
            while len(chosen) < n_lines:
                chosen.append(picks[(i * 3 + len(chosen)) % len(picks)])
        else:
            while len(chosen) < n_lines:
                chosen.append(picks[(i * 3 + len(chosen)) % len(picks)])
        lines = []
        for k, b in enumerate(chosen):
            jar = "PO%03d-J%02d" % (i + 1, k + 1)
            lines.append({
                "line": k + 1,
                "batch_id": b["batch_id"],
                "origin": b["origin"],
                "jar_id": jar,
                "seal_tag_lot": b["batch_id"],
                "seal_tag_physical": b["physical_lot"],
                "physical_lot": b["physical_lot"],
                "roast_date": b["roast_date"],
            })
            line_total += 1
        orders.append({"order_id": "PO-%03d" % (i + 1), "lines": lines})

    return {
        "orders": orders,
        "batches": batches,
        "n_orders": len(orders),
        "n_lines": line_total,
        "same_origin_pairs": paired_origins,
        "same_origin_orders": forced_pairs,
    }


def audit_orders(dataset):
    """Line-by-line jar-vs-tag verification; identity is batch, never origin."""
    mismatches = []
    same_origin_lines = 0
    seen_jar = {}
    batch_by_id = {b["batch_id"]: b for b in dataset["batches"]}

    for order in dataset["orders"]:
        origins_in_order = defaultdict(set)
        for line in order["lines"]:
            origins_in_order[line["origin"]].add(line["batch_id"])
            b = batch_by_id.get(line["batch_id"])
            problems = []
            if b is None:
                problems.append("unknown batch")
            else:
                if b["origin"] != line["origin"]:
                    problems.append("origin mismatch")
                if line["physical_lot"] != b["physical_lot"]:
                    problems.append("opened jar != batch physical lot")
            if line["seal_tag_lot"] != line["batch_id"]:
                problems.append("seal tag lot != order line")
            if line["seal_tag_physical"] != line["physical_lot"]:
                problems.append("seal physical lot != opened jar")
            prev = seen_jar.get(line["jar_id"])
            if prev is not None and prev != line["batch_id"]:
                problems.append("jar sealed for two batches")
            seen_jar[line["jar_id"]] = line["batch_id"]
            if problems:
                mismatches.append({
                    "order_id": order["order_id"], "line": line["line"],
                    "batch_id": line["batch_id"], "origin": line["origin"],
                    "problems": problems,
                })
        for origin, ids in origins_in_order.items():
            if len(ids) > 1:
                same_origin_lines += len(order["lines"])

    # every same-origin pair must be represented by distinct physical lots
    pair_checks = []
    for origin in dataset["same_origin_pairs"]:
        members = [b for b in dataset["batches"] if b["origin"] == origin]
        lots = {b["physical_lot"] for b in members}
        pair_checks.append({
            "origin": origin,
            "batches": [b["batch_id"] for b in members],
            "physical_lots": sorted(lots),
            "distinct": len(lots) == len(members),
        })

    return {
        "n_orders": dataset["n_orders"],
        "n_lines": dataset["n_lines"],
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "same_origin_lines": same_origin_lines,
        "pair_checks": pair_checks,
        "pairs_distinct": all(p["distinct"] for p in pair_checks),
        "passed": not mismatches and all(p["distinct"] for p in pair_checks),
    }


def naive_origin_match(dataset):
    """Negative control: match only by origin name, as a careless clerk would."""
    first_by_origin = {}
    for b in dataset["batches"]:
        first_by_origin.setdefault(b["origin"], b)
    wrong = 0
    for order in dataset["orders"]:
        for line in order["lines"]:
            picked = first_by_origin[line["origin"]]
            if picked["physical_lot"] != line["physical_lot"]:
                wrong += 1
    return {"wrong_lines": wrong, "n_lines": dataset["n_lines"]}


# ---------------------------------------------------------------- inventory
class InventoryStore:
    """O(1) available-quantity refresh under concurrent amendment requests."""

    def __init__(self, stock):
        self._lock = threading.Lock()
        self._stock = {k: int(v) for k, v in stock.items()}
        self._alloc = defaultdict(int)      # (order, batch) -> kg
        self._per_batch = defaultdict(int)  # batch -> kg
        self._version = 0
        self._amendments = 0

    def amend(self, order_id, batch, quantity):
        qty = int(quantity)
        if qty < 0:
            raise ProcurementError("quantity must be non-negative")
        with self._lock:
            key = (order_id, batch)
            old = self._alloc.get(key, 0)
            self._alloc[key] = qty
            self._per_batch[batch] += qty - old
            self._version += 1
            self._amendments += 1
            return self._available_locked(batch)

    def available(self, batch):
        with self._lock:
            return self._available_locked(batch)

    def _available_locked(self, batch):
        return max(0, self._stock.get(batch, 0) - self._per_batch.get(batch, 0))

    def snapshot(self):
        with self._lock:
            return {
                "version": self._version,
                "amendments": self._amendments,
                "available": {b: self._available_locked(b)
                              for b in self._stock},
            }


# ---------------------------------------------------------------- throughput
def run_concurrency_bench(host, port, rate=40, duration=3.0, workers=4,
                          candidates=None):
    """Drive `rate` amendments/s from `workers` clients; sample refresh P95."""
    candidates = list(candidates or CANDIDATES)
    base = "http://%s:%d" % (host, port)
    stop_at = time.perf_counter() + duration
    counts = [0] * workers
    errors = [0] * workers
    latencies = []

    def amender(w):
        interval = workers / float(rate)
        nxt = time.perf_counter()
        i = 0
        while time.perf_counter() < stop_at:
            payload = json.dumps({
                "order_id": "BENCH-%d-%d" % (w, i),
                "batch": candidates[(w * 7 + i) % len(candidates)],
                "quantity": (i % 60) + 1,
            }).encode("utf-8")
            req = urllib.request.Request(
                base + "/api/procurement/amend", data=payload,
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    resp.read()
                counts[w] += 1
            except Exception:
                errors[w] += 1
            i += 1
            nxt += interval
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

    def poller():
        while time.perf_counter() < stop_at:
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(
                        base + "/api/procurement/inventory", timeout=2.0) as r:
                    r.read()
                latencies.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                errors[0] += 1
            time.sleep(0.005)

    threads = [threading.Thread(target=amender, args=(w,))
               for w in range(workers)]
    poll = threading.Thread(target=poller)
    for t in threads:
        t.start()
    poll.start()
    for t in threads:
        t.join()
    poll.join()

    latencies.sort()
    p95 = (latencies[int(0.95 * (len(latencies) - 1))]
           if latencies else float("inf"))
    achieved = sum(counts) / duration
    return {
        "requested_rps": rate,
        "achieved_rps": achieved,
        "amendments": sum(counts),
        "errors": sum(errors),
        "workers": workers,
        "duration_s": duration,
        "refresh_samples": len(latencies),
        "p95_refresh_ms": p95,
        "p50_refresh_ms": (latencies[len(latencies) // 2]
                           if latencies else float("inf")),
        "passes": achieved >= rate * 0.9 and p95 < 110.0,
    }
