"""Acceptance tests for the procurement retention workflow.

Run:  python3 -I accept_procurement.py
Covers: retention gate, ruler-swap anti-interference, 50-order jar audit,
and in-process concurrent amendment throughput. Exits non-zero on failure.
"""
import sys
import threading
import time

sys.path.insert(0, "/workspace")
from coffee_cupping import data as D, engine as E, procurement as P

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("[PASS] " if cond else "[FAIL] ") + name + (("  -- " + detail) if detail else ""))


def main():
    ds = D.new_dataset()
    truth, judges, order = ds["truth"], ds["judges"], ds["order"]
    anchors = {c: truth[c]["flavor"] for c in D.ANCHOR_IDS}
    bals = D.generate_ballots(truth, judges, order, sessions=40, seed=11,
                              bridged=False)
    fit = E.fit(bals, anchors)

    # ------------------------------------------------ 1. retention workflow
    inv = P.InventoryStore({c: 600 for c in P.CANDIDATES})
    wf = P.ProcurementWorkflow(fit, truth, inv)
    chosen = [r["cup"] for r in P.shortlist_rows(fit)][:P.SHORTLIST_CAPACITY]
    wf.select(chosen)
    check("P1a 入围批次可指定烘焙日期与封样罐",
          wf.assign_sample(chosen[0], "2026-12-08", "JAR-X1") is not None)
    try:
        wf.assign_sample("C02", "2026-12-08", "JAR-X2")
        check("P1b 签约线外批次禁止入围/留样", False)
    except P.ProcurementError:
        check("P1b 签约线外批次禁止入围/留样", True)

    # cannot sign before re-cup confirmation
    try:
        wf.sign(chosen[0], 100)
        check("P1c 未复杯确认不得签采购量", False)
    except P.ProcurementError:
        check("P1c 未复杯确认不得签采购量", True)

    # wrong jar on re-cup is rejected
    try:
        wf.confirm_recup(chosen[0], "JAR-WRONG", True)
        check("P1d 开罐罐号与封样不符被拒绝", False)
    except P.ProcurementError:
        check("P1d 开罐罐号与封样不符被拒绝", True)

    # failed re-cup still blocks signing
    wf.confirm_recup(chosen[0], "JAR-X1", False)
    try:
        wf.sign(chosen[0], 100)
        check("P1e 复杯未通过不得签采购量", False)
    except P.ProcurementError:
        check("P1e 复杯未通过不得签采购量", True)

    # happy path: assign -> pass -> sign
    wf.assign_sample(chosen[1], "2026-12-07", "JAR-X2")
    wf.confirm_recup(chosen[1], "JAR-X2", True)
    st = wf.sign(chosen[1], 240, order_id="T-1")
    check("P1f 复杯通过后可按量签约并扣减可用库存",
          st["signed_total_kg"] == 240 and inv.available(chosen[1]) == 360)

    # ------------------------------------------------ 2. ruler swap audit
    audit = P.ruler_swap_audit(truth, judges, order)
    check("P2a 换尺前后入围率相差 ≤ 1 个百分点",
          audit["delta_pp"] <= 1.0, "delta = %.4f pp" % audit["delta_pp"])
    check("P2b 采购名单成员与次序完全一致",
          not audit["membership_changed"] and audit["order_preserved"])
    check("P2c 受影响评委席位被逐一拎出",
          len(audit["affected_judges"]) == D.MAIN_JUDGES
          and all(a["baseline_scales"] != a["swapped_scales"]
                  for a in audit["affected_judges"]))
    check("P2d 低分掺样换尺前后均在签约线外",
          audit["adulterants_ok"]
          and all(not v["on_baseline_list"] and not v["on_swapped_list"]
                  for v in audit["adulterants"].values()))
    check("P2e 换尺严测总体通过", audit["passes"])

    # ------------------------------------------------ 3. 50-order audit
    book = P.build_order_audit(n_orders=50)
    rep = P.audit_orders(book)
    check("P3a 50 单逐笔实物核对零错配",
          rep["n_orders"] == 50 and rep["n_mismatches"] == 0)
    check("P3b 同名产区确有双批次且实物批号互异",
          len(book["same_origin_pairs"]) >= 1 and rep["pairs_distinct"]
          and book["same_origin_orders"] >= 1)
    naive = P.naive_origin_match(book)
    check("P3c 仅按产区名蒙批会出错（证明批次必须实物核对）",
          naive["wrong_lines"] > 0,
          "%d/%d lines would be wrong" % (naive["wrong_lines"], naive["n_lines"]))

    # ------------------------------------------------ 4. concurrency
    store = P.InventoryStore({c: 10 ** 9 for c in P.CANDIDATES})
    rate, workers, duration = 40, 4, 2.0
    counts = [0] * workers
    lat = []
    stop = time.perf_counter() + duration

    def amend(w):
        i = 0
        while time.perf_counter() < stop:
            store.amend("B%d-%d" % (w, i), P.CANDIDATES[i % len(P.CANDIDATES)],
                        i % 50)
            counts[w] += 1
            i += 1

    def poll():
        while time.perf_counter() < stop:
            t0 = time.perf_counter()
            store.snapshot()
            lat.append((time.perf_counter() - t0) * 1000)
            time.sleep(0.001)

    ts = [threading.Thread(target=amend, args=(w,)) for w in range(workers)]
    pl = threading.Thread(target=poll)
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    pl.start()
    for t in ts:
        t.join()
    pl.join()
    elapsed = time.perf_counter() - t0
    achieved = sum(counts) / elapsed
    lat.sort()
    p95 = lat[int(0.95 * (len(lat) - 1))] if lat else float("inf")
    check("P4a 四核并发改签吞吐 ≥ 40 次/秒",
          achieved >= 40, "%.1f amendments/s" % achieved)
    check("P4b 库存刷新 P95 < 110 ms", p95 < 110.0, "%.3f ms" % p95)

    print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
    if FAIL:
        sys.exit(1)


if __name__ == "__main__":
    main()
