"""Standard-library HTTP server for the cupping scoring bench.

Endpoints (all JSON unless noted):
  GET /                       static single-page UI
  GET /api/meta               cups, judges, ruler geometry, round order
  GET /api/fit?stage=pre|post flavor estimates, ranking, components, ruler
  GET /api/ballots?judge=J1   that judge's raw tickets, in serving order
  GET /api/order?round=0      physical serving order of one round
  GET /api/bitterness?cup=C37 round means + per-judge slopes + truth
  GET /api/replay             two-core 1.8M-ticket replay timings

Procurement retention workflow:
  GET  /api/procurement              shortlist sample/sign state
  POST /api/procurement/select       {"cups":[...]}
  POST /api/procurement/sample       {"cup","roast_date","jar_id"}
  POST /api/procurement/recup        {"cup","jar_id","passed"}
  POST /api/procurement/sign         {"cup","quantity_kg","order_id"?}
  POST /api/procurement/amend        {"order_id","batch","quantity"}
  GET  /api/procurement/inventory    available kg per batch
  GET  /api/procurement/audit/ruler  ruler-swap counterfactual audit
  GET  /api/procurement/audit/orders 50-order physical jar verification
  POST /api/procurement/bench        {"rate","duration","workers"} throughput
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import data as D
from . import engine as E
from . import procurement as P
from . import replay as R

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
DEMO_SESSIONS = 40


class State:
    def __init__(self):
        self.ds = D.new_dataset()
        truth, judges, order = self.ds["truth"], self.ds["judges"], self.ds["order"]
        self.anchors = {c: truth[c]["flavor"] for c in D.ANCHOR_IDS}
        self.ballots_pre = D.generate_ballots(
            truth, judges, order, DEMO_SESSIONS, seed=11, bridged=False)
        self.ballots_post = D.generate_ballots(
            truth, judges, order, DEMO_SESSIONS, seed=11, bridged=True)
        self.fit_pre = E.fit(self.ballots_pre, self.anchors)
        self.fit_post = E.fit(self.ballots_post, self.anchors)
        self._replay = None

        self.inventory = P.InventoryStore(
            {c: 600 for c in P.CANDIDATES})
        self.workflow = P.demo_workflow(
            self.fit_post, truth, self.inventory)
        self.order_book = P.build_order_audit()
        self._ruler_audit = None

    def fit(self, stage):
        return self.fit_pre if stage == "pre" else self.fit_post

    def ballots(self, stage):
        return self.ballots_pre if stage == "pre" else self.ballots_post

    def replay(self):
        if self._replay is None:
            self._replay = R.replay(self.ds, sessions=975,
                                    bridged=False, workers=2)
        return self._replay

    def ruler_audit(self):
        if self._ruler_audit is None:
            self._ruler_audit = P.ruler_swap_audit(
                self.ds["truth"], self.ds["judges"], self.ds["order"])
        return self._ruler_audit

    def order_audit(self):
        return P.audit_orders(self.order_book)


STATE = State()
BENCH_PORT = 8000


def _serialize_cup(fit, cid):
    v = fit["cups"][cid]
    truth = STATE.ds["truth"][cid]
    out = {
        "cup": cid,
        "kind": truth["kind"],
        "truth_q": truth["flavor"],
        "q": v["q"],
        "se": v["se"],
        "anchored": v["anchored"],
        "component": fit["component_of"][cid],
        "is_anchor": cid in D.ANCHOR_IDS,
    }
    return out


def api_meta():
    ds = STATE.ds
    return {
        "rulers": {
            D.S5: {"min": 1.0, "max": 5.0, "step": D.S5_STEP, "label": "五分制"},
            D.S100: {"min": 0, "max": 100, "step": 1, "label": "百分制"},
        },
        "rounds": D.ROUNDS,
        "cups": [_serialize_cup(STATE.fit_post, c) for c in D.CUPS_ALL],
        "judges": [{"id": j, **ds["judges"][j]} for j in D.JUDGES_ALL],
        "order": {str(r): ds["order"][r] for r in range(D.ROUNDS)},
        "anchor_ids": D.ANCHOR_IDS,
        "island_pairs": D.ISLAND_PAIRS,
        "control_ids": D.CONTROL_IDS,
        "stable_ids": D.STABLE_IDS,
        "scale_schedule": {
            j: [D.flavor_scale(j, r, False) for r in range(D.ROUNDS)]
            for j in D.JUDGES_ALL[:D.MAIN_JUDGES]
        },
        "island_schedule": {
            j: D.island_schedule(j) for j in D.JUDGES_ALL[D.MAIN_JUDGES:]
        },
    }


def api_fit(stage):
    fit = STATE.fit(stage)
    rows = E.ranking(fit)
    contrasts = []
    cups = D.CUPS_ALL
    for i, a in enumerate(cups):
        for b in cups[i + 1:]:
            st = E.contrast_status(fit, a, b)
            if st != "determined":
                contrasts.append({"a": a, "b": b, "status": st})
    return {
        "stage": stage,
        "ranking": rows,
        "cups": {c: _serialize_cup(fit, c) for c in D.CUPS_ALL},
        "undetermined": contrasts,
        "components": sorted({fit["component_of"][c] for c in D.CUPS_ALL}),
        "anchored_components": sorted(fit["anchored_components"]),
        "sigma2": {k: v for k, v in fit["sigma2"].items()},
        "ruler_slopes": {
            root: {s: sl for s, sl in v["slope"].items()}
            for root, v in fit["ruler"].items()
        },
    }


def api_ballots(judge, stage, rnd_filter=None, limit=200, offset=0):
    ballots = [b for b in STATE.ballots(stage) if b["judge"] == judge]
    order = STATE.ds["order"]
    pos = {r: {c: i for i, c in enumerate(seq)} for r, seq in order.items()}
    out = []
    for b in ballots:
        r = min(b["rnd"], D.ROUNDS - 1)
        if rnd_filter is not None and b["rnd"] != rnd_filter:
            continue
        out.append({
            "round": b["rnd"],
            "position": pos[r].get(b["cup"]),
            "cup": b["cup"],
            "scale": b["scale"],
            "flavor_tick": b["flavor_tick"],
            "bitter_tick": b["bitter_tick"],
            "flavor_display": D.display_score(b["flavor_tick"], b["scale"]),
            "bitter_display": D.display_score(b["bitter_tick"], b["scale"]),
        })
    out.sort(key=lambda x: (x["round"],
                            x["position"] if x["position"] is not None else 999))
    total = len(out)
    page = out[offset:offset + limit]
    return {"judge": judge, "stage": stage, "total": total,
            "limit": limit, "offset": offset, "ballots": page}


def api_order(rnd):
    return {"round": rnd, "cups": STATE.ds["order"][rnd]}


def api_bitterness(cup, stage):
    fit = STATE.fit(stage)
    truth = STATE.ds["truth"][cup]
    rounds = {r: fit["bitterness_rounds"].get((cup, r))
              for r in range(D.ROUNDS)}
    jslopes = fit["judge_bitterness_slopes"].get(cup, {})
    truth_rounds = [D.bitterness_truth(STATE.ds["truth"], cup, r)
                    for r in range(D.ROUNDS)]
    return {
        "cup": cup,
        "stage": stage,
        "kind": truth["kind"],
        "drift_truth": truth["bitter_drift"],
        "round_means": rounds,
        "judge_slopes": jslopes,
        "pooled_slope": fit["bitterness_slopes"].get(cup),
        "truth_rounds": truth_rounds,
    }


def api_replay():
    rep = STATE.replay()
    return {
        "ballots": rep["ballots"],
        "wall_seconds": rep["wall"],
        "gen_seconds": rep["gen_s"],
        "merge_seconds": rep["merge_s"],
        "fit_seconds": rep["fit_s"],
        "workers": rep["workers"],
        "max_error": max(
            abs(rep["fit"]["cups"][c]["q"] - STATE.ds["truth"][c]["flavor"])
            for c in D.MAIN_CUPS),
        "undetermined_pairs": [
            {"a": a, "b": b,
             "status": E.contrast_status(rep["fit"], a, b)}
            for a, b in D.ISLAND_PAIRS
        ],
    }


# ---------------------------------------------------------------- procurement
def api_procurement_state():
    wf = STATE.workflow
    status = wf.status()
    status["candidates"] = [
        {"cup": c, "q": wf.q.get(c),
         "truth_q": STATE.ds["truth"][c]["flavor"],
         "control": c in D.CONTROL_IDS,
         "eligible": (wf.q.get(c) is not None
                      and wf.q[c] >= P.SIGN_Q)}
        for c in wf.candidates
    ]
    status["inventory"] = STATE.inventory.snapshot()
    return status


def api_procurement_select(body):
    cups = body.get("cups")
    if not isinstance(cups, list):
        raise P.ProcurementError("cups must be a list")
    return STATE.workflow.select(cups)


def api_procurement_sample(body):
    return STATE.workflow.assign_sample(
        body["cup"], body["roast_date"], body["jar_id"])


def api_procurement_recup(body):
    return STATE.workflow.confirm_recup(
        body["cup"], body["jar_id"], bool(body.get("passed")))


def api_procurement_sign(body):
    return STATE.workflow.sign(
        body["cup"], body["quantity_kg"], body.get("order_id"))


def api_procurement_amend(body):
    avail = STATE.inventory.amend(
        body["order_id"], body["batch"], body["quantity"])
    return {"batch": body["batch"], "available": avail,
            "version": STATE.inventory.snapshot()["version"]}


def api_procurement_audit_ruler():
    a = STATE.ruler_audit()
    a["labels"] = {
        "sign_q": "签约线（五分制风味估值）",
        "delta_pp": "换尺前后入围率差（百分点）",
        "affected_judges": "被换尺影响的评委席位",
    }
    return a


def api_procurement_audit_orders():
    rep = STATE.order_audit()
    rep["naive_origin_match"] = P.naive_origin_match(STATE.order_book)
    rep["orders"] = STATE.order_book["orders"]
    return rep


def api_procurement_bench(body):
    return P.run_concurrency_bench(
        "127.0.0.1", BENCH_PORT,
        rate=int(body.get("rate", 40)),
        duration=float(body.get("duration", 3.0)),
        workers=int(body.get("workers", 4)))


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, code=200, ctype="application/json; charset=utf-8"):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            raise P.ProcurementError("malformed JSON body")
        if not isinstance(body, dict):
            raise P.ProcurementError("JSON body must be an object")
        return body

    def _procurement_post(self, path):
        try:
            body = self._read_json()
            routes = {
                "/api/procurement/select": api_procurement_select,
                "/api/procurement/sample": api_procurement_sample,
                "/api/procurement/recup": api_procurement_recup,
                "/api/procurement/sign": api_procurement_sign,
                "/api/procurement/amend": api_procurement_amend,
                "/api/procurement/bench": api_procurement_bench,
            }
            self._send(routes[path](body))
        except P.ProcurementError as exc:
            self._send({"error": str(exc)}, 409)
        except KeyError as exc:
            self._send({"error": "missing field %s" % exc}, 400)
        except Exception as exc:  # noqa: BLE001
            self._send({"error": str(exc)}, 500)

    def do_GET(self):
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        path = parsed.path
        try:
            if path == "/":
                with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/meta":
                self._send(api_meta())
            elif path == "/api/fit":
                self._send(api_fit(q.get("stage", ["pre"])[0]))
            elif path == "/api/ballots":
                judge = q.get("judge", ["J1"])[0]
                stage = q.get("stage", ["pre"])[0]
                rnd_filter = int(q["round"][0]) if "round" in q else None
                limit = int(q.get("limit", ["200"])[0])
                offset = int(q.get("offset", ["0"])[0])
                self._send(api_ballots(judge, stage, rnd_filter,
                                       limit, offset))
            elif path == "/api/order":
                self._send(api_order(int(q.get("round", [0])[0])))
            elif path == "/api/bitterness":
                cup = q.get("cup", [D.CONTROL_IDS[0]])[0]
                stage = q.get("stage", ["pre"])[0]
                self._send(api_bitterness(cup, stage))
            elif path == "/api/replay":
                self._send(api_replay())
            elif path == "/api/procurement":
                self._send(api_procurement_state())
            elif path == "/api/procurement/inventory":
                self._send(STATE.inventory.snapshot())
            elif path == "/api/procurement/audit/ruler":
                self._send(api_procurement_audit_ruler())
            elif path == "/api/procurement/audit/orders":
                self._send(api_procurement_audit_orders())
            else:
                self._send({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._send({"error": str(exc)}, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        if path.startswith("/api/procurement/"):
            self._procurement_post(path)
        else:
            self._send({"error": "not found"}, 404)

    def log_message(self, fmt, *args):
        return


def main(host="127.0.0.1", port=8000):
    global BENCH_PORT
    BENCH_PORT = port
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print("cupping bench on http://%s:%d" % (host, port))
    server.serve_forever()


if __name__ == "__main__":
    main()
