"""Standard-library HTTP server for the cupping scoring bench.

Endpoints (all JSON unless noted):
  GET /                       static single-page UI
  GET /api/meta               cups, judges, ruler geometry, round order
  GET /api/fit?stage=pre|post flavor estimates, ranking, components, ruler
  GET /api/ballots?judge=J1   that judge's raw tickets, in serving order
  GET /api/order?round=0      physical serving order of one round
  GET /api/bitterness?cup=C37 round means + per-judge slopes + truth
  GET /api/replay             two-core 1.8M-ticket replay timings
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import data as D
from . import engine as E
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

    def fit(self, stage):
        return self.fit_pre if stage == "pre" else self.fit_post

    def ballots(self, stage):
        return self.ballots_pre if stage == "pre" else self.ballots_post

    def replay(self):
        if self._replay is None:
            self._replay = R.replay(self.ds, sessions=975,
                                    bridged=False, workers=2)
        return self._replay


STATE = State()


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


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, code=200, ctype="application/json; charset=utf-8"):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
            else:
                self._send({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._send({"error": str(exc)}, 500)

    def log_message(self, fmt, *args):
        return


def main(host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), Handler)
    print("cupping bench on http://%s:%d" % (host, port))
    server.serve_forever()


if __name__ == "__main__":
    main()
