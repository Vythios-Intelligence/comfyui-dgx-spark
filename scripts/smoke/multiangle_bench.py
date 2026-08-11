#!/usr/bin/env python3
"""Benchmark the Qwen Multiangle Camera workflow: N runs sweeping camera angles,
measuring total and per-node wall time via the ComfyUI WebSocket, plus GPU/RAM
sampling, to surface the bottleneck.

Runs against http://127.0.0.1:8188 from the host (no sudo). Reuses the UI->API
conversion from wf_smoke.py. Writes an incremental JSON report and a log line
per run so progress is followable with `tail -f`.
"""
import json, os, sys, time, uuid, subprocess, threading, asyncio, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import wf_smoke  # noqa: E402  (importable: exec block guarded under __main__)
import aiohttp  # noqa: E402

BASE = "http://127.0.0.1:8188"
WS = "ws://127.0.0.1:8188/ws"

WORKFLOW = os.path.join(
    REPO, "custom_nodes", "ComfyUI-qwenmultiangle", "workflow",
    "image_qwen_image_edit_2511_multiangle_camera.json",
)
INPUT_IMAGE = "ppe_0000_jpg.rf.dCaRuILBQc5ayAR7EILL.jpg"
N_RUNS = int(os.environ.get("BENCH_RUNS", "10"))
ANGLES = [round(i * 360 / N_RUNS) for i in range(N_RUNS)]  # even sweep 0..324
BASE_SEED = 1000
RUN_TIMEOUT = int(os.environ.get("BENCH_RUN_TIMEOUT", "600"))

REPORT_PATH = os.path.join(HERE, "multiangle_report.json")
LOG_PATH = os.path.join(HERE, "multiangle_bench.log")

_log_fh = open(LOG_PATH, "a", buffering=1)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    _log_fh.write(line + "\n")


# ----------------------------- GPU/RAM sampler -----------------------------
class GpuSampler(threading.Thread):
    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []  # (t, util_pct, power_w, ram_used_mb)
        self._stop = threading.Event()

    def _read(self):
        util = power = None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            util = float(parts[0]) if parts[0] not in ("", "[N/A]", "N/A") else None
            power = float(parts[1]) if len(parts) > 1 and parts[1] not in ("", "[N/A]", "N/A") else None
        except Exception:
            pass
        ram_used = None
        try:
            mem = {}
            for ln in open("/proc/meminfo"):
                k, _, v = ln.partition(":")
                mem[k] = int(v.split()[0])  # kB
            ram_used = (mem["MemTotal"] - mem["MemAvailable"]) // 1024  # MB
        except Exception:
            pass
        return util, power, ram_used

    def run(self):
        while not self._stop.is_set():
            u, p, r = self._read()
            self.samples.append((time.time(), u, p, r))
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()

    def window(self, t0, t1):
        return [s for s in self.samples if t0 <= s[0] <= t1]


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {
        "mean": round(statistics.mean(vals), 1),
        "p50": round(statistics.median(vals), 1),
        "max": round(max(vals), 1),
        "min": round(min(vals), 1),
        "n": len(vals),
    }


# ----------------------------- prompt building -----------------------------
def build_base_prompt():
    wf = json.load(open(WORKFLOW))
    object_info = wf_smoke.api("/object_info")
    prompt = wf_smoke.ui_to_api(wf, object_info)

    ks_id = mc_id = li_id = None
    for nid, node in prompt.items():
        ct = node.get("class_type")
        if ct == "KSampler":
            ks_id = nid
        elif ct == "QwenMultiangleCameraNode":
            mc_id = nid
        elif ct == "LoadImage":
            li_id = nid

    if li_id is None:
        raise RuntimeError("LoadImage node not found in converted prompt")
    if ks_id is None:
        raise RuntimeError("KSampler node not found in converted prompt")
    if mc_id is None:
        raise RuntimeError("QwenMultiangleCameraNode not found in converted prompt")

    prompt[li_id]["inputs"]["image"] = INPUT_IMAGE

    ks_in = prompt[ks_id]["inputs"]
    mc_in = prompt[mc_id]["inputs"]
    if "seed" not in ks_in:
        raise RuntimeError(f"KSampler has no 'seed' input; inputs={list(ks_in)}")
    if "horizontal_angle" not in mc_in:
        raise RuntimeError(f"multiangle node has no 'horizontal_angle'; inputs={list(mc_in)}")

    # class_type map for pretty per-node reporting (handles expanded subgraph ids)
    ctmap = {nid: node.get("class_type") for nid, node in prompt.items()}
    log(f"nodes: {len(prompt)} | KSampler={ks_id} multiangle={mc_id} LoadImage={li_id}")
    log(f"KSampler inputs: { {k: ks_in[k] for k in ('seed','steps','cfg','sampler_name','scheduler','denoise') if k in ks_in} }")
    return prompt, ks_id, mc_id, ctmap


# ----------------------------- one run over WS -----------------------------
async def run_once(session, prompt, cid, ctmap):
    """Submit prompt (already patched) and collect per-node timing via WS."""
    async with session.ws_connect(f"{WS}?clientId={cid}", heartbeat=30) as ws:
        # submit via the reused sync helper (fast, non-blocking enough)
        resp = wf_smoke.api("/prompt", {"prompt": prompt, "client_id": cid})
        if "prompt_id" not in resp:
            return {"error": f"queue rejected: {json.dumps(resp)[:500]}"}
        pid = resp["prompt_id"]

        t0 = time.time()
        order = []          # (t, node_id)
        cached = []
        t_end = None
        deadline = t0 + RUN_TIMEOUT
        err = None

        while time.time() < deadline:
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=deadline - time.time())
            except asyncio.TimeoutError:
                err = "timeout waiting for ws"
                break
            if msg.type == aiohttp.WSMsgType.BINARY:
                continue  # preview frames
            if msg.type != aiohttp.WSMsgType.TEXT:
                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
                continue
            m = json.loads(msg.data)
            mt = m.get("type")
            d = m.get("data", {}) or {}
            if d.get("prompt_id") not in (None, pid) and mt not in ("status",):
                continue
            if mt == "execution_start":
                t0 = time.time()
            elif mt == "execution_cached":
                cached = list(d.get("nodes", []))
            elif mt == "executing":
                node = d.get("node")
                if node is None:
                    t_end = time.time()
                    break
                order.append((time.time(), node))
            elif mt == "execution_success":
                t_end = time.time()
                break
            elif mt == "execution_error":
                err = json.dumps(d)[:800]
                t_end = time.time()
                break

        if t_end is None:
            t_end = time.time()

        # per-node durations: gap until the next executing event (or end)
        executed = []
        per_class = {}
        for i, (t, node) in enumerate(order):
            nxt = order[i + 1][0] if i + 1 < len(order) else t_end
            dur = round(nxt - t, 3)
            ct = ctmap.get(node, node)
            executed.append({"node": node, "class_type": ct, "dur_s": dur})
            per_class[ct] = round(per_class.get(ct, 0.0) + dur, 3)

        return {
            "prompt_id": pid,
            "total_s": round(t_end - t0, 2),
            "executed": executed,
            "cached_nodes": cached,
            "per_class_s": per_class,
            "error": err,
        }


async def amain():
    log("=" * 70)
    log(f"multiangle benchmark: {N_RUNS} runs, angles={ANGLES}")
    log(f"workflow: {WORKFLOW}")
    prompt, ks_id, mc_id, ctmap = build_base_prompt()

    sampler = GpuSampler(interval=1.0)
    sampler.start()

    report = {
        "workflow": WORKFLOW,
        "input_image": INPUT_IMAGE,
        "n_runs": N_RUNS,
        "angles": ANGLES,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs": [],
        "summary": {},
    }

    def flush():
        json.dump(report, open(REPORT_PATH, "w"), indent=2)

    flush()
    cid = f"bench-{uuid.uuid4().hex[:8]}"
    async with aiohttp.ClientSession() as session:
        for i in range(N_RUNS):
            angle = ANGLES[i]
            seed = BASE_SEED + i
            prompt[ks_id]["inputs"]["seed"] = seed
            prompt[mc_id]["inputs"]["horizontal_angle"] = angle
            t_run0 = time.time()
            log(f"run {i+1}/{N_RUNS}: angle={angle} seed={seed} ...")
            res = await run_once(session, prompt, cid, ctmap)
            t_run1 = time.time()
            win = sampler.window(t_run0, t_run1)
            res.update({
                "index": i, "angle": angle, "seed": seed,
                "gpu_util": _stats([s[1] for s in win]),
                "gpu_power_w": _stats([s[2] for s in win]),
                "ram_used_mb": _stats([s[3] for s in win]),
            })
            report["runs"].append(res)
            flush()
            if res.get("error"):
                log(f"run {i+1}: ERROR {res['error']}")
            else:
                top = sorted(res["per_class_s"].items(), key=lambda x: -x[1])[:3]
                util = res["gpu_util"]["mean"] if res["gpu_util"] else "?"
                log(f"run {i+1}: total={res['total_s']}s cached={len(res['cached_nodes'])} "
                    f"gpu_util~{util}% top={top}")

    sampler.stop()

    # ----------------------------- summary -----------------------------
    ok = [r for r in report["runs"] if not r.get("error")]
    warm = [r for r in ok if r["index"] >= 1]
    summ = {"ok_runs": len(ok), "failed_runs": len(report["runs"]) - len(ok)}
    if ok:
        summ["cold_total_s"] = ok[0]["total_s"] if ok[0]["index"] == 0 else None
    if warm:
        totals = [r["total_s"] for r in warm]
        summ["warm_total_s"] = {
            "mean": round(statistics.mean(totals), 2),
            "min": round(min(totals), 2),
            "max": round(max(totals), 2),
        }
        # per-class mean over warm runs
        classes = {}
        for r in warm:
            for c, v in r["per_class_s"].items():
                classes.setdefault(c, []).append(v)
        per_class_warm = {c: round(statistics.mean(v), 3) for c, v in classes.items()}
        summ["per_class_warm_mean_s"] = dict(
            sorted(per_class_warm.items(), key=lambda x: -x[1]))
        allutil = [s[1] for s in sampler.samples if s[1] is not None]
        summ["gpu_util_overall"] = _stats(allutil)
        if summ.get("cold_total_s") and summ["warm_total_s"]["mean"]:
            summ["model_load_cost_s_estimate"] = round(
                summ["cold_total_s"] - summ["warm_total_s"]["mean"], 2)
    report["summary"] = summ
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    flush()

    log("-" * 70)
    log(f"SUMMARY: ok={summ['ok_runs']} failed={summ['failed_runs']}")
    if warm:
        log(f"warm total: {summ['warm_total_s']}")
        if "model_load_cost_s_estimate" in summ:
            log(f"cold={summ['cold_total_s']}s -> model load est ~{summ['model_load_cost_s_estimate']}s")
        log("bottleneck (per-class warm mean s):")
        for c, v in list(summ["per_class_warm_mean_s"].items())[:8]:
            log(f"    {v:8.3f}s  {c}")
        log(f"gpu util overall: {summ['gpu_util_overall']}")
    log(f"report -> {REPORT_PATH}")
    log("DONE")


if __name__ == "__main__":
    try:
        asyncio.run(amain())
    except Exception as e:
        log(f"FATAL: {type(e).__name__}: {e}")
        raise
