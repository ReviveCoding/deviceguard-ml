"""Causal single-worker FIFO replay, with a decision deadline and a cached fallback."""

import numpy as np

FN_COST = 5
POLICIES = (
    "device",
    "server_all",
    "fixed",
    "random",
    "confidence",
    "local_error",
    "ova",
    "gain_raw",
    "gain",
    "state",
)
SEED = 20261124


def make_clock(profile, dev_times, selector_ms):
    s = profile["service_ms"]["p50"]
    return {
        "service_ms": s,
        "network_ms": profile["wire_residual_ms"]["p50"],
        "device_ms": profile["device_ms"]["p50"],
        "server_action_ms": profile["server_scalar_action_ms"]["p50"],
        "load_ms": profile["cold_layout_load_ms"]["p50"],
        "ttl_ms": 256 * s,
        "timeout_ms": max(6 * s, profile["cold_layout_load_ms"]["p50"] * 1.5 + 2 * s)
        + profile["wire_residual_ms"]["p50"],
        "timestamp_divisor": float(
            (dev_times[-1] - dev_times[0]) * 1000 / (len(dev_times) - 1) / (s / 1.5)
        ),
        "selector_ms": selector_ms,
        "cap_block": 5,
        "reply_loss": 0.02,
        "request_cost": 0.01,
        "delay_cost_per_ms": 0.001,
        "load_cost": 0.01,
    }


def random_channels(ids):
    # Request-indexed fault draws remain identical across all policies.
    ids = np.asarray(ids, dtype=np.uint64)

    def mix(v):
        v = (v ^ (v >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        v = (v ^ (v >> 27)) * np.uint64(0x94D049BB133111EB)
        return v ^ (v >> 31)

    faults = mix(ids ^ np.uint64(SEED)) % 10000 < 200
    positions = mix(np.arange((len(ids) + 4) // 5, dtype=np.uint64) ^ np.uint64(SEED + 1)) % 5
    return faults, positions


def replay(t, ids, local, server, policy, signal, threshold, clock, *, channels=None):
    n = len(local)
    faults, locations = random_channels(ids) if channels is None else channels
    t = (t - t[0]) * (1000.0 / clock["timestamp_divisor"])
    local_time = clock["device_ms"] + clock["selector_ms"].get(policy, 0.0)
    decision_t = t + local_time
    network, service, load = (clock[k] for k in ("network_ms", "service_ms", "load_ms"))
    timeout, ttl = clock["timeout_ms"], clock["ttl_ms"]
    action = local.copy()
    # local, server_success, queue_timeout, response_timeout, dropped_response
    event = np.zeros(n, np.int8)
    latency = np.full(n, local_time, dtype=float)
    wait = np.zeros(n)
    cold = np.zeros(n, bool)
    started = np.zeros(n, bool)
    sent_back = np.zeros(n, bool)
    success_prior = np.zeros(n)
    availability = -np.inf
    last_busy_end = -np.inf
    used = False
    for i, now in enumerate(decision_t):
        pos = i % 5
        if pos == 0:
            used = False
        if policy == "device":
            continue
        if policy == "server_all":
            choose = True
        elif policy == "fixed":
            choose = pos == 2
        elif policy == "random":
            choose = pos == locations[i // 5]
        else:
            # End-of-block reserve uses the current position, never a future observation.
            value = signal[i]
            if policy == "state":
                # Frozen service and return-time estimates; no current response or fault draw.
                predicted_wait = max(0.0, availability - now)
                reload = now - last_busy_end > ttl
                extra = network + predicted_wait + service + load * reload
                success = (1 - clock["reply_loss"]) if extra < timeout else 0.0
                value = (
                    success * value
                    - clock["request_cost"]
                    - clock["delay_cost_per_ms"] * min(extra, timeout)
                    - clock["load_cost"] * reload
                )
            choose = not used and (value >= threshold or pos == 4)
        if not choose:
            continue
        used = True
        enqueue = now + network / 2
        deadline = now + timeout
        start = max(enqueue, availability)
        wait[i] = max(0.0, min(start, deadline) - enqueue)
        if start >= deadline:
            # Expire waiting jobs without occupying the worker.
            event[i] = 2
            latency[i] += timeout
            continue
        cold[i] = start - last_busy_end > ttl
        started[i] = True
        finish = start + service + load * cold[i]
        availability = last_busy_end = finish
        deliver = finish + network / 2
        # An in-flight job runs to completion even if the client times out.
        sent_back[i] = not faults[i]
        # This probability uses the existing reservation and frozen service times only.
        success_prior[i] = float(deliver < deadline) * (1 - clock["reply_loss"])
        if faults[i]:
            event[i] = 4
            latency[i] += timeout
        elif deliver >= deadline:
            event[i] = 3
            latency[i] += timeout
        else:
            event[i] = 1
            action[i] = server[i]
            latency[i] += deliver - now + clock["server_action_ms"]
    return dict(
        action=action,
        event=event,
        latency_ms=latency,
        queue_ms=wait,
        cold=cold,
        started=started,
        sent_back=sent_back,
        success_prior=success_prior,
    )


def loss_vector(y, decisions):
    return ((y == 0) & decisions).astype(int) + FN_COST * ((y == 1) & ~decisions)


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def summarize(result, y, clock):
    y = np.asarray(y)
    known = (y == 0) | (y == 1)
    a, e = result["action"], result["event"]
    fp = int(np.sum((y == 0) & a))
    fn = int(np.sum((y == 1) & ~a))
    attempts = int(np.sum(e != 0))
    success = int(np.sum(e == 1))
    neg = int(np.sum(y == 0))
    n = len(y)
    cold = int(np.sum(result["cold"]))
    latency = result["latency_ms"]
    waits = result["queue_ms"][e != 0]
    return dict(
        requests=n,
        completed=n,
        held=0,
        unprocessed=0,
        labeled=int(sum(known)),
        unknown_labels=int(sum(~known)),
        negative=neg,
        positive=int(sum(y == 1)),
        allow=int(sum(~a)),
        flag=int(sum(a)),
        FP=fp,
        FN=fn,
        errors=fp + fn,
        FPR=fp / neg if neg else None,
        FPR_wilson95=wilson(fp, neg),
        loss=fp + FN_COST * fn,
        attempts=attempts,
        success=success,
        fallback=attempts - success,
        client_timeouts=attempts - success,
        queue_expired=int(sum(e == 2)),
        late_response=int(sum(e == 3)),
        lost_response=int(sum(e == 4)),
        cold_loads=cold,
        cold_load_ms=cold * clock["load_ms"],
        started=int(sum(result["started"])),
        request_bytes=attempts * 56,
        response_bytes=int(sum(result["sent_back"])) * 8,
        server_busy_ms=int(sum(result["started"])) * clock["service_ms"] + cold * clock["load_ms"],
        latency_ms_mean=float(latency.mean()),
        latency_ms_p50=float(np.median(latency)),
        latency_ms_p95=float(np.percentile(latency, 95)),
        latency_ms_p99=float(np.percentile(latency, 99)),
        latency_ms_total=float(sum(latency)),
        queue_ms_p95=float(np.percentile(waits, 95)) if len(waits) else 0.0,
        scenario_cost=float(
            fp
            + FN_COST * fn
            + clock["request_cost"] * attempts
            + clock["delay_cost_per_ms"] * latency.sum()
            + clock["load_cost"] * cold
        ),
    )
