"""Exercise the two host paths on real TCP loopback; profile only pre-final rows."""

import contextlib
import multiprocessing as mp
import os
import resource
import socket
import struct
import time

import numpy as np
from assets import device_score, encode_row

REQUEST = struct.Struct("<14f")
RESPONSE = struct.Struct("<d")
CLOCK = time.perf_counter_ns


def elapsed(start):
    return (CLOCK() - start) / 1e6


def receive(sock, size):
    data = bytearray()
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise EOFError("incomplete frame")
        data.extend(part)
    return bytes(data)


def server(pipe, forest, weights_path, count):
    # One worker, one score at a time. Reload the compact CPU layout from disk.
    for name in ("roots", "feature", "value", "left", "right"):
        setattr(forest, name, None)
    forest.nodes = forest.by_id = None
    loads = []
    for _ in range(7):
        start = CLOCK()
        with np.load(weights_path) as packed:
            for name in packed.files:
                setattr(forest, name, packed[name])
        loads.append(elapsed(start))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        pipe.send((listener.getsockname()[1], loads))
        conn, _ = listener.accept()
        service = []
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for _ in range(count):
                buf = receive(conn, REQUEST.size)
                start = CLOCK()
                score = forest.score(np.frombuffer(buf, dtype="<f4"))[0]
                payload = RESPONSE.pack(score)
                service.append(elapsed(start))
                conn.sendall(payload)
        # Two fresh connections exercise reply loss and a client-side deadline.
        for delay in (0.0, 0.06):
            conn, _ = listener.accept()
            with conn:
                buf = receive(conn, REQUEST.size)
                result = forest.score(np.frombuffer(buf, dtype="<f4"))[0]
                if delay:
                    time.sleep(delay)
                    with contextlib.suppress(OSError):
                        conn.sendall(RESPONSE.pack(result))
        with open("/proc/self/status") as f:
            rss = next(int(s.split()[1]) for s in f if s.startswith("VmRSS:"))
        pipe.send((service, int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), rss))


def profile(frame, rows, rules, x, smallw, smallb, forest, maps, out):
    n = len(rows)
    weights = out / "server_layout.npz"
    names = ("roots", "feature", "value", "left", "right")
    np.savez(weights, **{name: getattr(forest, name) for name in names})
    context = mp.get_context("fork")
    parent, child = context.Pipe()
    proc = context.Process(target=server, args=(child, forest, weights, n))
    proc.start()
    child.close()
    if not parent.poll(60):
        raise RuntimeError("one-worker server failed at startup")
    port, loads = parent.recv()
    device, net, action_lookup, end_to_end = [], [], [], []
    online = []
    sock = socket.create_connection(("127.0.0.1", port), timeout=15)
    with sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for i in rows:
            raw = frame.row(int(i))
            start = CLOCK()
            row = encode_row(raw, rules)
            ds = device_score(row, smallw, smallb)
            p_device = maps["device"](ds)
            _ = bool(p_device >= 1 / 6)
            device.append(elapsed(start))
            np.testing.assert_array_equal(row, x[i])
            start = CLOCK()
            sock.sendall(REQUEST.pack(*row))
            val = RESPONSE.unpack(receive(sock, RESPONSE.size))[0]
            net.append(elapsed(start))
            online.append(val)
            act_start = CLOCK()
            _ = bool(maps["server"](val) >= 1 / 6)
            action_lookup.append(elapsed(act_start))
            end_to_end.append(device[-1] + net[-1] + action_lookup[-1])
    expected_local = bool(maps["device"](device_score(x[rows[0]], smallw, smallb)) >= 1 / 6)
    faults = {}
    packet = REQUEST.pack(*x[rows[0]])
    for label in ("reply_lost", "timeout"):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.settimeout(0.01 if label == "timeout" else 10)
            sock.sendall(packet)
            try:
                RESPONSE.unpack(receive(sock, RESPONSE.size))
            except (TimeoutError, EOFError) as exc:
                fallback = bool(maps["device"](device_score(x[rows[0]], smallw, smallb)) >= 1 / 6)
                faults[label] = {
                    "exception": type(exc).__name__,
                    "fallback_action": int(fallback),
                    "matches_local": fallback == expected_local,
                }
    if not parent.poll(30):
        raise RuntimeError("missing server profile")
    service, peak, rss = parent.recv()
    proc.join(5)
    assert proc.exitcode == 0 and set(faults) == {"timeout", "reply_lost"}
    assert (
        faults["reply_lost"]["exception"] == "EOFError"
        and faults["timeout"]["exception"] == "TimeoutError"
    )
    np.testing.assert_allclose(online, forest.score(x[rows]), rtol=0, atol=1e-14)

    def quant(a):
        return dict(
            zip(
                ("p50", "p90", "p95", "p99"),
                map(float, np.percentile(a, [50, 90, 95, 99])),
                strict=False,
            )
        )

    return {
        "samples": n,
        "server_workers": 1,
        "input_bytes": REQUEST.size,
        "reply_bytes": RESPONSE.size,
        "device_ms": quant(device),
        "roundtrip_ms": quant(net),
        "service_ms": quant(service),
        "wire_residual_ms": quant(np.maximum(0.00001, np.array(net) - service)),
        "server_scalar_action_ms": quant(action_lookup),
        "end_to_end_ms": quant(end_to_end),
        "cold_layout_load_ms": quant(loads),
        "server_layout_bytes": weights.stat().st_size,
        "server_arrays_bytes": sum(getattr(forest, n).nbytes for n in names),
        "worker_peak_rss_kib": peak,
        "worker_rss_kib": rss,
        "worker_rss_scope": "forked benchmark process including inherited mappings",
        "benchmark_process_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "physical_device_peak_rss": None,
        "os": os.uname().release,
        "fault_checks": faults,
    }
