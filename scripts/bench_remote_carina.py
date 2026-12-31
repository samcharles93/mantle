#!/usr/bin/env python3
"""MNTL v1 remote-inference micro-benchmark for Mantle.

Implements the MNTL v1 binary wire framing and measures activation hop
latency and tensor-chunk streaming throughput between two hosts, for
example helix (client) and carina (server) over the LAN.

Frame layout (12-byte header, all integers little-endian):

    [4B magic "MNTL"][2B version=1][1B opcode][1B flags][4B payload_len][payload]

Opcodes: Hello=1, HelloAck=2, ForwardHidden=7, HiddenReply=8,
GetTensorRange=11, TensorData=12.

Payloads:
    Hello           client hostname, UTF-8
    HelloAck        <H host_len><host><Q free_vram_bytes><Q buffer_bytes>
    ForwardHidden   <Q request_id><H stream_id><H reserved><f16 activations>
    HiddenReply     same layout as ForwardHidden, echoed unchanged
    GetTensorRange  <Q offset><Q length>
    TensorData      <Q offset><Q length><bytes>

The server echoes ForwardHidden unchanged on purpose: this benchmark
measures the wire hop, so any server-side compute would pollute the
latency numbers. The tensor buffer is a real file when --mcf is given,
otherwise a deterministic synthetic buffer that exists purely to give
the wire something to move.

Examples:
    scripts/bench_remote_carina.py --mode server --bind 0.0.0.0:9140
    scripts/bench_remote_carina.py --mode server --bind 0.0.0.0:9140 --mcf /mnt/fast_models/model.mcf
    scripts/bench_remote_carina.py --mode bench --target 10.36.25.188:9140 --iters 50
    scripts/bench_remote_carina.py --mode self-test
"""

from __future__ import annotations

import argparse
import socket
import struct
import subprocess
import sys
import threading
import time

MAGIC = b"MNTL"
VERSION = 1
HEADER = struct.Struct("<4sHBBI")  # magic, version, opcode, flags, payload_len
MAX_PAYLOAD = 1 << 30

OP_HELLO = 1
OP_HELLO_ACK = 2
OP_FORWARD_HIDDEN = 7
OP_HIDDEN_REPLY = 8
OP_GET_TENSOR_RANGE = 11
OP_TENSOR_DATA = 12

HIDDEN_PREFIX = struct.Struct("<QHH")  # request_id, stream_id, reserved
RANGE_PREFIX = struct.Struct("<QQ")  # offset, length
HELLO_ACK_TAIL = struct.Struct("<QQ")  # free_vram_bytes, buffer_bytes

# Above this size, send header and payload as separate writes so large
# tensor chunks are never copied into a joined bytes object.
LARGE_PAYLOAD = 65536

PATTERN_TILE = bytes(range(256))


def pack_header(opcode: int, payload_len: int, flags: int = 0) -> bytes:
    return HEADER.pack(MAGIC, VERSION, opcode, flags, payload_len)


def send_frame(sock: socket.socket, opcode: int, payload: bytes = b"", flags: int = 0) -> None:
    header = pack_header(opcode, len(payload), flags)
    if len(payload) >= LARGE_PAYLOAD:
        sock.sendall(header)
        sock.sendall(payload)
    else:
        sock.sendall(header + payload)


def recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise EOFError("peer closed connection")
        got += r
    return buf


def recv_frame(sock: socket.socket) -> tuple[int, int, bytearray]:
    magic, version, opcode, flags, payload_len = HEADER.unpack(recv_exact(sock, HEADER.size))
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    if version != VERSION:
        raise ValueError(f"unsupported version {version}")
    if payload_len > MAX_PAYLOAD:
        raise ValueError(f"payload too large: {payload_len}")
    payload = recv_exact(sock, payload_len) if payload_len else bytearray()
    return opcode, flags, payload


def parse_host_port(text: str) -> tuple[str, int]:
    host, sep, port = text.rpartition(":")
    if not sep or not host or not port:
        raise ValueError(f"expected host:port, got {text!r}")
    return host, int(port)


def pattern_bytes(n: int) -> bytes:
    return (PATTERN_TILE * (n // len(PATTERN_TILE) + 1))[:n]


def synthetic_buffer(size_bytes: int) -> bytes:
    return PATTERN_TILE * (size_bytes // len(PATTERN_TILE))


def query_free_vram_bytes(timeout: float) -> int:
    """Sum free VRAM across visible GPUs via nvidia-smi; 0 if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if out.returncode != 0:
        return 0
    total_mib = 0
    for line in out.stdout.splitlines():
        line = line.strip()
        if line:
            try:
                total_mib += int(line)
            except ValueError:
                pass
    return total_mib * 1024 * 1024


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


def handle_connection(conn: socket.socket, buffer: bytes, host_name: str, free_vram: int) -> None:
    with conn:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            try:
                opcode, _flags, payload = recv_frame(conn)
            except (EOFError, ConnectionError, ValueError, OSError):
                return
            if opcode == OP_HELLO:
                host_b = host_name.encode("utf-8")
                ack = struct.pack("<H", len(host_b)) + host_b + HELLO_ACK_TAIL.pack(free_vram, len(buffer))
                send_frame(conn, OP_HELLO_ACK, ack)
            elif opcode == OP_FORWARD_HIDDEN:
                send_frame(conn, OP_HIDDEN_REPLY, payload)
            elif opcode == OP_GET_TENSOR_RANGE:
                offset, length = RANGE_PREFIX.unpack(payload)
                offset = min(offset, len(buffer))
                length = min(length, len(buffer) - offset)
                head = RANGE_PREFIX.pack(offset, length)
                conn.sendall(pack_header(OP_TENSOR_DATA, len(head) + length))
                conn.sendall(head)
                conn.sendall(memoryview(buffer)[offset : offset + length])
            else:
                return  # unknown opcode: drop the connection


def serve(listener: socket.socket, buffer: bytes, free_vram: int) -> None:
    host_name = socket.gethostname()
    while True:
        conn, _addr = listener.accept()
        threading.Thread(
            target=handle_connection,
            args=(conn, buffer, host_name, free_vram),
            daemon=True,
        ).start()


def cmd_server(args: argparse.Namespace) -> int:
    host, port = parse_host_port(args.bind)
    if args.mcf:
        with open(args.mcf, "rb") as fh:
            buffer = fh.read()
    else:
        buffer = synthetic_buffer(args.buffer_mib * 1024 * 1024)
    free_vram = query_free_vram_bytes(timeout=5)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(64)
    print(
        f"listening on {host}:{port}, buffer {len(buffer)} bytes, free VRAM {free_vram} bytes",
        flush=True,
    )
    try:
        serve(listener, buffer, free_vram)
    except KeyboardInterrupt:
        pass
    finally:
        listener.close()
    return 0


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


def connect(host: str, port: int, timeout: float) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def send_hello(sock: socket.socket, client_name: str) -> tuple[str, int, int]:
    send_frame(sock, OP_HELLO, client_name.encode("utf-8"))
    opcode, _flags, payload = recv_frame(sock)
    if opcode != OP_HELLO_ACK:
        raise ValueError(f"expected HelloAck, got opcode {opcode}")
    host_len = struct.unpack_from("<H", payload, 0)[0]
    host = bytes(payload[2 : 2 + host_len]).decode("utf-8", "replace")
    free_vram, buffer_bytes = HELLO_ACK_TAIL.unpack_from(payload, 2 + host_len)
    return host, free_vram, buffer_bytes


def make_hidden_payload(request_id: int, stream_id: int, activation: bytes) -> bytes:
    return HIDDEN_PREFIX.pack(request_id, stream_id, 0) + activation


def check_hidden_reply(reply: bytearray, request_id: int, stream_id: int, activation: bytes) -> None:
    rid, sid, _ = HIDDEN_PREFIX.unpack_from(reply, 0)
    if rid != request_id or sid != stream_id:
        raise ValueError(f"hidden reply id mismatch: got ({rid}, {sid})")
    if reply[HIDDEN_PREFIX.size :] != activation:
        raise ValueError("hidden reply activation mismatch")


def bench_single_stream(sock: socket.socket, iters: int, activation: bytes) -> list[float]:
    samples = []
    for i in range(iters):
        payload = make_hidden_payload(i, 0, activation)
        start = time.perf_counter()
        send_frame(sock, OP_FORWARD_HIDDEN, payload)
        opcode, _flags, reply = recv_frame(sock)
        samples.append((time.perf_counter() - start) * 1000.0)
        if opcode != OP_HIDDEN_REPLY:
            raise ValueError(f"expected HiddenReply, got opcode {opcode}")
        check_hidden_reply(reply, i, 0, activation)
    return samples


def bench_three_stream(socks: list[socket.socket], iters: int, activation: bytes) -> list[float]:
    samples = []
    for i in range(iters):
        start = time.perf_counter()
        for sid, sock in enumerate(socks):
            send_frame(sock, OP_FORWARD_HIDDEN, make_hidden_payload(i, sid, activation))
        replies = []
        for sock in socks:
            opcode, _flags, reply = recv_frame(sock)
            if opcode != OP_HIDDEN_REPLY:
                raise ValueError(f"expected HiddenReply, got opcode {opcode}")
            replies.append(reply)
        samples.append((time.perf_counter() - start) * 1000.0)
        for sid, reply in enumerate(replies):
            check_hidden_reply(reply, i, sid, activation)
    return samples


def bench_tensor_stream(
    sock: socket.socket, iters: int, chunk_bytes: int, buffer_bytes: int
) -> tuple[int, float]:
    if buffer_bytes < chunk_bytes:
        raise ValueError(f"server buffer ({buffer_bytes} B) smaller than chunk ({chunk_bytes} B)")
    span = buffer_bytes - chunk_bytes
    total = 0
    start = time.perf_counter()
    for i in range(iters):
        offset = (i * chunk_bytes) % (span + 1) if span > 0 else 0
        send_frame(sock, OP_GET_TENSOR_RANGE, RANGE_PREFIX.pack(offset, chunk_bytes))
        opcode, _flags, payload = recv_frame(sock)
        if opcode != OP_TENSOR_DATA:
            raise ValueError(f"expected TensorData, got opcode {opcode}")
        r_offset, r_length = RANGE_PREFIX.unpack_from(payload, 0)
        if r_offset != offset or r_length != chunk_bytes:
            raise ValueError("tensor range mismatch")
        total += r_length
    return total, time.perf_counter() - start


def verify_tensor_pattern(sock: socket.socket, offset: int = 12345, length: int = 4096) -> None:
    """Check served bytes against the synthetic buffer pattern (self-test only)."""
    send_frame(sock, OP_GET_TENSOR_RANGE, RANGE_PREFIX.pack(offset, length))
    opcode, _flags, payload = recv_frame(sock)
    if opcode != OP_TENSOR_DATA:
        raise ValueError(f"expected TensorData, got opcode {opcode}")
    r_offset, r_length = RANGE_PREFIX.unpack_from(payload, 0)
    data = payload[RANGE_PREFIX.size :]
    if r_offset != offset or r_length != length or len(data) != length:
        raise ValueError("tensor framing mismatch")
    for j in range(0, length, 977):
        if data[j] != (offset + j) % 256:
            raise ValueError(f"tensor content mismatch at byte {j}")


def run_bench(
    host: str,
    port: int,
    iters: int,
    hidden: int,
    chunk_bytes: int,
    timeout: float,
    verify_pattern: bool = False,
) -> dict:
    activation = pattern_bytes(hidden * 2)  # f16 elements are 2 bytes each
    primary = connect(host, port, timeout)
    try:
        srv_host, free_vram, buffer_bytes = send_hello(primary, socket.gethostname())
        single = bench_single_stream(primary, iters, activation)
        streams = [primary, connect(host, port, timeout), connect(host, port, timeout)]
        try:
            triple = bench_three_stream(streams, iters, activation)
        finally:
            for s in streams[1:]:
                s.close()
        total, elapsed = bench_tensor_stream(primary, iters, chunk_bytes, buffer_bytes)
        if verify_pattern:
            verify_tensor_pattern(primary)
    finally:
        primary.close()
    return {
        "server_host": srv_host,
        "free_vram": free_vram,
        "buffer_bytes": buffer_bytes,
        "activation_bytes": len(activation),
        "single_ms": single,
        "triple_ms": triple,
        "chunk_bytes": chunk_bytes,
        "chunk_total": total,
        "chunk_elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def summarise_ms(samples_ms: list[float]) -> tuple[float, float, float]:
    ordered = sorted(samples_ms)
    mean = sum(samples_ms) / len(samples_ms)
    return percentile(ordered, 50), percentile(ordered, 95), mean


def fmt_size(n: int) -> str:
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024} KiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def print_results(res: dict, iters: int) -> None:
    act = res["activation_bytes"]
    p50, p95, mean = summarise_ms(res["single_ms"])
    print(
        f"forward-hidden {fmt_size(act)} single-stream ({iters} iters): "
        f"p50 {p50:.3f} ms, p95 {p95:.3f} ms, mean {mean:.3f} ms"
    )
    p50, p95, mean = summarise_ms(res["triple_ms"])
    print(
        f"forward-hidden {fmt_size(act * 3)} 3-stream wide residual ({iters} iters): "
        f"p50 {p50:.3f} ms, p95 {p95:.3f} ms, mean {mean:.3f} ms"
    )
    mb_s = res["chunk_total"] / res["chunk_elapsed"] / 1e6
    mib = res["chunk_total"] / 2**20
    print(
        f"tensor-chunk {res['chunk_bytes'] / 2**20:g} MiB streaming "
        f"({iters} chunks, {mib:.1f} MiB in {res['chunk_elapsed']:.3f} s): {mb_s:.1f} MB/s"
    )


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def cmd_bench(args: argparse.Namespace) -> int:
    host, port = parse_host_port(args.target)
    chunk_bytes = args.chunk_mib * 1024 * 1024
    res = run_bench(host, port, args.iters, args.hidden, chunk_bytes, args.timeout)
    print(
        f"server: {res['server_host']} "
        f"(free VRAM {res['free_vram'] / 2**30:.1f} GiB, buffer {res['buffer_bytes'] / 2**20:.1f} MiB)"
    )
    print_results(res, args.iters)
    return 0


def cmd_self_test(args: argparse.Namespace) -> int:
    chunk_bytes = args.chunk_mib * 1024 * 1024
    buffer = synthetic_buffer(max(16 * 1024 * 1024, 2 * chunk_bytes))
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    port = listener.getsockname()[1]
    free_vram = query_free_vram_bytes(timeout=1)
    threading.Thread(target=serve, args=(listener, buffer, free_vram), daemon=True).start()

    started = time.perf_counter()
    res = run_bench(
        "127.0.0.1",
        port,
        args.iters,
        args.hidden,
        chunk_bytes,
        timeout=5,
        verify_pattern=True,
    )
    elapsed = time.perf_counter() - started
    listener.close()

    print(f"self-test: {args.iters} iters over loopback (127.0.0.1:{port})")
    print_results(res, args.iters)
    print(f"self-test OK in {elapsed:.2f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["server", "bench", "self-test"], required=True)
    parser.add_argument("--bind", default="0.0.0.0:9140", help="server bind address (server mode)")
    parser.add_argument("--target", help="host:port of the server (bench mode)")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=3072, help="f16 elements per stream")
    parser.add_argument("--chunk-mib", type=int, default=4, help="tensor chunk size in MiB")
    parser.add_argument(
        "--buffer-mib",
        type=int,
        default=64,
        help="synthetic buffer size in MiB (server mode, without --mcf)",
    )
    parser.add_argument("--mcf", help="serve byte ranges from this file (server mode)")
    parser.add_argument("--timeout", type=float, default=10.0, help="socket timeout in seconds")
    args = parser.parse_args(argv)

    if args.mode == "server":
        return cmd_server(args)
    if args.mode == "bench":
        if not args.target:
            parser.error("--mode bench requires --target host:port")
        return cmd_bench(args)
    return cmd_self_test(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, EOFError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
