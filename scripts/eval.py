"""Automated evaluation runner for measuring accuracy, tool usage, and latency."""

import argparse
import json
from pathlib import Path
import statistics
import time
import requests


def run_evaluation(api_url: str, questions_path: Path, delay_sec: float = 1.5) -> None:
    """Execute evaluation cases against the running FastAPI /ask endpoint."""
    cases = json.loads(questions_path.read_text(encoding="utf-8"))
    passed = 0
    latencies: list[int] = []

    print(f"Running {len(cases)} evaluation questions against {api_url}...\n")

    for idx, case in enumerate(cases):
        if idx > 0 and delay_sec > 0:
            time.sleep(delay_sec)
        headers = {}
        sid = case.get("student_id", "")
        if sid and sid != "GUEST":
            headers["X-Student-Id"] = sid

        resp = requests.post(
            f"{api_url}/ask",
            json={"question": case["question"]},
            headers=headers,
            timeout=60,
        )
        if not resp.ok:
            print(f"[FAIL] {case['id']} HTTP {resp.status_code}: {resp.text}")
            continue

        data = resp.json()
        latencies.append(data.get("latency_ms", 0))

        type_ok = data.get("answer_type") == case["expected_answer_type"]
        ans_lower = data.get("answer", "").lower()
        kw_ok = any(kw.lower() in ans_lower for kw in case.get("expected_keywords", []))

        expected_tool = case.get("expected_tool")
        called_tools = [t["tool_name"] for t in data.get("tools_used", [])]
        tool_ok = True if not expected_tool else (expected_tool in called_tools)

        ok = type_ok and kw_ok and tool_ok
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {case['id']} ({case['category']}) | "
            f"type={data.get('answer_type')} | tools={called_tools} | {data.get('latency_ms')} ms"
        )

    avg_ms = int(statistics.mean(latencies)) if latencies else 0
    p95_ms = int(sorted(latencies)[int(0.95 * (len(latencies) - 1))]) if latencies else 0
    print(f"\nSummary: {passed}/{len(cases)} passed | Avg latency: {avg_ms} ms | p95: {p95_ms} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the University Student Services Assistant.")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Base URL of FastAPI server")
    parser.add_argument("--file", default="data/eval_questions.json", help="Path to evaluation JSON")
    args = parser.parse_args()
    run_evaluation(args.api, Path(args.file))


if __name__ == "__main__":
    main()
