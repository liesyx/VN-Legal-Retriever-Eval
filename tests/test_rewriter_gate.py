"""Vòng đời model viết lại câu hỏi (mlops/rewriter_gate.py), không cần GPU, MinIO hay MLflow thật:
notebook publish (candidate) -> Job deploy check -> smoke test trên llama.cpp giả -> promote (champion) -> lần sau bỏ qua.

    python -m tests.test_rewriter_gate
"""
import gzip
import json
import os
import re
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mlops import rewrite as rw
from mlops import rewriter_gate as rg
from tests.fake_mlflow import FakeMlflow


class FakeLlama(BaseHTTPRequestHandler):
    """llama-server giả: /health + /v1/chat/completions (OpenAI-compatible). reply/delay chỉnh theo từng test."""
    reply, delay, seen = "Tiêu đề: Đòi lại quyền sử dụng đất đã tặng cho con lần {n}", 0.0, []

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200 if self.path == "/health" else 404, {"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLlama.seen.append(body)
        time.sleep(FakeLlama.delay)
        m = re.search(r"trường hợp (\d+)", body["messages"][-1]["content"])
        reply = FakeLlama.reply.format(n=m.group(1) if m else "0")     # mỗi câu một tiêu đề khác nhau (trừ khi test cố ý)
        self._send(200, {"choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": 90, "completion_tokens": 12}})


def summary(nd):
    return {"ndcg_at_10": nd, "hit_at_1": 0.3, "n_queries": 483}


def test_decide():
    o = summary(0.430)
    assert rg.decide(summary(0.440), o, None)[0]
    ok, why = rg.decide(summary(0.420), o, None)
    assert not ok and "câu hỏi gốc" in why                         # viết lại mà bộ tìm kém đi -> chặn
    champ = {"version": "3", "metrics": {"ndcg_at_10": 0.455}, "params": {"golden": "eval/golden_v1.jsonl.gz"}}
    assert not rg.decide(summary(0.440), o, champ, 0.01, "eval/golden_v1.jsonl.gz")[0]   # tụt 0,015 so với champion
    assert rg.decide(summary(0.446), o, champ, 0.01, "eval/golden_v1.jsonl.gz")[0]        # tụt 0,009: cho qua
    assert rg.decide(summary(0.440), o, champ, 0.01, "eval/golden_v2.jsonl.gz")[0]        # bộ câu hỏi khác: chỉ so câu gốc
    champ_r = {**champ, "params": {**champ["params"], "retriever": "phapdien_v1"}}
    assert not rg.decide(summary(0.440), o, champ_r, 0.01, "eval/golden_v1.jsonl.gz", "phapdien_v1")[0]
    assert rg.decide(summary(0.440), o, champ_r, 0.01, "eval/golden_v1.jsonl.gz", "phapdien_v2")[0]  # chỉ mục mới: chỉ so câu gốc


def test_fingerprint():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "model.gguf"
        f.write_bytes(b"GGUF" + bytes(range(256)) * 10)
        m = rg.make_manifest(f, base_model="Qwen/Qwen2.5-1.5B-Instruct", quant="Q4_K_M", checkpoint="ck")
        a = rg.describe(m, "eval/golden_v1.jsonl.gz", "models/qwen-rewriter/v1", "phapdien_v1")
        assert rg.fingerprint(a) == rg.fingerprint(dict(a))
        f.write_bytes(b"GGUF other")                                # train lại -> file khác -> vân tay khác
        b = rg.describe(rg.make_manifest(f, base_model="x", quant="Q4_K_M", checkpoint="ck"), "eval/golden_v1.jsonl.gz",
                        "models/qwen-rewriter/v1", "phapdien_v1")
        assert rg.fingerprint(a) != rg.fingerprint(b)
        assert rg.fingerprint(a) != rg.fingerprint({**a, "golden": "eval/golden_v2.jsonl.gz"})
        assert rg.fingerprint(a) != rg.fingerprint({**a, "retriever": "phapdien_v2"})   # đổi chỉ mục -> phải chấm lại
        assert a["prompt_sha"] == rg.prompt_sha() and a["gen.max_tokens"] == 48


def test_lifecycle():
    fake = FakeMlflow()
    old_ml, old_env = rg.Mlflow, dict(os.environ)
    rg.Mlflow = lambda: rg._RealMlflow(uri="http://mlflow.test", client=fake.client())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            gguf = d / "model.gguf"
            gguf.write_bytes(b"GGUF v1")
            manifest = rg.make_manifest(gguf, base_model="Qwen/Qwen2.5-1.5B-Instruct", quant="Q4_K_M", checkpoint="checkpoint-300")
            (d / "manifest.json").write_text(json.dumps(manifest))
            with gzip.open(d / "golden.jsonl.gz", "wt", encoding="utf-8") as f:
                for i in range(40):
                    f.write(json.dumps({"item_id": f"q{i}", "split": "dev" if i % 3 == 0 else "test", "lv_name": "Đất đai",
                                        "query": f"Bố mẹ cho đất rồi đòi lại được không, trường hợp {i}?", "gold": ["k|1"]}) + "\n")
            os.environ.update(MLFLOW_TRACKING_URI="http://mlflow.test", GOLDEN_REF="eval/golden_v1.jsonl.gz",
                              REWRITER_MODEL_REF="models/qwen-rewriter/v1", RETRIEVER_REF="phapdien_v1", REWRITER_MAX_P95="6", REWRITER_MIN_FORMAT="0.95")
            mf, skip = str(d / "manifest.json"), str(d / "skip")
            smoke = lambda *a: rg.main(["smoke", "--manifest", mf, "--skip", skip, "--golden", str(d / "golden.jsonl.gz"),
                                        "--base-url", base, "--n", "10", "--wait", "5", *a])

            # chưa có run ĐẠT offline -> Job chặn deploy
            assert rg.main(["check", "--manifest", mf, "--skip", skip]) == 1

            # notebook: cổng offline đạt -> run passed + phiên bản 1, alias candidate
            desc = rg.describe(manifest, "eval/golden_v1.jsonl.gz", "models/qwen-rewriter/v1", "phapdien_v1")
            ok, why = rg.decide(summary(0.440), summary(0.430), None)
            out = rg.publish(desc, summary(0.440), summary(0.430), ok, why, name="rewriter v1",
                             artifacts={"manifest.json": json.dumps(manifest)})
            assert out["version"] == "1" and fake.models["legal-rag-rewriter"]["aliases"] == {"candidate": "1"}
            run = fake.runs[out["run_id"]]
            tags = {t["key"]: t["value"] for t in run["data"]["tags"]}
            mets = {m["key"]: m["value"] for m in run["data"]["metrics"]}
            assert tags["gate"] == "passed" and tags["model_ref"] == "models/qwen-rewriter/v1"
            assert abs(mets["delta_vs_original"] - 0.01) < 1e-9 and mets["original_ndcg_at_10"] == 0.430
            assert fake.models["legal-rag-rewriter"]["versions"][0]["source"] == "s3://models/qwen-rewriter/v1/model.gguf"

            # Job deploy: check thấy run đạt nhưng chưa smoke CPU -> không ghi skip; smoke đạt -> tag cpu_smoke=passed
            assert rg.main(["check", "--manifest", mf, "--skip", skip]) == 0 and not os.path.exists(skip)
            FakeLlama.seen.clear()
            assert smoke() == 0
            req = FakeLlama.seen[-1]
            assert req["messages"] == [{"role": "user", "content": rw.sft_prompt(req["messages"][0]["content"].split("Câu hỏi: ", 1)[1])}]
            assert req["max_tokens"] == 48 and req["temperature"] == 0.0 and len(FakeLlama.seen) == 11   # 10 câu dev + 1 câu khởi động
            tags = {t["key"]: t["value"] for t in fake.runs[out["run_id"]]["data"]["tags"]}
            assert tags["cpu_smoke"] == "passed", tags
            assert rg.main(["promote", "--manifest", mf]) == 0
            assert fake.models["legal-rag-rewriter"]["aliases"]["champion"] == "1"

            # đổi data.version (chỉ mục mới) mà chưa chấm lại model viết lại trên chỉ mục đó -> chặn
            os.environ["RETRIEVER_REF"] = "phapdien_v2"
            assert rg.main(["check", "--manifest", mf, "--skip", skip]) == 1
            os.environ["RETRIEVER_REF"] = "phapdien_v1"

            # lần deploy sau (chỉ đổi code): đã đạt cả hai bước -> ghi skip, smoke bỏ qua không gọi model
            assert rg.main(["check", "--manifest", mf, "--skip", skip]) == 0 and open(skip).read() == out["run_id"]
            n = len(FakeLlama.seen)
            assert smoke() == 0 and len(FakeLlama.seen) == n
            os.remove(skip)

            # model mới trả sai định dạng / quá chậm trên CPU -> smoke không đạt -> Job exit 1 -> Helm dừng deploy
            gguf.write_bytes(b"GGUF v2")
            m2 = rg.make_manifest(gguf, base_model="Qwen/Qwen2.5-1.5B-Instruct", quant="Q4_K_M", checkpoint="ck")
            (d / "manifest.json").write_text(json.dumps(m2))
            os.environ["REWRITER_MODEL_REF"] = "models/qwen-rewriter/v2"
            d2 = rg.describe(m2, "eval/golden_v1.jsonl.gz", "models/qwen-rewriter/v2", "phapdien_v1")
            o2 = rg.publish(d2, summary(0.445), summary(0.430), True, "đạt", name="rewriter v2")
            FakeLlama.reply = "Xin chào, tôi là trợ lý số {n}"         # không có "Tiêu đề:", 7 từ -> vẫn đọc được dòng đầu
            assert smoke() == 0
            FakeLlama.reply = "Tiêu đề: Quyền sử dụng đất"            # đúng định dạng nhưng mọi câu cùng một tiêu đề
            assert smoke() == 1
            t2 = {t["key"]: t["value"] for t in fake.runs[o2["run_id"]]["data"]["tags"]}
            assert t2["cpu_smoke"] == "failed" and "khác nhau" in t2["cpu_smoke_reason"]
            FakeLlama.reply = "Tôi"                                    # 1 từ -> không đọc được tiêu đề
            assert smoke() == 1
            t2 = {t["key"]: t["value"] for t in fake.runs[o2["run_id"]]["data"]["tags"]}
            assert t2["cpu_smoke"] == "failed" and "định dạng" in t2["cpu_smoke_reason"]
            FakeLlama.reply, FakeLlama.delay = "Tiêu đề: Đòi lại quyền sử dụng đất đã tặng cho con lần {n}", 0.05
            os.environ["REWRITER_MAX_P95"] = "0.01"
            assert smoke() == 1                                        # chậm hơn ngưỡng p95
            assert fake.models["legal-rag-rewriter"]["aliases"]["champion"] == "1"   # production giữ model cũ

            # llama.cpp không lên -> không đạt (không treo Job)
            assert rg.main(["smoke", "--manifest", mf, "--golden", str(d / "golden.jsonl.gz"), "--base-url",
                            "http://127.0.0.1:9/v1", "--wait", "1"]) == 1
    finally:
        srv.shutdown()
        rg.Mlflow = old_ml
        FakeLlama.reply, FakeLlama.delay = "Tiêu đề: Đòi lại quyền sử dụng đất đã tặng cho con lần {n}", 0.0
        os.environ.clear()
        os.environ.update(old_env)


def test_check_fails_closed_without_mlflow():
    """MLflow sập: không xác minh được model đã đạt cổng offline -> chặn deploy (trừ khi bật cờ khẩn cấp)."""
    def down():
        raise rg.MlflowError(0, "UNAVAILABLE", "connection refused")

    class Broken:
        def experiment_id(self, *_):
            raise ConnectionError("mlflow timeout")

    old_ml, old_env = rg.Mlflow, dict(os.environ)
    try:
        with tempfile.TemporaryDirectory() as d:
            mf = Path(d) / "manifest.json"
            mf.write_text(json.dumps({"gguf_sha256": "ab" * 32, "base_model": "x", "quant": "Q4_K_M"}))
            os.environ.update(GOLDEN_REF="eval/golden_v1.jsonl.gz", REWRITER_MODEL_REF="models/qwen-rewriter/v9")
            os.environ.pop("REWRITER_GATE_ALLOW_UNVERIFIED", None)
            for fake in (down, Broken):                                 # không tạo được client / tra cứu lỗi
                rg.Mlflow = fake
                assert rg.main(["check", "--manifest", str(mf)]) == 1
            os.environ["REWRITER_GATE_ALLOW_UNVERIFIED"] = "true"
            assert rg.main(["check", "--manifest", str(mf)]) == 0     # cờ khẩn cấp: chỉ còn smoke test
    finally:
        rg.Mlflow = old_ml
        os.environ.clear()
        os.environ.update(old_env)


def test_judge_smoke_distinct():
    s = {"p95_s": 2.0, "p50_s": 1.0, "format_rate": 1.0, "distinct_rate": 0.1}
    ok, why = rg.judge_smoke(s, 15, 0.95)
    assert not ok and "khác nhau" in why
    assert rg.judge_smoke({**s, "distinct_rate": 0.9}, 15, 0.95)[0]


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print("✓", t.__name__)
    print(f"{len(tests)} kiểm tra đạt")


if __name__ == "__main__":
    main()
