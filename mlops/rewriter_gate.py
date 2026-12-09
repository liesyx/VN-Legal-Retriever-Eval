"""Cổng chất lượng + Model Registry cho model viết lại câu hỏi (Qwen2.5 LoRA, file GGUF chạy bằng llama.cpp).

Vòng đời (docs/QWEN_REWRITER.md):
  notebook kaggle/legal_rag_rewrite.ipynb   train LoRA -> merge -> GGUF Q4 -> chấm TEST bằng chính file GGUF
      -> decide() (cổng offline) -> publish(): MinIO models/qwen-rewriter/vN/{model.gguf, manifest.json}
         + MLflow run (experiment legal-rag-rewrite, tag gate=passed) + Model Registry legal-rag-rewriter alias candidate
  Job pre-upgrade của Helm (helm/legal-rag/templates/rewriter-gate.yaml)
      check   MLflow đã có run ĐẠT cho đúng fingerprint (file GGUF + bộ câu hỏi chuẩn + prompt + tham số sinh)?
              chưa có, hoặc KHÔNG TRA ĐƯỢC MLflow -> exit 1 -> Helm dừng deploy (đóng khi lỗi: không có bằng chứng
              chất lượng thì không phát hành). Đã qua smoke test CPU trước đó -> ghi --skip, bỏ qua bước sau.
              Khẩn cấp: REWRITER_GATE_ALLOW_UNVERIFIED=1 (values rewriter.gate.allowUnverified) cho qua khi MLflow
              sập — chỉ dùng khi biết chắc file GGUF đã đạt cổng offline; Job ghi cảnh báo rõ ràng.
      smoke   llama.cpp (sidecar trong Job) viết lại N câu dev trên CPU của cụm: p95, tỉ lệ đúng định dạng và tỉ lệ
              câu viết lại khác nhau (chặn model suy biến trả cùng một tiêu đề cho mọi câu).
              không đạt -> exit 1 -> Helm dừng deploy, production giữ model cũ.
  Job post-upgrade
      promote alias champion -> phiên bản vừa lên production (không bao giờ báo lỗi).

Fingerprint dùng chung cho notebook và Job: describe(manifest, golden_ref, model_ref, retriever_ref).
Model viết lại được chấm GIÁN TIẾP qua bộ truy xuất, nên collection của bộ truy xuất là một phần của vân tay:
đổi data.version (phapdien_vN) -> run cũ không còn khớp -> phải chấm lại model viết lại trên chỉ mục mới.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from mlops import golden as gs
from mlops import rewrite as rw
from mlops.evaluate import fingerprint
from mlops.mlflow_rest import Mlflow, MlflowError, metrics_of, tags_of

log = logging.getLogger("legal_rag.rewriter_gate")
env = os.environ.get
MAIN = "ndcg_at_10"
GEN = {"max_tokens": 48, "temperature": 0.0}     # = tham số sinh của notebook (MAX_NEW_TOKENS, greedy) và node n8n
SERVED_MODEL = "qwen-rewriter"                   # tên model trong request (llama.cpp chỉ phục vụ một model, không xét tên)

EXPERIMENT = lambda: env("MLFLOW_REWRITER_EXPERIMENT", "legal-rag-rewrite")
MODEL = lambda: env("MLFLOW_REWRITER_MODEL", "legal-rag-rewriter")


# ---------- cấu hình & vân tay ----------
def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def prompt_sha() -> str:
    return hashlib.sha256(rw.SFT_INSTRUCTION.encode("utf-8")).hexdigest()[:12]


def describe(manifest: dict, golden_ref: str, model_ref: str, retriever_ref: str) -> dict:
    """Những gì quyết định chất lượng: đúng file GGUF (sha256), bộ truy xuất dùng để chấm (collection), bộ câu hỏi
    chuẩn, prompt, tham số sinh."""
    return {"model": model_ref, "gguf_sha256": manifest["gguf_sha256"], "base_model": manifest.get("base_model", ""),
            "quant": manifest.get("quant", ""), "retriever": retriever_ref, "golden": golden_ref, "prompt_sha": prompt_sha(),
            **{f"gen.{k}": v for k, v in GEN.items()}}


def make_manifest(gguf_path, *, base_model: str, quant: str, checkpoint: str, extra: dict | None = None) -> dict:
    """manifest.json đặt cạnh model.gguf trên MinIO: Job deploy đọc file nhỏ này để tính fingerprint, khỏi tải 1 GB."""
    return {"gguf_sha256": sha256_file(gguf_path), "gguf_bytes": Path(gguf_path).stat().st_size, "base_model": base_model,
            "quant": quant, "checkpoint": checkpoint, "prompt_sha": prompt_sha(), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            **(extra or {})}


# ---------- cổng offline (notebook) ----------
def decide(s_model: dict, s_original: dict, champion: dict | None, max_drop: float = 0.01,
           golden: str | None = None, retriever: str | None = None) -> tuple[bool, str]:
    """Đạt khi (1) không kém câu hỏi gốc (viết lại phải có ích) và (2) không tụt quá max_drop so với champion."""
    nd, base = s_model[MAIN], s_original[MAIN]
    if nd < base:
        return False, f"nDCG@10 {nd:.4f} < câu hỏi gốc {base:.4f}: viết lại làm bộ tìm kém đi"
    if champion and golden and champion.get("params", {}).get("golden") not in (None, golden):
        return True, f"nDCG@10 {nd:.4f} ≥ câu gốc {base:.4f} (bộ câu hỏi mới {golden}, champion chấm trên {champion['params']['golden']})"
    if champion and retriever and champion.get("params", {}).get("retriever") not in (None, retriever):
        return True, f"nDCG@10 {nd:.4f} ≥ câu gốc {base:.4f} (bộ truy xuất mới {retriever}, champion chấm trên {champion['params']['retriever']})"
    if champion and MAIN in champion.get("metrics", {}):
        ref = champion["metrics"][MAIN]
        if nd < ref - max_drop:
            return False, f"nDCG@10 {nd:.4f} tụt hơn {max_drop:.3f} so với champion v{champion['version']} ({ref:.4f})"
        return True, f"nDCG@10 {nd:.4f} ≥ câu gốc {base:.4f}; champion v{champion['version']} {ref:.4f}, cho phép tụt {max_drop:.3f}"
    return True, f"nDCG@10 {nd:.4f} ≥ câu gốc {base:.4f} (chưa có champion)"


def _ml() -> Mlflow | None:
    try:
        return Mlflow()
    except MlflowError as e:
        log.warning("không dùng được MLflow: %s", e)
        return None


_RealMlflow = Mlflow


def champion(ml: Mlflow) -> dict | None:
    mv = ml.get_alias(MODEL(), "champion")
    if not mv:
        return None
    run = ml.get_run(mv["run_id"]) if mv.get("run_id") else {}
    return {"version": mv["version"], "run_id": mv.get("run_id"), "metrics": metrics_of(run),
            "params": {p["key"]: p["value"] for p in run.get("data", {}).get("params", [])}}


def find_passed(ml: Mlflow, fp: str) -> dict | None:
    runs = ml.search_runs([ml.experiment_id(EXPERIMENT())], f"tags.fingerprint = '{fp}' and tags.gate = 'passed'")
    return runs[0] if runs else None


def publish(desc: dict, s_model: dict, s_original: dict, ok: bool, why: str, *, name: str,
            metrics: dict | None = None, params: dict | None = None, tags: dict | None = None,
            artifacts: dict | None = None) -> dict:
    """Ghi một run MLflow cho lần chấm GGUF; ĐẠT -> đăng ký phiên bản legal-rag-rewriter, alias candidate.
    -> {"run_id", "version"} (version None nếu không đạt hoặc MLflow lỗi)."""
    ml = _ml()
    if not ml:
        return {"run_id": None, "version": None}
    fp = fingerprint(desc)
    m = {f"{k}": v for k, v in s_model.items() if isinstance(v, (int, float))}
    m.update({f"original_{k}": v for k, v in s_original.items() if k == MAIN or k.startswith("hit_at")})
    m["delta_vs_original"] = s_model[MAIN] - s_original[MAIN]
    m.update(metrics or {})
    info = ml.create_run(ml.experiment_id(EXPERIMENT()), name,
                         {"fingerprint": fp, "gate": "passed" if ok else "failed", "gate_reason": why,
                          "purpose": "gate", "model_ref": desc["model"], **(tags or {})})
    rid = info["run_id"]
    ml.log_batch(rid, params={**desc, **(params or {})}, metrics=m)
    for path, text in (artifacts or {}).items():
        ml.log_text(info, path, text)
    version = None
    if ok:
        version = ml.register(MODEL(), f"s3://{desc['model']}/model.gguf", rid,
                              {"fingerprint": fp, "model": desc["model"], "gguf_sha256": desc["gguf_sha256"], MAIN: s_model[MAIN]},
                              why)
        ml.set_tag(rid, "model_version", version)
        ml.set_alias(MODEL(), "candidate", version)
        log.info("MLflow: run %s · %s v%s (alias candidate)", rid, MODEL(), version)
    ml.finish(rid, ok)
    return {"run_id": rid, "version": version}


# ---------- Job deploy: check / smoke / promote ----------
def _desc_from_env(manifest_path: str) -> dict:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return describe(manifest, env("GOLDEN_REF", ""), env("REWRITER_MODEL_REF", ""), env("RETRIEVER_REF", ""))


def _allow_unverified() -> bool:
    return (env("REWRITER_GATE_ALLOW_UNVERIFIED") or "").strip().lower() in ("1", "true", "yes")


def _unverified(reason: str) -> int:
    """MLflow không dùng được: mặc định CHẶN (không có bằng chứng chất lượng offline thì không phát hành)."""
    if _allow_unverified():
        log.warning("⚠ %s -> REWRITER_GATE_ALLOW_UNVERIFIED=1: cho qua KHÔNG kiểm chứng chất lượng offline, "
                    "chỉ còn smoke test CPU. Tắt cờ này ngay khi MLflow hoạt động lại.", reason)
        return 0
    log.error("✗ %s -> không xác minh được model đã đạt cổng offline -> dừng deploy, production giữ model cũ.\n"
              "  Khôi phục MLflow rồi deploy lại (khẩn cấp: rewriter.gate.allowUnverified=true).", reason)
    return 1


def cmd_check(a) -> int:
    desc = _desc_from_env(a.manifest)
    fp = fingerprint(desc)
    ml = _ml()
    if ml is None:
        return _unverified("không có MLflow")
    try:
        run = find_passed(ml, fp)
    except Exception as e:
        return _unverified(f"không tra được MLflow ({e!r})")
    if not run:
        log.error("✗ model %s (fingerprint %s) chưa có run ĐẠT trong MLflow experiment %s.\n"
                  "  Chạy kaggle/legal_rag_rewrite.ipynb với PUBLISH=True cho đúng phiên bản này rồi deploy lại.\n  %s",
                  desc["model"], fp, EXPERIMENT(), json.dumps(desc, ensure_ascii=False))
        return 1
    t, m = tags_of(run), metrics_of(run)
    log.info("✓ offline: run %s ĐẠT (nDCG@10 %.4f, câu gốc %.4f)", run["info"]["run_id"], m.get(MAIN, 0), m.get(f"original_{MAIN}", 0))
    if t.get("cpu_smoke") == "passed":
        log.info("✓ đã qua smoke test CPU ở lần deploy trước -> bỏ qua")
        if a.skip:
            Path(a.skip).write_text(run["info"]["run_id"])
    return 0


def _wait_ready(base_url: str, timeout: float) -> bool:
    import urllib.request
    root = base_url.rstrip("/").removesuffix("/v1")
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def smoke(base_url: str, questions: list[str], api_key: str = "", timeout: float = 60.0) -> dict:
    """Viết lại từng câu (batch 1, như lúc phục vụ) -> độ trễ + tỉ lệ đọc được tiêu đề 3–30 từ."""
    call = lambda q: rw.call_chat(q, base_url=base_url, api_key=api_key or "none", model=SERVED_MODEL, prompt=rw.sft_prompt,
                                  temperature=GEN["temperature"], max_tokens=GEN["max_tokens"], timeout=timeout, retries=1)
    call(questions[0])                                       # câu đầu nạp model vào RAM: không tính
    recs = [call(q) for q in questions]
    sec = np.array([r["seconds"] for r in recs if "error" not in r] or [float("inf")])
    titles = [" ".join(r["rewrite"].lower().split()) for r in recs if r.get("rewrite")]
    return {"n": len(recs), "errors": sum("error" in r for r in recs),
            "format_rate": round(float(np.mean([bool(r.get("rewrite")) for r in recs])), 4),
            "distinct_rate": round(len(set(titles)) / max(1, len(recs)), 4),
            "p50_s": round(float(np.percentile(sec, 50)), 3), "p95_s": round(float(np.percentile(sec, 95)), 3),
            "examples": [r.get("rewrite", "") for r in recs[:5]]}


def judge_smoke(s: dict, max_p95: float, min_format: float, min_distinct: float = 0.8) -> tuple[bool, str]:
    if s["p95_s"] > max_p95:
        return False, f"p95 {s['p95_s']:.2f} s > {max_p95:g} s trên CPU của cụm"
    if s["format_rate"] < min_format:
        return False, f"chỉ {s['format_rate']:.0%} câu ra tiêu đề đúng định dạng (cần ≥ {min_format:.0%})"
    if s.get("distinct_rate", 1.0) < min_distinct:
        return False, (f"chỉ {s['distinct_rate']:.0%} câu viết lại khác nhau (cần ≥ {min_distinct:.0%}): "
                       "model trả gần như cùng một tiêu đề cho mọi câu")
    return True, (f"p50 {s['p50_s']:.2f} s · p95 {s['p95_s']:.2f} s ≤ {max_p95:g} s · đúng định dạng {s['format_rate']:.0%}"
                  f" · khác nhau {s.get('distinct_rate', 1.0):.0%}")


def cmd_smoke(a) -> int:
    if a.skip and Path(a.skip).exists():
        log.info("bỏ qua smoke test: đã đạt ở run %s", Path(a.skip).read_text())
        return 0
    if not _wait_ready(a.base_url, a.wait):
        log.error("✗ llama.cpp không sẵn sàng sau %ds (xem log container llama của Job)", a.wait)
        return 1
    items = gs.load(a.golden, "dev", a.n) or gs.load(a.golden, None, a.n)
    s = smoke(a.base_url, [it["query"] for it in items], env("REWRITER_API_KEY", ""))
    ok, why = judge_smoke(s, float(env("REWRITER_MAX_P95") or a.max_p95), float(env("REWRITER_MIN_FORMAT") or a.min_format),
                          float(env("REWRITER_MIN_DISTINCT") or a.min_distinct))
    log.info("%s smoke test CPU: %s · vd: %s", "✓ ĐẠT" if ok else "✗ KHÔNG ĐẠT", why, s["examples"][:3])
    ml = _ml()
    if ml:
        try:
            run = find_passed(ml, fingerprint(_desc_from_env(a.manifest)))
            if run:
                rid = run["info"]["run_id"]
                ml.set_tag(rid, "cpu_smoke", "passed" if ok else "failed")
                ml.set_tag(rid, "cpu_smoke_reason", why)
                ml.log_batch(rid, metrics={"cpu_p50_s": s["p50_s"], "cpu_p95_s": s["p95_s"], "cpu_format_rate": s["format_rate"],
                                           "cpu_distinct_rate": s["distinct_rate"]})
        except Exception as e:
            log.warning("không ghi được kết quả smoke vào MLflow: %r", e)
    return 0 if ok else 1


def cmd_promote(a) -> int:
    """Sau khi Helm deploy xong. Không bao giờ trả lỗi."""
    try:
        ml = Mlflow()
        run = find_passed(ml, fingerprint(_desc_from_env(a.manifest)))
        if not run:
            log.warning("không có run ĐẠT cho model đang chạy (cổng tắt?) -> không đổi champion")
            return 0
        v = tags_of(run).get("model_version")
        if v:
            ml.set_alias(MODEL(), "champion", v)
        ml.set_tag(run["info"]["run_id"], "deployed", time.strftime("%Y-%m-%d %H:%M:%S"))
        log.info("✓ champion = %s v%s", MODEL(), v)
    except Exception as e:
        log.warning("promote lỗi (bỏ qua): %r", e)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("--manifest", required=True); c.add_argument("--skip")
    s = sub.add_parser("smoke")
    s.add_argument("--manifest", required=True); s.add_argument("--skip")
    s.add_argument("--golden", required=True); s.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    s.add_argument("--n", type=int, default=30); s.add_argument("--wait", type=int, default=300)
    s.add_argument("--max-p95", type=float, default=6.0); s.add_argument("--min-format", type=float, default=0.95)
    s.add_argument("--min-distinct", type=float, default=0.8)
    pr = sub.add_parser("promote"); pr.add_argument("--manifest", required=True)
    a = p.parse_args(argv)
    return {"check": cmd_check, "smoke": cmd_smoke, "promote": cmd_promote}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
