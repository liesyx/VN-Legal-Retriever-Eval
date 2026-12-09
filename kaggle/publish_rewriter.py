# legal-rag · Đóng gói + phát hành model viết lại câu hỏi TỪ LORA ĐÃ TRAIN (không train lại)
#
# Dùng khi notebook legal_rag_rewrite.ipynb đã chạy xong phần train (1–15) ở một version trước.
# Notebook Kaggle MỚI -> dán cả file này vào 1 ô (hoặc Add Input repo rồi %run) -> Run.
#
#   Settings: Accelerator GPU T4 (bộ tìm chạy trên GPU; merge + llama.cpp chạy CPU), Internet on
#   Add Input: Output của version notebook legal_rag_rewrite đã train (cần có out/lora/checkpoint-*, out/index,
#              out/golden_v1.jsonl.gz, out/summary.json). Thiếu out/index thì Add Input thêm Output notebook build.
#   Secrets:   GITHUB_TOKEN (repo private), S3_ENDPOINT / S3_ACCESS_KEY / S3_SECRET_KEY (quyền ghi bucket legal-rag),
#              MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD
#   Repo trên GitHub phải có mlops/rewriter_gate.py (push code trước, hoặc đổi BRANCH sang nhánh đã push).
#
# Luồng: tìm checkpoint đã chọn trên DEV -> merge LoRA -> GGUF f16 -> Q4_K_M -> llama-server (CPU, --jinja)
#        viết lại TEST -> bộ tìm hybrid như production -> cổng (≥ câu gốc, không tụt > 0,01 so với champion)
#        -> PUBLISH: MinIO models/qwen-rewriter/vN/{model.gguf, manifest.json} + MLflow Registry alias candidate
import os, sys, glob, json, time, gc, subprocess, urllib.request
from pathlib import Path

# ───────────── cấu hình ─────────────
REPO, BRANCH     = "https://github.com/liesyx/VN-Legal-Retriever-Eval", "main"
BASE_MODEL       = "Qwen/Qwen2.5-1.5B-Instruct"         # phải trùng model đã train
CHECKPOINT       = None                                  # None = đọc best_checkpoint trong summary.json; hoặc "checkpoint-300"
REWRITER_VERSION = 1                                     # -> s3://legal-rag/models/qwen-rewriter/v1/ (không ghi đè bản đã có)
PUBLISH          = False                                 # chạy 1 lần False để xem số, đạt thì đổi True chạy lại (cache giữ kết quả)
QUANT, MAX_DROP  = "Q4_K_M", 0.01
GOLDEN_VERSION   = 1
GOLDEN_REF       = f"eval/golden_v{GOLDEN_VERSION}.jsonl.gz"   # = quality.golden trong helm values (vân tay khớp Job deploy)
RETRIEVER_REF    = "phapdien_v1"   # collection mà index dùng để chấm tương ứng (= "phapdien_" + data.version trong helm values)
LLAMA_CPP_REPO, LLAMA_CPP_REF = "https://github.com/ggml-org/llama.cpp", "master"   # nên ghim cùng bản với rewriter.image
S3_BUCKET        = "legal-rag"
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "rewrites_gguf.jsonl"

# ───────────── 1. secrets + code ─────────────
def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)

for k in ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD",
          "S3_ENDPOINT", "S3_ACCESS_KEY", "S3_SECRET_KEY", "HF_TOKEN"]:
    v = secret(k)
    if v:
        os.environ[k] = v
SRC, _gh = "/tmp/legal_rag", secret("GITHUB_TOKEN")
_url = REPO.replace("https://", f"https://x-access-token:{_gh}@") if _gh else REPO
if not os.path.exists(SRC):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, _url, SRC], check=True)
else:                                     # bản clone từ lần chạy trước trong cùng phiên: kéo code mới nhất của nhánh
    subprocess.run(["git", "-C", SRC, "fetch", "-q", "--depth", "1", _url, BRANCH], check=True)
    subprocess.run(["git", "-C", SRC, "reset", "-q", "--hard", "FETCH_HEAD"], check=True)
COMMIT = subprocess.run(["git", "-C", SRC, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
sys.path.insert(0, SRC)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft>=0.12", "boto3"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)   # xem notebook gốc, ô 1
assert Path(SRC, "mlops/rewriter_gate.py").exists(), f"nhánh {BRANCH} chưa có mlops/rewriter_gate.py -> push code trước"

import torch
from dataclasses import replace
from mlops import rewrite as rw, golden as gs, rewriter_gate as rg
from mlops.evaluate import evaluate, to_csv
print("code", COMMIT, "· GPU", torch.cuda.device_count(), "· MLflow", bool(os.environ.get("MLFLOW_TRACKING_URI")),
      "· S3", bool(os.environ.get("S3_ENDPOINT")))

# ───────────── 2. tìm Output của lần train trước ─────────────
def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))

_sum = find("out/summary.json")
TRAIN_SUMMARY = json.loads(Path(_sum[0]).read_text()) if _sum else {}
_ck = [Path(p) for p in find("lora/checkpoint-*") if Path(p, "adapter_config.json").exists()]
assert _ck, "không thấy lora/checkpoint-*/adapter_config.json trong /kaggle/input -> Add Input Output của version đã train"
_want = CHECKPOINT or str(TRAIN_SUMMARY.get("best_checkpoint", "")).replace("qwen_ft_", "")
_hit = [p for p in _ck if p.name == _want]
if _hit:
    BEST_CKPT = _hit[0]
else:
    BEST_CKPT = max(_ck, key=lambda p: int(p.name.split("-")[1]))
    print(f"⚠️  không xác định được checkpoint chọn trên DEV ({_want!r}) -> dùng checkpoint cuối {BEST_CKPT.name}")
BEST_SRC = f"qwen_ft_{BEST_CKPT.name}"
_adapter_base = json.loads((BEST_CKPT / "adapter_config.json").read_text()).get("base_model_name_or_path", BASE_MODEL)
assert _adapter_base.rstrip("/").endswith(BASE_MODEL.split("/")[-1]), f"adapter train trên {_adapter_base}, không phải {BASE_MODEL}"

_idx = [Path(p).parent for p in find("manifest.json") if Path(p).parent.joinpath("chunks.parquet").exists()]
if _idx:
    INDEX = _idx[0]
else:
    # Notebook train dùng index từ Input nên không lưu vào Output -> dựng lại đúng revision dataset/model của lần train
    # (cùng code pipeline.embed như notebook build). ~35 phút trên GPU; dựng xong nằm ở /kaggle/working/out/index,
    # Save Version để lần sau Add Input dùng lại.
    assert torch.cuda.is_available(), "không có index trong Input và chưa bật GPU: Settings -> Accelerator -> GPU T4 x2"
    from datasets import load_dataset
    from tqdm.auto import tqdm
    from pipeline.embed import IndexConfig, build_index
    INDEX = OUT / "index"
    if not (INDEX / "chunks.parquet").exists():
        icfg = IndexConfig()
        _drev, _mrev = TRAIN_SUMMARY.get("dataset_rev"), TRAIN_SUMMARY.get("model_rev")
        assert _drev and _mrev, "summary.json không có dataset_rev/model_rev -> Add Input Output notebook build"
        print(f"không có index trong Input -> dựng lại (dataset {_drev[:7]}, model {_mrev[:7]}, ~35 phút)…")
        _df = load_dataset(icfg.dataset_id, icfg.dataset_cfg, split="train", revision=_drev).to_pandas()
        build_index(_df, INDEX, icfg, dataset_rev=_drev, model_rev=_mrev, progress=tqdm)
        del _df; gc.collect(); torch.cuda.empty_cache()
_gold = find(f"golden_v{GOLDEN_VERSION}.jsonl.gz")
assert _gold, f"không thấy golden_v{GOLDEN_VERSION}.jsonl.gz trong Input"
ALL = gs.load(_gold[0], split=None)
TEST = [x for x in ALL if x["split"] == "test"]
print(f"checkpoint {BEST_CKPT} · index {INDEX} · golden {_gold[0]}: {len(TEST)} câu test")

# ───────────── 3. merge LoRA -> GGUF -> Q4_K_M ─────────────
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
MERGED, LLAMA = OUT / "merged", Path("/kaggle/working/llama.cpp")
F16, GGUF = OUT / "model-f16.gguf", OUT / "model.gguf"
if not GGUF.exists():
    if not (MERGED / "config.json").exists():
        _base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)   # merge trên CPU bằng fp32 cho chắc
        PeftModel.from_pretrained(_base, str(BEST_CKPT)).merge_and_unload().half().save_pretrained(MERGED, safe_serialization=True)
        AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(MERGED)    # chat template gốc -> nhúng vào GGUF (--jinja)
        del _base; gc.collect()
    if not LLAMA.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", LLAMA_CPP_REF, LLAMA_CPP_REPO, str(LLAMA)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(LLAMA / "gguf-py"), "sentencepiece"], check=True)
    subprocess.run([sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(MERGED), "--outfile", str(F16), "--outtype", "f16"], check=True)
    print("build llama.cpp (CPU, ~5 phút)…")
    subprocess.run(["cmake", "-S", str(LLAMA), "-B", str(LLAMA / "build"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF",
                    "-DLLAMA_BUILD_TESTS=OFF", "-DCMAKE_BUILD_TYPE=Release"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", str(LLAMA / "build"), "--target", "llama-quantize", "llama-server", "-j", "4"],
                   check=True, capture_output=True)
    subprocess.run([str(LLAMA / "build/bin/llama-quantize"), str(F16), str(GGUF), QUANT], check=True, capture_output=True)
    F16.unlink()
LLAMA_COMMIT = subprocess.run(["git", "-C", str(LLAMA), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
MANIFEST = rg.make_manifest(GGUF, base_model=BASE_MODEL, quant=QUANT, checkpoint=BEST_SRC,
                            extra={"llama_cpp": LLAMA_CPP_REF + "@" + LLAMA_COMMIT, "code_commit": COMMIT,
                                   "train_code_commit": TRAIN_SUMMARY.get("code_commit"), "golden": GOLDEN_REF,
                                   "dataset_rev": TRAIN_SUMMARY.get("dataset_rev"), "qa_rev": TRAIN_SUMMARY.get("qa_rev"),
                                   "train_pairs": (TRAIN_SUMMARY.get("pairs") or {}).get("train"),
                                   "lora": TRAIN_SUMMARY.get("lora"), "epochs": TRAIN_SUMMARY.get("epochs"),
                                   "lr": TRAIN_SUMMARY.get("lr")})
(OUT / "manifest.json").write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=1))
print(f"{GGUF.name}: {GGUF.stat().st_size / 1e9:.2f} GB · {QUANT} · sha256 {MANIFEST['gguf_sha256'][:12]} · llama.cpp {LLAMA_COMMIT}")

# ───────────── 4. llama-server (CPU) viết lại TEST ─────────────
PORT = 8090
_srv = subprocess.Popen([str(LLAMA / "build/bin/llama-server"), "--model", str(GGUF), "--alias", rg.SERVED_MODEL, "--jinja",
                         "--host", "127.0.0.1", "--port", str(PORT), "--ctx-size", "4096", "--threads", "4", "--parallel", "2",
                         "--n-predict", str(rg.GEN["max_tokens"])], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(2)
    else:
        raise SystemExit("llama-server không lên sau 4 phút")
    GGUF_SRC = f"qwen_gguf_{MANIFEST['gguf_sha256'][:10]}"
    gguf_fn = lambda q: rw.call_chat(q, base_url=f"http://127.0.0.1:{PORT}/v1", api_key="none", model=rg.SERVED_MODEL,
                                     prompt=rw.sft_prompt, temperature=rg.GEN["temperature"], max_tokens=rg.GEN["max_tokens"],
                                     timeout=120, retries=2)
    t0 = time.time()
    GGUF_RECS = rw.rewrite_all(TEST, gguf_fn, CACHE, source=GGUF_SRC, workers=2)
    print(f"viết lại {len(GGUF_RECS)} câu trong {time.time() - t0:.0f}s")
finally:
    _srv.terminate()
STATS = rw.rewrite_stats(GGUF_RECS)

# ───────────── 5. bộ tìm hybrid như production: câu gốc vs câu Qwen ─────────────
from legal_core.search import Config
from pipeline.file_retriever import FileRetriever
FR = FileRetriever(Config(device="cuda:0" if torch.cuda.is_available() else "cpu", depth=0), str(INDEX))
texts = {k: v.get("rewrite", "") for k, v in GGUF_RECS.items()}
ROWS_O, S_ORIG = evaluate(FR, rw.variant_items(TEST, None), rerank_field="rw", progress=0)
ROWS_G, S_GGUF = evaluate(FR, rw.variant_items(TEST, texts), rerank_field="rw", progress=0)
print(f"nDCG@10 TEST: câu gốc {S_ORIG['ndcg_at_10']:.4f} · Qwen {QUANT} {S_GGUF['ndcg_at_10']:.4f} "
      f"(Δ {S_GGUF['ndcg_at_10'] - S_ORIG['ndcg_at_10']:+.4f}) · fp16 lúc train: "
      f"{next((r['ndcg_at_10'] for r in TRAIN_SUMMARY.get('results', []) if r.get('variant') == 'qwen_ft' and r.get('depth') == 0), '?')}")
print(f"CPU Kaggle p50 {STATS['latency_p50_s']} s · p95 {STATS['latency_p95_s']} s · đúng định dạng {STATS['coverage']:.0%}")
(OUT / "per_query_gguf.csv").write_text(to_csv(ROWS_G), encoding="utf-8")

# ───────────── 6. cổng offline -> publish ─────────────
MODEL_REF = f"models/qwen-rewriter/v{REWRITER_VERSION}"
DESC = rg.describe(MANIFEST, GOLDEN_REF, MODEL_REF, RETRIEVER_REF)
CHAMP, _ml = None, rg._ml()
if _ml:
    try:
        CHAMP = rg.champion(_ml)
    except Exception as e:
        print("không đọc được champion:", repr(e))
GATE_OK, GATE_WHY = rg.decide(S_GGUF, S_ORIG, CHAMP, MAX_DROP, GOLDEN_REF, RETRIEVER_REF)
print(("✓ ĐẠT" if GATE_OK else "✗ KHÔNG ĐẠT"), "—", GATE_WHY, "· vân tay", rg.fingerprint(DESC))
if PUBLISH and GATE_OK:
    import boto3
    assert os.environ.get("S3_ENDPOINT"), "thiếu secret S3_*"
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"], aws_access_key_id=os.environ["S3_ACCESS_KEY"],
                      aws_secret_access_key=os.environ["S3_SECRET_KEY"])
    if s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=MODEL_REF + "/").get("KeyCount", 0):
        raise SystemExit(f"{MODEL_REF} đã có trên MinIO -> tăng REWRITER_VERSION (không ghi đè phiên bản cũ)")
    try:                                   # golden phải có trên MinIO cho Job deploy (smoke test đọc câu dev từ đó)
        s3.head_object(Bucket=S3_BUCKET, Key=GOLDEN_REF)
    except Exception:
        s3.upload_file(_gold[0], S3_BUCKET, GOLDEN_REF); print("đã đẩy", GOLDEN_REF)
    s3.upload_file(str(GGUF), S3_BUCKET, f"{MODEL_REF}/model.gguf")
    s3.upload_file(str(OUT / "manifest.json"), S3_BUCKET, f"{MODEL_REF}/manifest.json")   # file cuối: có manifest = đủ
    PUBLISHED = rg.publish(DESC, S_GGUF, S_ORIG, GATE_OK, GATE_WHY, name=f"rewriter v{REWRITER_VERSION} · {QUANT}",
                           metrics={f"kaggle_cpu_{k}": STATS[k] for k in ("latency_p50_s", "latency_p95_s", "coverage")},
                           params={"checkpoint": BEST_SRC, "llama_cpp": MANIFEST["llama_cpp"],
                                   "train_code_commit": str(TRAIN_SUMMARY.get("code_commit"))},
                           tags={"code_commit": COMMIT, "s3_uri": f"s3://{S3_BUCKET}/{MODEL_REF}/"},
                           artifacts={"manifest.json": json.dumps(MANIFEST, ensure_ascii=False, indent=1),
                                      "per_query_gguf.csv": to_csv(ROWS_G)})
    print(f"✓ s3://{S3_BUCKET}/{MODEL_REF}/ · MLflow run {PUBLISHED['run_id']} · {rg.MODEL()} v{PUBLISHED['version']} (candidate)")
    print(f"-> helm/legal-rag/values.yaml: rewriter.enabled: true, rewriter.version: v{REWRITER_VERSION} -> push")
elif PUBLISH:
    print("không đạt cổng -> không đẩy, production giữ model cũ")
else:
    print("PUBLISH = False: mới chấm, chưa đẩy. Đạt rồi thì đặt PUBLISH = True và chạy lại (không merge/chấm lại)")
