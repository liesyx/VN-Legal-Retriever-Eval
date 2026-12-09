# Thiết kế: đưa Qwen2.5 LoRA (viết lại câu hỏi) lên production

> Bản nháp để chốt trước khi code. Chưa có file code nào thay đổi.

## 1. Mục tiêu

Hiện tại mọi model trong hệ thống đều là model có sẵn: embedding AITeamVN, LLM qua API. Model Registry đang quản lý
phiên bản **cấu hình + dữ liệu**, chưa quản lý **trọng số do nhóm tự train**.

Tài liệu này đưa model **Qwen2.5-1.5B-Instruct fine-tune LoRA** (đã có thí nghiệm ở `kaggle/legal_rag_rewrite.ipynb`)
đi qua **toàn bộ vòng đời một model**:

```
thu thập dữ liệu → train → chọn checkpoint → đóng gói → quality gate → đăng ký Registry
   → deploy lên k3s → phục vụ thật trong n8n → giám sát → thu feedback → retrain
```

## 2. Căn cứ số liệu (TEST 483 câu, golden_v1, hybrid như production)

| Đầu vào cho bộ tìm | nDCG@10 (CI 95 %) | Thời gian viết lại p50 / p95 |
|---|---|---|
| Câu gốc (không viết lại) | 0,430 (0,394–0,466) | 0 |
| Qwen gốc, chưa fine-tune | 0,430 | 1,31 / 2,06 s (T4) |
| **Qwen fine-tune LoRA** | **0,440** | **1,72 / 2,40 s (T4)** |
| API deepseek, prompt n8n | 0,449 | 3,48 / 14,78 s |
| Tiêu đề biên tập viên (trần) | 0,470 | — |

- Qwen LoRA hơn câu gốc +0,010, kém API −0,009. Các khoảng tin cậy chồng nhau.
- Qwen có **độ trễ ổn định hơn nhiều** (p95 2,4 s so với 14,8 s), **không tốn phí**, **không phụ thuộc quota**
  (từng gây lỗi 500 ở giao diện).
- Thời gian đo trên GPU T4. Trên CPU của node (2 vCPU) phải đo lại, đây là một điều kiện của gate (mục 5).

## 3. Quyết định đã chốt

| # | Quyết định | Lý do |
|---|---|---|
| 1 | **Lượt 1 (không có lịch sử) → Qwen LoRA** | Có dữ liệu train (`câu hỏi → tiêu đề`) và có bộ test để đo |
| 2 | **Lượt 2+ (có lịch sử) → API LLM** như hiện tại | Không có dữ liệu hội thoại để train hay đánh giá. Tự sinh bằng LLM là chưng cất, không có nhãn thật |
| 3 | Model **Qwen2.5-1.5B** (không dùng 3B) | 3B chậm gấp đôi, tốn ~2 GB RAM, tranh CPU với API |
| 4 | Runtime **llama.cpp server**, GGUF **Q4_K_M** (~1 GB), chạy CPU | Nhẹ, có API OpenAI-compatible: n8n chỉ đổi Base URL |
| 5 | **n8n vẫn điều phối**, Qwen là một service n8n gọi tới | Không đổi kiến trúc, chỉ thêm một nhánh |

## 4. Tổng quan luồng

```
┌──────────────────────────── 1. TRAIN (Kaggle 2×T4) ────────────────────────────┐
│ pbgdpl-vn-legal-qna (ghim revision): cặp question_text → tiêu đề đã làm sạch      │
│   + feedback_titles_vK.jsonl (câu 👎 lượt 1 đã được người sửa tiêu đề)            │
│   − toàn bộ câu golden (dev + test) và câu gần trùng (cosine ≥ 0,80)             │
│ → LoRA r=16 trên Qwen2.5-1.5B-Instruct, 3 epoch                                   │
│ → chọn checkpoint trên DEV theo nDCG@10 của bộ tìm (không theo loss)              │
│ → merge LoRA vào model gốc → chuyển GGUF → lượng tử hoá Q4_K_M                    │
│ → chấm TEST bằng chính file GGUF (llama.cpp) → GATE OFFLINE                       │
│ → ĐẠT + PUBLISH=True:                                                             │
│     MinIO   s3://legal-rag/models/qwen-rewriter/vN/model.gguf (+ manifest.json)   │
│     MLflow  experiment legal-rag-rewrite: run gate=passed, report.html, per_query │
│     Registry legal-rag-rewriter: version mới, alias "candidate"                   │
└──────────────────────────────────────────────────────────────────────────────────┘
                      │  người vận hành: values.yaml › rewriter.version: vN → git push
                      ▼
┌─────────────────────── 2. DEPLOY (Jenkins → Helm → k3s) ───────────────────────┐
│ pre-upgrade Job "legal-rag-rewriter-gate":                                       │
│   a. MLflow đã có run ĐẠT cho đúng fingerprint (model + collection + golden + prompt)?│
│      chưa có → DỪNG deploy                                                       │
│   b. Smoke test trên CPU của cụm: nạp GGUF, viết lại 30 câu dev                  │
│      p95 ≤ 6 s và ≥ 95 % câu parse đúng format → đạt; không → DỪNG deploy        │
│ Deployment "rewriter": llama.cpp server, initContainer rclone tải GGUF từ MinIO  │
│   --jinja (chat template = lúc train) · NodePort 30086 · API key · /health       │
│ post-upgrade Job: alias "champion" → vN                                          │
│ Lỗi bất kỳ → helm --atomic tự rollback, production giữ bản cũ                    │
└──────────────────────────────────────────────────────────────────────────────────┘
                      ▼
┌──────────────────────────── 3. SERVING (n8n) ──────────────────────────────────┐
│ Web → API /ask → n8n "legal-ask"                                                 │
│   ├─ Chuẩn hoá câu hỏi                                                           │
│   ├─ IF có lịch sử?                                         ← node mới           │
│   │    ├─ KHÔNG → "Viết lại (Qwen)"  rewriter.oci…/v1, timeout 15 s ← node mới    │
│   │    │           Qwen lỗi / quá giờ / sai format → "Viết lại (API)"            │
│   │    └─ CÓ    → "Viết lại (API)"   deepseek (giữ nguyên prompt 2 dòng)         │
│   │                 API lỗi / quá giờ → dùng câu hỏi gốc                         │
│   ├─ Tìm Điều luật → API /search (giữ nguyên, kèm traceparent)                   │
│   └─ Trả lời → deepseek (giữ nguyên), kèm rewrite_source = qwen | api | none      │
└──────────────────────────────────────────────────────────────────────────────────┘
                      ▼
┌────────────────────────── 4. MONITOR + FEEDBACK ───────────────────────────────┐
│ Prometheus scrape /metrics của llama.cpp: thời gian xử lý, token/s, số request   │
│ API ghi legal_rewrite_total{turn=first|follow, source=qwen|api|none}             │
│ Grafana: hàng "Rewriter" — tỉ lệ từng nhánh, p95 Qwen, tỉ lệ fallback,           │
│          tỉ lệ 👎 tách theo rewrite_source (Qwen so với API trên lưu lượng thật) │
│ Jaeger: span /ask có thuộc tính rewrite.turn, rewrite.source                     │
│ 👎 ở lượt 1 → mlops.feedback export-titles → người sửa tiêu đề                    │
│   → feedback_titles_vK.jsonl trên MinIO → lần train sau dùng → quay lại bước 1   │
└──────────────────────────────────────────────────────────────────────────────────┘
```

## 5. Quality gate của rewriter

Hai lớp, giống cách gate của retriever đang làm:

| Lớp | Chạy ở đâu | Điều kiện đạt |
|---|---|---|
| Offline | Kaggle, sau khi train | nDCG@10(Qwen) ≥ nDCG@10(câu gốc) trên TEST **và** không thấp hơn champion quá **0,01** |
| Trên cụm | pre-upgrade Job | Có run ĐẠT cùng fingerprint trong MLflow; smoke test CPU: **p95 ≤ 15 s**, **≥ 95 %** câu đúng format, **≥ 80 %** câu viết lại khác nhau; MLflow không tra được -> chặn |

- **Fingerprint** = sha256 của file GGUF + phiên bản golden + prompt `sft_prompt` + tham số sinh (max_tokens, nhiệt độ 0).
- Chấm offline bằng **chính file GGUF Q4** sẽ deploy, không phải model fp16, để lượng tử hoá không làm sai kết quả.
- Lần đầu chưa có champion: chỉ cần thắng câu gốc.

## 6. Thay đổi trong repo

| File | Thay đổi |
|---|---|
| `kaggle/legal_rag_rewrite.ipynb` | Thêm: merge LoRA, chuyển GGUF Q4, chấm TEST bằng GGUF, gate offline, publish MinIO + Registry (`PUBLISH`, `REWRITER_VERSION`) |
| `mlops/rewriter_gate.py` (mới) | `check` (MLflow fingerprint), `smoke` (30 câu, p95, format, tỉ lệ khác nhau), `promote` (alias champion) |
| `mlops/rewrite.py` | `read_feedback_titles` + `build_pairs(extra=...)`: tiêu đề đã sửa vào train (lọc trùng với golden) |
| `mlops/feedback.py` | Thêm lệnh `export-titles`: câu 👎 lượt 1 kèm tiêu đề Qwen đã viết, để người sửa |
| `helm/legal-rag/templates/rewriter.yaml` (mới) | Deployment llama.cpp + initContainer rclone + Service NodePort 30086 + probe |
| `helm/legal-rag/templates/rewriter-gate.yaml` (mới) | Job pre-upgrade (gate) + post-upgrade (promote) |
| `helm/legal-rag/values.yaml` | Khối `rewriter:` (enabled, version, image, port, resources, gate) |
| `prod/app.py`, `prod/telemetry.py` | Nhận `rewrite_source` từ n8n; `legal_rewrite_total`, `legal_ask_by_rewrite_seconds`, `legal_feedback_total{vote,turn,source}` |
| `web/app.js` | Gửi kèm `rewrite_source`, `follow_up`, `title` (tiêu đề đã viết lại) khi bấm 👍/👎 |
| `n8n/legal-ask.nodes.json` | Node IF lịch sử, node "Viết lại (Qwen)", nhánh fallback |
| `helm/observability/…` | Job Prometheus `rewriter` (key đọc từ Secret `rewriter-metrics`), hàng panel "Viết lại câu hỏi" |
| `tests/` | `test_rewriter_gate` (MLflow + llama.cpp giả), `test_rewrite` (prompt khớp n8n, feedback), `test_n8n.js` (rẽ nhánh, fallback), `test_all` (metrics) |
| `README.md` | Mục mới "Model viết lại câu hỏi: vòng đời" |

**Bên ngoài repo (làm tay một lần):**
- Secret `legal-rag-secrets` thêm `REWRITER_API_KEY`; namespace `observability` thêm Secret `rewriter-metrics` (key `api-key`, cùng giá trị).
- Cụm k3s ≥ 1.29 (Job gate dùng native sidecar: initContainer `restartPolicy: Always`).
- Route Coolify `rewriter.oci.lexsy.pro.vn` → `http://10.0.0.47:30086`.
- n8n: credential OpenAI mới (Base URL rewriter, key ở trên), import các node đã sửa.

## 7. Tài nguyên trên node (2 vCPU / ~12 GB)

| Pod | requests | limits |
|---|---|---|
| API (hiện tại) | 500m / 3 Gi | 2 / 4 Gi |
| **rewriter (mới)** | **500m / 1,5 Gi** | **2 / 2 Gi** |
| Observability (hiện tại) | ~150m / ~700 Mi | — |

Rolling update cần chỗ cho 2 pod cùng lúc. Rewriter dùng `strategy: Recreate` để tiết kiệm CPU: lúc đổi phiên bản
Qwen mất vài giây, n8n tự chuyển sang API, người dùng không thấy lỗi.

## 8. Hạn chế (ghi trong báo cáo)

- Qwen **chỉ xử lý câu hỏi lượt 1**. Câu hỏi tiếp vẫn cần LLM lớn vì không có dữ liệu hội thoại để train và đo.
  Hướng phát triển: tích luỹ hội thoại thật từ log Loki, gán nhãn, rồi train tiếp.
- Đánh giá đo **chất lượng tìm Điều** (nDCG@10), không đo chất lượng câu trả lời cuối.
- Nhãn golden là silver label tự sinh: số đo dùng để **so sánh phiên bản**, không phải độ chính xác tuyệt đối.
- Độ trễ trên CPU cụm đo được p95 = 10,9 s; gate chặn nếu p95 vượt 15 s (= timeout node Qwen trong n8n).
- MLflow không truy cập được lúc deploy: bước `check` **chặn** deploy (không có bằng chứng model đã đạt cổng offline thì không
  phát hành; smoke test không đo chất lượng). Khẩn cấp: `rewriter.gate.allowUnverified=true` cho qua, Job ghi cảnh báo.

## 9. Kịch bản demo vòng đời

1. Kaggle: chạy `legal_rag_rewrite` với `REWRITER_VERSION = 1`, `PUBLISH = True`, xem loss, checkpoint, report trong MLflow.
2. MLflow: model `legal-rag-rewriter` v1, alias `candidate`.
3. Sửa `rewriter.version: v1`, push. Jenkins chạy gate (log trong stage Deploy), alias chuyển `champion`.
4. Hỏi một câu trên web: span `/ask` trong Jaeger có `rewrite.source=qwen`, Grafana tăng `source=qwen`.
5. Hỏi tiếp câu thứ hai: đi API (`source=api`).
6. Tắt pod rewriter (Headlamp): câu hỏi vẫn được trả lời, panel "lượt 1 chuyển sang API" tăng.
7. Bấm 👎 → `mlops.feedback export-titles` → sửa tiêu đề → train v2 → gate → deploy hoặc bị chặn.
