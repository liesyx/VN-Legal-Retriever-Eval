"""Thí nghiệm viết lại câu hỏi: LLM nhỏ fine-tune (LoRA) so với gọi API (DeepSeek/GPT) và với câu hỏi gốc.

Bước "Viết lại câu hỏi" của n8n gọi LLM để lấy một câu ngắn ("Tiêu đề: ..."), rồi gửi API /search:
    question     = (tiêu đề + ". " nếu có) + câu hỏi gốc      -> nhánh dense + BM25
    rerank_query = tiêu đề (3–30 từ, không đạt thì để trống)   -> reranker (trống -> main_question)
Module này giữ đúng quy tắc đó (parse_rewrite, compose_query) để số đo khớp với lúc triển khai.

Dữ liệu huấn luyện lấy từ chính bộ hỏi đáp (tmquan/pbgdpl-vn-legal-qna): question_text -> title (tiêu đề do biên tập
viên cổng Bộ Tư pháp viết). Không lấy câu nào có trong bộ câu hỏi chuẩn (cả dev lẫn test) và không lấy câu gần trùng
với chúng, để điểm trên test không bị rò rỉ. Tiêu đề được làm sạch: bỏ tên/số hiệu/năm của văn bản luật (biên tập viên
viết sau khi đọc câu trả lời; giữ lại thì model học đoán tên luật, dễ đoán ra luật đã hết hiệu lực).

Không đổi index, không đổi 8 phương pháp của benchmark: chỉ đổi ĐẦU VÀO của bộ tìm đang triển khai.
Notebook chạy: kaggle/legal_rag_rewrite.ipynb.
"""
from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

log = logging.getLogger("legal_rag.rewrite")

MIN_WORDS, MAX_WORDS = 3, 30            # = node "Câu hỏi ngắn" của n8n
MAX_INPUT_CHARS = 2000                  # câu hỏi dài hơn bị cắt khi đưa vào LLM (bộ tìm vẫn nhận nguyên câu)

# ---------- prompt ----------
# Prompt của node "Viết lại câu hỏi" (n8n/legal-ask.nodes.json), nhánh không có lịch sử hội thoại.
# Proxy OpenAI-compatible bỏ qua system message nên toàn bộ hướng dẫn nằm trong tin nhắn user, như n8n.
N8N_PROMPT = (
    "Bạn giúp hệ thống tra cứu văn bản luật Việt Nam hiểu câu hỏi của người dân. Có thể kèm LỊCH SỬ HỘI THOẠI "
    "(các lượt hỏi trước) và luôn có CÂU HỎI MỚI.\n\n"
    "Trả về ĐÚNG 2 dòng, không thêm gì khác:\nCâu hỏi đầy đủ: <...>\nTiêu đề: <...>\n\n"
    "Dòng \"Câu hỏi đầy đủ\":\n"
    "- Không có lịch sử hội thoại: ghi đúng một dấu gạch ngang \"-\".\n"
    "- Có lịch sử và câu hỏi mới là câu hỏi tiếp (dùng \"thế\", \"vậy\", \"còn\", \"trường hợp đó\", \"nếu vậy\", "
    "hỏi tiếp về cùng sự việc...): viết lại thành MỘT câu hỏi tự đứng được, ghép đủ tình tiết pháp lý cần thiết từ "
    "các lượt trước (ai với ai, tài sản gì, đã xảy ra gì) và điều mới được hỏi. Tối đa khoảng 80 từ. Không thêm tình "
    "tiết người hỏi chưa nói. Không trả lời câu hỏi.\n"
    "- Có lịch sử nhưng câu hỏi mới là chuyện khác hẳn: chép lại nguyên câu hỏi mới.\n\n"
    "Dòng \"Tiêu đề\": 5–15 từ, một dòng, không dấu chấm cuối; nêu vấn đề pháp lý chính của câu hỏi đầy đủ (hoặc của "
    "câu hỏi mới nếu không có lịch sử) bằng thuật ngữ pháp lý (vd. \"đăng ký thường trú\" thay vì \"nhập hộ khẩu\"); "
    "bỏ tên người, số tiền, ngày tháng.\n\n"
    "Ví dụ 1 (không có lịch sử):\n"
    "CÂU HỎI MỚI: Năm 2010 bố mẹ tôi cho vợ chồng tôi mảnh đất, đã sang tên sổ đỏ. Nay bố mẹ muốn đòi lại để chia "
    "cho em tôi. Có được không?\nCâu hỏi đầy đủ: -\nTiêu đề: Đòi lại quyền sử dụng đất đã tặng cho con\n\n"
    "Ví dụ 2 (câu hỏi tiếp):\nLỊCH SỬ HỘI THOẠI:\nLượt 1\n"
    "Người hỏi: Bố mẹ đã sang tên đất cho tôi, nay đòi lại để chia cho em tôi được không?\n"
    "Trợ lý: Không, nếu việc tặng cho hợp pháp và đã đăng ký thì quyền sử dụng đất đã thuộc về bạn...\n"
    "CÂU HỎI MỚI: Thế nếu lúc cho có điều kiện là tôi phải nuôi bố mẹ mà tôi không làm thì sao?\n"
    "Câu hỏi đầy đủ: Bố mẹ tặng cho con quyền sử dụng đất kèm điều kiện con phải phụng dưỡng, con không thực hiện "
    "điều kiện thì bố mẹ có đòi lại được đất không?\n"
    "Tiêu đề: Đòi lại đất tặng cho có điều kiện khi con không phụng dưỡng\n\n"
    "Ví dụ 3 (câu hỏi tiếp):\nLỊCH SỬ HỘI THOẠI:\nLượt 1\n"
    "Người hỏi: Vợ chồng ly hôn, con mới 2 tuổi thì ai được nuôi?\n"
    "Trợ lý: Con dưới 36 tháng tuổi về nguyên tắc được giao cho mẹ trực tiếp nuôi...\n"
    "CÂU HỎI MỚI: Còn người không nuôi thì phải cấp dưỡng bao nhiêu?\n"
    "Câu hỏi đầy đủ: Sau khi ly hôn, người không trực tiếp nuôi con 2 tuổi phải cấp dưỡng cho con như thế nào và "
    "mức cấp dưỡng được xác định ra sao?\nTiêu đề: Nghĩa vụ và mức cấp dưỡng nuôi con sau ly hôn"
)

# Hướng dẫn ngắn cho model nhỏ: không cần ví dụ (đã học từ dữ liệu), đầu ra cùng dạng "Tiêu đề: ..." để dùng chung parser.
SFT_INSTRUCTION = ("Viết tiêu đề 5–15 từ nêu vấn đề pháp lý chính của câu hỏi sau, dùng thuật ngữ pháp lý; "
                   "bỏ tên người, số tiền, ngày tháng; không nêu tên, số hiệu hay năm của văn bản luật.\n\n"
                   "Câu hỏi: {question}")


def clip(question: str, limit: int = MAX_INPUT_CHARS) -> str:
    q = re.sub(r"\s+", " ", str(question or "")).strip()
    return q if len(q) <= limit else q[:limit].rsplit(" ", 1)[0] + " …"


def n8n_prompt(question: str) -> str:
    """Đúng chuỗi n8n gửi cho LLM khi không có lịch sử hội thoại."""
    return N8N_PROMPT + "\n\n=====\n\n" + "CÂU HỎI MỚI:\n" + str(question or "").strip()


def sft_prompt(question: str) -> str:
    return SFT_INSTRUCTION.format(question=clip(question))


# ---------- đọc đầu ra LLM (giống node "Câu hỏi ngắn" của n8n) ----------
_TITLE = re.compile(r"Tiêu đề:\s*(.+)", re.I)
_TRIM = re.compile(r"^[\"'“”\s]+|[\"'“”.\s]+$")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")   # Qwen đôi khi chêm chữ Hán/kana/Hangul


def parse_rewrite(text: str) -> str:
    """Đầu ra LLM -> câu ngắn cho bộ tìm; "" nếu không đọc được, ngoài 3–30 từ hoặc lẫn chữ Hán/kana/Hangul (khi đó API dùng main_question)."""
    raw = str(text or "").strip()
    m = _TITLE.search(raw)
    t = m.group(1) if m else ("" if "Câu hỏi đầy đủ" in raw else raw.split("\n")[0])
    t = _TRIM.sub("", t.strip())
    n = len(t.split())
    return t if MIN_WORDS <= n <= MAX_WORDS and not _CJK.search(t) else ""


def compose_query(question: str, rewrite: str | None) -> str:
    """Chuỗi n8n gửi vào trường question của API /search."""
    return (f"{rewrite}. " if rewrite else "") + question


# ---------- làm sạch tiêu đề của biên tập viên ----------
_LAW = r"(?:bộ\s+luật|luật|nghị\s+định|thông\s+tư(?:\s+liên\s+tịch)?|quyết\s+định|pháp\s+lệnh|nghị\s+quyết|hiến\s+pháp|chỉ\s+thị)"
_YEAR = r"(?:19|20)\d{2}"
_CLEAN = [
    # "... theo quy định của Bộ luật Lao động năm 2012" / "... căn cứ Nghị định 145/2020/NĐ-CP" -> bỏ cả mệnh đề
    (re.compile(r"[,;]?\s*\b(?:theo|căn\s+cứ(?:\s+vào)?|tại|trong)\s+(?:(?:các\s+|những\s+)?quy\s+định\s+(?:của|tại|trong)\s+)?"
                r"(?:pháp\s+luật\s+hiện\s+hành|" + _LAW + r"\b[^,;?]*)", re.I), ""),
    (re.compile(r"\([^()]*" + _YEAR + r"[^()]*\)"), ""),                                  # (sửa đổi, bổ sung năm 2014)
    (re.compile(r"\b(?:số\s+)?\d+/\d{4}/[\w\-]+", re.I), ""),                              # 145/2020/NĐ-CP
    (re.compile(r"(" + _LAW + r"\b[^,;?]{0,60}?)\s+(?:năm\s+)?" + _YEAR + r"\b", re.I), r"\1"),   # Luật Đất đai năm 2013
    (re.compile(r"\bnăm\s+" + _YEAR + r"\b", re.I), ""),
]
_DANGLING = re.compile(r"(?:\s+|^)(?:theo|của|tại|trong|và|về|với|quy\s+định|hiện\s+hành)$", re.I)


def clean_title(title: str) -> str:
    """Tiêu đề biên tập viên -> nhãn huấn luyện: bỏ tên/số hiệu/năm văn bản luật, bỏ ngoặc kép và dấu câu cuối."""
    t = unicodedata.normalize("NFC", str(title or ""))
    t = re.sub(r"\s+", " ", t).strip()
    for rx, rep in _CLEAN:
        t = rx.sub(rep, t)
    t = re.sub(r"\s+([,;:?.!])", r"\1", re.sub(r"\s+", " ", t)).strip()
    prev = None
    while prev != t:
        prev = t
        t = t.strip(" \t\"'“”‘’,;:-–—?.!…")
        t = _DANGLING.sub("", t).strip()
    return t if MIN_WORDS <= len(t.split()) <= MAX_WORDS else ""


# ---------- câu gần trùng (chống rò rỉ test vào dữ liệu huấn luyện) ----------
def _feats(text: str) -> dict:
    s = re.findall(r"\w+", unicodedata.normalize("NFC", str(text or "")).lower())
    f = defaultdict(float)
    for w in s:
        f[w] += 1.0
    for a, b in zip(s, s[1:]):
        f[a + " " + b] += 1.0
    n = np.sqrt(sum(v * v for v in f.values())) or 1.0
    return {k: v / n for k, v in f.items()}


def max_similarity(texts: list[str], refs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Cosine (tần suất âm tiết + bigram) của mỗi text với ref gần nhất -> (điểm, chỉ số ref). Không cần sklearn/GPU."""
    inv = defaultdict(list)
    for j, r in enumerate(refs):
        for k, v in _feats(r).items():
            inv[k].append((j, v))
    best, arg = np.zeros(len(texts)), np.full(len(texts), -1)
    for i, t in enumerate(texts):
        acc = defaultdict(float)
        for k, v in _feats(t).items():
            for j, w in inv.get(k, ()):
                acc[j] += v * w
        if acc:
            j = max(acc, key=acc.get)
            best[i], arg[i] = acc[j], j
    return best, arg


# ---------- dữ liệu huấn luyện ----------
def read_feedback_titles(paths: Iterable) -> list[dict]:
    """File do `python -m mlops.feedback export-titles` xuất ra, người vận hành đã điền "target" (tiêu đề đúng).
    -> [{item_id, question, target}] chỉ những dòng đã điền; trùng câu hỏi thì lấy dòng sau cùng."""
    out = {}
    for p in paths:
        for r in read_jsonl(p):
            q = re.sub(r"\s+", " ", str(r.get("question") or "")).strip()
            t = str(r.get("target") or "").strip()
            if q and t:
                out[q] = {"item_id": str(r.get("item_id") or f"fb-{len(out)}"), "question": q, "target": t}
    return list(out.values())


def build_pairs(qa, exclude_ids: Iterable, ref_questions: list[str], *, sim_threshold: float = 0.80,
                min_question_chars: int = 20, val_frac: float = 0.10, seed: int = 0,
                similarity: Callable[[list, list], tuple] | None = None, extra: list[dict] | None = None):
    """qa: DataFrame (item_id, question_text, title) của bộ hỏi đáp.
    exclude_ids: item_id của bộ câu hỏi chuẩn (dev + test) -> bỏ.
    ref_questions: câu hỏi của bộ câu hỏi chuẩn -> bỏ câu huấn luyện gần trùng (cosine >= sim_threshold).
    similarity: hàm (texts, refs) -> (điểm, chỉ số), mặc định max_similarity; notebook có thể truyền bản dùng embedding.
    extra: cặp từ phản hồi 👎 đã sửa tiêu đề (read_feedback_titles) -> luôn vào train, qua cùng bộ lọc (làm sạch tiêu
           đề, bỏ câu gần trùng bộ câu hỏi chuẩn: câu 👎 đã được ghép vào golden_v2 thì không được dùng để train).
    -> (train, val, stats); train/val là DataFrame (item_id, question, target)."""
    import pandas as pd
    ex = {str(i) for i in exclude_ids}
    d = qa[["item_id", "question_text", "title"]].copy()
    d["item_id"] = d.item_id.astype(str)
    d["question"] = d.question_text.fillna("").map(lambda s: re.sub(r"\s+", " ", str(s)).strip())
    st = {"rows": len(d)}
    d = d[~d.item_id.isin(ex)]
    st["after_exclude_golden"] = len(d)
    d = d[d.question.str.len() >= min_question_chars]
    st["after_min_chars"] = len(d)
    d["target"] = d.title.map(clean_title)
    d = d[d.target != ""]
    st["after_clean_title"] = len(d)
    d = d[d.target.str.lower() != d.question.str.lower()]
    d = d.drop_duplicates("question")
    st["after_dedup"] = len(d)
    sim, _ = (similarity or max_similarity)(d.question.tolist(), list(ref_questions))
    d = d.assign(max_sim_to_golden=np.round(sim, 4))
    st["near_duplicates_removed"] = int((sim >= sim_threshold).sum())
    d = d[sim < sim_threshold].reset_index(drop=True)
    is_val = np.random.default_rng(seed).random(len(d)) < val_frac
    cols = ["item_id", "question", "target", "max_sim_to_golden"]
    train, val = d.loc[~is_val, cols].reset_index(drop=True), d.loc[is_val, cols].reset_index(drop=True)
    if extra:
        e = pd.DataFrame(extra)
        e = e.assign(item_id=e.item_id.astype(str), target=e.target.map(clean_title))
        e = e[(e.target != "") & ~e.item_id.isin(ex) & (e.question.str.len() >= min_question_chars)]
        e = e[~e.question.isin(set(train.question) | set(val.question))]
        esim, _ = (similarity or max_similarity)(e.question.tolist(), list(ref_questions)) if len(e) else (np.zeros(0), None)
        e = e.assign(max_sim_to_golden=np.round(esim, 4))[esim < sim_threshold]
        st["feedback_rows"], st["feedback_used"] = len(extra), len(e)
        train = pd.concat([train, e[cols]], ignore_index=True)
    st.update(train=len(train), val=len(val), sim_threshold=sim_threshold)
    return train, val, st


def write_jsonl(rows: Iterable[dict], path) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def sft_example(question: str, target: str) -> dict:
    """Một mẫu dạng chat (prompt của user + đáp án của assistant)."""
    return {"messages": [{"role": "user", "content": sft_prompt(question)},
                         {"role": "assistant", "content": f"Tiêu đề: {target}"}]}


def tokenize_sft(tok, question: str, target: str, max_len: int = 768) -> dict:
    """Mã hoá một mẫu: chỉ tính loss trên phần đáp án (prompt -> nhãn -100). Cắt bớt câu hỏi nếu quá dài."""
    prompt = tok.apply_chat_template([{"role": "user", "content": sft_prompt(question)}],
                                     tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(f"Tiêu đề: {target}", add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    p = p[: max(0, max_len - len(a))]
    ids = p + a
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p) + a}


# ---------- gọi API OpenAI-compatible (DeepSeek / GPT), có cache ----------
def call_chat(question: str, *, base_url: str, api_key: str, model: str, prompt: Callable[[str], str] = n8n_prompt,
              temperature: float = 0.0, max_tokens: int = 200, timeout: float = 60.0, retries: int = 4) -> dict:
    """Một lần gọi /chat/completions (chỉ thư viện chuẩn: chạy được cả trên máy không có httpx)."""
    import urllib.error
    import urllib.request
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt(question)}],
                       "temperature": temperature, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                                          "User-Agent": "legal-rag-eval"})
    err = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.loads(r.read().decode("utf-8"))
            u = j.get("usage") or {}
            text = j["choices"][0]["message"].get("content") or ""
            return {"raw": text, "rewrite": parse_rewrite(text), "seconds": round(time.perf_counter() - t0, 3),
                    "tokens_in": int(u.get("prompt_tokens") or 0), "tokens_out": int(u.get("completion_tokens") or 0)}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code in (400, 401, 403, 404):          # sai key / sai model: thử lại cũng vô ích
                break
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, ValueError) as e:
            err = repr(e)
        time.sleep(min(30, 2 ** attempt))
    return {"raw": "", "rewrite": "", "seconds": 0.0, "tokens_in": 0, "tokens_out": 0, "error": str(err)}


def rewrite_all(items: list[dict], fn: Callable[[str], dict], cache_path, *, source: str, workers: int = 8) -> dict:
    """Viết lại mọi câu (item: item_id, query); kết quả ghi nối vào cache JSONL nên chạy lại không gọi API lần nữa.
    -> {item_id: bản ghi}. Câu lỗi (có "error") không được cache, lần sau gọi lại."""
    cache = {r["item_id"]: r for r in read_jsonl(cache_path) if r.get("source") == source and "error" not in r}
    todo = [it for it in items if it["item_id"] not in cache]
    log.info("%s: %d câu đã có trong cache, gọi thêm %d câu", source, len(items) - len(todo), len(todo))
    if todo:
        with ThreadPoolExecutor(workers) as ex, open(cache_path, "a", encoding="utf-8") as f:
            for it, r in zip(todo, ex.map(lambda it: fn(it["query"]), todo)):
                r = {"item_id": it["item_id"], "source": source, **r}
                if "error" not in r:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                cache[it["item_id"]] = r
    return {it["item_id"]: cache[it["item_id"]] for it in items}


# ---------- đánh giá ----------
def variant_items(items: list[dict], rewrites: dict | None) -> list[dict]:
    """Bộ câu hỏi chuẩn -> đầu vào cho mlops.evaluate.evaluate(..., rerank_field="rw").
    rewrites None = câu hỏi gốc (rw rỗng -> reranker dùng main_question, như API khi LLM lỗi)."""
    out = []
    for it in items:
        rw = (rewrites or {}).get(it["item_id"], "") or ""
        out.append({**it, "question": it["query"], "rw": rw, "query": compose_query(it["query"], rw)})
    return out


def paired_randomization(a, b, n: int = 10000, seed: int = 0) -> float:
    """= mlops.bench_lib.paired_randomization (chép lại để module không phải nạp BM25/sklearn)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if not d.size or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    null = np.abs((rng.choice([-1.0, 1.0], size=(n, d.size)) * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


def holm(pvals: dict) -> dict:
    """= mlops.bench_lib.holm."""
    items = sorted(pvals.items(), key=lambda x: x[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def compare(rows: dict, pairs: list[tuple[str, str]], metric: str = "ndcg@10", seed: int = 0) -> list[dict]:
    """rows: {tên biến thể: per-query rows của evaluate (cùng thứ tự câu)}. -> bảng so sánh từng cặp (A - B),
    p-value đảo dấu ghép cặp, khoảng tin cậy bootstrap 95% của chênh lệch, p hiệu chỉnh Holm, số câu thắng/thua."""
    from mlops.metrics import bootstrap_ci
    out, ps = [], {}
    for a, b in pairs:
        ia = {r["item_id"]: r[metric] for r in rows[a]}
        ib = {r["item_id"]: r[metric] for r in rows[b]}
        ids = [i for i in ia if i in ib]
        x, y = np.array([ia[i] for i in ids]), np.array([ib[i] for i in ids])
        d = x - y
        lo, hi = bootstrap_ci(d, seed=seed)
        p = paired_randomization(x, y, seed=seed)
        ps[(a, b)] = p
        out.append({"a": a, "b": b, "n": len(ids), f"{metric}_a": round(float(x.mean()), 4), f"{metric}_b": round(float(y.mean()), 4),
                    "diff": round(float(d.mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "p": round(p, 4),
                    "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum())})
    adj = holm(ps)
    for r in out:
        r["p_holm"] = round(adj[(r["a"], r["b"])], 4)
        r["significant"] = bool(r["p_holm"] < 0.05)
    return out


def rewrite_stats(records: dict, price_in: float | None = None, price_out: float | None = None) -> dict:
    """Thời gian / độ phủ / chi phí của một nguồn viết lại. price_*: USD cho 1 triệu token (None = không tính)."""
    r = list(records.values())
    if not r:
        return {}
    sec = np.array([x.get("seconds", 0.0) for x in r], float)
    tin = sum(int(x.get("tokens_in", 0)) for x in r)
    tout = sum(int(x.get("tokens_out", 0)) for x in r)
    s = {"n": len(r), "coverage": round(float(np.mean([bool(x.get("rewrite")) for x in r])), 4),
         "errors": int(sum("error" in x for x in r)),
         "latency_p50_s": round(float(np.percentile(sec, 50)), 3), "latency_p95_s": round(float(np.percentile(sec, 95)), 3),
         "avg_words": round(float(np.mean([len((x.get("rewrite") or "").split()) for x in r if x.get("rewrite")] or [0])), 2),
         "tokens_in": tin, "tokens_out": tout}
    if price_in is not None and price_out is not None:
        s["usd_total"] = round((tin * price_in + tout * price_out) / 1e6, 4)
        s["usd_per_1k_questions"] = round(s["usd_total"] / len(r) * 1000, 4)
    return s


# ---------- dòng lệnh: gọi API trước, song song, để notebook Kaggle không cần key ----------
def load_dotenv(path=".env"):
    """Đọc KEY=VALUE từ .env (đã nằm trong .gitignore) vào os.environ, không ghi đè biến đã có."""
    import os
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main(argv=None) -> int:
    """python -m mlops.rewrite api --golden golden_v1.jsonl.gz --out rewrites_api.jsonl [--workers 16]

    Đọc LLM_BASE_URL, LLM_API_KEY, LLM_MODEL từ biến môi trường hoặc file .env. Chạy lại thì chỉ gọi những câu còn
    thiếu hoặc lỗi. Upload file --out làm Input của notebook kaggle/legal_rag_rewrite.ipynb."""
    import argparse
    import os
    import sys
    from mlops import golden
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    p = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("api")
    a.add_argument("--golden", required=True, help="golden_vK.jsonl.gz (Output của notebook build) hoặc qrels.parquet")
    a.add_argument("--split", default="all", choices=["all", "dev", "test"])
    a.add_argument("--out", default="rewrites_api.jsonl")
    a.add_argument("--workers", type=int, default=16)
    a.add_argument("--limit", type=int, default=0, help="chỉ N câu đầu (chạy thử)")
    a.add_argument("--env", default=".env")
    args = p.parse_args(argv)
    load_dotenv(args.env)
    base, key, model = os.environ.get("LLM_BASE_URL"), os.environ.get("LLM_API_KEY"), os.environ.get("LLM_MODEL", "deepseek-v4-flash")
    if not (base and key):
        print("thiếu LLM_BASE_URL / LLM_API_KEY (đặt trong .env hoặc biến môi trường)")
        return 2
    items = golden.load(args.golden, None if args.split == "all" else args.split)
    if args.limit:
        items = items[: args.limit]
    t0 = time.time()
    recs = rewrite_all(items, lambda q: call_chat(q, base_url=base, api_key=key, model=model), args.out,
                       source=f"api_{model}", workers=args.workers)
    st = rewrite_stats(recs)
    print(json.dumps({"model": model, "minutes": round((time.time() - t0) / 60, 2), **st}, ensure_ascii=False, indent=1))
    errs = [r.get("error") for r in recs.values() if "error" in r]
    if errs:
        print(f"{len(errs)} câu lỗi (chạy lại lệnh để gọi lại), vd.: {errs[0]}")
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
