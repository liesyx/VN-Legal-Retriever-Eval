"""Kiểm tra mlops/rewrite.py (không cần GPU, mạng hay API thật):
    python -m tests.test_rewrite
"""
import json
import pathlib
import re
import tempfile

import numpy as np
import pandas as pd

from mlops import rewrite as rw

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_prompt_matches_n8n():
    """Prompt gửi API phải đúng từng chữ với node "Viết lại câu hỏi" của n8n (nhánh không có lịch sử)."""
    node = json.loads((ROOT / "n8n/legal-ask.nodes.json").read_text(encoding="utf-8"))["nodes"]["Viết lại câu hỏi"]["text"]
    lit = re.match(r'=\{\{ (".*?(?<!\\)") \+ ', node, re.S).group(1)
    assert json.loads(lit) == rw.N8N_PROMPT, "prompt n8n đã đổi -> cập nhật mlops/rewrite.N8N_PROMPT"
    assert "'\\n\\n=====\\n\\n'" in node and "'CÂU HỎI MỚI:\\n' + $json.question" in node
    assert rw.n8n_prompt(" Hỏi gì? ").endswith("\n\n=====\n\nCÂU HỎI MỚI:\nHỏi gì?")


def test_prompt_matches_n8n_qwen():
    """Node "Viết lại (Qwen)" phải gửi đúng prompt lúc train (sft_prompt), nếu không model fine-tune nhận đầu vào lạ."""
    node = json.loads((ROOT / "n8n/legal-ask.nodes.json").read_text(encoding="utf-8"))["nodes"]["Viết lại (Qwen)"]["text"]
    lit = re.match(r'=\{\{ (".*?(?<!\\)") \+ ', node, re.S).group(1)
    assert json.loads(lit) == rw.SFT_INSTRUCTION.format(question=""), "prompt Qwen trong n8n khác SFT_INSTRUCTION"
    assert "lastIndexOf(' ')" in node and str(rw.MAX_INPUT_CHARS) in node and "' …'" in node      # = rw.clip


def test_feedback_pairs():
    """Câu 👎 lượt 1 đã sửa tiêu đề -> vào train; câu đã ghép vào bộ câu hỏi chuẩn (golden_v2) thì không."""
    import pandas as pd
    import tempfile
    from pathlib import Path
    qa = pd.DataFrame({"item_id": ["1", "2", "3"], "title": ["Thủ tục ly hôn đơn phương theo Luật Hôn nhân và gia đình 2014"] * 3,
                       "question_text": [f"Tôi muốn ly hôn mà chồng không đồng ý thì làm sao hả luật sư {i}?" for i in range(3)]})
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "feedback_titles_v2.jsonl"
        rw.write_jsonl([{"item_id": "fb-a", "question": "Hàng xóm xây nhà lấn sang đất nhà tôi hơn nửa mét, tôi phải làm gì?",
                         "title": "Xây nhà", "target": "Xử lý tranh chấp đất do hàng xóm xây lấn"},
                        {"item_id": "fb-b", "question": "Công ty nợ lương ba tháng rồi không trả thì tôi kiện ở đâu được?",
                         "title": "", "target": ""},                                     # chưa sửa -> bỏ
                        {"item_id": "fb-c", "question": "Câu này đã vào bộ câu hỏi chuẩn golden v2 rồi nên không train",
                         "title": "x", "target": "Câu hỏi đã nằm trong bộ chuẩn"}], f)
        extra = rw.read_feedback_titles([f])
        assert [e["item_id"] for e in extra] == ["fb-a", "fb-c"]
        train, val, st = rw.build_pairs(qa, [], ["Câu này đã vào bộ câu hỏi chuẩn golden v2 rồi nên không train"],
                                        val_frac=0.0, extra=extra)
    assert "fb-a" in set(train.item_id) and "fb-c" not in set(train.item_id), train
    assert train.set_index("item_id").target["fb-a"] == "Xử lý tranh chấp đất do hàng xóm xây lấn"
    assert st["feedback_rows"] == 2 and st["feedback_used"] == 1, st


def test_parse_rewrite():
    ok = "Câu hỏi đầy đủ: -\nTiêu đề: Đòi lại quyền sử dụng đất đã tặng cho con"
    assert rw.parse_rewrite(ok) == "Đòi lại quyền sử dụng đất đã tặng cho con"
    assert rw.parse_rewrite('Tiêu đề: "Điều kiện đăng ký thường trú."') == "Điều kiện đăng ký thường trú"
    assert rw.parse_rewrite("tiêu đề:   Thủ tục ly hôn đơn phương  ") == "Thủ tục ly hôn đơn phương"
    assert rw.parse_rewrite("Tiêu đề: Ly hôn") == ""                          # < 3 từ
    assert rw.parse_rewrite("Tiêu đề: " + "từ " * 31) == ""                   # > 30 từ
    assert rw.parse_rewrite("Câu hỏi đầy đủ: -") == ""                        # thiếu dòng tiêu đề
    assert rw.parse_rewrite("Mức cấp dưỡng nuôi con sau ly hôn\nthừa") == "Mức cấp dưỡng nuôi con sau ly hôn"
    assert rw.parse_rewrite("") == "" and rw.parse_rewrite(None) == ""
    assert rw.parse_rewrite("Tiêu đề: Con mới 2 tuổi được cha mẹ nhận赡养") == ""   # Qwen chêm chữ Hán


def test_compose_query():
    assert rw.compose_query("Câu hỏi gốc?", "Tiêu đề ngắn gọn đây") == "Tiêu đề ngắn gọn đây. Câu hỏi gốc?"
    assert rw.compose_query("Câu hỏi gốc?", "") == "Câu hỏi gốc?"
    assert rw.compose_query("Câu hỏi gốc?", None) == "Câu hỏi gốc?"


def test_clean_title():
    c = rw.clean_title
    assert c("Thời giờ làm việc theo quy định của Bộ luật Lao động năm 2012?") == "Thời giờ làm việc"
    assert c("Mức phạt khi không đội mũ bảo hiểm theo Nghị định 100/2019/NĐ-CP") == "Mức phạt khi không đội mũ bảo hiểm"
    assert c("Quy định của Luật Đất đai năm 2013 về thu hồi đất") == "Quy định của Luật Đất đai về thu hồi đất"
    assert c("Điều kiện kết hôn (sửa đổi năm 2014) của công dân") == "Điều kiện kết hôn của công dân"
    assert c("“Tổ chức trọng tài nước ngoài thành lập chi nhánh tại Việt Nam cần điều kiện gì?”") == \
        "Tổ chức trọng tài nước ngoài thành lập chi nhánh tại Việt Nam cần điều kiện gì"
    assert c("Thủ tục ly hôn, theo pháp luật hiện hành") == "Thủ tục ly hôn"
    assert c("Căn cứ Luật Hôn nhân và gia đình năm 2014") == ""               # chỉ có tên luật -> bỏ cặp này
    assert c("") == "" and c(None) == ""
    assert c("Tạm trú") == ""                                                 # < 3 từ


def test_similarity_and_pairs():
    refs = ["Tôi muốn hỏi thủ tục ly hôn đơn phương cần những giấy tờ gì?",
            "Công ty nợ lương 3 tháng thì người lao động phải làm gì?"]
    s, j = rw.max_similarity(["Tôi muốn hỏi thủ tục ly hôn đơn phương cần những giấy tờ gì ạ?",
                              "Đăng ký thường trú cho con mới sinh ở đâu?"], refs)
    assert s[0] > 0.9 and j[0] == 0 and s[1] < 0.3, (s, j)

    qa = pd.DataFrame({
        "item_id": [1, 2, 3, 4, 5, 6, 7],
        "question_text": [
            refs[0],                                                             # trong bộ chuẩn (theo id)
            "Tôi muốn hỏi thủ tục ly hôn đơn phương cần những giấy tờ gì ạ?",     # gần trùng câu chuẩn
            "Ngắn quá",                                                          # < 20 ký tự
            "Đăng ký thường trú cho con mới sinh thì làm ở đâu và cần giấy tờ gì?",
            "Đăng ký thường trú cho con mới sinh thì làm ở đâu và cần giấy tờ gì?",  # trùng câu 4
            "Hợp đồng thuê nhà không công chứng có hiệu lực không, xin cho biết?",
            "Bố mẹ đã tặng cho con đất, nay muốn đòi lại có được không vậy?"],
        "title": ["Thủ tục ly hôn đơn phương", "Thủ tục ly hôn đơn phương", "Tạm trú tạm vắng ở đâu",
                  "Đăng ký thường trú cho trẻ mới sinh", "Đăng ký thường trú cho trẻ mới sinh",
                  "Hiệu lực hợp đồng thuê nhà theo Bộ luật Dân sự năm 2015", "Theo Luật Đất đai 2013"],
    })
    tr, va, st = rw.build_pairs(qa, exclude_ids=["1"], ref_questions=refs, val_frac=0.0)
    assert st["after_exclude_golden"] == 6 and st["after_min_chars"] == 5 and st["near_duplicates_removed"] == 1, st
    assert va.empty and sorted(tr.item_id) == ["4", "6"], tr
    assert tr.set_index("item_id").target["6"] == "Hiệu lực hợp đồng thuê nhà"
    assert not set(tr.item_id) & {"1"}
    tr2, va2, _ = rw.build_pairs(qa, ["1"], refs, val_frac=0.5, seed=3)
    assert len(tr2) + len(va2) == 2 and not set(tr2.item_id) & set(va2.item_id)


class FakeTok:
    eos_token_id = 0
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "<u>" + msgs[0]["content"] + "</u><a>"
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) % 1000 + 1 for ch in text]}


def test_tokenize_sft():
    tok = FakeTok()
    ex = rw.tokenize_sft(tok, "Câu hỏi về đất đai", "Tranh chấp đất đai")
    n_a = len("Tiêu đề: Tranh chấp đất đai") + 1
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])
    assert ex["labels"][-n_a:] == ex["input_ids"][-n_a:] and ex["labels"][-1] == 0
    assert all(l == -100 for l in ex["labels"][:-n_a])
    long = rw.tokenize_sft(tok, "x " * 3000, "Tranh chấp đất đai", max_len=200)
    assert len(long["input_ids"]) == 200 and long["labels"][-n_a:] == long["input_ids"][-n_a:]
    m = rw.sft_example("Q dài?", "T")["messages"]
    assert m[0]["role"] == "user" and "Câu hỏi: Q dài?" in m[0]["content"] and m[1]["content"] == "Tiêu đề: T"
    assert len(rw.clip("a " * 5000)) <= rw.MAX_INPUT_CHARS + 2


def test_rewrite_all_cache():
    calls = []
    def fn(q):
        calls.append(q)
        if "lỗi" in q:
            return {"raw": "", "rewrite": "", "seconds": 0.0, "tokens_in": 0, "tokens_out": 0, "error": "x"}
        return {"raw": "Tiêu đề: " + q, "rewrite": q, "seconds": 0.1, "tokens_in": 10, "tokens_out": 5}
    items = [{"item_id": "a", "query": "một hai ba"}, {"item_id": "b", "query": "có lỗi ở đây"}]
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "c.jsonl"
        r1 = rw.rewrite_all(items, fn, p, source="api", workers=2)
        assert r1["a"]["rewrite"] == "một hai ba" and "error" in r1["b"] and len(calls) == 2
        r2 = rw.rewrite_all(items, fn, p, source="api", workers=2)       # a lấy từ cache, b gọi lại
        assert len(calls) == 3 and r2["a"]["seconds"] == 0.1
        rw.rewrite_all(items[:1], fn, p, source="ft", workers=1)         # nguồn khác không dùng chung cache
        assert len(calls) == 4
        st = rw.rewrite_stats(r2, price_in=1.0, price_out=2.0)
        assert st["n"] == 2 and st["coverage"] == 0.5 and st["errors"] == 1 and st["tokens_in"] == 10
        assert st["usd_total"] == round((10 * 1 + 5 * 2) / 1e6, 4)


def test_variants_and_compare():
    items = [{"item_id": str(i), "lv_name": "x", "title": "", "query": f"câu {i}?", "gold": ["k"]} for i in range(4)]
    v0 = rw.variant_items(items, None)
    assert [v["query"] for v in v0] == [it["query"] for it in items] and all(v["rw"] == "" for v in v0)
    v1 = rw.variant_items(items, {"0": "tiêu đề số không", "2": ""})
    assert v1[0]["query"] == "tiêu đề số không. câu 0?" and v1[0]["question"] == "câu 0?" and v1[1]["query"] == "câu 1?"
    assert items[0]["query"] == "câu 0?"                                    # không sửa bộ gốc

    rng = np.random.default_rng(0)
    base = rng.random(300)
    rows = {"orig": [{"item_id": str(i), "ndcg@10": base[i]} for i in range(300)],
            "same": [{"item_id": str(i), "ndcg@10": base[i]} for i in range(300)],
            "better": [{"item_id": str(i), "ndcg@10": min(1, base[i] + 0.1)} for i in range(300)]}
    out = {(r["a"], r["b"]): r for r in rw.compare(rows, [("same", "orig"), ("better", "orig")])}
    assert out[("same", "orig")]["p"] == 1.0 and not out[("same", "orig")]["significant"]
    b = out[("better", "orig")]
    assert b["diff"] > 0.05 and b["ci_low"] > 0 and b["significant"] and b["losses"] == 0 and b["p_holm"] >= b["p"]


def test_cli_with_fake_api():
    """python -m mlops.rewrite api: gọi song song một API OpenAI-compatible giả, đọc key từ .env, ghi cache, sai key thì báo lỗi."""
    import gzip
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body))
            if self.headers["Authorization"] != "Bearer good":
                self.send_response(401); self.end_headers(); return
            q = body["messages"][0]["content"].rsplit("CÂU HỎI MỚI:\n", 1)[1]
            out = {"choices": [{"message": {"content": f"Câu hỏi đầy đủ: -\nTiêu đề: Vấn đề pháp lý của {q}"}}],
                   "usage": {"prompt_tokens": 900, "completion_tokens": 20}}
            data = json.dumps(out, ensure_ascii=False).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    keys = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
    old = {k: os.environ.pop(k, None) for k in keys}
    try:
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            with gzip.open(d / "g.jsonl.gz", "wt", encoding="utf-8") as f:
                for i in range(6):
                    f.write(json.dumps({"item_id": i, "split": "dev" if i < 2 else "test", "lv_name": "x", "title": "t",
                                        "query": f"câu số {i}", "gold": ["k"]}, ensure_ascii=False) + "\n")
            (d / ".env").write_text(f"LLM_BASE_URL=http://127.0.0.1:{srv.server_port}/v1/\nLLM_API_KEY='good'\n"
                                    "LLM_MODEL=fake-model\n", encoding="utf-8")
            out = d / "rw.jsonl"
            assert rw.main(["api", "--golden", str(d / "g.jsonl.gz"), "--out", str(out), "--env", str(d / ".env"), "--workers", "4"]) == 0
            recs = rw.read_jsonl(out)
            assert len(recs) == 6 and {r["source"] for r in recs} == {"api_fake-model"}
            assert {r["rewrite"] for r in recs} == {f"Vấn đề pháp lý của câu số {i}" for i in range(6)}
            path, auth, body = seen[0]
            assert path == "/v1/chat/completions" and body["model"] == "fake-model" and body["temperature"] == 0.0
            assert body["messages"][0]["content"].startswith(rw.N8N_PROMPT) and len(body["messages"]) == 1
            n = len(seen)
            assert rw.main(["api", "--golden", str(d / "g.jsonl.gz"), "--out", str(out), "--env", str(d / ".env")]) == 0
            assert len(seen) == n                                                # đủ trong cache: không gọi lại
            for k in keys:
                os.environ.pop(k, None)
            os.environ["LLM_API_KEY"] = "bad"                                    # biến môi trường thắng .env
            out2 = d / "rw2.jsonl"
            assert rw.main(["api", "--golden", str(d / "g.jsonl.gz"), "--out", str(out2), "--env", str(d / ".env"),
                            "--split", "dev"]) == 1
            assert rw.read_jsonl(out2) == [] and len(seen) == n + 2              # 401: không thử lại, không cache
    finally:
        srv.shutdown()
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print("✓", t.__name__)
    print(f"{len(tests)} kiểm tra đạt")


if __name__ == "__main__":
    main()
