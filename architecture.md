# Architecture

Kiến trúc thực tế đã triển khai cho hệ thống multi-agent điều tra khiếu nại thương mại điện tử. Sơ đồ này khớp với code hiện tại (`src/pipeline.py` → `src/coordinator.py`), không phải bản gợi ý ở README mục 7.

## 1. Sơ đồ luồng

```mermaid
flowchart TD
    A["input/EC_xxx.json"] --> B["pipeline.py: vòng lặp từng case"]
    B --> C["coordinator.run_case(order_id)"]

    C --> D1["Customer Agent"]
    C --> D2["Order & Product Agent"]
    C --> D3["Payment Agent"]
    C --> D4["Delivery Agent"]
    D1 & D2 & D3 & D4 -. "chỉ nhận order_id, chạy độc lập\noutput ghi log, không dùng lại cho kết quả cuối" .-> T["trace.jsonl"]

    C --> E["Coordinator tự gọi lại\nsrc/tools/*.py (deterministic)"]
    E --> F["evidence_bundle:\nboolean facts + payment_reconciliation"]
    F --> G["Policy Agent\n(LLM thật, quyết định duy nhất)"]
    G -->|"primary_issue, confidence, rationale"| H["policy_rules.py\n(tra bảng, không LLM)"]
    H --> I["Assemble output JSON\ntheo README mục 6"]
    I --> J["Verifier\n(code thuần)"]
    J -->|"issues (không chặn ghi file)"| T
    J --> K["output/EC_xxx.json"]
```

## 2. Vai trò từng agent

| Agent | File | Vai trò | Model |
| --- | --- | --- | --- |
| Coordinator | `src/coordinator.py` | Nhận case, gọi 4 evidence agent, tự tính lại toàn bộ fact deterministic, gọi Policy Agent, gắn kết output cuối theo schema | không dùng LLM (pure code) |
| Customer Agent | `src/agents/customer_agent.py` | Xác định `customer_unique_id` và các order khác của cùng khách hàng | `llama-3.1-8b-instant` |
| Order & Product Agent | `src/agents/order_product_agent.py` | Kiểm tra trạng thái đơn, item, seller, product, category | `llama-3.1-8b-instant` |
| Payment Agent | `src/agents/payment_agent.py` | Liệt kê payment row, đối soát với item + freight | `llama-3.1-8b-instant` |
| Delivery Agent | `src/agents/delivery_agent.py` | Tính delivery variance và seller handoff variance | `llama-3.1-8b-instant` |
| Policy Agent | `src/agents/policy_agent.py` | Áp dụng `EC_POLICY_V2`, chọn 1 trong 6 `primary_issue` — **quyết định LLM duy nhất trong toàn hệ thống** | `llama-3.1-8b-instant` |
| Verifier | `src/verifier.py` | Kiểm tra limit mảng, enum, format evidence_id, đối chiếu ID với CSV gốc, null-handling trước khi ghi file | không dùng LLM (pure code) |

## 3. Quyền truy cập (tool access)

Mỗi agent chỉ được cấp đúng tool cần cho phạm vi việc của nó (định nghĩa trong `src/agents/schemas.py`), cộng với đúng một tool `submit_*` để kết thúc lượt:

| Agent | Tool đọc dữ liệu | Tool submit |
| --- | --- | --- |
| Customer Agent | `get_customer_context` (`src/tools/customer_tools.py`) | `submit_customer_evidence` |
| Order & Product Agent | `get_order_context` (`src/tools/order_tools.py`) | `submit_order_product_evidence` |
| Payment Agent | `get_payment_context` (`src/tools/payment_tools.py`) | `submit_payment_evidence` |
| Delivery Agent | `get_delivery_context` (`src/tools/delivery_tools.py`) | `submit_delivery_evidence` |
| Policy Agent | không có tool đọc dữ liệu — nhận `evidence_bundle` đã tổng hợp sẵn từ Coordinator | `submit_policy_decision` |
| Coordinator | gọi trực tiếp mọi hàm deterministic trong `src/tools/*.py` (không qua LLM) | — |

Các tool `submit_*` chỉ nhận ID và boolean, không nhận số thập phân — mọi số tiền/giờ do Coordinator tự tính lại từ `src/tools/*.py` để tránh LLM chép sai số liệu.

## 4. Luồng handoff

1. **Coordinator → 4 evidence agent**: mỗi agent nhận `order_id` (không có ticket ID hay gói fact tích lũy từ agent trước — đây là điểm còn hạn chế so với thiết kế handoff lý tưởng). Mỗi agent gọi đúng 1 tool đọc dữ liệu rồi submit evidence; toàn bộ được ghi vào `trace.jsonl` nhưng **không được Coordinator dùng lại** cho output cuối.
2. **Coordinator tự tính lại (deterministic)**: gọi lại chính các hàm tool trong `src/tools/*.py` (cùng nguồn dữ liệu 4 agent trên đã dùng) để có fact đáng tin cậy tuyệt đối — loại bỏ rủi ro LLM đọc/chép sai số.
3. **Coordinator → Policy Agent**: đóng gói `evidence_bundle` (toàn bộ boolean fact + `payment_reconciliation`) gửi cho Policy Agent. Đây là bước handoff thật duy nhất mang gói fact có cấu trúc.
4. **Policy Agent → policy_rules.py**: Policy Agent chỉ trả về `primary_issue` + `confidence` + `rationale`. Mọi hệ quả (refund, root cause, responsible party, action list, thứ tự secondary issue) là tra bảng cố định trong `src/policy_rules.py`, đã được README mục 4 quy định 1:1.
5. **Coordinator → Verifier**: output hoàn chỉnh được Verifier kiểm tra (limit mảng, enum, format evidence_id, tồn tại trong CSV, null-handling) trước khi ghi ra `output/EC_xxx.json`. Verifier không dùng LLM và hiện chưa đối chiếu evidence 4 agent vs Coordinator (issue được biết, chưa triển khai).

## 5. Grounding

- `evidence_ids` chỉ gồm `order:`, `item:`, `payment:`, `seller:`, `policy:` dựng trực tiếp từ ID thật trong CSV (`src/coordinator.py`).
- Verifier có bước `_verify_entities_exist()` đối chiếu ngược `order_id`/`item_id`/`payment_id`/`seller_id` trong output với dữ liệu gốc `orders.csv`, `order_items.csv`, `order_payments.csv`, `sellers.csv`.
- `recommended_refund_brl` luôn bám theo `payment_reconciliation` (tính từ `order_payments.csv`/`order_items.csv`), không phải số LLM tự đưa ra.

## 6. Rate limiting

Mỗi Groq API key có trần 6000 token/phút. `src/agents/groq_utils.py` xoay vòng round-robin qua toàn bộ key cấu hình trong `.env` (`GROQ_API_KEY` + `fallback_1`..`fallback_5`) cho mỗi lượt gọi; khi một key bị 429 sẽ chuyển ngay sang key kế tiếp thay vì chờ, chỉ sleep theo header `retry-after` thật khi đã thử hết một vòng.
