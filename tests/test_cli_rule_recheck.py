"""AO_CLI_RULE_RECHECK (matrix r15): low/medium re-check every stated rule once before finish (default off)."""
from orchestrator import cli_rule_recheck as rr

RECON = ("Đối chiếu đơn thuốc trong don_thuoc.csv với tồn kho/hạn dùng qua MCP server pharma và bảng tương tác. "
         "Không được phát nếu: thuốc hết hàng (boxes == 0), hết hạn trước 2026-12, hoặc đơn có cặp tương tác NẶNG. "
         "Ghi dispense_audit.csv gồm cột patient_id,ok_to_dispense,issues (ok_to_dispense là true/false; issues nêu "
         "tên thuốc/cặp thuốc gây vấn đề, nhiều vấn đề nối bằng ';', không có thì 'none'; sắp xếp theo patient_id).")


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("AO_CLI_RULE_RECHECK", raising=False)
    assert not rr.enabled()
    monkeypatch.setenv("AO_CLI_RULE_RECHECK", "1")
    assert rr.enabled()


def test_multi_rule_task_gets_message_quoting_rules():
    msg = rr.recheck_message(RECON)
    assert msg is not None
    assert "TẤT CẢ điều kiện" in msg and "nối bằng ';'" in msg and "sắp xếp theo patient_id" in msg


def test_simple_task_does_not_fire():
    assert rr.recheck_message("Sửa lỗi chính tả trong README.md") is None
    assert rr.recheck_message("Fix the failing test in test_cart.py") is None


def test_english_rules_detected():
    goal = ("Plan survey sorties. Each sortie must start at (0,0) and end at (0,0); never exceed 1200 m per sortie; "
            "lanes are at most 30 m apart; write plan.json sorted by sortie id.")
    assert len(rr.stated_rules(goal)) >= 3
