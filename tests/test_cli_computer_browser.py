"""browser_action against a real Chromium and a local page (skipped where Playwright is not installed)."""
import http.server
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from orchestrator.cli_computer import run_browser_action
from orchestrator.cli_tools import ToolSessionState, dispatch_cli_tool, is_ssrf_blocked_url

ORDERS = """<!doctype html><meta charset=utf8><title>Tra don</title><h1>Tra cứu đơn hàng</h1>
<label for=ma>Mã đơn</label><input id=ma><button>Xoá</button><button id=tim>Tìm</button><div id=kq></div>
<input type=password value=bimat><select><option>Tất cả</option><option>Đã giao</option></select>
<a href="/two" target=_blank>Trang hai</a><a href="http://169.254.169.254/latest">Ra ngoài</a>
<button onclick="this.textContent=confirm('Chắc chưa?')?'đã đồng ý':'đã huỷ'">Huỷ đơn</button>
<script>
const D={A101:'Lan, đang giao',A102:'Minh, đã giao'};
document.querySelector('button').onclick=()=>{kq.textContent='BẤM NHẦM'};
tim.onclick=()=>{kq.textContent='Đang tải...';setTimeout(()=>{kq.textContent='Đơn '+ma.value+': '+(D[ma.value]||'không thấy')},1200)}
</script>"""


class _Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/never":
            time.sleep(20)
        body = (ORDERS if self.path == "/" else "<title>Hai</title><p>Đây là trang hai" if self.path == "/two" else
                "<a href='/never'>Máy chết</a>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def site():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/"
    srv.shutdown()


@pytest.fixture
def act(site, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AO_BROWSER_ALLOW_LOCALHOST", "1")
    st = ToolSessionState(repo=tmp_path, allow_computer=True)

    def run(**args):
        return run_browser_action(st, args, is_ssrf_blocked_url)
    run.state = st
    assert run(action="open", url=site)["ok"]
    yield run
    run(action="close")


def ref(view: dict, words: str) -> str:
    return next(e for e in view["elements"] if words in e).split()[0]


def test_the_answer_is_waited_for_not_the_loading_text(act):
    view = act(action="snapshot")
    act(action="fill", selector=ref(view, "Mã đơn"), text="A101")
    r = act(action="click", selector=ref(view, "Tìm"))
    assert "Đơn A101: Lan" in r["changed_text"] and "Đang tải" not in r["changed_text"]


def test_elements_without_id_are_hit_exactly(act):
    view = act(action="snapshot")
    assert "BẤM NHẦM" in act(action="click", selector=ref(view, '"Xoá"'))["changed_text"]


def test_many_moves_in_one_call_each_with_its_result(act):
    view = act(action="snapshot")
    box, find = ref(view, "Mã đơn"), ref(view, "Tìm")
    r = act(action="steps", steps=[{"action": "fill", "selector": box, "text": "A101"}, {"action": "click", "selector": find},
                                   {"action": "fill", "selector": box, "text": "A102"}, {"action": "click", "selector": find}])
    assert r["ok"] and "Lan" in r["steps"][1]["changed_text"] and "Minh" in r["steps"][3]["changed_text"]


def test_steps_stop_at_the_first_failure_and_show_the_page(act):
    r = act(action="steps", steps=[{"action": "click", "selector": "e999"}, {"action": "click", "text": "Xoá"}])
    assert not r["ok"] and len(r["steps"]) == 1 and "e999" in r["steps"][0]["error"]
    assert "BẤM NHẦM" not in r["text_preview"] and r["elements"]


def test_password_is_never_shown_and_select_works(act):
    view = act(action="snapshot")
    assert "bimat" not in str(view) and "value=(hidden)" in str(view["elements"])
    r = act(action="select", selector=ref(view, "select"), text="Đã giao")
    assert r["ok"] and 'value="Đã giao"' in str(r["changed_elements"])


def test_new_tab_is_followed(act):
    r = act(action="click", text="Trang hai")
    assert r["ok"] and r["new_tab"] and "trang hai" in r["text_preview"]


def test_a_link_cannot_lead_to_an_internal_address(act):
    r = act(action="click", text="Ra ngoài")
    assert "169.254.169.254" not in str(r.get("url")) and "text_preview" not in r


def test_confirm_box_is_cancelled_unless_asked(act):
    r = act(action="click", text="Huỷ đơn")
    assert "dismissed" in r["dialog"][0]
    r = act(action="click", text="đã huỷ", accept_dialog=True)
    assert "accepted" in r["dialog"][0] and "đã đồng ý" in r["changed_text"]


def test_screenshot_leaves_the_result_and_waits_as_a_picture(act):
    act.state.collect_images = True
    r = dispatch_cli_tool(act.state, "browser_action", {"action": "screenshot"})
    assert r["ok"] and "image_base64" not in r and len(act.state.pending_images) == 1


def test_a_dead_server_does_not_hang_the_session(act, site):
    act(action="open", url=site + "dead")
    t0 = time.monotonic()
    r = act(action="click", text="Máy chết")
    assert not r["ok"] and time.monotonic() - t0 < 15
    assert act(action="open", url=site)["ok"]


def test_reading_the_same_text_again_brings_a_picture_then_a_refusal(act):
    reads = [act(action="eval_text", selector="h1") for _ in range(4)]
    assert "note" not in reads[0] and reads[1]["image_base64"] and "picture" in reads[1]["note"] and not reads[3]["ok"]
    assert act(action="eval_text", selector="body")["ok"]
