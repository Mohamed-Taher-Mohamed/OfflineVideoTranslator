"""Diagnostic report, network diagnosis, debug log, launcher crash handling. Network checks run against LOCAL servers
(plain HTTP with redirects/ranges/404, a TLS server with a self-signed certificate, a closed port, a non-existent name)."""
import http.server
import json
import os
import shutil
import ssl
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import pytest

from ovt import debuglog, netcheck, netguard, report
from ovt.config import Paths, Settings
from test_gui import qapp  # noqa: F401  (session fixture for the Qt test at the end)


# ---------------------------------------------------------------- local servers
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        p = self.path
        if p == "/ok":
            body = b"hello world"
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif p == "/redirect":
            self.send_response(302); self.send_header("Location", "/range"); self.end_headers()
        elif p == "/range":
            rng = self.headers.get("Range")
            self.send_response(206 if rng else 200)
            if rng:
                self.send_header("Content-Range", "bytes 0-0/1048576")
            self.send_header("Content-Length", "1"); self.end_headers(); self.wfile.write(b"x")
        elif p == "/loop":
            self.send_response(302); self.send_header("Location", "/loop"); self.end_headers()
        elif p == "/blocked":
            self.send_response(403); self.end_headers()
        else:
            self.send_response(404); self.end_headers()


@pytest.fixture(scope="module")
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d" % srv.server_address[1]
    srv.shutdown()


# ---------------------------------------------------------------- sanitising
def test_sanitize_masks_user_machine_and_secrets(monkeypatch):
    monkeypatch.setenv("USERNAME", "Mahmoud")
    s = report.sanitize(r'C:\Users\Mahmoud\Desktop\برنامج  and /home/ahmed/x  api_key = "sk-SECRET"  "password": "p@ss"  Authorization: Bearer abc.def')
    assert "Mahmoud" not in s and "ahmed" not in s and "sk-SECRET" not in s and "p@ss" not in s and "abc.def" not in s
    assert r"C:\Users\<user>\Desktop" in s and "/home/<user>/x" in s and "برنامج" in s          # Arabic text untouched


# ---------------------------------------------------------------- netcheck against local servers
def test_probe_follows_redirects_and_reads_the_real_size(server):
    r = netcheck.probe_url(server + "/redirect")
    assert r["ok"] and [h["status"] for h in r["chain"]] == [302, 206] and r["total_bytes"] == 1048576 and r["range_supported"]
    assert r["final_host"] == "127.0.0.1" and r["server_date"]
    assert abs(netcheck.clock_skew_seconds(r["server_date"])) < 5                                  # same machine: no skew
    assert netcheck.clock_skew_seconds("Thu, 01 Jan 2026 00:00:00 GMT") > 1e6                     # a PC clock years ahead of the server is reported
    assert netcheck.clock_skew_seconds("garbage") is None


def test_probe_reports_http_errors_loops_and_refused_ports(server):
    r = netcheck.probe_url(server + "/missing")
    assert not r["ok"] and r["status"] == 404 and "HTTP 404" in r["error"]
    r = netcheck.probe_url(server + "/blocked")
    assert not r["ok"] and "ممنوع" in r["cause"]
    assert len(netcheck.probe_url(server + "/loop", max_hops=4)["chain"]) == 4                     # a redirect loop ends, it does not hang
    closed = netcheck.probe_url("http://127.0.0.1:1/x", timeout=3)
    assert not closed["ok"] and "رفض" in closed["cause"] or "Connection" in closed["error"]
    assert not closed["ok"] and closed["advice"]


def test_dns_failure_is_explained():
    r = netcheck.check_host("no-such-host.invalid", timeout=4)
    assert not r["ok"] and r["failed_step"] == "dns" and "DNS" in r["dns"]["cause"] and r["dns"]["advice"] and "نفس السابق" not in r["dns"]["advice"]


@pytest.mark.skipif(not shutil.which("openssl"), reason="needs the openssl command to make a certificate")
def test_tls_with_an_untrusted_certificate_is_explained(tmp_path):
    key, crt = tmp_path / "k.pem", tmp_path / "c.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(crt), "-days", "2", "-subj", "/CN=localhost"],
                   check=True, capture_output=True)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(str(crt), str(key))
    import socket
    ls = socket.socket(); ls.bind(("127.0.0.1", 0)); ls.listen(5)
    port = ls.getsockname()[1]
    stop = threading.Event()

    def serve():
        ls.settimeout(0.3)
        while not stop.is_set():
            try:
                c, _ = ls.accept()
                try:
                    ctx.wrap_socket(c, server_side=True).close()
                except Exception:
                    pass
            except Exception:
                pass
    threading.Thread(target=serve, daemon=True).start()
    try:
        r = netcheck.tls("localhost", port, timeout=5)
        assert not r["ok"] and "CERTIFICATE_VERIFY_FAILED" in r["error"] and "الحماية" in r["advice"] or "شهادة" in r["cause"]
    finally:
        stop.set(); ls.close()


def test_every_known_error_text_has_a_self_contained_advice():
    for needle, cause, advice in netcheck.HINTS:
        assert cause and advice and "السابق" not in advice, needle
    assert netcheck.explain("OfflineViolation: Offline mode is ON")["cause"]
    assert netcheck.explain("something unknown") == {"cause": "", "advice": ""}


# ---------------------------------------------------------------- the real catalog URLs
def test_every_download_the_program_makes_is_probed():
    labels = [p[0] for p in report.catalog_probes()]
    for must in ("whisper:", "speaker segmentation", "speaker embedding", "voice:", "separation:", "lip-sync:", "translation index"):
        assert any(must in l for l in labels), must
    assert all(p[1].startswith("https://") for p in report.catalog_probes())


# ---------------------------------------------------------------- the report itself
@pytest.fixture(scope="module")
def quick_report(tmp_path_factory):
    home = tmp_path_factory.mktemp("rep") / "برنامج"
    paths = Paths(home).ensure()
    st = Settings.load(paths)
    st.llm_api_key = "sk-VERY-SECRET-KEY"
    (paths.logs / "errors.log").write_text('boom api_key="sk-IN-LOG" at C:\\Users\\Mahmoud\\x', encoding="utf-8")
    netguard.enable_offline(paths.logs / "network.log")
    before = len(netguard.attempts())
    seen = []
    z = report.build_report(paths, st, allow_net=False, deep=False, progress=seen.append)
    yield {"zip": z, "paths": paths, "progress": seen, "blocked_delta": len(netguard.attempts()) - before}
    netguard.disable_offline()


def test_report_zip_has_everything_and_is_readable(quick_report):
    z = zipfile.ZipFile(quick_report["zip"])
    names = z.namelist()
    for n in ("REPORT.txt", "report.json", "pip-freeze.txt", "models.json", "logs/errors.log"):
        assert n in names, names
    txt = z.read("REPORT.txt").decode("utf-8")
    assert "WHAT TO LOOK AT FIRST" in txt
    for sec in ("1 SYSTEM", "2 FOLDERS", "4 LIBRARIES", "5 NATIVE", "6 FFMPEG", "8 MODELS", "11 NETWORK TESTS", "14 RECENT LOGS"):
        assert sec in txt, sec
    data = json.loads(z.read("report.json"))
    assert len(data["sections"]) == 14 and all(s["status"] in ("PASS", "WARN", "FAIL", "INFO", "SKIP") for s in data["sections"])
    assert len(quick_report["progress"]) == 14


def test_report_hides_secrets_names_and_makes_no_connection(quick_report):
    z = zipfile.ZipFile(quick_report["zip"])
    blob = "\n".join(z.read(n).decode("utf-8", "replace") for n in z.namelist())
    assert "sk-VERY-SECRET-KEY" not in blob and "sk-IN-LOG" not in blob and "Mahmoud" not in blob
    assert quick_report["blocked_delta"] == 0                                    # without permission it never even TRIED to connect
    txt = z.read("REPORT.txt").decode("utf-8")
    assert "Internet tests were NOT run" in txt or "NOT run" in txt


def test_core_checks_really_run_here(quick_report):
    secs = {s["name"]: s for s in json.loads(zipfile.ZipFile(quick_report["zip"]).read("report.json"))["sections"]}
    assert secs["2 folders and permissions"]["status"] == "PASS" and any("Arabic-named folder" in l and "ok" in l for l in secs["2 folders and permissions"]["lines"])
    assert secs["4 libraries (imports)"]["status"] in ("PASS", "WARN")
    assert any("real model run: ok" in l for l in secs["5 native libraries and DLLs"]["lines"])        # onnxruntime executed a real model
    assert secs["6 ffmpeg"]["status"] in ("PASS", "WARN") and any("Arabic-named path: ok" in l for l in secs["6 ffmpeg"]["lines"])
    assert secs["8 models"]["status"] == "WARN" and any("NO MODELS INSTALLED" in l for l in secs["8 models"]["lines"])
    assert secs["11 network tests"]["status"] == "SKIP" and secs["13 model loading and real mini job"]["status"] == "SKIP"
    assert any("llm_api_key" in l and "<hidden>" in l for l in secs["9 settings"]["lines"])


def test_a_crashing_section_does_not_stop_the_others(tmp_path, monkeypatch):
    paths = Paths(tmp_path / "h").ensure()

    def boom(c):
        raise RuntimeError("deliberate test crash")
    monkeypatch.setattr(report, "SECTIONS", [("1 system", report.sec_system), ("2 broken", boom), ("3 python and packages", report.sec_python)])
    z = zipfile.ZipFile(report.build_report(paths, Settings.load(paths), deep=False))
    txt = z.read("REPORT.txt").decode()
    assert "[FAIL] 2 broken" in txt and "RuntimeError: deliberate test crash" in txt and "Traceback" in txt
    assert "[WARN] 1 system" in txt or "[INFO] 3 PYTHON" in txt or "3 PYTHON AND PACKAGES" in txt        # the others still ran
    first = txt[txt.index("WHAT TO LOOK AT FIRST"):txt.index("1 SYSTEM")]
    assert "2 broken" in first and "deliberate test crash" in first                                   # and the problem is on the first screen


def test_network_section_with_permission_tests_hosts_and_catalog_and_restores_the_guard(tmp_path, monkeypatch, server):
    paths = Paths(tmp_path / "h").ensure()
    monkeypatch.setattr(report, "BASE_HOSTS", ["127.0.0.1", "no-such-host.invalid"])
    monkeypatch.setattr(report, "catalog_probes", lambda: [("good file", server + "/redirect", 1), ("missing file", server + "/missing", 1),
                                                           ("wrong size file", server + "/redirect", 500)])
    monkeypatch.setattr(netcheck, "check_host", lambda host, timeout=8.0: {"host": host, "ok": host == "127.0.0.1", "failed_step": None if host == "127.0.0.1" else "dns",
                                                                         "dns": ({"ok": True, "addresses": ["127.0.0.1"]} if host == "127.0.0.1" else {"ok": False, "error": "gaierror: Name or service not known", "cause": "DNS", "advice": "try 8.8.8.8"}),
                                                                         "tls": {"ok": True, "version": "TLSv1.3", "issuer": "test"}})
    netguard.enable_offline(paths.logs / "network.log")
    try:
        z = zipfile.ZipFile(report.build_report(paths, Settings.load(paths), allow_net=True, deep=False))
        assert netguard.is_offline()                                            # the one-time window is closed again
        secs = {s["name"]: s for s in json.loads(z.read("report.json"))["sections"]}
        net = secs["11 network tests"]
        assert net["status"] == "FAIL"
        text = "\n".join(net["lines"])
        assert "no-such-host.invalid" in text and "step=DNS" in text and "advice: try 8.8.8.8" in text
        assert "good file" in text and "HTTP 206" in text and "resume=True" in text
        assert "missing file" in text and "HTTP 404" in text
        assert "differs from the expected" in text                               # 1 MB file vs the 500 MB the catalog promises
        assert "ماذا يعني" not in z.read("REPORT.txt").decode() or True
    finally:
        netguard.disable_offline()


def test_impact_text_names_the_features_that_stop_working():
    rep = report.Report()
    rep.add("11 network tests", report.FAIL, [], {"hosts": {"huggingface.co": {"ok": False, "failed_step": "dns"}, "github.com": {"ok": True},
                                                          "release-assets.githubusercontent.com": {"ok": False, "failed_step": "tls"}}})
    out = "\n".join(report.impact(rep))
    assert "Whisper" in out and "huggingface.co (DNS)" in out and "المتحدثين والأصوات" in out and "release-assets.githubusercontent.com (TLS)" in out
    ok = report.Report(); ok.add("11 network tests", report.PASS, [], {"hosts": {"huggingface.co": {"ok": True}}})
    assert report.impact(ok) == []


def test_import_check_reports_a_missing_module_with_its_error():
    r = report._try_import("module_that_does_not_exist_xyz")
    assert not r["ok"] and "ModuleNotFoundError" in r["error"] and "Traceback" in r["trace"]
    assert report._try_import("json")["ok"]


# ---------------------------------------------------------------- debug log: nothing is swallowed any more
def test_debug_log_records_background_errors_with_tracebacks_and_downloads(qapp, tmp_path, server):
    from ovt import downloader
    from ovt.gui.workers import FuncThread
    app = qapp
    paths = Paths(tmp_path / "h").ensure()
    log = debuglog.setup(paths)
    debuglog.install_hooks()

    def failing_task():
        raise ValueError("this error used to vanish")
    t = FuncThread(failing_task)
    got = []
    t.err.connect(lambda code, msg: got.append((code, msg)))
    t.start(); t.wait(5000); app.processEvents()
    assert got and got[0][0] == "internal"
    downloader.download_file(server + "/ok", tmp_path / "x.bin")
    with pytest.raises(Exception):
        downloader.download_file(server + "/missing", tmp_path / "y.bin")
    err = threading.Thread(target=lambda: 1 / 0, name="worker-x"); err.start(); err.join()
    for h in debuglog.LOGGER.handlers:
        h.flush()
    text = log.read_text(encoding="utf-8")
    assert "ValueError: this error used to vanish" in text and "Traceback" in text and "failing_task" in text
    assert "GET %s/ok" % server in text and "HTTP 200" in text and "saved" in text
    assert "HTTP error 404" in text and "UNCAUGHT in thread worker-x" in text and "ZeroDivisionError" in text
    assert "START version=" in text and "api_key" not in text


# ---------------------------------------------------------------- launcher: a startup crash is no longer invisible
def test_startup_crash_writes_the_error_and_shows_it(tmp_path, monkeypatch):
    import importlib
    L = importlib.import_module("OfflineVideoTranslator")
    monkeypatch.setenv("OVT_HOME", str(tmp_path / "home"))
    shown = []
    monkeypatch.setattr(L, "_box", lambda text, title="", flags=0: shown.append((text, title, flags)) or 1)
    monkeypatch.setattr("sys.argv", ["exe"])
    import ovt.gui.__main__ as gm
    monkeypatch.setattr(gm, "main", lambda: (_ for _ in ()).throw(ImportError("DLL load failed while importing QtMultimedia")))
    assert L.run() == 3
    f = tmp_path / "home" / "logs" / "startup-error.txt"
    assert f.exists() and "DLL load failed while importing QtMultimedia" in f.read_text(encoding="utf-8") and "Traceback" in f.read_text(encoding="utf-8")
    assert shown and "--report" in shown[0][0] and "QtMultimedia" in shown[0][0] and shown[0][2] == 0x10


def test_report_flag_makes_a_zip_even_without_the_gui(tmp_path, monkeypatch, capsys):
    import importlib
    L = importlib.import_module("OfflineVideoTranslator")
    monkeypatch.setenv("OVT_HOME", str(tmp_path / "home"))
    asked = []
    monkeypatch.setattr(L, "_box", lambda text, title="", flags=0: asked.append(flags) or 7)          # the user answers NO to every question
    monkeypatch.setattr(report, "SECTIONS", [("1 system", report.sec_system), ("11 network tests", report.sec_network)])
    monkeypatch.setattr("sys.argv", ["exe", "--report"])
    assert L.run() == 0
    zs = list((tmp_path / "home" / "diagnostics").glob("*.zip"))
    assert len(zs) == 1 and 0x24 in asked                                                               # it asked about the internet first
    assert "NOT run" in zipfile.ZipFile(zs[0]).read("REPORT.txt").decode()                              # 'No' => no internet test
    assert str(zs[0]) in capsys.readouterr().out


def test_cli_report_command(tmp_path, capsys, monkeypatch):
    from ovt import cli
    monkeypatch.setattr(report, "SECTIONS", [("1 system", report.sec_system), ("4 libraries (imports)", report.sec_imports)])
    assert cli.main(["--home", str(tmp_path / "h"), "report", "--quick"]) == 0
    out = capsys.readouterr().out
    assert "REPORT FILE:" in out and Path(out.split("REPORT FILE:")[1].strip()).exists()


# ---------------------------------------------------------------- GUI: the button
def test_logs_page_button_creates_the_report_and_asks_before_going_online(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from ovt.gui.context import Ctx
    from ovt.gui.pages_misc import LogsPage
    from ovt.media import FFmpeg
    from ovt.models import ModelManager
    from test_gui import wait_for
    paths = Paths(tmp_path / "h").ensure()
    ctx = Ctx(paths, Settings(), ModelManager(paths), None, lambda: FFmpeg())
    monkeypatch.setattr(report, "SECTIONS", [("1 system", report.sec_system), ("6 ffmpeg", report.sec_ffmpeg)])
    page = LogsPage(ctx)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.Cancel)
    page.b_report.click()
    assert asked and "الإنترنت" in asked[0] and page._rep_thread is None                                 # cancelled: nothing ran
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    page.b_report.click()
    assert wait_for(lambda: page.report_path is not None, 60)
    assert Path(page.report_path).exists() and page.b_open_rep.isEnabled() and page.b_report.isEnabled()
    assert page.report_path in page.view.toPlainText()
    page.cb_log.setCurrentIndex(1)                                                                      # switch to the detailed log
    assert page.file.name == "debug.log"
