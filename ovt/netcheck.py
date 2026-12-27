"""Step-by-step network diagnosis: DNS -> TCP -> TLS -> HTTP, and redirect chains of real download URLs.
Every function returns a plain dict (never raises) so the report can show exactly WHICH step fails and why."""
import http.client
import socket
import ssl
import time
import urllib.parse
from typing import Dict, List, Optional

UA = "OfflineVideoTranslator-diagnostic/1.0"

# error text -> (short cause, advice). First match wins.
HINTS = [
    ("CERTIFICATE_VERIFY_FAILED", "شهادة الموقع لا تُقبل على هذا الجهاز",
     "غالبًا برنامج حماية/جدار ناري يفحص HTTPS (Kaspersky/ESET/Avast...) أو شبكة عمل بوكيل، أو ساعة الجهاز خاطئة. صحّح الوقت وعطّل فحص HTTPS مؤقتًا."),
    ("certificate has expired", "الشهادة منتهية", "تحقق من تاريخ ووقت الجهاز."),
    ("getaddrinfo failed", "فشل تحويل اسم الموقع إلى عنوان (DNS)", "الـ DNS محجوب أو لا يوجد إنترنت. جرّب DNS آخر (8.8.8.8 أو 1.1.1.1) وافحص ملف hosts."),
    ("Name or service not known", "فشل تحويل اسم الموقع إلى عنوان (DNS)", "الـ DNS لا يحلّ هذا الموقع: إما لا يوجد إنترنت، أو مزوّد الإنترنت/الشبكة يحجبه. جرّب DNS آخر (8.8.8.8 أو 1.1.1.1 من إعدادات الشبكة) أو VPN، وافحص ملف hosts وبرنامج الحماية."),
    ("Temporary failure in name resolution", "فشل تحويل اسم الموقع إلى عنوان (DNS)", "الـ DNS لا يحلّ هذا الموقع: إما لا يوجد إنترنت، أو مزوّد الإنترنت/الشبكة يحجبه. جرّب DNS آخر (8.8.8.8 أو 1.1.1.1 من إعدادات الشبكة) أو VPN، وافحص ملف hosts وبرنامج الحماية."),
    ("timed out", "انتهت المهلة", "جدار ناري أو شبكة بطيئة/محجوبة لهذا المضيف تحديدًا."),
    ("WinError 10060", "انتهت المهلة", "جدار ناري أو شبكة محجوبة."),
    ("WinError 10061", "الاتصال مرفوض", "المنفذ محجوب أو بوكيل خاطئ."),
    ("Connection refused", "الاتصال مرفوض", "المنفذ محجوب أو بوكيل خاطئ."),
    ("WinError 10013", "الوصول للشبكة ممنوع", "جدار Windows أو برنامج حماية يمنع البرنامج من الاتصال: اسمح له."),
    ("Network is unreachable", "الشبكة غير متاحة", "لا يوجد اتصال بالإنترنت."),
    ("Connection reset", "قُطع الاتصال", "جدار ناري/برنامج حماية يقطع الاتصال أو الشبكة غير مستقرة."),
    ("EOF occurred in violation of protocol", "قُطع تفاوض TLS", "برنامج حماية أو بوكيل يعترض الاتصال."),
    ("WRONG_VERSION_NUMBER", "ردّ غير TLS على منفذ 443", "بوكيل/شاشة تسجيل دخول شبكة (Captive portal) تعترض الاتصال."),
    ("OfflineViolation", "وضع Offline في البرنامج يمنع الاتصال", "هذا ليس عطلًا في الشبكة: السماح بنافذة اتصال أو إلغاء وضع Offline."),
    ("Offline mode", "وضع Offline في البرنامج يمنع الاتصال", "هذا ليس عطلًا في الشبكة."),
]
HTTP_HINTS = {
    401: "يحتاج تسجيل دخول", 403: "ممنوع (قد يكون حجب جغرافي/سياسة شبكة/CDN)", 404: "الرابط غير موجود (تغيّر في المصدر؟)",
    407: "البوكيل يحتاج اسم مستخدم وكلمة مرور", 429: "طلبات كثيرة: جرّب لاحقًا", 451: "محجوب قانونيًا/جغرافيًا",
    502: "خلل في الخادم/البوكيل", 503: "الخدمة غير متاحة مؤقتًا",
}


def explain(error_text: str) -> Dict[str, str]:
    for needle, cause, advice in HINTS:
        if needle.lower() in error_text.lower():
            return {"cause": cause, "advice": advice}
    return {"cause": "", "advice": ""}


def _err(e: BaseException) -> str:
    return "%s: %s" % (type(e).__name__, e)


def dns(host: str, timeout: float = 8.0) -> Dict:
    t = time.time()
    try:
        old = socket.getdefaulttimeout()
        socket.setdefaulttimeout(timeout)
        try:
            infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        finally:
            socket.setdefaulttimeout(old)
        addrs = sorted({i[4][0] for i in infos})
        return {"ok": True, "addresses": addrs, "seconds": round(time.time() - t, 2)}
    except Exception as e:
        return {"ok": False, "error": _err(e), "seconds": round(time.time() - t, 2), **explain(_err(e))}


def tcp(host: str, port: int = 443, timeout: float = 8.0) -> Dict:
    t = time.time()
    try:
        s = socket.create_connection((host, port), timeout=timeout)
        peer = s.getpeername()[0]
        s.close()
        return {"ok": True, "peer": peer, "seconds": round(time.time() - t, 2)}
    except Exception as e:
        return {"ok": False, "error": _err(e), "seconds": round(time.time() - t, 2), **explain(_err(e))}


def tls(host: str, port: int = 443, timeout: float = 8.0) -> Dict:
    t = time.time()
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, port), timeout=timeout) as raw:
            with ctx.wrap_socket(raw, server_hostname=host) as s:
                cert = s.getpeercert() or {}
                flat = lambda rdn: ", ".join("%s=%s" % kv for part in rdn for kv in part)
                return {"ok": True, "version": s.version(), "cipher": (s.cipher() or ("",))[0], "subject": flat(cert.get("subject", ())),
                        "issuer": flat(cert.get("issuer", ())), "not_after": cert.get("notAfter", ""), "seconds": round(time.time() - t, 2)}
    except Exception as e:
        return {"ok": False, "error": _err(e), "seconds": round(time.time() - t, 2), **explain(_err(e))}


def probe_url(url: str, timeout: float = 15.0, max_hops: int = 8, range_header: str = "bytes=0-0") -> Dict:
    """GET the first byte of `url` following redirects by hand. Returns the whole chain (every host is a possible blocker),
    the final status, the TOTAL size (from Content-Range/Content-Length) and the server clock (to spot a wrong PC clock)."""
    chain: List[Dict] = []
    cur, t0 = url, time.time()
    server_date: Optional[str] = None
    for _ in range(max_hops):
        u = urllib.parse.urlsplit(cur)
        host, path = u.hostname, (u.path or "/") + (("?" + u.query) if u.query else "")
        hop = {"url": cur, "host": host}
        try:
            conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(host, u.port, timeout=timeout)
            hdr = {"User-Agent": UA, "Accept": "*/*"}
            if range_header:
                hdr["Range"] = range_header
            conn.request("GET", path, headers=hdr)
            r = conn.getresponse()
            hop.update(status=r.status, reason=r.reason, content_type=r.getheader("Content-Type"), content_length=r.getheader("Content-Length"),
                       content_range=r.getheader("Content-Range"), location=r.getheader("Location"))
            server_date = r.getheader("Date") or server_date
            r.read(1)
            conn.close()
        except Exception as e:
            hop.update(error=_err(e), **explain(_err(e)))
            chain.append(hop)
            return {"ok": False, "chain": chain, "error": hop["error"], "seconds": round(time.time() - t0, 2), "server_date": server_date, **explain(hop["error"])}
        chain.append(hop)
        if hop["status"] in (301, 302, 303, 307, 308) and hop.get("location"):
            cur = urllib.parse.urljoin(cur, hop["location"])
            continue
        break
    last = chain[-1]
    total = None
    if last.get("content_range") and "/" in last["content_range"]:
        tail = last["content_range"].rsplit("/", 1)[1]
        total = int(tail) if tail.isdigit() else None
    elif last.get("content_length") and str(last["content_length"]).isdigit() and last["status"] == 200:
        total = int(last["content_length"])
    ok = last.get("status") in (200, 206)
    out = {"ok": ok, "chain": chain, "final_url": last["url"], "final_host": last.get("host"), "status": last.get("status"), "total_bytes": total,
           "range_supported": last.get("status") == 206, "seconds": round(time.time() - t0, 2), "server_date": server_date}
    if not ok:
        out["error"] = "HTTP %s %s" % (last.get("status"), last.get("reason"))
        out["cause"] = HTTP_HINTS.get(last.get("status"), "")
    return out


def check_host(host: str, timeout: float = 8.0) -> Dict:
    """DNS, TCP and TLS for one host; stops at the first failing step (later steps cannot succeed)."""
    out = {"host": host, "dns": dns(host, timeout)}
    if out["dns"]["ok"]:
        out["tcp"] = tcp(host, 443, timeout)
        if out["tcp"]["ok"]:
            out["tls"] = tls(host, 443, timeout)
    steps = [out.get(k) for k in ("dns", "tcp", "tls")]
    out["ok"] = all(s and s["ok"] for s in steps)
    bad = next((n for n, s in zip(("dns", "tcp", "tls"), steps) if s and not s["ok"]), None)
    out["failed_step"] = bad
    return out


def clock_skew_seconds(server_date: str) -> Optional[float]:
    """PC clock minus the server's clock. A skew of minutes/days breaks TLS certificate checks."""
    import email.utils
    try:
        return round(time.time() - email.utils.parsedate_to_datetime(server_date).timestamp(), 1)
    except Exception:
        return None
