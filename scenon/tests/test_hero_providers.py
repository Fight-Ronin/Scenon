"""Deterministic cloud transports, loopback REST and a real local command."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
from threading import Event, Thread
import time
import traceback
from urllib.error import HTTPError, URLError
from urllib.request import Request

from PIL import Image
import pytest

from scenon.adapters import hero_http, hero_providers as hp
from scenon.core.glb import encode_glb, load_glb, webp_dimensions
from scenon.creation.hero_sanitize import sanitize_generated_glb

SECRET = "private-provider-key"
GLB = encode_glb(dict(asset=dict(version="2.0"), buffers=[{}]), b"test")
URL = "https://files.example/asset.glb"


def _image(fmt="PNG", size=(8, 8)):
    out = BytesIO()
    image = Image.new("RGBA", size, (10, 20, 30, 0))
    if fmt == "JPEG":
        image = image.convert("RGB")
    image.save(out, fmt)
    return out.getvalue()


PNG = _image()


class _Cloud:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []
        self.clock = 0
        self.options = dict(api_key=SECRET, opener=self.open, sleep_fn=self.sleep,
                            monotonic_fn=lambda: self.clock)

    def open(self, request, timeout):
        self.requests.append(request)
        assert 0 < timeout <= 300
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, dict):
            response = json.dumps(response).encode()
        return BytesIO(response) if isinstance(response, bytes) else response

    def sleep(self, interval):
        self.clock += interval

    def check_auth(self):
        for req in self.requests[:-1]:
            assert req.get_header("Authorization") == "Bearer " + SECRET
            assert "Authorization" not in req.headers  # Never copied on redirect.
        assert self.requests[-1].full_url == URL
        assert not self.requests[-1].has_header("Authorization")


TRIPO_START = ({"data": {"file_token": "img"}}, {"data": {"task_id": "task1"}})
MESHY_START = ({"result": "task2"},)


@pytest.mark.parametrize("output", [dict(model_url=URL, pbr_model="https://alternate.example"),
                                    dict(pbr_model=URL, model="https://alternate.example"), dict(model=URL)])
def test_tripo_upload_task_and_download(output):
    server = _Cloud(*TRIPO_START, {"data": {"status": "pending"}},
                    {"data": {"status": "success", "output": output}}, GLB)
    provider = hp.TripoHeroProvider(**server.options)
    sheet = provider.concept(PNG, brief="chair", seed=7)
    assert provider.image_to_3d(sheet, seed=7) == GLB
    assert server.clock == 2
    server.check_auth()
    base = "https://openapi.tripo3d.ai/v3"
    assert [(r.get_method(), r.full_url) for r in server.requests] == [
        ("POST", base + "/files"), ("POST", base + "/generation/image-to-model"),
        ("GET", base + "/tasks/task1"), ("GET", base + "/tasks/task1"), ("GET", URL)]
    upload, task = server.requests[:2]
    assert upload.get_header("Content-type").startswith("multipart/form-data; boundary=")
    assert b'name="file"; filename="input.png"' in upload.data and sheet in upload.data
    assert json.loads(task.data) == {"input": "img", "model": "v3.5-20261108", "face_limit": 100_000,
                                     "texture": True, "pbr": True, "model_seed": 7}


def test_tripo_image_token_fallback_and_model_override():
    server = _Cloud({"data": {"image_token": "fallback"}}, TRIPO_START[1],
                    {"data": {"status": "success", "output": {"model_url": URL}}}, GLB)
    provider = hp.TripoHeroProvider(model_version="custom", **server.options)
    assert provider.image_to_3d(PNG, seed=1) == GLB
    payload = json.loads(server.requests[1].data)
    assert (payload["input"], payload["model"]) == ("fallback", "custom")


def test_meshy_task_and_download():
    server = _Cloud(*MESHY_START, dict(status="IN_PROGRESS"), dict(status="SUCCEEDED", model_urls=dict(glb=URL)), GLB)
    provider = hp.MeshyHeroProvider(**server.options)
    sheet = provider.concept(PNG, brief="", seed=8)
    assert provider.image_to_3d(sheet, seed=8) == GLB
    assert server.clock == 2
    server.check_auth()
    base = "https://api.meshy.ai/openapi/v1/image-to-3d"
    assert [(r.get_method(), r.full_url) for r in server.requests] == [
        ("POST", base), ("GET", base + "/task2"), ("GET", base + "/task2"), ("GET", URL)]
    assert json.loads(server.requests[0].data) == {
        "image_url": "data:image/png;base64," + base64.b64encode(sheet).decode(),
        "ai_model": "meshy-7.5", "should_texture": True, "enable_pbr": True, "seed": 8,
        "should_remesh": True, "target_polycount": 100_000}


@pytest.mark.parametrize("size,expected", [((8, 8), (32, 32)), ((8, 600), (32, 2048)),
                                           ((600, 8), (2048, 32)), ((8, 12), (32, 48))])
def test_meshy_minimum_dimensions_on_both_entry_points(size, expected):
    server = _Cloud(*MESHY_START, dict(status="SUCCEEDED", model_urls=dict(glb=URL)), GLB)
    provider = hp.MeshyHeroProvider(**server.options)
    raw = _image(size=size)
    sheet = provider.concept(raw, brief="", seed=8)
    assert provider.image_to_3d(raw, seed=8) == GLB
    submitted = json.loads(server.requests[0].data)["image_url"].split(",")[1]
    assert base64.b64decode(submitted) == sheet
    with Image.open(BytesIO(sheet)) as image:
        assert image.format == "PNG" and image.size == expected
        assert image.getpixel((0, 0)) == (242, 242, 242)


@pytest.mark.parametrize("status", ["failed", "cancelled", "banned", "expired",
                                    "FAILED", "EXPIRED", "CANCELED"])
def test_terminal_status(status):
    if status.isupper():
        server = _Cloud(*MESHY_START, dict(status=status, error=SECRET))
        provider = hp.MeshyHeroProvider(**server.options)
    else:
        server = _Cloud(*TRIPO_START, dict(data=dict(status=status, error=SECRET)))
        provider = hp.TripoHeroProvider(**server.options)
    with pytest.raises(RuntimeError, match=status) as err:
        provider.image_to_3d(PNG, seed=0)
    assert SECRET not in str(err.value)


def test_tripo_unknown_keeps_polling():
    server = _Cloud(*TRIPO_START, {"data": {"status": "unknown"}},
                    {"data": {"status": "success", "output": {"model_url": URL}}}, GLB)
    assert hp.TripoHeroProvider(**server.options).image_to_3d(PNG, seed=0) == GLB
    assert server.clock == 2 and len(server.requests) == 5


@pytest.mark.parametrize("statuses", [("pending", "running"), ("queued", "running"), ("unknown", "unknown")])
def test_poll_deadline(statuses):
    server = _Cloud(*TRIPO_START, *({"data": {"status": s}} for s in statuses))
    with pytest.raises(RuntimeError, match="timeout"):
        hp.TripoHeroProvider(**server.options, timeout_s=3).image_to_3d(PNG, seed=0)
    assert server.clock == 3
    assert len(server.requests) == 4


@pytest.mark.parametrize("cls", [hp.TripoHeroProvider, hp.MeshyHeroProvider])
@pytest.mark.parametrize("kind", ["403", "url", "read", "json"])
def test_secret_never_in_transport_errors(cls, kind):
    class BrokenResponse(BytesIO):
        def read(self, size):
            raise ValueError(SECRET)

    response = {"403": HTTPError(URL + SECRET, 403, SECRET, {"Authorization": SECRET}, BytesIO(SECRET.encode())),
                "url": URLError(SECRET), "read": BrokenResponse(), "json": SECRET.encode()}[kind]
    server = _Cloud(response)
    with pytest.raises(RuntimeError, match=cls.provider_id) as err:
        cls(**server.options).image_to_3d(PNG, seed=0)
    if kind == "403":
        assert "403" in str(err.value)
    assert SECRET not in "".join(traceback.format_exception(err.value))
    assert "Authorization" not in str(err.value)


def test_large_download_stops_at_first_excess_byte():
    class Infinite(BytesIO):
        count = 0

        def read(self, n):
            assert 0 < n <= 65536
            self.count += n
            assert self.count <= hp.MAX_BYTES + 1
            return bytes(n)

    stream = Infinite()
    server = _Cloud(*TRIPO_START, {"data": {"status": "success", "output": {"model": URL}}}, stream)
    with pytest.raises(ValueError, match="limit"):
        hp.TripoHeroProvider(**server.options).image_to_3d(PNG, seed=2)
    assert stream.count == (32 << 20) + 1


PROVIDERS = [hp.TripoHeroProvider, hp.MeshyHeroProvider, hp.HttpHeroProvider]


def _linked_provider(cls, url, *responses, **kwargs):
    if cls is hp.TripoHeroProvider:
        start = (*TRIPO_START, dict(data=dict(status="success", output=dict(model=url))))
    elif cls is hp.MeshyHeroProvider:
        start = (*MESHY_START, dict(status="SUCCEEDED", model_urls=dict(glb=url)))
    else:
        start = (dict(glb_url=url),)
    server = _Cloud(*start, *responses)
    options = dict(server.options)
    if cls is hp.HttpHeroProvider:
        del options["api_key"]
        options["endpoint_url"] = "https://api.example/gen"
    return cls(**options, **kwargs), server, len(start)


class _Redirect(BytesIO):
    def __init__(self, location, status=302):
        super().__init__()
        self.status = status
        self.headers = {"Location": location, "Content-Length": str(hp.MAX_BYTES * 10)}

    def read(self, *args):
        pytest.fail("Redirect body must never be read")


@pytest.mark.parametrize("cls", PROVIDERS)
@pytest.mark.parametrize("target", [
    "http://127.0.0.1/a", "http://localhost/a", "https://127.0.0.2/a", "https://[::1]/a",
    "https://localhost./a", "https://sub.LOCALHOST/a", "https://169.254.169.254/a",
    "https://10.0.0.1/a", "https://172.16.0.1/a", "https://192.168.1.1/a", "https://[fe80::1]/",
    "https://[::ffff:127.0.0.1]/", "https://[::ffff:192.168.0.1]/", "https://[::]/", "https://[fec0::1]/",
    "https://0.0.0.0/", "https://224.0.0.1/", "https://[ff02::1]/", "https://240.0.0.1/",
    "https://100.64.0.1/", "https://127.1/", "https://2130706433/", "https://0x7f000001/",
    "https://user:pass@host/", "ftp://files.example/a", "file:///tmp/asset",
])
def test_reject_unsafe_download_before_open(cls, target):
    provider, server, count = _linked_provider(cls, target, GLB)
    with pytest.raises(ValueError):
        provider.image_to_3d(PNG, seed=0)
    assert len(server.requests) == count


@pytest.mark.parametrize("cls", PROVIDERS)
@pytest.mark.parametrize("target", ["https://127.0.0.1/x", "//10.0.0.1/x", "https://localhost/x",
                                    "ftp://host/x", "https://user:pass@host/", "\n/asset", ""])
def test_redirect_revalidates_before_open(cls, target):
    redirect = _Redirect(target)
    provider, server, count = _linked_provider(cls, URL, redirect, GLB)
    with pytest.raises(ValueError):
        provider.image_to_3d(PNG, seed=0)
    assert len(server.requests) == count + 1 and redirect.closed


def _addresses(*ips):
    return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM,
             6, "", (ip, 443)) for ip in ips]


@pytest.mark.parametrize("cls", PROVIDERS)
@pytest.mark.parametrize("redirect", [False, True])
@pytest.mark.parametrize("results", [[], ["10.0.0.1"], ["fec0::1"], ["8.8.8.8", "::ffff:127.0.0.1"], None])
def test_dns_failure_or_any_nonpublic_answer_blocks_request(cls, redirect, results):
    calls = []

    def resolve(host, port, *, type):
        calls.append((host, port, type))
        if host != "unsafe.example":
            return _addresses("8.8.8.8", "2606:4700:4700::1111")
        if results is None:
            raise socket.gaierror(SECRET)
        return _addresses(*results)

    target = "https://unsafe.example:8443/out"
    link = URL if redirect else target
    responses = [_Redirect(target), GLB] if redirect else [GLB]
    provider, server, count = _linked_provider(cls, link, *responses, resolve_fn=resolve)
    with pytest.raises(ValueError) as err:
        provider.image_to_3d(PNG, seed=0)
    assert SECRET not in str(err.value)
    assert calls[-1] == ("unsafe.example", 8443, socket.SOCK_STREAM)
    assert len(server.requests) == count + int(redirect)


def test_default_opener_checks_dns_before_connecting(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: _addresses("169.254.169.254"))
    monkeypatch.setattr(socket, "socket", lambda *a, **kw: pytest.fail("Unexpected connection"))
    with pytest.raises(ValueError):
        hp.HttpHeroProvider(URL).image_to_3d(PNG, seed=1)


def test_default_transport_connects_only_to_validated_ips(monkeypatch):
    attempts, closed = [], []

    class Socket:
        def __init__(self, family, kind):
            assert kind == socket.SOCK_STREAM
            self.family = family

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, address):
            assert 0 < self.timeout <= 300
            attempts.append((self.family, address))
            raise TimeoutError(SECRET)

        def close(self):
            closed.append(self.family)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: pytest.fail("Second DNS lookup"))
    monkeypatch.setattr(socket, "socket", Socket)
    provider = hp.HttpHeroProvider(URL, resolve_fn=lambda *a, **kw: _addresses("8.8.8.8", "2606:4700:4700::1111"))
    with pytest.raises(RuntimeError, match="timeout") as error:
        provider.image_to_3d(PNG, seed=0)
    assert attempts == [(socket.AF_INET, ("8.8.8.8", 443)), (socket.AF_INET6, ("2606:4700:4700::1111", 443, 0, 0))]
    assert closed == [socket.AF_INET, socket.AF_INET6]
    assert SECRET not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("injected", [False, True])
def test_stalled_dns_is_bounded(monkeypatch, injected):
    started, release = Event(), Event()

    def stall(*args, **kwargs):
        started.set()
        release.wait(3)
        return _addresses("8.8.8.8")

    if not injected:
        monkeypatch.setattr(socket, "getaddrinfo", stall)
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            hero_http.resolve_url(URL, stall if injected else socket.getaddrinfo, deadline=start + .1)
        assert started.is_set() and time.monotonic() - start < 1
    finally:
        release.set()


def test_injected_dns_must_finish_before_deadline():
    server = _Cloud(GLB)

    def resolve(*args, **kwargs):
        server.sleep(1)
        return _addresses("8.8.8.8")

    provider = hp.HttpHeroProvider(URL, opener=server.open, resolve_fn=resolve, timeout_s=1,
                                   monotonic_fn=lambda: server.clock)
    with pytest.raises(RuntimeError, match="timeout"):
        provider.image_to_3d(PNG, seed=1)
    assert not server.requests


@pytest.mark.parametrize("prefix", [b"", b"{", b"g"])
def test_stalled_response_uses_remaining_deadline_even_for_prefix(prefix):
    client, peer = socket.socketpair()
    with client, peer, hp.HTTPResponse(client) as response:
        client.settimeout(3)
        peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n" + prefix)
        response.begin()
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            hp._read_bounded(response, deadline=start + .08)
        assert time.monotonic() - start < 1


@pytest.mark.parametrize("payload", [GLB, json.dumps({"glb_b64": base64.b64encode(GLB).decode()}).encode()])
def test_http_response_limit_includes_json_envelope(monkeypatch, payload):
    monkeypatch.setattr(hp, "MAX_BYTES", len(payload))
    provider = hp.HttpHeroProvider(URL, opener=_Cloud(payload, payload + b" ").open)
    assert provider.image_to_3d(PNG, seed=0) == GLB
    with pytest.raises(ValueError, match="response exceeds byte limit"):
        provider.image_to_3d(PNG, seed=0)


@pytest.mark.parametrize("prefix", [b"", b"1\r\n{\r\n0\r\n"])
def test_oversized_chunk_size_or_trailer_fails_before_eof(prefix):
    headers = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
    stream = BytesIO(headers + prefix + b"a" * 100_000)

    class Socket:
        def makefile(self, mode):
            return stream

    with hp.HTTPResponse(Socket()) as response:
        response.begin()
        with pytest.raises(ValueError, match="framing"):
            hp._read_bounded(response)
        assert stream.tell() <= len(headers) + 2 * 8192


@pytest.mark.parametrize("phase", ["headers", "chunk_size", "body"])
def test_deadline_shrinks_within_http_framing(monkeypatch, phase):
    clock = _Cloud()
    timeouts = []

    class Socket:
        def connect(self, address):
            pass

        def settimeout(self, timeout):
            timeouts.append(timeout)

        def setsockopt(self, *args):
            pass

        def sendall(self, data):
            pass

        def close(self):
            pass

        def makefile(self, mode):
            header = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
            prefix = {"headers": b"", "chunk_size": header, "body": header + b"10\r\n"}[phase]
            return Drip(self, prefix)

    class Drip(BytesIO):
        def __init__(self, sock, prefix):
            super().__init__(prefix + b"a" * 16)
            self.raw = self
            self._sock = sock
            self.prefix = len(prefix)

        def readinto1(self, buffer):
            if self.tell() < self.prefix:
                return self.readinto(buffer[:self.prefix])
            clock.sleep(1)
            return self.readinto(buffer[:1])

    monkeypatch.setattr(socket, "socket", lambda *args: Socket())
    provider = hp.HttpHeroProvider("http://localhost", timeout_s=3, monotonic_fn=lambda: clock.clock,
                                   resolve_fn=lambda *a, **kw: _addresses("127.0.0.1"))
    with pytest.raises(RuntimeError, match="timeout"):
        provider.image_to_3d(PNG, seed=0)
    assert clock.clock == 3 and timeouts[-3:] == [3, 2, 1]


def test_direct_https_preserves_hostname_and_refreshes_each_timeout(monkeypatch):
    server = _Cloud()
    timeouts, headers = [], []

    class Socket:
        def connect(self, address):
            assert address == ("8.8.8.8", 443)
            server.sleep(1)

        def settimeout(self, timeout):
            timeouts.append(timeout)

        def setsockopt(self, *args):
            pass

        def sendall(self, data):
            headers.append(data)
            server.sleep(1)

        def makefile(self, mode):
            return BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")

        def close(self):
            pass

    def wrap(context, sock, *, server_hostname):
        assert context.check_hostname is True and context.verify_mode == ssl.CERT_REQUIRED
        assert server_hostname == "files.example"
        server.sleep(1)
        return sock

    monkeypatch.setattr(socket, "socket", lambda *args: Socket())
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", wrap)
    request = Request(URL, data=b"upload")
    request.addresses, request.deadline, request.now_fn = ["8.8.8.8"], 10, lambda: server.clock
    with hero_http.direct_opener()(request, timeout=10) as response:
        assert response.status == 200
    assert b"Host: files.example\r\n" in headers[0] and headers[1] == b"upload"
    assert timeouts == [10, 9, 8, 7, 6]  # TCP, TLS, headers, body, response


@pytest.mark.skipif(not shutil.which("openssl"), reason="openssl unavailable")
def test_direct_https_rejects_trusted_certificate_for_wrong_host(tmp_path, monkeypatch):
    cert, key = tmp_path / "test.crt", tmp_path / "test.key"
    config = tmp_path / "openssl.cnf"
    config.write_text("[req]\ndistinguished_name=dn\nx509_extensions=server\n[dn]\n[server]\n"
                      "basicConstraints=critical,CA:FALSE\nsubjectAltName=DNS:wrong.example\n")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-config", config, "-subj", "/CN=wrong.example", "-keyout", key, "-out", cert],
                   check=True, capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    client, peer = socket.socketpair()
    # socketpair uses Unix sockets. http.client normally sets TCP_NODELAY.
    monkeypatch.setattr(socket.socket, "setsockopt", lambda *args: None)
    peer.settimeout(3)

    def serve():
        try:
            context.wrap_socket(peer, server_side=True).close()
        except ssl.SSLError:
            pass  # The client rejects the certificate.

    monkeypatch.setattr(socket.socket, "connect", lambda *args: None)
    monkeypatch.setattr(socket, "socket", lambda *args: client)
    handler = hero_http._DirectHandler()
    handler._context.load_verify_locations(cafile=str(cert))
    req = Request(URL)
    req.addresses, req.timeout, req.now_fn = ["8.8.8.8"], 3, time.monotonic
    req.deadline = time.monotonic() + req.timeout
    thread = Thread(target=serve, daemon=True)
    thread.start()
    with client, peer, pytest.raises(URLError) as exc:
        handler.https_open(req)
    thread.join(3)
    assert isinstance(exc.value.reason, ssl.SSLCertVerificationError)
    assert exc.value.reason.verify_code == 62  # X509_V_ERR_HOSTNAME_MISMATCH


@pytest.mark.parametrize("host", ["127.0.0.1", "[::1]", "localhost"])
def test_authenticated_loopback_allows_same_host_links_and_redirects(host, monkeypatch):
    monkeypatch.setenv("LOCAL_TOKEN", SECRET)
    base = f"http://{host}:8000"
    server = _Cloud(dict(glb_url=base + "/out"), _Redirect("/file", 307), GLB)
    provider = hp.HttpHeroProvider(base, auth_env="LOCAL_TOKEN", opener=server.open)
    assert provider.image_to_3d(PNG, seed=1) == GLB
    assert server.requests[0].has_header("Authorization")
    assert [r.full_url for r in server.requests[1:]] == [base + "/out", base + "/file"]
    assert all(r.get_method() == "GET" and not r.has_header("Authorization") for r in server.requests[1:])


@pytest.mark.parametrize("target", ["http://127.0.0.1:8001/", "https://127.0.0.1:8000/",
                                    "http://localhost/", "http://[::1]/", "http://127.0.0.2/",
                                    "http://10.0.0.1/", "http://169.254.169.254/", "file:///x"])
@pytest.mark.parametrize("redirect", [False, True])
def test_loopback_cannot_switch_to_another_local_origin(target, redirect):
    base = "http://127.0.0.1:8000"
    server = _Cloud(dict(glb_url=base), _Redirect(target), GLB) if redirect else _Cloud(dict(glb_url=target), GLB)
    with pytest.raises(ValueError):
        hp.HttpHeroProvider(base, opener=server.open).image_to_3d(PNG, seed=1)
    assert len(server.requests) == 1 + int(redirect)


def test_generation_redirect_cannot_change_loopback_port():
    server = _Cloud(_Redirect("http://localhost:8001/glb", 307), GLB)
    with pytest.raises(RuntimeError, match="Cross-origin"):
        hp.HttpHeroProvider("http://localhost:8000", opener=server.open).image_to_3d(PNG, seed=1)
    assert len(server.requests) == 1


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("concept", [False, True])
def test_loopback_post_never_reaches_public_redirect_target(status, concept):
    local = "http://127.0.0.1:8000/generate"
    redirect = _Redirect(URL + "?signature=" + SECRET, status)
    server = _Cloud(redirect, PNG if concept else GLB)
    provider = hp.HttpHeroProvider(local, concept_url=local, opener=server.open)
    with pytest.raises(RuntimeError, match="Cross-origin") as err:
        if concept:
            provider.concept(PNG, brief="private", seed=1)
        else:
            provider.image_to_3d(PNG, seed=1)
    assert SECRET not in str(err.value) and redirect.closed
    assert [(req.full_url, req.get_method()) for req in server.requests] == [(local, "POST")]
    assert base64.b64encode(hp._normalize_png(PNG)) in server.requests[0].data


def test_loopback_concept_and_endpoint_permissions_are_independent():
    local = "http://localhost:8000/gen"
    for concept in (URL, "http://localhost:8001/concept"):
        server = _Cloud(_Redirect(local), PNG)
        provider = hp.HttpHeroProvider(local, concept_url=concept, opener=server.open)
        with pytest.raises(RuntimeError, match="Cross-origin"):
            provider.concept(PNG, brief="", seed=1)
        assert [r.full_url for r in server.requests] == [concept]

    server = _Cloud(_Redirect("https://localhost:443/png"), PNG, dict(glb_url="http://localhost:80/out"), GLB)
    provider = hp.HttpHeroProvider("http://localhost", concept_url="https://localhost", opener=server.open)
    assert provider.concept(PNG, brief="", seed=1) == hp._normalize_png(PNG)
    assert provider.image_to_3d(PNG, seed=1) == GLB


@pytest.mark.parametrize("first,second", [("redirect", "redirect"), ("redirect", "link"), ("link", "redirect")])
def test_public_hop_permanently_revokes_loopback(first, second):
    local = "http://127.0.0.1:8000"
    server = _Cloud(_Redirect("/result", 303), _Redirect(URL) if first == "redirect" else dict(glb_url=URL),
                    _Redirect(local) if second == "redirect" else dict(glb_url=local), GLB)
    with pytest.raises(ValueError):
        hp.HttpHeroProvider(local, opener=server.open).image_to_3d(PNG, seed=1)
    assert [r.full_url for r in server.requests] == [local, local + "/result", URL]


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("raised", [False, True])
def test_redirect_method_body_and_auth(status, raised, monkeypatch):
    monkeypatch.setenv("LOCAL_TOKEN", SECRET)
    first = _Redirect("https://API.example:443/step", status)
    response = HTTPError(URL, status, "", first.headers, first) if raised else first
    server = _Cloud(response, _Redirect("//cdn.example/out", 308), GLB)
    provider = hp.HttpHeroProvider("https://api.example/v1/gen", auth_env="LOCAL_TOKEN", opener=server.open)
    if status in (307, 308):
        with pytest.raises(RuntimeError, match="Cross-origin"):
            provider.image_to_3d(PNG, seed=0)
    else:
        assert provider.image_to_3d(PNG, seed=0) == GLB
    initial, *redirected = server.requests
    assert first.closed and initial.get_header("Authorization") == "Bearer " + SECRET
    expected = ["https://API.example:443/step"]
    if status in (301, 302, 303):
        expected.append("https://cdn.example/out")
    assert [r.full_url for r in redirected] == expected
    for req in redirected:
        assert not req.has_header("Authorization")
        if status in (307, 308):
            assert req.get_method() == "POST" and req.data == initial.data
            assert req.get_header("Content-type") == "application/json"
        else:
            assert req.get_method() == "GET" and req.data is None and not req.has_header("Content-type")


@pytest.mark.parametrize("hops", [5, 6])
def test_redirect_limit(hops):
    redirects = [_Redirect("/next") for _ in range(hops)]
    server = _Cloud(*redirects, GLB)
    provider = hp.HttpHeroProvider(URL, opener=server.open)
    if hops == 5:
        assert provider.image_to_3d(PNG, seed=0) == GLB
    else:
        with pytest.raises(RuntimeError, match="redirect"):
            provider.image_to_3d(PNG, seed=0)
    assert len(server.requests) == 6 and all(r.closed for r in redirects)


@pytest.mark.parametrize("cls", PROVIDERS[:2])
def test_cloud_requires_https_for_api_downloads_and_redirects(cls):
    target = "http://files.example/out"
    with pytest.raises(ValueError, match="HTTPS"):
        cls(api_key=SECRET, base_url=target)
    provider, server, count = _linked_provider(cls, target, GLB)
    with pytest.raises(ValueError, match="HTTPS"):
        provider.image_to_3d(PNG, seed=0)
    assert len(server.requests) == count
    server = _Cloud(_Redirect(target, 307))
    with pytest.raises(RuntimeError, match="Cross-origin"):
        cls(**server.options).image_to_3d(PNG, seed=0)
    assert len(server.requests) == 1


def test_authenticated_remote_http_requires_https(monkeypatch):
    monkeypatch.setenv("LOCAL_TOKEN", SECRET)
    target = "http://remote.example/gen"
    with pytest.raises(ValueError, match="HTTPS"):
        hp.HttpHeroProvider(target, auth_env="LOCAL_TOKEN")
    with pytest.raises(ValueError, match="HTTPS"):
        hp.HttpHeroProvider("http://localhost/gen", concept_url=target, auth_env="LOCAL_TOKEN")
    assert hp.HttpHeroProvider(target, opener=_Cloud(GLB).open).image_to_3d(PNG, seed=0) == GLB


@pytest.mark.parametrize("cls", PROVIDERS)
def test_one_deadline_covers_all_requests_and_redirects(cls):
    provider, server, count = _linked_provider(cls, URL, _Redirect("/next"), GLB, timeout_s=10)
    timeouts = []

    def slow_open(request, timeout):
        timeouts.append(timeout)
        server.sleep(2 if len(timeouts) <= count + 1 else 10)
        return server.open(request, timeout)

    provider._open = slow_open
    with pytest.raises(RuntimeError, match="timeout"):
        provider.image_to_3d(PNG, seed=0)
    assert timeouts == [10 - 2*i for i in range(count + 2)]


def test_expired_budget_prevents_next_request():
    server = _Cloud(*TRIPO_START)

    def upload(request, timeout):
        server.sleep(1)
        return server.open(request, timeout)

    server.options["opener"] = upload
    with pytest.raises(RuntimeError, match="timeout"):
        hp.TripoHeroProvider(**server.options, timeout_s=1).image_to_3d(PNG, seed=0)
    assert len(server.requests) == 1


@pytest.mark.parametrize("concept", [False, True])
def test_slow_drip_expires_during_read(concept):
    class Drip(BytesIO):
        def read(self, n):
            server.sleep(1)
            return super().read(1)

    stream = Drip(PNG if concept else GLB)
    server = _Cloud(stream)
    provider = hp.HttpHeroProvider(URL, concept_url=URL, opener=server.open, timeout_s=3,
                                   monotonic_fn=lambda: server.clock)
    with pytest.raises(RuntimeError, match="timeout"):
        if concept:
            provider.concept(PNG, brief="", seed=0)
        else:
            provider.image_to_3d(PNG, seed=0)
    assert server.clock == 3 and stream.closed


@pytest.mark.parametrize("bad", [b"glTFgarbage", GLB[:-1], GLB + b"extra", GLB[:4] + bytes(4) + GLB[8:]])
def test_invalid_glb_header_rejected(bad):
    with pytest.raises(ValueError, match="GLB"):
        hp.HttpHeroProvider(URL, opener=_Cloud(bad).open).image_to_3d(PNG, seed=0)


@pytest.mark.parametrize("bad", [GLB.replace(b"JSON", b"XXXX"), GLB.replace(b"BIN\0", b"BIN!"),
                                 GLB.replace(b'"buffers"', b'"unknown"'), GLB.replace(b'{"asset"', b'!"asset"')])
def test_creation_rejects_corrupt_chunks_after_header_check(bad):
    raw = hp.HttpHeroProvider(URL, opener=_Cloud(bad).open).image_to_3d(PNG, seed=0)
    with pytest.raises(ValueError):
        sanitize_generated_glb(raw)


@pytest.mark.parametrize("reply", [b"bad", dict(glb_b64="not base64"), dict(glb_url="file:///tmp/x"),
                                   dict(glb_b64=base64.b64encode(b"glTF" + bytes(253)).decode())])
def test_invalid_or_oversized_envelopes(monkeypatch, reply):
    monkeypatch.setattr(hp, "MAX_BYTES", 256)
    provider = hp.HttpHeroProvider(URL, opener=_Cloud(reply).open)
    with pytest.raises((RuntimeError, ValueError)):
        provider.image_to_3d(PNG, seed=0)


@pytest.mark.parametrize("url", ["", " ", "https://", "http:///asset", "file:///tmp/x", "ftp://host",
                                  "https://user:password@host", "https://@host", "http://a b", "http://a:bad",
                                  "https://host:0", "https://host:65536", "https://host:", "https://a/\tx"])
def test_invalid_urls(url):
    with pytest.raises(ValueError):
        hp.HttpHeroProvider(url)
    with pytest.raises(ValueError):
        hp.HttpHeroProvider(URL, concept_url=url)


@pytest.mark.parametrize("url", [f"https://user:{SECRET}@host:{SECRET}", f"https://[{SECRET}]/"])
def test_malformed_endpoint_does_not_echo_credentials(url):
    for options in (dict(endpoint_url=url), dict(endpoint_url=URL, concept_url=url)):
        with pytest.raises(ValueError, match="Invalid HTTP") as exc:
            hp.HttpHeroProvider(**options)
        assert SECRET not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_normalize_images(fmt):
    data = hp._normalize_png(_image(fmt, (3072, 48)))
    with Image.open(BytesIO(data)) as image:
        assert image.mode == "RGB" and image.format == "PNG" and image.size == (2048, 32)
        if fmt != "JPEG":
            assert image.getpixel((0, 0)) == (242, 242, 242)
    for bad in (b"", b"bad", _image(size=(4097, 1))):
        with pytest.raises(ValueError):
            hp._normalize_png(bad)


@pytest.mark.parametrize("kind,payload", [
    (b"VP8X", bytes(4) + (16383).to_bytes(3, "little") * 2),
    (b"VP8X", bytes(4) + (4096).to_bytes(3, "little") + bytes(3)),
    (b"VP8X", b"\x80" + bytes(9)),
    (b"VP8L", b"\x2f" + (4096 << 14).to_bytes(4, "little")),
    (b"VP8 ", bytes(3) + b"\x9d\x01\x2a\x01\x10\x01\x00"),
    (b"VP8X", bytes(8)), (b"VP8L", bytes(5)), (b"VP8 ", bytes(10)), (b"JUNK", bytes(10)),
])
def test_bad_webp_rejected_before_decoder(monkeypatch, kind, payload):
    chunk = kind + len(payload).to_bytes(4, "little") + payload + bytes(len(payload) % 2)
    raw = b"RIFF" + (4 + len(chunk)).to_bytes(4, "little") + b"WEBP" + chunk
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("opened unsafe WebP"))
    with pytest.raises(ValueError):
        hp._normalize_png(raw)


@pytest.mark.parametrize("lossless", [True, False])
def test_webp_preflight_preserves_valid_images(lossless):
    out = BytesIO()
    Image.new("RGB", (913, 271)).save(out, "WEBP", lossless=lossless)
    raw = out.getvalue()
    assert raw[12:16] == (b"VP8L" if lossless else b"VP8 ")
    assert webp_dimensions(raw) == (913, 271)
    assert Image.open(BytesIO(hp._normalize_png(raw))).size == (913, 271)


@pytest.fixture(params=["live", "in_memory"])
def http_service(request):
    requests = []

    def respond(path, token, payload):
        requests.append((path, token, payload))
        if path == "/redirect":
            return _Redirect("/download")
        return {
            "/raw": GLB,
            "/inline": dict(glb_b64=base64.b64encode(GLB).decode()),
            "/link": dict(glb_url=base + "/download"),
            "/unsafe": dict(glb_url="file:///tmp/asset.glb"),
            "/bad": dict(glb_b64="dGVzdA=="),
            "/concept": dict(image_png_b64=base64.b64encode(PNG).decode()),
            "/png": PNG,
            "/download": GLB,
        }[path]

    if request.param == "in_memory":
        base = "https://local.example"

        def opener(req, timeout):
            data = json.loads(req.data) if req.data else None
            body = respond(req.selector, req.get_header("Authorization"), data)
            if isinstance(body, _Redirect):
                return body
            return BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())

        yield base, requests, opener
        return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, payload):
            body = respond(self.path, self.headers.get("Authorization"), payload)
            if isinstance(body, _Redirect):
                self.send_response(body.status)
                for key, value in body.headers.items():
                    self.send_header(key, value)
                self.end_headers()
                return
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.reply(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def do_GET(self):
            self.reply(None)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        pytest.skip("Loopback socket binding denied by the environment")
    with server as httpd:
        base = f"http://127.0.0.1:{httpd.server_port}"
        thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        try:
            yield base, requests, None
        finally:
            httpd.shutdown()
            thread.join()


@pytest.mark.parametrize("path,concept", [("/raw", "/png"), ("/inline", "/concept"), ("/link", None)])
def test_http(http_service, monkeypatch, path, concept):
    base, requests, opener = http_service
    monkeypatch.setenv("LOCAL_TOKEN", SECRET)
    provider = hp.HttpHeroProvider(base + path, auth_env="LOCAL_TOKEN", opener=opener,
                                   concept_url=base + concept if concept else None)
    sheet = provider.concept(PNG, brief="a chair", seed=13)
    assert sheet == hp._normalize_png(PNG)
    assert provider.image_to_3d(sheet, seed=13) == GLB
    payload = dict(image_png_b64=base64.b64encode(sheet).decode(), seed=13)
    if concept:
        assert requests.pop(0) == (concept, "Bearer " + SECRET, dict(payload, brief="a chair"))
    assert requests.pop(0) == (path, "Bearer " + SECRET, payload)
    assert requests == ([("/download", None, None)] if path == "/link" else [])


def test_http_redirect_closes_without_draining(http_service, monkeypatch):
    base, requests, opener = http_service
    monkeypatch.setenv("LOCAL_TOKEN", SECRET)
    original = hp.HTTPResponse.read

    def checked_read(response, *args):
        if response.status == 302:
            pytest.fail("urllib drained the redirect response")
        return original(response, *args)

    monkeypatch.setattr(hp.HTTPResponse, "read", checked_read)
    provider = hp.HttpHeroProvider(base + "/redirect", auth_env="LOCAL_TOKEN", opener=opener)
    assert provider.image_to_3d(PNG, seed=0) == GLB
    assert requests[0][:2] == ("/redirect", "Bearer " + SECRET)
    assert requests[1:] == [("/download", None, None)]


@pytest.mark.parametrize("path", ["/unsafe", "/bad"])
def test_invalid_http_output(http_service, path):
    base, requests, opener = http_service
    with pytest.raises(ValueError):
        hp.HttpHeroProvider(base + path, opener=opener).image_to_3d(PNG, seed=3)
    assert len(requests) == 1


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True, False, None, "10"])
def test_command_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="Invalid request timing"):
        hp.CommandHeroProvider(["generate"], timeout_s=timeout)


def test_live_command(tmp_path, monkeypatch):
    helper = tmp_path / "generator with spaces.py"
    helper.write_text("""
from pathlib import Path
import os
import sys
src, dst, brief, seed, literal, out, report, payload = sys.argv[1:]
assert src == os.environ['SCENON_HERO_INPUT'] and Path(src).name == 'input.png'
assert dst == os.environ['SCENON_HERO_OUTPUT'] and Path(dst).name == 'output.glb'
assert brief == os.environ['SCENON_HERO_BRIEF'] == 'a chair $HOME {seed}'
assert seed == os.environ['SCENON_HERO_SEED'] == '123'
assert literal == '{}' and out == '--out=' + dst
assert Path(src).read_bytes()[1:4] == b'PNG'
Path(report).write_text(str(Path(src).parent))
Path(dst).write_bytes(bytes.fromhex(payload))
""")
    report = tmp_path / "location"
    run = subprocess.run
    calls = []

    def checked_run(*args, **kwargs):
        calls.append(kwargs["shell"])
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL
        assert not kwargs.get("capture_output") and kwargs["timeout"] == 15
        return run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", checked_run)
    provider = hp.CommandHeroProvider([sys.executable, "-B", str(helper), "{input_png}", "{output_glb}", "{brief}",
                                       "{seed}", "{}", "--out={output_glb}", str(report), GLB.hex()], timeout_s=15)
    sheet = provider.concept(PNG, brief="a chair $HOME {seed}", seed=123)
    raw = provider.image_to_3d(sheet, seed=123)
    assert raw == GLB and load_glb(raw)[0]["asset"]["version"] == "2.0"
    assert calls == [False]
    assert not Path(report.read_text()).exists()


@pytest.mark.parametrize("script", ["import sys; sys.exit('private-provider-key')", "pass",
                                     "import os; os.symlink(os.environ['SCENON_HERO_INPUT'], os.environ['SCENON_HERO_OUTPUT'])"])
def test_command_failures(script):
    provider = hp.CommandHeroProvider([sys.executable, "-B", "-c", script])
    with pytest.raises(RuntimeError, match="command") as err:
        provider.image_to_3d(PNG, seed=5)
    assert SECRET not in str(err.value)


def test_command_timeout_is_sanitized():
    provider = hp.CommandHeroProvider([sys.executable, "-B", "-c", "import time; time.sleep(5)", SECRET], timeout_s=.05)
    with pytest.raises(RuntimeError, match="timeout") as err:
        provider.image_to_3d(PNG, seed=1)
    assert SECRET not in "".join(traceback.format_exception(err.value))


@pytest.mark.parametrize("argv", ["echo", [], ["echo", 1], [""], None])
def test_bad_argv(argv):
    with pytest.raises(ValueError):
        hp.CommandHeroProvider(argv)


def test_factory_and_availability(monkeypatch):
    names = dict(tripo="TRIPO_API_KEY", meshy="MESHY_API_KEY", command="SCENON_HERO_COMMAND",
                 http="SCENON_HERO_HTTP_URL")
    for key in names.values():
        monkeypatch.delenv(key, raising=False)
    for name in (None, "", "none"):
        assert hp.build_hero_provider(name) is None
    with pytest.raises(ValueError):
        hp.build_hero_provider("bogus")
    with pytest.raises(ValueError):
        hp.HttpHeroProvider(URL, auth_env="TRIPO_API_KEY")
    assert hp.provider_availability() == dict.fromkeys(names, False)
    for name, key in names.items():
        with pytest.raises(ValueError, match="Missing " + key):
            hp.build_hero_provider(name)
        monkeypatch.setenv(key, {"http": URL, "command": 'python "my generator.py"'}.get(name, SECRET))
        provider = hp.build_hero_provider(name, model_version="custom")
        assert provider.provider_id == name and provider.model_version == "custom"
    available = hp.provider_availability()
    assert available == dict.fromkeys(names, True) and all(type(x) is bool for x in available.values())
    assert SECRET not in repr(available)
    assert hp.build_hero_provider("command").argv == ("python", "my generator.py")
    assert hp.build_hero_provider("command", command=["custom"]).argv == ("custom",)
    assert hp.build_hero_provider("http", endpoint=URL + "/2").endpoint_url == URL + "/2"
