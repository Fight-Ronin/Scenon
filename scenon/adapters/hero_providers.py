"""Opt-in image-to-3D adapters. Only configured API endpoints receive credentials."""
import base64
from collections.abc import Sequence
from http.client import HTTPResponse, LineTooLong
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request

from PIL import Image

from .hero_http import (LOOPBACK, MAX_REDIRECTS, REDIRECTS, set_response_timeout, bound_response, direct_opener,
                        origin_of, redirect_url, remaining_time, resolve_url, validate_url as _validate_url)

MAX_BYTES = 32 << 20
MAX_IMAGE_EDGE = 2048
_MAX_BASE64 = 4 * ((MAX_BYTES + 2) // 3)
_ENV = {"tripo": "TRIPO_API_KEY", "meshy": "MESHY_API_KEY",
        "http": "SCENON_HERO_HTTP_URL", "command": "SCENON_HERO_COMMAND"}


def _webp_size(raw):
    """Preflight the canvas before Pillow can allocate a WebP decoder."""
    if raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return None
    if len(raw) < 20 or int.from_bytes(raw[4:8], "little") != len(raw) - 8:
        raise ValueError("Invalid WebP container")
    kind, length = struct.unpack_from("<4sI", raw, 12)
    if 20 + length + (length & 1) > len(raw):
        raise ValueError("Truncated WebP chunk")
    if kind == b"VP8X" and length == 10 and not raw[20] & 0xc1 and raw[21:24] == bytes(3):
        return 1 + int.from_bytes(raw[24:27], "little"), 1 + int.from_bytes(raw[27:30], "little")
    if kind == b"VP8L" and length >= 5 and raw[20] == 0x2f:
        bits = int.from_bytes(raw[21:25], "little")
        if bits >> 29 == 0:
            return 1 + (bits & 0x3fff), 1 + ((bits >> 14) & 0x3fff)
    if kind == b"VP8 " and length >= 10 and not raw[20] & 1 and raw[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack_from("<HH", raw, 26)
        if w & 0x3fff and h & 0x3fff:
            return w & 0x3fff, h & 0x3fff
    raise ValueError("Invalid WebP dimensions")


def _normalize_png(raw: bytes, *, max_edge: int = MAX_IMAGE_EDGE, min_edge: int = 1) -> bytes:
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("Invalid concept image size")
    try:
        size = _webp_size(raw)
        if not 1 <= min_edge <= max_edge or (size and (max(size) > 4096 or math.prod(size) > 16_777_216)):
            raise ValueError
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as src:
            if max(src.size) > 4096 or (size and src.size != size):
                raise ValueError
            rgba = src.convert("RGBA")
            image = Image.new("RGB", src.size, "#f2f2f2")
            image.paste(rgba, mask=rgba.getchannel("A"))
            scale = min(max_edge / max(src.size), max(1, min_edge / min(src.size)))
            if scale != 1:
                size = tuple(max(1, round(x * scale)) for x in src.size)
                image = image.resize(size, Image.Resampling.LANCZOS)
            if min(image.size) < min_edge:
                padded = Image.new("RGB", tuple(max(min_edge, x) for x in image.size), "#f2f2f2")
                padded.paste(image, ((padded.width - image.width) // 2, (padded.height - image.height) // 2))
                image = padded
            out = BytesIO()
            image.save(out, "PNG")
    except Exception:
        raise ValueError("Invalid or oversized concept image") from None
    if out.tell() > MAX_BYTES:
        raise ValueError("Concept exceeds byte limit")
    return out.getvalue()


class _TooLarge(ValueError):
    pass


def _read_bounded(resp, limit: int = MAX_BYTES, *, label: str = "response",
                  deadline=None, now=time.monotonic) -> bytes:
    out = BytesIO()
    # HTTPResponse.read(n) can wait for n bytes even when the peer only trickles data.
    if isinstance(resp, HTTPResponse):
        bound_response(resp, deadline, now)
        read = resp.read1
    else:
        read = resp.read
    while True:
        if deadline is not None:
            set_response_timeout(resp, remaining_time(deadline, now))
        try:
            chunk = read(min(65536, limit - out.tell() + 1))
        except LineTooLong:
            raise _TooLarge("HTTP framing exceeds byte limit") from None
        if deadline is not None:
            remaining_time(deadline, now)
        if not chunk:
            return out.getvalue()
        if out.tell() + len(chunk) > limit:
            raise _TooLarge(f"{label} exceeds byte limit")
        out.write(chunk)


def _multipart_png(field_name: str, filename: str, png_bytes: bytes) -> tuple[bytes, str]:
    boundary = secrets.token_hex(24)
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field_name}"; '
            f'filename="{filename}"\r\nContent-Type: image/png\r\n\r\n')
    return (head.encode() + png_bytes + f"\r\n--{boundary}--\r\n".encode(),
            f"multipart/form-data; boundary={boundary}")


def _safe_http_error(provider_id: str, exc: Exception) -> RuntimeError:
    if isinstance(exc, HTTPError) and isinstance(exc.code, int):
        return RuntimeError(f"{provider_id} HTTP {int(exc.code)} request failed")
    if isinstance(exc, URLError):
        exc = exc.reason
    reason = "timeout" if isinstance(exc, TimeoutError) else "transport error"
    return RuntimeError(f"{provider_id} {reason}")


def _glb(raw: bytes) -> bytes:
    # The creation sanitizer owns chunk parsing, scene validation and decoding.
    if (len(raw) < 12 or len(raw) > MAX_BYTES or raw[:4] != b"glTF"
            or struct.unpack_from("<II", raw, 4) != (2, len(raw))):
        raise ValueError("Invalid or oversized GLB")
    return raw


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _unpack(value):
    if isinstance(value, str) and len(value) <= _MAX_BASE64:
        try:
            raw = base64.b64decode(value, validate=True)
            if len(raw) <= MAX_BYTES:
                return raw
        except ValueError:
            pass
    raise ValueError("Invalid or oversized base64 response")


def _object(raw, provider):
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except (ValueError, RecursionError):
        pass
    raise RuntimeError(f"{provider} invalid JSON response")


def _field(data, key, provider):
    value = data.get(key) if isinstance(data, dict) else None
    if isinstance(value, str) and value and not re.search(r"[\ud800-\udfff]", value):
        return value
    raise RuntimeError(f"{provider} missing {key}")


def _token(name, value=None):
    token = os.environ.get(name) if value is None else value
    if not token or not token.strip():
        raise ValueError(f"Missing {name}")
    return token


def _check_timeout(timeout_s):
    if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
            or not 0 < timeout_s < math.inf):
        raise ValueError("Invalid request timing")


class _Transport:
    _cloud = True
    _auth_header = ("Authorization", "Bearer ")
    default_front = "-Z"

    def __init__(self, model_version, token, timeout_s, opener, sleep_fn, monotonic_fn, resolve_fn,
                 poll_interval_s=2.0):
        _check_timeout(timeout_s)
        if not math.isfinite(poll_interval_s) or poll_interval_s < 0:
            raise ValueError("Invalid request timing")
        self.model_version = model_version
        self._token = token
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self._open = direct_opener() if opener is None else opener
        self._resolve = socket.getaddrinfo if opener is None and resolve_fn is None else resolve_fn
        self._sleep = sleep_fn or time.sleep
        self._now = monotonic_fn or time.monotonic

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        return _normalize_png(crop_png)

    def config_fingerprint(self) -> dict:
        return {"base_url": self.base_url}

    def _response(self, req, timeout):
        try:
            return self._open(req, timeout=timeout)
        except HTTPError as exc:
            # Handle urllib's redirects exactly like a returned 3xx response.
            return exc

    def _resolve_addresses(self, url, deadline):
        try:
            return resolve_url(url, self._resolve, deadline=deadline, now_fn=self._now)
        except ValueError:
            # resolve_url already sanitizes lookup failures and unsafe addresses.
            raise
        except Exception as exc:
            error = _safe_http_error(self.provider_id, exc)
        raise error

    def _request(self, url, data=None, *, deadline, content_type="application/json", download=False,
                 loopback_origin=None):
        """Return the body and any loopback permission still valid for a linked download."""
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        original_origin = origin_of(url)
        for hop in range(MAX_REDIRECTS + 1):
            require_https = self._cloud or (bool(self._token) and not download)
            _validate_url(url, https=require_https, loopback_origin=loopback_origin)
            if loopback_origin is not None and origin_of(url) != loopback_origin:
                loopback_origin = None
            req = Request(url, data=data)
            req.deadline, req.now_fn = deadline, self._now
            if data is not None:
                req.add_header("Content-Type", content_type)
            if self._token and not download and not hop:
                name, prefix = self._auth_header
                req.add_unredirected_header(name, prefix + self._token)
            if self._resolve is not None:
                req.addresses = self._resolve_addresses(url, deadline)
            try:
                with self._response(req, remaining_time(deadline, self._now)) as resp:
                    remaining_time(deadline, self._now)
                    status = getattr(resp, "status", None)
                    if status in REDIRECTS:
                        location = resp.headers.get("Location") or resp.headers.get("location")
                    elif isinstance(status, int) and status >= 300:
                        raise HTTPError(url, status, "", {}, None)
                    else:
                        raw = _read_bounded(resp, MAX_BYTES, deadline=deadline, now=self._now)
                        return raw, loopback_origin
            except (_TooLarge, LineTooLong):
                error = ValueError(f"{self.provider_id} response exceeds byte limit")
            except Exception as exc:
                error = _safe_http_error(self.provider_id, exc)
            else:
                if hop == MAX_REDIRECTS:
                    raise RuntimeError(f"{self.provider_id} too many redirects")
                url = redirect_url(url, location)
                upload = data is not None or req.get_method() in ("POST", "PUT", "PATCH")
                if upload and origin_of(url) != original_origin:
                    raise RuntimeError("Cross-origin upload redirect rejected")
                if status in (301, 302, 303):
                    data = None
                continue
            # Leave the exception handler so transport details aren't chained.
            raise error

    def _json(self, url, data=None, **kwargs):
        raw, _ = self._request(url, data, **kwargs)
        return _object(raw, self.provider_id)

    def _download(self, url, deadline, loopback_origin=None):
        raw, _ = self._request(url, download=True, deadline=deadline, loopback_origin=loopback_origin)
        return _glb(raw)

    def _poll(self, path, task_id, success, failed, *, deadline, nested=False):
        url = path + "/" + quote(task_id, safe="")
        while self._now() < deadline:
            data = self._json(url, deadline=deadline)
            if self._now() >= deadline:
                break
            if nested:
                data = data.get("data")
            status = _field(data, "status", self.provider_id)
            if status == success:
                return data
            if status in failed:
                raise RuntimeError(f"{self.provider_id} task {status}")
            self._sleep(min(self.poll_interval_s, max(0, deadline - self._now())))
        raise RuntimeError(f"{self.provider_id} task timeout")


class TripoHeroProvider(_Transport):
    """Crop-only image reconstruction. The concept step ignores the text brief."""

    provider_id = "tripo"
    supports_brief = False
    default_front = "+X"

    def __init__(self, api_key=None, *, model_version="v3.5-20261108",
                 base_url="https://openapi.tripo3d.ai/v3", timeout_s=300.0, poll_interval_s=2.0,
                 opener=None, sleep_fn=None, monotonic_fn=None, resolve_fn=None):
        super().__init__(model_version, _token("TRIPO_API_KEY", api_key), timeout_s,
                         opener, sleep_fn, monotonic_fn, resolve_fn, poll_interval_s)
        self.base_url = _validate_url(base_url, https=True).rstrip("/")

    def image_to_3d(self, sheet_png: bytes, *, seed: int) -> bytes:
        deadline = self._now() + self.timeout_s
        body, mime = _multipart_png("file", "input.png", _normalize_png(sheet_png))
        upload = self._json(self.base_url + "/files", body, content_type=mime, deadline=deadline)
        uploaded = upload.get("data")
        field = "image_token" if isinstance(uploaded, dict) and not uploaded.get("file_token") else "file_token"
        token = _field(uploaded, field, self.provider_id)
        payload = dict(input=token, model=self.model_version, face_limit=100_000,
                       texture=True, pbr=True, model_seed=int(seed))
        task = self._json(self.base_url + "/generation/image-to-model", payload, deadline=deadline)
        task_id = _field(task.get("data"), "task_id", self.provider_id)
        data = self._poll(self.base_url + "/tasks", task_id, "success",
                          ("failed", "cancelled", "banned", "expired"), nested=True, deadline=deadline)
        output = data.get("output")
        if not isinstance(output, dict):
            raise RuntimeError("tripo missing output")
        url = output.get("model_url") or output.get("pbr_model") or _field(output, "model", self.provider_id)
        return self._download(url, deadline)


class MeshyHeroProvider(_Transport):
    """Crop-only reconstruction without text conditioning. Meshy v1 EOL is scheduled for 2027-03-15."""

    provider_id = "meshy"
    supports_brief = False

    def __init__(self, api_key=None, *, model_version="meshy-7.5",
                 base_url="https://api.meshy.ai/openapi/v1", timeout_s=300.0, poll_interval_s=2.0,
                 opener=None, sleep_fn=None, monotonic_fn=None, resolve_fn=None):
        super().__init__(model_version, _token("MESHY_API_KEY", api_key), timeout_s,
                         opener, sleep_fn, monotonic_fn, resolve_fn, poll_interval_s)
        self.base_url = _validate_url(base_url, https=True).rstrip("/")

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        return _normalize_png(crop_png, min_edge=32)

    def image_to_3d(self, sheet_png: bytes, *, seed: int) -> bytes:
        deadline = self._now() + self.timeout_s
        path = self.base_url + "/image-to-3d"
        png = _normalize_png(sheet_png, min_edge=32)
        task = self._json(path, {"image_url": "data:image/png;base64," + _b64(png),
                                 "ai_model": self.model_version, "should_texture": True,
                                 "should_remesh": True, "target_polycount": 100_000,
                                 "enable_pbr": True, "seed": int(seed)}, deadline=deadline)
        task_id = _field(task, "result", self.provider_id)
        data = self._poll(path, task_id, "SUCCEEDED", ("FAILED", "EXPIRED", "CANCELED"), deadline=deadline)
        return self._download(_field(data.get("model_urls"), "glb", self.provider_id), deadline)


def _loopback_origin(url):
    origin = origin_of(url)
    return origin if origin[1] in LOOPBACK else None


class HttpHeroProvider(_Transport):
    provider_id = "http"
    _cloud = False

    def __init__(self, endpoint_url, *, concept_url=None, auth_env=None, model_version="http-1",
                 timeout_s=300.0, opener=None, sleep_fn=None, monotonic_fn=None, resolve_fn=None):
        self._endpoint_origin = _loopback_origin(endpoint_url)
        self._concept_origin = _loopback_origin(concept_url) if concept_url else None
        self.endpoint_url = _validate_url(endpoint_url, https=bool(auth_env), loopback_origin=self._endpoint_origin)
        self.concept_url = None
        if concept_url is not None:
            self.concept_url = _validate_url(concept_url, https=bool(auth_env), loopback_origin=self._concept_origin)
        self.supports_brief = bool(self.concept_url)
        super().__init__(model_version, _token(auth_env) if auth_env else None, timeout_s,
                         opener, sleep_fn, monotonic_fn, resolve_fn)

    def config_fingerprint(self) -> dict:
        return {"endpoint_url": self.endpoint_url, "concept_url": self.concept_url}

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        deadline = self._now() + self.timeout_s
        png = _normalize_png(crop_png)
        if not self.concept_url:
            return png
        data = {"image_png_b64": _b64(png), "brief": brief, "seed": int(seed)}
        raw, _ = self._request(self.concept_url, data, deadline=deadline,
                               loopback_origin=self._concept_origin)
        if raw.lstrip().startswith(b"{"):
            raw = _unpack(_object(raw, self.provider_id).get("image_png_b64"))
        return _normalize_png(raw)

    def image_to_3d(self, sheet_png: bytes, *, seed: int) -> bytes:
        deadline = self._now() + self.timeout_s
        data = {"image_png_b64": _b64(_normalize_png(sheet_png)), "seed": int(seed)}
        raw, origin = self._request(self.endpoint_url, data, deadline=deadline,
                                    loopback_origin=self._endpoint_origin)
        if raw.startswith(b"glTF"):
            return _glb(raw)
        result = _object(raw, self.provider_id)
        if "glb_b64" in result:
            return _glb(_unpack(result["glb_b64"]))
        return self._download(_field(result, "glb_url", self.provider_id), deadline, origin)


class CommandHeroProvider:
    """Run a local generator. The most recent concept supplies the brief for the CLI."""
    provider_id = "command"
    supports_brief = True
    default_front = "-Z"

    def __init__(self, argv: Sequence[str], *, model_version="cli-1", timeout_s=300.0):
        if (not isinstance(argv, Sequence) or isinstance(argv, str) or not argv
                or not all(isinstance(arg, str) for arg in argv) or not argv[0].strip()):
            raise ValueError("Expected a nonempty command argument sequence")
        _check_timeout(timeout_s)
        self.argv = tuple(argv)
        self.model_version = model_version
        self.timeout_s = timeout_s
        self._brief = ""

    def config_fingerprint(self) -> dict:
        return {"argv": list(self.argv)}

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        png = _normalize_png(crop_png)
        self._brief = brief
        return png

    def image_to_3d(self, sheet_png: bytes, *, seed: int) -> bytes:
        return self._run_image_to_3d(sheet_png, seed=seed, brief=self._brief)

    def _run_image_to_3d(self, sheet_png: bytes, *, seed: int, brief: str) -> bytes:
        with TemporaryDirectory() as folder:
            src, dst = Path(folder) / "input.png", Path(folder) / "output.glb"
            src.write_bytes(_normalize_png(sheet_png))
            values = dict(input_png=str(src), output_glb=str(dst), brief=brief, seed=str(int(seed)))
            cmd = [re.sub(r"{(input_png|output_glb|brief|seed)}", lambda m: values[m[1]], arg)
                   for arg in self.argv]
            env = dict(os.environ, SCENON_HERO_INPUT=str(src), SCENON_HERO_OUTPUT=str(dst),
                       SCENON_HERO_BRIEF=brief, SCENON_HERO_SEED=values["seed"])
            try:
                result = subprocess.run(cmd, shell=False, timeout=self.timeout_s, env=env,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                raise RuntimeError("command timeout") from None
            except (OSError, ValueError, subprocess.SubprocessError):
                raise RuntimeError("command execution failed") from None
            if result.returncode:
                raise RuntimeError(f"command failed with exit code {result.returncode}")
            if dst.is_symlink() or not dst.is_file():
                raise RuntimeError("command missing regular output.glb")
            def open_output(path, flags):
                return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))

            try:
                with open(dst, "rb", opener=open_output) as stream:
                    return _glb(_read_bounded(stream, label="command GLB"))
            except OSError:
                raise RuntimeError("command output unavailable") from None


class ComposedHeroProvider:
    """Use a separate concept stage and only the mesh stage of a hero adapter."""

    def __init__(self, concept_provider, mesh_provider):
        if not callable(getattr(concept_provider, "concept", None)):
            raise ValueError("concept_provider requires a callable concept method")
        self.concept_provider = concept_provider
        self.mesh_provider = mesh_provider
        self.supports_brief = getattr(concept_provider, "supports_brief", True) is not False
        self.provider_id = f"{concept_provider.provider_id}+{mesh_provider.provider_id}"
        self.model_version = f"{concept_provider.model_version}+{mesh_provider.model_version}"
        self.default_front = getattr(mesh_provider, "default_front", "-Z")
        self._min_edge = 32 if mesh_provider.provider_id == "meshy" else 1

    def config_fingerprint(self) -> dict:
        def stage(provider):
            fingerprint = getattr(provider, "config_fingerprint", None)
            return {"provider": provider.provider_id, "model": provider.model_version,
                    "config": fingerprint() if callable(fingerprint) else {}}

        return {"concept": stage(self.concept_provider), "mesh": stage(self.mesh_provider)}

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        sheet = self.concept_provider.concept(crop_png, brief=brief, seed=seed)
        return _normalize_png(sheet, min_edge=self._min_edge)

    def image_to_3d(self, sheet_png: bytes, *, seed: int) -> bytes:
        mesh = self.mesh_provider
        if isinstance(mesh, CommandHeroProvider):
            return mesh._run_image_to_3d(sheet_png, seed=seed, brief="")
        return mesh.image_to_3d(sheet_png, seed=seed)


def build_hero_provider(name: str | None, *, endpoint: str | None = None,
                        command: str | Sequence[str] | None = None,
                        model_version: str | None = None, concept_provider=None) -> object | None:
    options = {} if model_version is None else {"model_version": model_version}
    if name in (None, "", "none"):
        if concept_provider is not None:
            raise ValueError("concept_provider requires a hero provider")
        return None
    if name == "tripo":
        mesh = TripoHeroProvider(**options)
    elif name == "meshy":
        mesh = MeshyHeroProvider(**options)
    elif name == "http":
        mesh = HttpHeroProvider(endpoint or _token(_ENV[name]), **options)
    elif name == "command":
        if command is None:
            command = _token(_ENV[name])
        mesh = CommandHeroProvider(shlex.split(command) if isinstance(command, str) else command, **options)
    else:
        raise ValueError("Unknown hero provider")
    return mesh if concept_provider is None else ComposedHeroProvider(concept_provider, mesh)


def provider_availability() -> dict[str, bool]:
    return {name: bool(os.environ.get(key, "").strip()) for name, key in _ENV.items()}
