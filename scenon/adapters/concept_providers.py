"""Opt-in crop and brief to PNG adapters for two-stage hero generation."""
from collections.abc import Sequence
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .hero_http import origin_of, validate_url
from .hero_providers import (
    MAX_BYTES, ComposedHeroProvider as ComposedHeroProvider, _Transport, _b64, _check_timeout,
    _field, _loopback_origin, _multipart_png, _normalize_png, _object, _read_bounded, _token, _unpack,
)

_ENV = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY",
        "http": "SCENON_CONCEPT_HTTP_URL", "command": "SCENON_CONCEPT_COMMAND"}


def concept_provider_availability() -> dict[str, bool]:
    return {name: bool(os.environ.get(key, "").strip()) for name, key in _ENV.items()}


def _first(data, key):
    items = data.get(key)
    return items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else {}


class _ConceptTransport(_Transport):
    """Share the hero transport's pinned DNS, redirect policy, deadlines and bounded reads."""

    def __init__(self, model_version, token, *, timeout_s=300.0, opener=None, monotonic_fn=None, resolve_fn=None):
        super().__init__(model_version, token, timeout_s, opener, None, monotonic_fn, resolve_fn)

    def config_fingerprint(self) -> dict:
        return {"base_url": self.base_url, "model": self.model_version}

    def _image(self, encoded):
        try:
            return _normalize_png(_unpack(encoded))
        except ValueError:
            error = RuntimeError(f"{self.provider_id} invalid concept image")
        raise error


class GeminiConceptProvider(_ConceptTransport):
    provider_id = "gemini"
    _auth_header = ("x-goog-api-key", "")

    def __init__(self, api_key=None, *, model_version="gemini-2.5-flash-image",
                 base_url="https://generativelanguage.googleapis.com/v1beta", **options):
        self.base_url = validate_url(base_url, https=True).rstrip("/")
        super().__init__(model_version, _token(_ENV[self.provider_id], api_key), **options)

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        deadline = self._now() + self.timeout_s
        url = f"{self.base_url}/models/{quote(self.model_version, safe='')}:generateContent"
        image = {"mime_type": "image/png", "data": _b64(_normalize_png(crop_png))}
        payload = {"contents": [{"parts": [{"inline_data": image}, {"text": brief}]}],
                   "generationConfig": {"responseModalities": ["IMAGE"], "seed": int(seed)}}
        response = self._json(url, payload, deadline=deadline)
        content = _first(response, "candidates").get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if isinstance(parts, list):
            for part in parts:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if not isinstance(inline, dict):
                    continue
                mime = inline.get("mimeType") or inline.get("mime_type")
                if isinstance(mime, str) and mime.startswith("image/") and inline.get("data"):
                    return self._image(inline["data"])
        raise RuntimeError("gemini missing concept image")


class OpenAIConceptProvider(_ConceptTransport):
    provider_id = "openai"

    def __init__(self, api_key=None, *, model_version="gpt-image-2.6-flare",
                 base_url="https://api.openai.com/v1", **options):
        self.base_url = validate_url(base_url, https=True).rstrip("/")
        super().__init__(model_version, _token(_ENV[self.provider_id], api_key), **options)

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        deadline = self._now() + self.timeout_s
        image, mime = _multipart_png("image", "input.png", _normalize_png(crop_png))
        boundary = mime.split("boundary=", 1)[1]
        fields = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
                         for name, value in (("model", self.model_version), ("prompt", brief)))
        response = self._json(self.base_url + "/images/edits", fields.encode() + image,
                              content_type=mime, deadline=deadline)
        result = _first(response, "data")
        if "b64_json" in result:
            return self._image(result["b64_json"])
        url = _field(result, "url", self.provider_id)
        raw, _ = self._request(url, download=True, deadline=deadline)
        return _normalize_png(raw)


class HttpConceptProvider(_ConceptTransport):
    provider_id = "http"

    def __init__(self, endpoint_url, *, auth_env=None, model_version="http-1", **options):
        self._origin = _loopback_origin(endpoint_url)
        # validate_url exempts a configured loopback origin from the HTTPS check.
        if auth_env and origin_of(endpoint_url)[0] != "https":
            raise ValueError("Expected an HTTPS URL")
        self.endpoint_url = validate_url(endpoint_url, https=True, loopback_origin=self._origin)
        super().__init__(model_version, _token(auth_env) if auth_env else None, **options)

    def config_fingerprint(self) -> dict:
        return {"endpoint_url": self.endpoint_url}

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        deadline = self._now() + self.timeout_s
        payload = {"image_png_b64": _b64(_normalize_png(crop_png)), "brief": brief, "seed": int(seed)}
        raw, _ = self._request(self.endpoint_url, payload, deadline=deadline, loopback_origin=self._origin)
        if raw.lstrip().startswith(b"{"):
            raw = _unpack(_object(raw, self.provider_id).get("image_png_b64"))
        return _normalize_png(raw)


class CommandConceptProvider:
    """Run a local image editor in a private temporary directory."""
    provider_id = "command"
    model_version = "cli-1"

    def __init__(self, argv: Sequence[str], *, model_version="cli-1", timeout_s=300.0):
        if (not isinstance(argv, Sequence) or isinstance(argv, str) or not argv
                or not all(isinstance(arg, str) for arg in argv) or not argv[0].strip()):
            raise ValueError("Expected a nonempty command argument sequence")
        _check_timeout(timeout_s)
        self.argv = tuple(argv)
        self.model_version = model_version
        self.timeout_s = timeout_s

    def config_fingerprint(self) -> dict:
        return {"argv": list(self.argv)}

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes:
        with TemporaryDirectory() as folder:
            src, dst = Path(folder) / "input.png", Path(folder) / "output.png"
            src.write_bytes(_normalize_png(crop_png))
            values = dict(input_png=str(src), output_png=str(dst), brief=brief, seed=str(int(seed)))
            cmd = [re.sub(r"{(input_png|output_png|brief|seed)}", lambda m: values[m[1]], arg)
                   for arg in self.argv]
            env = dict(os.environ, SCENON_CONCEPT_INPUT=str(src), SCENON_CONCEPT_OUTPUT=str(dst),
                       SCENON_CONCEPT_BRIEF=brief, SCENON_CONCEPT_SEED=values["seed"])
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
                raise RuntimeError("command missing regular output.png")

            def open_output(path, flags):
                return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

            try:
                with open(dst, "rb", opener=open_output) as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        raise RuntimeError("command missing regular output.png")
                    raw = _read_bounded(stream, MAX_BYTES, label="command image")
            except OSError:
                raise RuntimeError("command output unavailable") from None
            return _normalize_png(raw)


def validate_concept_options(name: str | None, *, endpoint=None, command=None):
    if endpoint is not None and name != "http":
        raise ValueError("--concept-endpoint requires --concept-provider http")
    if endpoint is not None and (not isinstance(endpoint, str) or not endpoint.strip()):
        raise ValueError("--concept-endpoint must be a nonempty HTTP(S) URL")
    if command is not None and name != "command":
        raise ValueError("--concept-command requires --concept-provider command")


def build_concept_provider(name: str | None, *, endpoint=None, command=None, model_version=None):
    validate_concept_options(name, endpoint=endpoint, command=command)
    options = {} if model_version is None else {"model_version": model_version}
    if name in (None, "", "none"):
        return None
    if name == "gemini":
        return GeminiConceptProvider(**options)
    if name == "openai":
        return OpenAIConceptProvider(**options)
    if name == "http":
        return HttpConceptProvider(endpoint if endpoint is not None else _token(_ENV[name]), **options)
    if name == "command":
        if command is None:
            command = _token(_ENV[name])
        return CommandConceptProvider(shlex.split(command) if isinstance(command, str) else command, **options)
    raise ValueError("Unknown concept provider")
