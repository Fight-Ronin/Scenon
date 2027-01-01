"""Offline contracts for brief-aware image adapters and composition with hero providers."""
import base64
from email.parser import BytesParser
from email.policy import default
from io import BytesIO
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import traceback
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from PIL import Image
import pytest

from scenon import cli
from scenon.adapters import concept_providers as cp, hero_providers as hp
from scenon.core.glb import encode_glb
from scenon.create.restyle import restyle_world


SECRET = "private-concept-key"
BRIEF = "Glazed urn • {seed} $(echo test)"
ARGS = dict(brief=BRIEF, seed=17)
CDN = "https://files.example/art.png?signature=private-link"
ENV = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY",
       "http": "SCENON_CONCEPT_HTTP_URL", "command": "SCENON_CONCEPT_COMMAND"}
ENDPOINT = "http://localhost:9000/edit"
ENDPOINT_ERROR = "--concept-endpoint requires --concept-provider http"
COMMAND_ERROR = "--concept-command requires --concept-provider command"


def _image(fmt="PNG", size=(16, 16)):
    out = BytesIO()
    Image.new("RGB", size, "orange").save(out, fmt)
    return out.getvalue()


PNG = _image()
B64 = base64.b64encode(PNG).decode()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for key in ENV.values():
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(hp, "direct_opener", lambda: Mock(side_effect=AssertionError("Unexpected request")))
    monkeypatch.setattr(hp.socket, "getaddrinfo", Mock(side_effect=AssertionError("Unexpected DNS")))


def _opener(*responses):
    return Mock(side_effect=[BytesIO(json.dumps(r).encode()) if isinstance(r, dict) else
                             BytesIO(r) if isinstance(r, bytes) else r for r in responses])


def _redirect(location, code=307):
    return HTTPError("https://api.example", code, SECRET, {"Location": location}, BytesIO())


def _gemini(*parts):
    return {"candidates": [{"content": {"parts": list(parts)}}]}


def _check_png(raw, size=(16, 16)):
    assert len(raw) <= hp.MAX_BYTES
    with Image.open(BytesIO(raw)) as image:
        assert (image.format, image.mode, image.size) == ("PNG", "RGB", size)


def test_availability_and_factories(monkeypatch):
    assert cp.concept_provider_availability() == dict.fromkeys(ENV, False)
    for name in (None, "", "none"):
        assert cp.build_concept_provider(name) is None
    with pytest.raises(ValueError, match="Unknown concept provider"):
        cp.build_concept_provider("other")
    for name, key in ENV.items():
        monkeypatch.setenv(key, "  ")
        assert cp.concept_provider_availability()[name] is False
        with pytest.raises(ValueError, match=key):
            cp.build_concept_provider(name)
        monkeypatch.setenv(key, {"http": "http://localhost", "command": 'edit "two words"'}.get(name, SECRET))
        provider = cp.build_concept_provider(name, model_version="pinned")
        assert (provider.provider_id, provider.model_version) == (name, "pinned")
        assert SECRET not in str(provider.config_fingerprint())
    assert cp.concept_provider_availability() == dict.fromkeys(ENV, True)
    assert cp.build_concept_provider("command").argv == ("edit", "two words")
    assert cp.build_concept_provider("command", command=["local"]).argv == ("local",)
    assert cp.build_concept_provider("http", endpoint="https://custom.example").endpoint_url == "https://custom.example"


@pytest.mark.parametrize("name,options,expected", [
    ("openai", {"endpoint": ENDPOINT}, ENDPOINT_ERROR),
    ("gemini", {"command": "echo hi"}, COMMAND_ERROR),
    ("http", {"command": "echo hi"}, COMMAND_ERROR),
    ("command", {"endpoint": ENDPOINT}, ENDPOINT_ERROR),
    (None, {"endpoint": ENDPOINT}, ENDPOINT_ERROR),
    ("", {"command": ""}, COMMAND_ERROR),
    ("none", {"command": "edit"}, COMMAND_ERROR),
])
def test_factory_rejects_misrouted_options_before_credentials(name, options, expected, monkeypatch):
    with patch.object(cp, "_token", wraps=cp._token) as token:
        with pytest.raises(ValueError, match=expected):
            cp.build_concept_provider(name, **options)
        token.assert_not_called()
    if name == "openai":
        monkeypatch.setenv("OPENAI_API_KEY", SECRET)
        with pytest.raises(ValueError, match=expected):
            cp.build_concept_provider(name, **options)


@pytest.mark.parametrize("field,mime", [("inlineData", "mimeType"), ("inline_data", "mime_type")])
def test_gemini_request_and_first_image(field, mime):
    opener = _opener(_gemini({"text": "preface"}, {field: {mime: "text/plain", "data": SECRET}},
                             {field: {mime: "image/png", "data": B64}},
                             {field: {mime: "image/png", "data": SECRET}}))
    provider = cp.GeminiConceptProvider(SECRET, opener=opener)
    _check_png(provider.concept(PNG, **ARGS))
    req = opener.call_args.args[0]
    base = "https://generativelanguage.googleapis.com/v1beta"
    assert provider.config_fingerprint() == {"base_url": base, "model": "gemini-2.5-flash-image"}
    assert req.full_url == base + "/models/gemini-2.5-flash-image:generateContent"
    assert req.get_method() == "POST" and req.get_header("Content-type") == "application/json"
    assert req.unredirected_hdrs == {"X-goog-api-key": SECRET}
    assert SECRET not in req.full_url and "?" not in req.full_url
    assert json.loads(req.data) == {
        "contents": [{"parts": [{"inline_data": {"mime_type": "image/png", "data": B64}}, {"text": BRIEF}]}],
        "generationConfig": {"responseModalities": ["IMAGE"], "seed": 17}}


def test_gemini_quoted_model_and_redirect_drops_key():
    opener = _opener(_redirect("/step"), _gemini({"inlineData": {"mimeType": "image/png", "data": B64}}))
    provider = cp.GeminiConceptProvider(SECRET, model_version="a/b ?#", opener=opener)
    _check_png(provider.concept(PNG, **ARGS))
    first, second = [call.args[0] for call in opener.call_args_list]
    assert first.full_url.endswith("/models/a%2Fb%20%3F%23:generateContent")
    assert second.data == first.data and not second.has_header("X-goog-api-key")


@pytest.mark.parametrize("result", [
    {"error": SECRET}, {"candidates": [None]}, _gemini({"text": SECRET}),
    _gemini({"inlineData": {"mimeType": "image/png", "data": SECRET}}),
    _gemini({"inline_data": {"mime_type": "image/jpeg", "data": "YWJj"}}),
])
def test_gemini_invalid_or_missing_image(result):
    with pytest.raises(RuntimeError, match="gemini") as err:
        cp.GeminiConceptProvider(SECRET, opener=_opener(result)).concept(PNG, **ARGS)
    assert SECRET not in "".join(traceback.format_exception(err.value))
    assert err.value.__cause__ is None and err.value.__context__ is None


def test_openai_edit_multipart_and_base64_priority():
    opener = _opener({"data": [{"b64_json": B64, "url": CDN}]})
    provider = cp.OpenAIConceptProvider(SECRET, opener=opener)
    _check_png(provider.concept(PNG, **ARGS))
    assert provider.config_fingerprint() == {"base_url": "https://api.openai.com/v1", "model": "gpt-image-2.6-flare"}
    opener.assert_called_once()
    req = opener.call_args.args[0]
    assert req.full_url == "https://api.openai.com/v1/images/edits" and req.get_method() == "POST"
    assert req.unredirected_hdrs == {"Authorization": "Bearer " + SECRET}
    header = f"Content-Type: {req.get_header('Content-type')}\r\n\r\n"
    form = BytesParser(policy=default).parsebytes(header.encode() + req.data)
    assert form.get_content_type() == "multipart/form-data"
    parts = {part.get_param("name", header="content-disposition"): part for part in form.iter_parts()}
    assert parts["image"].get_content_type() == "image/png"
    assert {k: v.get_payload(decode=True) for k, v in parts.items()} == {
        "model": b"gpt-image-2.6-flare", "prompt": BRIEF.encode(), "image": PNG}


def test_openai_url_download_and_redirect_share_deadline_without_auth():
    replies = _opener({"data": [{"url": CDN}]}, _redirect("https://cdn.example/image"), _image("JPEG"))
    clock = 0

    def fetch(req, timeout):
        nonlocal clock
        clock += 1
        return replies(req, timeout)

    provider = cp.OpenAIConceptProvider(SECRET, opener=fetch, monotonic_fn=lambda: clock, timeout_s=3.5)
    _check_png(provider.concept(PNG, **ARGS))
    assert [call.args[1] for call in replies.call_args_list] == [3.5, 2.5, 1.5]
    _, download, redirected = [call.args[0] for call in replies.call_args_list]
    assert download.full_url == CDN
    for req in (download, redirected):
        assert req.get_method() == "GET" and not req.has_header("Authorization")


@pytest.mark.parametrize("target", ["http://cdn.example", "https://127.0.0.1", "https://user:pwd@host"])
def test_openai_unsafe_url_rejected(target):
    opener = _opener({"data": [{"url": target}]})
    with pytest.raises(ValueError):
        cp.OpenAIConceptProvider(SECRET, opener=opener).concept(PNG, **ARGS)
    opener.assert_called_once()


def test_openai_download_expires_during_read():
    clock = 0

    class SlowImage(BytesIO):
        def read(self, size):
            nonlocal clock
            clock += 2
            return super().read(size)

    stream = SlowImage(PNG)
    opener = _opener({"data": [{"url": CDN}]}, stream)
    provider = cp.OpenAIConceptProvider(SECRET, opener=opener, monotonic_fn=lambda: clock, timeout_s=1)
    with pytest.raises(RuntimeError, match="timeout") as err:
        provider.concept(PNG, **ARGS)
    assert stream.closed and CDN not in "".join(traceback.format_exception(err.value))


@pytest.mark.parametrize("cls", [cp.GeminiConceptProvider, cp.OpenAIConceptProvider])
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_cloud_requires_https_and_rejects_cross_origin_upload(cls, status):
    with pytest.raises(ValueError, match="HTTPS"):
        cls(SECRET, base_url="http://api.example")
    opener = _opener(_redirect(CDN, status))
    with pytest.raises(RuntimeError, match="Cross-origin") as err:
        cls(SECRET, opener=opener).concept(PNG, **ARGS)
    opener.assert_called_once()
    assert CDN not in str(err.value)


@pytest.mark.parametrize("cls", [cp.GeminiConceptProvider, cp.OpenAIConceptProvider])
@pytest.mark.parametrize("failure", ["http", "transport", "read", "json", "missing"])
def test_sanitized_errors(cls, failure):
    class Broken(BytesIO):
        def read(self, size):
            raise OSError(SECRET)

    response = {"http": HTTPError(CDN, 403, SECRET, {}, BytesIO()), "transport": URLError(SECRET),
                "read": Broken(), "json": SECRET.encode(), "missing": {"error": SECRET}}[failure]
    with pytest.raises(RuntimeError, match=cls.provider_id) as err:
        cls(SECRET, opener=_opener(response)).concept(PNG, **ARGS)
    trace = "".join(traceback.format_exception(err.value))
    assert SECRET not in trace and CDN not in trace
    assert err.value.__cause__ is None and err.value.__context__ is None


@pytest.mark.parametrize("cls", [cp.GeminiConceptProvider, hp.TripoHeroProvider])
@pytest.mark.parametrize("failure,expected,message", [
    (TimeoutError, RuntimeError, "timeout"),
    (OSError, ValueError, "Cannot resolve provider host"),
    (ValueError, ValueError, "Cannot resolve provider host"),
    (RuntimeError, RuntimeError, "transport error"),
])
def test_dns_errors_discard_resolver_exception(cls, failure, expected, message):
    opener = _opener()
    provider = cls(SECRET, opener=opener, resolve_fn=Mock(side_effect=failure(SECRET)))
    with pytest.raises(expected, match=message) as err:
        if cls is cp.GeminiConceptProvider:
            provider.concept(PNG, **ARGS)
        else:
            provider.image_to_3d(PNG, seed=17)
    opener.assert_not_called()
    assert SECRET not in str(err.value)
    assert err.value.__context__ is None and err.value.__cause__ is None


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
@pytest.mark.parametrize("response", [PNG, _image("JPEG"), _image("WEBP"), {"image_png_b64": B64}])
def test_http_loopback_and_formats(host, response):
    url = f"http://{host}:9000/edit"
    opener = _opener(response)
    provider = cp.HttpConceptProvider(url, opener=opener)
    _check_png(provider.concept(PNG, **ARGS))
    assert provider.config_fingerprint() == {"endpoint_url": url}
    req = opener.call_args.args[0]
    assert req.full_url == url and not req.has_header("Authorization")
    assert json.loads(req.data) == {"image_png_b64": B64, **ARGS}


def test_http_auth_and_size_limits(monkeypatch):
    monkeypatch.setenv("LOCAL_TOKEN", SECRET)
    with pytest.raises(ValueError, match="HTTPS"):
        cp.HttpConceptProvider("http://public.example")
    for host in ("localhost", "127.0.0.1", "[::1]", "public.example"):
        with pytest.raises(ValueError, match="HTTPS"):
            cp.HttpConceptProvider("http://" + host, auth_env="LOCAL_TOKEN")
    opener = _opener(_image(size=(4096, 64)))
    provider = cp.HttpConceptProvider("https://public.example", auth_env="LOCAL_TOKEN", opener=opener)
    _check_png(provider.concept(_image(size=(32, 4096)), **ARGS), (2048, 32))
    req = opener.call_args.args[0]
    assert req.unredirected_hdrs == {"Authorization": "Bearer " + SECRET}
    _check_png(base64.b64decode(json.loads(req.data)["image_png_b64"]), (16, 2048))


def test_http_bounds_and_destination_checks(monkeypatch):
    service = "https://public.example"
    opener = _opener()
    with pytest.raises(ValueError, match="Unsafe"):
        cp.HttpConceptProvider(service, opener=opener, resolve_fn=lambda *a, **kw: [
            (2, 1, 6, "", ("10.0.0.1", 443))]).concept(PNG, **ARGS)
    opener.assert_not_called()
    with pytest.raises(RuntimeError, match="too many redirects"):
        cp.HttpConceptProvider(service, opener=_opener(*[_redirect("/a") for _ in range(6)])).concept(PNG, **ARGS)
    monkeypatch.setattr(hp, "MAX_BYTES", len(PNG))
    with pytest.raises(ValueError, match="byte limit"):
        cp.HttpConceptProvider(service, opener=_opener(PNG + b"!")).concept(PNG, **ARGS)


@pytest.mark.parametrize("argv", ["edit", b"edit", [], [""], ["  "], ["edit", None]])
def test_command_rejects_invalid_arguments(argv):
    with pytest.raises(ValueError):
        cp.CommandConceptProvider(argv)


def test_command_substitution_environment_and_cleanup(monkeypatch):
    argv = ["edit", "{input_png}", "--out={output_png}", "{brief}", "{seed}", "{}"]
    provider = cp.CommandConceptProvider(argv, timeout_s=12)
    assert provider.config_fingerprint() == {"argv": argv}
    assert provider.model_version == "cli-1"

    def run(cmd, *, shell, timeout, env, stdout, stderr):
        assert shell is False and timeout == 12 and stdout == stderr == subprocess.DEVNULL
        src, dst = Path(env["SCENON_CONCEPT_INPUT"]), Path(env["SCENON_CONCEPT_OUTPUT"])
        assert src.parent == dst.parent and (src.name, dst.name) == ("input.png", "output.png")
        assert env["SCENON_CONCEPT_BRIEF"] == BRIEF and env["SCENON_CONCEPT_SEED"] == "17"
        assert cmd == ["edit", str(src), f"--out={dst}", BRIEF, "17", "{}"]
        _check_png(src.read_bytes())
        dst.write_bytes(_image("JPEG", (12, 24)))
        return subprocess.CompletedProcess(cmd, 0)

    runner = Mock(side_effect=run)
    monkeypatch.setattr(subprocess, "run", runner)
    _check_png(provider.concept(PNG, **ARGS), (12, 24))
    assert not Path(runner.call_args.args[0][1]).parent.exists()


@pytest.mark.parametrize("failure,expected", [
    ("exit", "exit code 5"), ("timeout", "timeout"), ("start", "execution failed"),
    ("symlink", "regular output.png"), ("missing", "regular output.png"),
])
def test_command_failures_do_not_echo_arguments(monkeypatch, failure, expected):
    def run(cmd, *, env, **kwargs):
        if failure == "symlink":
            Path(env["SCENON_CONCEPT_OUTPUT"]).symlink_to(env["SCENON_CONCEPT_INPUT"])
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        if failure == "start":
            raise OSError(SECRET)
        return subprocess.CompletedProcess(cmd, 5 if failure == "exit" else 0, stderr=SECRET)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match=expected) as err:
        cp.CommandConceptProvider(["edit", SECRET]).concept(PNG, **ARGS)
    assert SECRET not in "".join(traceback.format_exception(err.value))


def test_composed_factory_delegates_each_stage_exactly_once(monkeypatch):
    monkeypatch.setenv("TRIPO_API_KEY", "test")
    concept = cp.GeminiConceptProvider(SECRET)
    concept.concept = Mock(return_value=_image("JPEG", (24, 12)))
    provider = hp.build_hero_provider("tripo", concept_provider=concept)
    assert isinstance(provider, cp.ComposedHeroProvider)
    assert provider.supports_brief is True
    assert provider.provider_id == "gemini+tripo" and provider.default_front == "+X"
    mesh = provider.mesh_provider
    assert provider.model_version == f"{concept.model_version}+{mesh.model_version}"
    mesh.concept = Mock(side_effect=AssertionError("Mesh provider must never generate the concept"))
    mesh.image_to_3d = Mock(return_value=b"glb")
    sheet = provider.concept(PNG, **ARGS)
    _check_png(sheet, (24, 12))
    concept.concept.assert_called_once_with(PNG, **ARGS)
    mesh.concept.assert_not_called()
    mesh.image_to_3d.assert_not_called()
    assert provider.image_to_3d(sheet, seed=18) == b"glb"
    mesh.image_to_3d.assert_called_once_with(sheet, seed=18)
    assert provider.config_fingerprint() == {
        "concept": {"provider": "gemini", "model": concept.model_version, "config": concept.config_fingerprint()},
        "mesh": {"provider": "tripo", "model": mesh.model_version, "config": mesh.config_fingerprint()},
    }
    for other in (cp.GeminiConceptProvider(SECRET, model_version="new"), cp.OpenAIConceptProvider(SECRET)):
        assert cp.ComposedHeroProvider(other, mesh).config_fingerprint() != provider.config_fingerprint()


@pytest.mark.parametrize("size,expected", [((16, 16), (32, 32)), ((8, 1024), (32, 2048))])
def test_composed_meshy_minimum_and_fallbacks(size, expected):
    concept = SimpleNamespace(provider_id="custom", model_version="v1", concept=Mock(return_value=_image(size=size)))
    mesh = SimpleNamespace(provider_id="meshy", model_version="v2", concept=Mock(), config_fingerprint=None)
    provider = cp.ComposedHeroProvider(concept, mesh)
    assert provider.default_front == "-Z"
    assert provider.supports_brief is True
    assert provider.config_fingerprint() == {
        "concept": {"provider": "custom", "model": "v1", "config": {}},
        "mesh": {"provider": "meshy", "model": "v2", "config": {}},
    }
    _check_png(provider.concept(PNG, **ARGS), expected)
    mesh.concept.assert_not_called()


def test_composed_command_isolates_standalone_brief(monkeypatch):
    calls = []
    glb = encode_glb(dict(asset=dict(version="2.0"), buffers=[{}]), b"test")

    def run(argv, *, env, **kwargs):
        calls.append((argv[1], env["SCENON_HERO_BRIEF"]))
        Path(env["SCENON_HERO_OUTPUT"]).write_bytes(glb)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    cmd = hp.CommandHeroProvider(["mesh", "{brief}"])
    previous = cmd.concept(PNG, brief="previous job", seed=1)
    concept = SimpleNamespace(provider_id="fake", model_version="v1", concept=Mock(return_value=PNG))
    composed = hp.ComposedHeroProvider(concept, cmd)
    sheet = composed.concept(PNG, **ARGS)
    assert composed.image_to_3d(sheet, seed=17) == glb
    assert cmd.image_to_3d(previous, seed=1) == glb
    assert calls == [("", ""), ("previous job", "previous job")]


def test_composed_reconstruction_only_concept_rejects_theme():
    from scenon.core.style_spec import load_style_spec
    from scenon.create.theme_heroes import check_theme_provider

    composed = hp.ComposedHeroProvider(hp.TripoHeroProvider("k"), hp.TripoHeroProvider("k"))
    assert composed.supports_brief is False
    with pytest.raises(ValueError, match="reconstruction-only"):
        check_theme_provider(load_style_spec("cyberpunk"), composed)


def test_composed_fingerprint_preserves_stage_boundaries():
    def compose(concept_version, mesh_version):
        return hp.ComposedHeroProvider(cp.CommandConceptProvider(["edit"], model_version=concept_version),
                                       hp.CommandHeroProvider(["mesh"], model_version=mesh_version))

    first = compose("v1+v2", "v3")
    second = compose("v1", "v2+v3")
    assert first.model_version == second.model_version
    assert first.config_fingerprint() != second.config_fingerprint()


def test_hero_factory_rejects_missing_stage():
    with pytest.raises(ValueError, match="concept_provider requires a hero provider"):
        hp.build_hero_provider("none", concept_provider=cp.GeminiConceptProvider(SECRET))
    with pytest.raises(ValueError, match="callable concept"):
        hp.build_hero_provider("command", command=["mesh"], concept_provider=SimpleNamespace(concept=False))


def test_themed_cache_replays_both_stages_and_separates_model_versions(tmp_path, monkeypatch):
    from scenon.core.style_spec import load_style_spec
    from scenon.create import assets

    theme = load_style_spec("medieval_tavern")
    crop = _image(size=(64, 64))
    monkeypatch.setattr(assets, "render_mesh_concept", lambda mesh: crop)
    sanitize = Mock(return_value=b"clean")
    monkeypatch.setattr(assets, "sanitize_generated_glb", sanitize)
    response = _gemini({"inlineData": {"mimeType": "image/png", "data": B64}})
    opener = _opener(response, response)
    mesh = hp.TripoHeroProvider("offline")
    mesh.image_to_3d = Mock(return_value=b"mesh")

    def generate(model, key):
        concept = cp.GeminiConceptProvider(key, model_version=model, opener=opener)
        provider = cp.ComposedHeroProvider(concept, mesh)
        return assets._cloud(tmp_path, {}, "chair", {}, provider, set(), None, theme.base_style,
                             theme=theme, verified=None, fallback_mesh=object())

    raw, decision, pending = generate("first", SECRET)
    blobs, request = pending
    assert blobs == {"crop": crop, "sheet": PNG, "glb": raw}
    assert request["provider"] == "gemini+tripo" and SECRET not in str(request)
    parts = json.loads(opener.call_args.args[0].data)["contents"][0]["parts"]
    assert theme.id in parts[1]["text"] == request["brief"]
    mesh.image_to_3d.assert_called_once_with(PNG, seed=request["seed"])
    sanitize.assert_called_once_with(b"mesh", front="+X")
    assets._publish(tmp_path, decision, pending)
    assert generate("first", "rotated") == (raw, decision, None)
    assert opener.call_count == mesh.image_to_3d.call_count == 1
    assert generate("second", SECRET)[1]["asset_id"] != decision["asset_id"]
    assert opener.call_count == mesh.image_to_3d.call_count == 2


@pytest.mark.parametrize("name,option,value", [
    ("http", "--concept-endpoint", "http://localhost:9000/edit"),
    ("command", "--concept-command", 'style "two words"'),
])
def test_restyle_cli_builds_and_passes_composed_provider(name, option, value, monkeypatch):
    monkeypatch.setenv("TRIPO_API_KEY", "test")
    with patch("scenon.create.theme_heroes.check_theme_provider", side_effect=StopIteration) as check:
        with pytest.raises(StopIteration):
            cli.main(["restyle", "work", "out", "--style", "genshin", "--hero-provider", "tripo",
                      "--concept-provider", name, option, value])
    provider = check.call_args.args[1]
    assert isinstance(provider, cp.ComposedHeroProvider) and provider.provider_id == name + "+tripo"
    if name == "http":
        assert provider.concept_provider.endpoint_url == value
    else:
        assert provider.concept_provider.argv == ("style", "two words")


def test_restyle_wraps_existing_instances_and_preserves_opt_out():
    mesh, concept = hp.TripoHeroProvider("test"), cp.GeminiConceptProvider(SECRET)
    with patch("scenon.create.theme_heroes.check_theme_provider", side_effect=StopIteration) as check:
        for selected in (concept, "none", None):
            with pytest.raises(StopIteration):
                restyle_world("work", "out", style="genshin", hero_provider=mesh, concept_provider=selected)
            provider = check.call_args.args[1]
            if selected is concept:
                assert provider.concept_provider is concept and provider.mesh_provider is mesh
            else:
                assert provider is mesh


@pytest.mark.parametrize("options,expected", [
    ({"concept_endpoint": ENDPOINT}, ENDPOINT_ERROR),
    ({"concept_command": "edit"}, COMMAND_ERROR),
])
def test_restyle_rejects_overrides_for_existing_instances(options, expected):
    with patch.object(hp, "build_hero_provider") as build:
        with pytest.raises(ValueError, match=expected):
            restyle_world("work", "out", style="genshin", hero_provider="tripo",
                          concept_provider=cp.HttpConceptProvider(ENDPOINT), **options)
        build.assert_not_called()


@pytest.mark.parametrize("args,expected", [
    (["--concept-provider", "gemini"], "--concept-provider requires --hero-provider"),
    (["--hero-provider", "none", "--concept-provider", "openai"], "--concept-provider requires --hero-provider"),
    (["--concept-endpoint", ENDPOINT], ENDPOINT_ERROR),
    (["--concept-provider", "none", "--concept-command", "edit"], COMMAND_ERROR),
    (["--hero-provider", "tripo", "--concept-provider", "openai", "--concept-endpoint", ENDPOINT], ENDPOINT_ERROR),
    (["--hero-provider", "tripo", "--concept-provider", "gemini", "--concept-command", "cmd"], COMMAND_ERROR),
])
def test_restyle_cli_rejects_invalid_options_before_credentials_or_checkpoint(args, expected, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["restyle", "work", "out", "--style", "genshin", *args])
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err


def test_doctor_reports_only_availability(monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    monkeypatch.setenv("SCENON_CONCEPT_COMMAND", SECRET)
    monkeypatch.setattr(cli, "_tool_checks", lambda: {})
    cli.main(["doctor", "--json"])
    raw = capsys.readouterr().out
    flags = json.loads(raw)["concept_providers"]
    assert flags == {"gemini": True, "openai": False, "http": False, "command": True}
    assert all(type(value) is bool for value in flags.values()) and SECRET not in raw
    cli.main(["doctor"])
    report = capsys.readouterr().out
    assert "[OPTIONAL] concept_providers" in report and SECRET not in report
    assert all(f"{k}={v}" in report for k, v in flags.items())
