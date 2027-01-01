"""Destination checks and direct HTTP connections for image-to-3D providers."""
from concurrent.futures import Future
from http.client import HTTPResponse, LineTooLong
from io import BufferedReader, RawIOBase
import ipaddress
import os
from pathlib import Path
import re
import socket
import ssl
from threading import Thread
import time
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPHandler, HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener

LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
REDIRECTS = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 5
_LINE_LIMIT = 8192
_UNSAFE = re.compile(r"[\s\x00-\x1f\x7f-\x9f\\]")


def _public(ip):
    if ip.version == 6:
        ip = ip.ipv4_mapped or ip
    return ip.is_global and not (ip.is_private or ip.is_loopback or ip.is_link_local
                                 or ip.is_multicast or ip.is_reserved or ip.is_unspecified
                                 or getattr(ip, "is_site_local", False))


def origin_of(url) -> tuple[str, str, int]:
    if not isinstance(url, str):
        raise ValueError("Invalid HTTP(S) URL")
    try:
        parts = urlsplit(url)
        return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise ValueError("Invalid HTTP(S) URL") from None


def validate_url(url, *, https=False, loopback_origin=None):
    if not isinstance(url, str) or not url or _UNSAFE.search(url):
        raise ValueError("Invalid HTTP(S) URL")
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("Invalid HTTP(S) URL") from None
    if (parts.scheme not in ("http", "https") or not host or parts.username is not None
            or port == 0 or parts.netloc.endswith(":") or "%" in host):
        raise ValueError("Expected an HTTP(S) URL without credentials")
    if host in LOOPBACK and loopback_origin is not None and origin_of(url) == loopback_origin:
        return url
    if https and parts.scheme != "https":
        raise ValueError("Expected an HTTPS URL")
    host = host.rstrip(".")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Reject legacy numeric IPv4 spellings (127.1, octal, hex) even without DNS.
        if (not host or host == "localhost" or host.endswith(".localhost")
                or re.fullmatch(r"(?:0x[\da-f]+|\d+)(?:\.(?:0x[\da-f]+|\d+))*", host)):
            raise ValueError("Expected a public host") from None
    else:
        if not _public(ip):
            raise ValueError("Expected a public IP address")
    return url


def redirect_url(url, location):
    # Check before urljoin, which silently discards certain control characters.
    if not isinstance(location, str) or not location or _UNSAFE.search(location):
        raise ValueError("Invalid redirect location")
    try:
        return urljoin(url, location)
    except ValueError:
        raise ValueError("Invalid redirect location") from None


def remaining_time(deadline, now_fn):
    remaining = deadline - now_fn()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _lookup(resolve_fn, host, port, deadline, now_fn):
    # Neither getaddrinfo nor a supplied resolver has a timeout argument.
    result = Future()

    def lookup():
        try:
            result.set_result(list(resolve_fn(host, port, type=socket.SOCK_STREAM)))
        except Exception as exc:
            result.set_exception(exc)

    remaining_time(deadline, now_fn)
    Thread(target=lookup, daemon=True).start()
    return result.result(timeout=remaining_time(deadline, now_fn))


def resolve_url(url, resolve_fn, *, deadline, now_fn=time.monotonic):
    """Require every address to match the destination class checked by validate_url."""
    _, host, port = origin_of(url)
    try:
        answers = _lookup(resolve_fn, host, port, deadline, now_fn)
        remaining_time(deadline, now_fn)
        ips = [ipaddress.ip_address(answer[4][0]) for answer in answers]
    except TimeoutError:
        raise
    except (OSError, ValueError, TypeError, IndexError):
        error = ValueError("Cannot resolve provider host")
    else:
        error = None
    if error is not None:
        raise error
    if host == "localhost":
        safe = all(ip.is_loopback for ip in ips)
    elif host in LOOPBACK:
        safe = all(str(ip) == host for ip in ips)
    else:
        safe = all(map(_public, ips))
    if not ips or not safe:
        raise ValueError("Unsafe provider address")
    return ips


def set_response_timeout(resp, remaining):
    sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
    if sock is not None:
        sock.settimeout(remaining)


class _DeadlineStream(RawIOBase):
    """Refresh the socket budget even within a single HTTP header or chunk."""

    def __init__(self, fp, deadline, now):
        self.fp, self.deadline, self.now = fp, deadline, now

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.deadline is not None:
            set_response_timeout(self, remaining_time(self.deadline, self.now))
        # At most one underlying read. Preserve any bytes buffered by begin().
        return self.fp.readinto1(buffer)

    def close(self):
        self.fp.close()
        super().close()


class _FramingReader(BufferedReader):
    def readline(self, size=-1):
        limit = _LINE_LIMIT if size < 0 else min(size, _LINE_LIMIT)
        line = super().readline(limit)
        if len(line) == _LINE_LIMIT and not line.endswith(b"\n"):
            # http.client translates ValueError from a chunk size into IncompleteRead.
            raise LineTooLong("HTTP framing")
        return line


def bound_response(response, deadline, now):
    """Guard both direct connections and pre-opened HTTPResponse objects."""
    if response.fp is not None and not isinstance(response.fp, _FramingReader):
        response.fp = _FramingReader(_DeadlineStream(response.fp, deadline, now))


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # urllib will raise an HTTPError containing the unread, closable response.
        return None


def _ssl_context() -> ssl.SSLContext:
    paths = ssl.get_default_verify_paths()
    if paths.openssl_cafile_env in os.environ or paths.openssl_capath_env in os.environ:
        env_file = os.environ.get(paths.openssl_cafile_env) or None
        env_dir = os.environ.get(paths.openssl_capath_env) or None
        if env_file and not Path(env_file).is_file():
            raise ssl.SSLError(f"Configured {paths.openssl_cafile_env} does not exist")
        if env_dir and not Path(env_dir).is_dir():
            raise ssl.SSLError(f"Configured {paths.openssl_capath_env} does not exist")
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.check_hostname = True
        if env_file or env_dir:
            ctx.load_verify_locations(cafile=env_file, capath=env_dir)
        return ctx
    ctx = ssl.create_default_context()
    if paths.cafile or paths.capath:
        return ctx
    for candidate in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"):
        if Path(candidate).is_file():
            ctx.load_verify_locations(cafile=candidate)
            return ctx
    return ctx


class _DirectHandler(HTTPSHandler, HTTPHandler):
    def __init__(self):
        super().__init__(context=_ssl_context())

    def do_open(self, http_class, req, **kwargs):
        def remaining():
            return remaining_time(req.deadline, req.now_fn)

        # Keep the original host for Host, TLS SNI and certificate verification.
        # Connect only to checked addresses, avoiding a second lookup after validation.
        def connect(address, timeout, source_address):
            for ip in req.addresses:
                timeout = remaining()
                host, port = str(ip), address[1]
                if ":" in host:
                    family, sockaddr = socket.AF_INET6, (host, port, 0, 0)
                else:
                    family, sockaddr = socket.AF_INET, (host, port)
                sock = None
                try:
                    sock = socket.socket(family, socket.SOCK_STREAM)
                    sock.settimeout(timeout)
                    if source_address:
                        sock.bind(source_address)
                    sock.connect(sockaddr)
                    sock.settimeout(remaining())  # HTTPS wraps this socket for the TLS handshake.
                    return sock
                except OSError as exc:
                    if sock is not None:
                        sock.close()
                    last_error = exc
            raise last_error

        class DirectResponse(HTTPResponse):
            def begin(self):
                bound_response(self, req.deadline, req.now_fn)
                super().begin()

        class DirectConnection(http_class):
            response_class = DirectResponse

            def __init__(self, *args, **options):
                super().__init__(*args, **options)
                self._create_connection = connect

            def send(self, data):
                if self.sock is None:
                    self.connect()
                self.sock.settimeout(remaining())
                super().send(data)

            def getresponse(self):
                self.sock.settimeout(remaining())
                return super().getresponse()

        return super().do_open(DirectConnection, req, **kwargs)


def direct_opener():
    # A proxy would resolve the target independently of the checks above.
    return build_opener(ProxyHandler({}), _DirectHandler(), NoRedirects()).open
