"""Remote HTTP/S3 CassetteStores, tiered caching, SigV4 signing, and CAS lockfile sync."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlsplit, urlunsplit

import httpx

from rhinotape.cassette import MAX_CASSETTE_BYTES, Cassette, iter_cassette_files
from rhinotape.crypto import is_encrypted_cassette_path, resolve_encryption_key
from rhinotape.models import CorruptCassetteError, TapeError, TapeNotFoundError

__all__ = [
    "HTTPCassetteStore",
    "LOCKFILE_NAME",
    "S3CassetteStore",
    "TieredCassetteStore",
    "build_lockfile",
    "load_lockfile",
    "make_remote_blob_callbacks",
    "pull_cassettes",
    "push_cassettes",
    "sign_s3_request",
    "validate_store_key",
    "write_lockfile",
]

LOCKFILE_NAME = "tapes.lock.json"
_HANDLED_EXT_KEY = "_rhinotape_handled"
_RETRYABLE_STATUSES = frozenset({502, 503, 504})
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_WIN_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")
_WIN_DRIVE_ONLY_RE = re.compile(r"^[A-Za-z]:$")
_SLASH_WIN_DRIVE_RE = re.compile(r"^/[A-Za-z]:")
_XML_DTD_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def validate_store_key(key: str) -> str:
    """Validate and normalize a relative POSIX cassette store key, preventing traversal."""
    if not isinstance(key, str):
        raise ValueError(f"Store key must be a string, got {type(key).__name__}")
    if not key or not key.strip():
        raise ValueError("Store key must be a non-empty relative path")
    if "\x00" in key:
        raise ValueError(f"Store key must not contain NUL bytes: {key!r}")
    if key.startswith(("/", "\\")) or _DRIVE_PREFIX_RE.match(key):
        raise ValueError(f"Store key must be relative, got {key!r}")
    normalized = key.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe or malformed store key: {key!r}")
    return "/".join(parts)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _rfc3986_quote(text: str, *, safe: str = "-_.~") -> str:
    return quote(unquote(text), safe=safe)


def _send_with_retries(
    client: httpx.Client,
    build_request: Callable[[], httpx.Request],
    *,
    max_retries: int,
    backoff_base_s: float,
) -> httpx.Response:
    attempts = 1 + max(0, max_retries)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            req = build_request()
            resp = client.send(req)
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt + 1 >= attempts:
                raise TapeError(
                    f"HTTP store request failed after {attempts} attempt(s): {exc}"
                ) from exc
            if backoff_base_s > 0.0:
                time.sleep(backoff_base_s * (2**attempt))
            continue

        if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < attempts:
            if backoff_base_s > 0.0:
                time.sleep(backoff_base_s * (2**attempt))
            continue
        return resp
    raise TapeError(f"HTTP store request failed: {last_exc}")


class HTTPCassetteStore:
    """CassetteStore backed by an HTTP/HTTPS object endpoint (stdlib + httpx only)."""

    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        bearer_token: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.05,
        max_bytes: int = MAX_CASSETTE_BYTES,
        compress: bool = False,
        encryption_key: str | bytes | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        parsed = urlsplit(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")

        self.base_url = cleaned
        self._max_retries = max_retries
        self._backoff_base_s = max(0.0, float(backoff_base_s))
        self._max_bytes = max_bytes
        self._compress = compress
        self._encryption_key = encryption_key

        merged_headers: dict[str, str] = {str(k): str(v) for k, v in (headers or {}).items()}
        if bearer_token and not any(k.lower() == "authorization" for k in merged_headers):
            merged_headers["Authorization"] = f"Bearer {bearer_token}"
        self._default_headers = merged_headers
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def __enter__(self) -> HTTPCassetteStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _key_url(self, key: str) -> str:
        norm = validate_store_key(key)
        encoded = "/".join(quote(seg, safe="-_.~") for seg in norm.split("/"))
        return f"{self.base_url}/{encoded}"

    def _request(
        self,
        method: str,
        url: str,
        *,
        content: bytes | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        req_headers = dict(self._default_headers)
        if extra_headers:
            req_headers.update(extra_headers)
        return _send_with_retries(
            self._client,
            lambda: self._client.build_request(
                method,
                url,
                headers=req_headers,
                content=content,
                extensions={_HANDLED_EXT_KEY: True},
            ),
            max_retries=self._max_retries,
            backoff_base_s=self._backoff_base_s,
        )

    def _check_response_size(self, resp: httpx.Response, key: str) -> bytes:
        raw_cl = resp.headers.get("content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl) > self._max_bytes:
                    raise CorruptCassetteError(
                        f"Remote cassette {key!r} Content-Length ({raw_cl}) exceeds "
                        f"max_bytes ({self._max_bytes})."
                    )
            except ValueError:
                pass
        data = resp.content
        if len(data) > self._max_bytes:
            raise CorruptCassetteError(
                f"Remote cassette {key!r} exceeds max_bytes ({self._max_bytes})."
            )
        return data

    def get_bytes(self, key: str) -> bytes:
        norm = validate_store_key(key)
        resp = self._request("GET", self._key_url(norm))
        if resp.status_code == 404:
            raise TapeNotFoundError(f"Cassette key not found in HTTPCassetteStore: {norm!r}")
        if resp.status_code >= 400:
            raise TapeError(
                f"HTTP GET {norm!r} failed with status {resp.status_code}: {resp.text[:200]}"
            )
        return self._check_response_size(resp, norm)

    def put_bytes(self, key: str, data: bytes) -> None:
        norm = validate_store_key(key)
        if len(data) > self._max_bytes:
            raise CorruptCassetteError(
                f"Payload for {norm!r} ({len(data)} bytes) exceeds max_bytes ({self._max_bytes})."
            )
        resp = self._request(
            "PUT",
            self._key_url(norm),
            content=data,
            extra_headers={"Content-Type": "application/octet-stream"},
        )
        if resp.status_code >= 400:
            raise TapeError(
                f"HTTP PUT {norm!r} failed with status {resp.status_code}: {resp.text[:200]}"
            )

    def exists(self, key: str) -> bool:
        norm = validate_store_key(key)
        resp = self._request("HEAD", self._key_url(norm))
        if resp.status_code == 404:
            return False
        if resp.status_code < 400:
            return True
        raise TapeError(f"HTTP HEAD {norm!r} failed with status {resp.status_code}")

    def load(self, key: str) -> Cassette:
        norm = validate_store_key(key)
        raw = self.get_bytes(norm)
        return Cassette.from_bytes(
            raw,
            path=Path(norm),
            max_bytes=self._max_bytes,
            encryption_key=self._encryption_key,
        )

    def save(self, key: str, cassette: Cassette) -> None:
        norm = validate_store_key(key)
        key_name = Path(norm).name
        eff_key = (
            resolve_encryption_key(self._encryption_key)
            if (self._encryption_key is not None or is_encrypted_cassette_path(key_name))
            else None
        )
        raw = cassette.to_bytes(
            compress=self._compress or norm.lower().endswith(".gz"),
            encryption_key=eff_key,
        )
        self.put_bytes(norm, raw)

    def delete(self, key: str) -> bool:
        norm = validate_store_key(key)
        resp = self._request("DELETE", self._key_url(norm))
        if resp.status_code == 404:
            return False
        if resp.status_code < 400:
            return True
        raise TapeError(f"HTTP DELETE {norm!r} failed with status {resp.status_code}")

    def list_keys(self) -> list[str]:
        resp = self._request("GET", f"{self.base_url}/")
        if resp.status_code == 204 or resp.status_code == 404:
            return []
        if resp.status_code >= 400:
            raise TapeError(f"HTTP list_keys failed with status {resp.status_code}")
        data = self._check_response_size(resp, "list_keys")
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptCassetteError(f"Invalid JSON returned from HTTP list_keys: {exc}") from exc
        raw_keys = parsed.get("keys") if isinstance(parsed, dict) else parsed
        if not isinstance(raw_keys, list):
            raise CorruptCassetteError(
                "HTTP list_keys response must be a JSON list or {'keys': [...]}"
            )
        valid_keys: list[str] = []
        for item in raw_keys:
            if isinstance(item, str):
                valid_keys.append(validate_store_key(item))
        return sorted(valid_keys)


def sign_s3_request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    content: bytes = b"",
    access_key: str,
    secret_key: str,
    region: str = "us-east-1",
    service: str = "s3",
    session_token: str | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """Compute AWS Signature Version 4 (`AWS4-HMAC-SHA256`) headers using pure stdlib."""
    if not access_key or not secret_key:
        raise ValueError("access_key and secret_key must be non-empty for AWS SigV4 signing")
    ts = (datetime.now(timezone.utc) if now is None else now).astimezone(timezone.utc)
    amz_date = ts.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = ts.strftime("%Y%m%d")

    parts = urlsplit(url)
    host = parts.netloc
    if not host:
        raise ValueError(f"Cannot SigV4 sign URL without host: {url!r}")

    payload_hash = hashlib.sha256(content).hexdigest()

    norm_headers: dict[str, str] = {}
    for k, v in (headers or {}).items():
        norm_headers[k.lower().strip()] = " ".join(str(v).strip().split())
    norm_headers.setdefault("host", host)
    norm_headers["x-amz-date"] = amz_date
    norm_headers["x-amz-content-sha256"] = payload_hash
    if session_token:
        norm_headers["x-amz-security-token"] = session_token.strip()

    raw_path = parts.path or "/"
    encoded_path = "/".join(_rfc3986_quote(seg, safe="-_.~") for seg in raw_path.split("/"))
    if not encoded_path.startswith("/"):
        encoded_path = "/" + encoded_path

    query_pairs = parse_qsl(parts.query, keep_blank_values=True)
    encoded_query_pairs = sorted(
        (_rfc3986_quote(k, safe="-_.~"), _rfc3986_quote(v, safe="-_.~")) for k, v in query_pairs
    )
    canonical_query = "&".join(f"{k}={v}" for k, v in encoded_query_pairs)

    sorted_header_items = sorted(norm_headers.items(), key=lambda item: item[0])
    canonical_headers = "".join(f"{k}:{v}\n" for k, v in sorted_header_items)
    signed_headers = ";".join(k for k, _ in sorted_header_items)

    canonical_request = "\n".join(
        (
            method.upper(),
            encoded_path,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_hash,
        )
    )
    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    canonical_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
    string_to_sign = "\n".join(("AWS4-HMAC-SHA256", amz_date, credential_scope, canonical_hash))

    k_date = hmac.new(
        f"AWS4{secret_key}".encode(), date_stamp.encode("utf-8"), hashlib.sha256
    ).digest()
    k_region = hmac.new(k_date, region.encode("utf-8"), hashlib.sha256).digest()
    k_service = hmac.new(k_region, service.encode("utf-8"), hashlib.sha256).digest()
    k_signing = hmac.new(k_service, b"aws4_request", hashlib.sha256).digest()
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    auth_value = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )

    signed_out: dict[str, str] = {}
    for k, v in sorted_header_items:
        out_key = "Host" if k == "host" else k
        signed_out[out_key] = v
    signed_out["Authorization"] = auth_value
    return signed_out


def _parse_s3_list_xml(xml_text: str) -> tuple[list[str], str | None]:
    if _XML_DTD_RE.search(xml_text):
        raise CorruptCassetteError(
            "Unsafe XML DOCTYPE/ENTITY declaration rejected in S3 ListObjectsV2 response."
        )
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise CorruptCassetteError(f"Failed to parse S3 ListObjectsV2 XML: {exc}") from exc

    keys: list[str] = []
    is_truncated = False
    next_token: str | None = None

    for child in root:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "Contents":
            for sub in child:
                if sub.tag.rsplit("}", 1)[-1] == "Key" and sub.text:
                    keys.append(sub.text)
        elif tag == "IsTruncated" and child.text:
            is_truncated = child.text.strip().lower() == "true"
        elif tag == "NextContinuationToken" and child.text:
            next_token = child.text.strip() or None

    return keys, (next_token if is_truncated else None)


class S3CassetteStore:
    """Zero-boto3 Amazon S3 / S3-compatible CassetteStore signed with pure-stdlib AWS SigV4."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        region: str | None = None,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        session_token: str | None = None,
        path_style: bool | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.05,
        max_bytes: int = MAX_CASSETTE_BYTES,
        compress: bool = False,
        encryption_key: str | bytes | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_bucket = bucket.strip()
        if not cleaned_bucket or "/" in cleaned_bucket:
            raise ValueError(f"Invalid S3 bucket name: {bucket!r}")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")

        self.bucket = cleaned_bucket
        self.prefix = prefix.strip("/")
        self.region = (
            region
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-east-1"
        )
        self.endpoint_url = endpoint_url.strip().rstrip("/") if endpoint_url else None
        self.path_style = (self.endpoint_url is not None) if path_style is None else path_style

        self._access_key = (
            access_key if access_key is not None else os.environ.get("AWS_ACCESS_KEY_ID")
        )
        self._secret_key = (
            secret_key if secret_key is not None else os.environ.get("AWS_SECRET_ACCESS_KEY")
        )
        self._session_token = (
            session_token if session_token is not None else os.environ.get("AWS_SESSION_TOKEN")
        )
        self._has_transport = transport is not None
        self._max_retries = max_retries
        self._backoff_base_s = max(0.0, float(backoff_base_s))
        self._max_bytes = max_bytes
        self._compress = compress
        self._encryption_key = encryption_key
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def __enter__(self) -> S3CassetteStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _full_object_key(self, key: str) -> str:
        norm = validate_store_key(key)
        return f"{self.prefix}/{norm}" if self.prefix else norm

    def _build_url(self, object_key: str | None = None, query: str = "") -> str:
        encoded_key = (
            "/".join(quote(seg, safe="-_.~") for seg in object_key.split("/")) if object_key else ""
        )
        if self.endpoint_url is not None:
            ep = urlsplit(self.endpoint_url)
            base_path = ep.path.rstrip("/")
            if self.path_style:
                path = (
                    f"{base_path}/{self.bucket}/{encoded_key}"
                    if encoded_key
                    else f"{base_path}/{self.bucket}"
                )
                netloc = ep.netloc
            else:
                path = f"{base_path}/{encoded_key}" if encoded_key else (base_path or "/")
                netloc = f"{self.bucket}.{ep.netloc}"
            return urlunsplit((ep.scheme, netloc, path, query, ""))

        if self.path_style:
            netloc = f"s3.{self.region}.amazonaws.com"
            path = f"/{self.bucket}/{encoded_key}" if encoded_key else f"/{self.bucket}"
        else:
            netloc = f"{self.bucket}.s3.{self.region}.amazonaws.com"
            path = f"/{encoded_key}" if encoded_key else "/"
        return urlunsplit(("https", netloc, path, query, ""))

    def _send_s3(
        self,
        method: str,
        url: str,
        *,
        content: bytes = b"",
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        def _mk_req() -> httpx.Request:
            req_headers = dict(headers or {})
            if self._access_key and self._secret_key:
                signed = sign_s3_request(
                    method,
                    url,
                    headers=req_headers,
                    content=content,
                    access_key=self._access_key,
                    secret_key=self._secret_key,
                    region=self.region,
                    service="s3",
                    session_token=self._session_token,
                )
                req_headers = signed
            elif not self._has_transport:
                raise TapeError(
                    "S3 credentials are not configured (pass access_key/secret_key or set "
                    "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY)."
                )
            return self._client.build_request(
                method,
                url,
                headers=req_headers,
                content=content if method.upper() in {"PUT", "POST"} else None,
                extensions={_HANDLED_EXT_KEY: True},
            )

        return _send_with_retries(
            self._client,
            _mk_req,
            max_retries=self._max_retries,
            backoff_base_s=self._backoff_base_s,
        )

    def _check_response_size(self, resp: httpx.Response, key: str) -> bytes:
        raw_cl = resp.headers.get("content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl) > self._max_bytes:
                    raise CorruptCassetteError(
                        f"S3 object {key!r} Content-Length ({raw_cl}) exceeds "
                        f"max_bytes ({self._max_bytes})."
                    )
            except ValueError:
                pass
        data = resp.content
        if len(data) > self._max_bytes:
            raise CorruptCassetteError(f"S3 object {key!r} exceeds max_bytes ({self._max_bytes}).")
        return data

    def get_bytes(self, key: str) -> bytes:
        full_key = self._full_object_key(key)
        resp = self._send_s3("GET", self._build_url(full_key))
        if resp.status_code == 404:
            raise TapeNotFoundError(
                f"Cassette key not found in S3CassetteStore s3://{self.bucket}/{full_key}"
            )
        if resp.status_code >= 400:
            raise TapeError(
                f"S3 GET {full_key!r} failed with status {resp.status_code}: {resp.text[:200]}"
            )
        return self._check_response_size(resp, full_key)

    def put_bytes(self, key: str, data: bytes) -> None:
        full_key = self._full_object_key(key)
        if len(data) > self._max_bytes:
            raise CorruptCassetteError(
                f"Payload for {full_key!r} ({len(data)} bytes) exceeds "
                f"max_bytes ({self._max_bytes})."
            )
        resp = self._send_s3(
            "PUT",
            self._build_url(full_key),
            content=data,
            headers={"Content-Type": "application/octet-stream"},
        )
        if resp.status_code >= 400:
            raise TapeError(
                f"S3 PUT {full_key!r} failed with status {resp.status_code}: {resp.text[:200]}"
            )

    def exists(self, key: str) -> bool:
        full_key = self._full_object_key(key)
        resp = self._send_s3("HEAD", self._build_url(full_key))
        if resp.status_code == 404:
            return False
        if resp.status_code < 400:
            return True
        raise TapeError(f"S3 HEAD {full_key!r} failed with status {resp.status_code}")

    def load(self, key: str) -> Cassette:
        norm = validate_store_key(key)
        raw = self.get_bytes(norm)
        return Cassette.from_bytes(
            raw,
            path=Path(norm),
            max_bytes=self._max_bytes,
            encryption_key=self._encryption_key,
        )

    def save(self, key: str, cassette: Cassette) -> None:
        norm = validate_store_key(key)
        key_name = Path(norm).name
        eff_key = (
            resolve_encryption_key(self._encryption_key)
            if (self._encryption_key is not None or is_encrypted_cassette_path(key_name))
            else None
        )
        raw = cassette.to_bytes(
            compress=self._compress or norm.lower().endswith(".gz"),
            encryption_key=eff_key,
        )
        self.put_bytes(norm, raw)

    def delete(self, key: str) -> bool:
        if not self.exists(key):
            return False
        full_key = self._full_object_key(key)
        resp = self._send_s3("DELETE", self._build_url(full_key))
        if resp.status_code == 404:
            return False
        if resp.status_code < 400:
            return True
        raise TapeError(f"S3 DELETE {full_key!r} failed with status {resp.status_code}")

    def list_keys(self) -> list[str]:
        collected: list[str] = []
        continuation: str | None = None
        prefix_filter = f"{self.prefix}/" if self.prefix else ""

        while True:
            q_parts = ["list-type=2"]
            if prefix_filter:
                q_parts.append(f"prefix={quote(prefix_filter, safe='-_.~')}")
            if continuation:
                q_parts.append(f"continuation-token={quote(continuation, safe='-_.~')}")
            url = self._build_url(None, "&".join(q_parts))
            resp = self._send_s3("GET", url)
            if resp.status_code >= 400:
                raise TapeError(f"S3 ListObjectsV2 failed with status {resp.status_code}")
            xml_bytes = self._check_response_size(resp, "ListObjectsV2")
            try:
                xml_text = xml_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise CorruptCassetteError(f"Invalid UTF-8 in S3 XML response: {exc}") from exc
            page_keys, continuation = _parse_s3_list_xml(xml_text)
            for raw_k in page_keys:
                if raw_k.endswith("/"):
                    continue
                rel = (
                    raw_k[len(prefix_filter) :]
                    if prefix_filter and raw_k.startswith(prefix_filter)
                    else raw_k
                )
                if rel:
                    collected.append(validate_store_key(rel))
            if continuation is None:
                break
        return sorted(collected)


class TieredCassetteStore:
    """Read-through local cache + remote backend CassetteStore."""

    def __init__(
        self,
        local: Any,
        remote: Any,
        *,
        write_through: bool = False,
    ) -> None:
        self.local = local
        self.remote = remote
        self.write_through = write_through
        self._closed = False

    def __enter__(self) -> TieredCassetteStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close both closeable backends once, including if the first close fails."""
        if self._closed:
            return
        self._closed = True
        try:
            close_local = getattr(self.local, "close", None)
            if callable(close_local):
                close_local()
        finally:
            if self.remote is not self.local:
                close_remote = getattr(self.remote, "close", None)
                if callable(close_remote):
                    close_remote()

    def exists(self, key: str) -> bool:
        norm = validate_store_key(key)
        return bool(self.local.exists(norm) or self.remote.exists(norm))

    def load(self, key: str) -> Cassette:
        norm = validate_store_key(key)
        if self.local.exists(norm):
            return self.local.load(norm)  # type: ignore[no-any-return]
        cassette: Cassette = self.remote.load(norm)
        self.local.save(norm, cassette)
        return cassette

    def save(self, key: str, cassette: Cassette) -> None:
        norm = validate_store_key(key)
        self.local.save(norm, cassette)
        if self.write_through:
            self.remote.save(norm, cassette)

    def delete(self, key: str) -> bool:
        norm = validate_store_key(key)
        deleted_local = bool(self.local.delete(norm))
        deleted_remote = bool(self.remote.delete(norm)) if self.write_through else False
        return deleted_local or deleted_remote

    def list_keys(self) -> list[str]:
        return sorted(set(self.local.list_keys()) | set(self.remote.list_keys()))


def build_lockfile(directory: str | Path) -> dict[str, Any]:
    """Scan `directory` for cassettes and return a deterministic v1 CAS lockfile dict."""
    root = Path(directory).resolve()
    entries: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return {"version": 1, "entries": entries}

    for path in iter_cassette_files(root):
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            continue
        rel = resolved.relative_to(root).as_posix()
        st_size = resolved.stat().st_size
        if st_size > MAX_CASSETTE_BYTES:
            raise CorruptCassetteError(
                f"Cassette {rel!r} exceeds MAX_CASSETTE_BYTES ({MAX_CASSETTE_BYTES})."
            )
        raw = resolved.read_bytes()
        entries[rel] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size": len(raw),
        }
    return {"version": 1, "entries": entries}


def write_lockfile(directory: str | Path, lock_path: str | Path | None = None) -> Path:
    """Build and atomically write `tapes.lock.json` for `directory`."""
    root = Path(directory)
    target = root / LOCKFILE_NAME if lock_path is None else Path(lock_path)
    lock_data = build_lockfile(root)
    payload = (json.dumps(lock_data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(target, payload)
    return target


def load_lockfile(lock_path: str | Path) -> dict[str, Any]:
    """Load and strictly validate a `tapes.lock.json` CAS manifest."""
    path = Path(lock_path)
    if not path.exists():
        raise TapeNotFoundError(f"Lockfile not found: {path}")
    if path.stat().st_size > MAX_CASSETTE_BYTES:
        raise CorruptCassetteError(
            f"Lockfile {path} exceeds MAX_CASSETTE_BYTES ({MAX_CASSETTE_BYTES})."
        )
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptCassetteError(f"Failed to parse lockfile {path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise CorruptCassetteError(f"Lockfile {path} must be a JSON object.")
    version = parsed.get("version")
    if isinstance(version, bool) or version != 1:
        raise CorruptCassetteError(f"Unsupported lockfile version {version!r} in {path}.")
    raw_entries = parsed.get("entries")
    if not isinstance(raw_entries, dict):
        raise CorruptCassetteError(f"Lockfile {path} 'entries' must be a JSON object.")

    validated_entries: dict[str, dict[str, Any]] = {}
    for raw_key, meta in sorted(raw_entries.items()):
        if not isinstance(raw_key, str):
            raise CorruptCassetteError(
                f"Lockfile key must be a string, got {type(raw_key).__name__}"
            )
        norm_key = validate_store_key(raw_key)
        if not isinstance(meta, dict):
            raise CorruptCassetteError(f"Lockfile entry {raw_key!r} must be an object.")
        sha_val = meta.get("sha256")
        if not isinstance(sha_val, str) or not _SHA256_HEX_RE.fullmatch(sha_val):
            raise CorruptCassetteError(
                f"Lockfile entry {raw_key!r} has invalid sha256 digest: {sha_val!r}"
            )
        size_val = meta.get("size")
        if isinstance(size_val, bool) or not isinstance(size_val, int) or size_val < 0:
            raise CorruptCassetteError(f"Lockfile entry {raw_key!r} has invalid size: {size_val!r}")
        validated_entries[norm_key] = {"sha256": sha_val.lower(), "size": size_val}

    return {"version": 1, "entries": validated_entries}


def _validate_sha256_digest(digest: str) -> str:
    if not isinstance(digest, str) or not _SHA256_HEX_RE.fullmatch(digest):
        raise CorruptCassetteError(f"Invalid SHA-256 CAS digest: {digest!r}")
    return digest.lower()


def _blob_store_key(digest: str) -> str:
    d = _validate_sha256_digest(digest)
    return f"blobs/sha256/{d[:2]}/{d}"


def make_remote_blob_callbacks(
    remote_uri: str,
    *,
    transport: httpx.BaseTransport | None = None,
    **kwargs: Any,
) -> tuple[Callable[[str], bytes], Callable[[str, bytes], None]]:
    """Build `(get_blob, put_blob)` CAS callbacks for `http(s)://`, `s3://`, or `file://`."""
    raw_uri = remote_uri.strip()
    if _WIN_DRIVE_PATH_RE.match(raw_uri):
        parsed = urlsplit("")
        scheme = ""
    else:
        parsed = urlsplit(raw_uri)
        scheme = parsed.scheme.lower()

    if scheme in {"http", "https"}:
        http_store = HTTPCassetteStore(remote_uri, transport=transport, **kwargs)

        def _http_get(digest: str) -> bytes:
            data = http_store.get_bytes(_blob_store_key(digest))
            actual = hashlib.sha256(data).hexdigest()
            expected = _validate_sha256_digest(digest)
            if actual != expected:
                raise CorruptCassetteError(
                    f"CAS blob checksum mismatch from {remote_uri}: "
                    f"expected {expected}, got {actual}"
                )
            return data

        def _http_put(digest: str, data: bytes) -> None:
            http_store.put_bytes(_blob_store_key(digest), data)

        return _http_get, _http_put

    if scheme == "s3":
        bucket = parsed.netloc
        url_prefix = parsed.path.strip("/")
        kw = dict(kwargs)
        if "prefix" not in kw and url_prefix:
            kw["prefix"] = url_prefix
        s3_store = S3CassetteStore(bucket, transport=transport, **kw)

        def _s3_get(digest: str) -> bytes:
            data = s3_store.get_bytes(_blob_store_key(digest))
            actual = hashlib.sha256(data).hexdigest()
            expected = _validate_sha256_digest(digest)
            if actual != expected:
                raise CorruptCassetteError(
                    f"CAS blob checksum mismatch from {remote_uri}: "
                    f"expected {expected}, got {actual}"
                )
            return data

        def _s3_put(digest: str, data: bytes) -> None:
            s3_store.put_bytes(_blob_store_key(digest), data)

        return _s3_get, _s3_put

    if scheme in {"", "file"}:
        if scheme == "file":
            raw_dir = unquote(parsed.path)
            if _WIN_DRIVE_ONLY_RE.match(parsed.netloc):
                raw_dir = f"{parsed.netloc}{raw_dir}"
            elif parsed.netloc and parsed.netloc not in {"", "localhost"}:
                raw_dir = f"//{parsed.netloc}{raw_dir}"
            elif _SLASH_WIN_DRIVE_RE.match(raw_dir):
                raw_dir = raw_dir[1:]
            base_dir = Path(raw_dir).resolve()
        else:
            base_dir = Path(raw_uri).resolve()

        def _blob_path(digest: str) -> Path:
            rel_key = _blob_store_key(digest)
            target = (base_dir / rel_key).resolve()
            if not target.is_relative_to(base_dir):
                raise ValueError(f"Blob path escapes CAS root: {target}")
            return target

        def _file_get(digest: str) -> bytes:
            target = _blob_path(digest)
            if not target.is_file():
                raise TapeNotFoundError(f"CAS blob not found: {digest}")
            if target.stat().st_size > MAX_CASSETTE_BYTES:
                raise CorruptCassetteError(
                    f"CAS blob {digest} exceeds MAX_CASSETTE_BYTES ({MAX_CASSETTE_BYTES})."
                )
            data = target.read_bytes()
            expected = _validate_sha256_digest(digest)
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise CorruptCassetteError(
                    f"CAS blob checksum mismatch at {target}: expected {expected}, got {actual}"
                )
            return data

        def _file_put(digest: str, data: bytes) -> None:
            if len(data) > MAX_CASSETTE_BYTES:
                raise CorruptCassetteError(
                    f"CAS blob {digest} exceeds MAX_CASSETTE_BYTES ({MAX_CASSETTE_BYTES})."
                )
            target = _blob_path(digest)
            if target.is_file():
                return
            _atomic_write_bytes(target, data)

        return _file_get, _file_put

    raise ValueError(
        f"Unsupported CAS remote URI scheme {scheme!r}; expected http, https, s3, or file."
    )


def _resolve_blob_callbacks(
    remote: str | tuple[Callable[[str], bytes], Callable[[str, bytes], None]],
    *,
    transport: httpx.BaseTransport | None = None,
) -> tuple[Callable[[str], bytes], Callable[[str, bytes], None]]:
    if isinstance(remote, str):
        return make_remote_blob_callbacks(remote, transport=transport)
    if (
        isinstance(remote, tuple)
        and len(remote) == 2
        and callable(remote[0])
        and callable(remote[1])
    ):
        return remote
    raise TypeError(
        "remote must be a URI string ('http(s)://', 's3://', 'file://') or "
        "(get_blob, put_blob) tuple."
    )


def push_cassettes(
    directory: str | Path,
    remote: str | tuple[Callable[[str], bytes], Callable[[str, bytes], None]],
    *,
    lock_path: str | Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Build/update CAS lockfile and push unique SHA-256 cassette blobs to `remote`."""
    root = Path(directory)
    eff_lock = root / LOCKFILE_NAME if lock_path is None else Path(lock_path)
    write_lockfile(root, eff_lock)
    lock_data = load_lockfile(eff_lock)
    entries: dict[str, dict[str, Any]] = lock_data["entries"]
    _, put_blob = _resolve_blob_callbacks(remote, transport=transport)

    uploaded = 0
    skipped = 0
    total_bytes = 0
    seen_digests: set[str] = set()

    root_resolved = root.resolve()
    for rel_key, meta in entries.items():
        digest = meta["sha256"]
        if digest in seen_digests:
            skipped += 1
            continue
        seen_digests.add(digest)
        file_path = (root_resolved / rel_key).resolve()
        if not file_path.is_relative_to(root_resolved):
            raise ValueError(f"Lockfile entry {rel_key!r} escapes {root_resolved}")
        raw = file_path.read_bytes()
        put_blob(digest, raw)
        uploaded += 1
        total_bytes += len(raw)

    return {
        "files": len(entries),
        "uploaded": uploaded,
        "skipped": skipped,
        "bytes": total_bytes,
        "lockfile": str(eff_lock),
    }


def pull_cassettes(
    directory: str | Path,
    remote: str | tuple[Callable[[str], bytes], Callable[[str, bytes], None]],
    *,
    lock_path: str | Path | None = None,
    force: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Pull cassettes listed in `tapes.lock.json` after strict SHA-256 verification before write."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()
    eff_lock = root / LOCKFILE_NAME if lock_path is None else Path(lock_path)
    lock_data = load_lockfile(eff_lock)
    entries: dict[str, dict[str, Any]] = lock_data["entries"]
    get_blob, _ = _resolve_blob_callbacks(remote, transport=transport)

    downloaded = 0
    up_to_date = 0
    total_bytes = 0
    cached_blobs: dict[str, bytes] = {}

    for rel_key, meta in entries.items():
        expected_sha = meta["sha256"]
        expected_size = meta["size"]
        norm_key = validate_store_key(rel_key)
        dest = (root_resolved / norm_key).resolve()
        if dest == root_resolved or not dest.is_relative_to(root_resolved):
            raise ValueError(f"Lockfile entry {rel_key!r} escapes root directory {root_resolved}")

        if not force and dest.is_file():
            existing_raw = dest.read_bytes()
            if (
                len(existing_raw) == expected_size
                and hashlib.sha256(existing_raw).hexdigest() == expected_sha
            ):
                up_to_date += 1
                continue

        if expected_sha in cached_blobs:
            blob = cached_blobs[expected_sha]
        else:
            blob = get_blob(expected_sha)
            if len(blob) > MAX_CASSETTE_BYTES:
                raise CorruptCassetteError(
                    f"Downloaded blob for {norm_key!r} exceeds MAX_CASSETTE_BYTES "
                    f"({MAX_CASSETTE_BYTES})."
                )
            actual_sha = hashlib.sha256(blob).hexdigest()
            if actual_sha != expected_sha or len(blob) != expected_size:
                raise CorruptCassetteError(
                    f"Checksum or size mismatch while pulling {norm_key!r}: "
                    f"expected {expected_sha} ({expected_size}B), "
                    f"got {actual_sha} ({len(blob)}B)."
                )
            cached_blobs[expected_sha] = blob

        _atomic_write_bytes(dest, blob)
        downloaded += 1
        total_bytes += len(blob)

    return {
        "files": len(entries),
        "downloaded": downloaded,
        "up_to_date": up_to_date,
        "bytes": total_bytes,
        "lockfile": str(eff_lock),
    }
