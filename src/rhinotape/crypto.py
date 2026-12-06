"""At-rest envelope encryption and HMAC-SHA256 integrity signing for rhinotape cassettes."""

from __future__ import annotations

import base64
import binascii
import gzip
import hashlib
import hmac
import importlib
import io
import json
import os
from typing import Any

from rhinotape.models import CorruptCassetteError, TapeError

ENCRYPTION_KEY_ENV = "RHINOTAPE_ENCRYPTION_KEY"
SIGNING_KEY_ENV = "RHINOTAPE_SIGNING_KEY"
ENVELOPE_FORMAT_VERSION = 1
DEFAULT_PBKDF2_ITERATIONS = 210_000
_MIN_PBKDF2_ITERATIONS = 10_000
_MAX_PBKDF2_ITERATIONS = 10_000_000
SUPPORTED_ENCRYPTION_ALGS: tuple[str, ...] = ("stdlib-etm-sha256", "aes-256-gcm")
SIGNATURE_META_KEY = "signature"
_SIGNATURE_PREFIX = "hmac-sha256:"
_DEFAULT_MAX_BYTES = 100 * 1024 * 1024
_SALT_LEN = 16
_NONCE_LEN_STDLIB = 16
_NONCE_LEN_GCM = 12
_TAG_LEN_STDLIB = 32
_TAG_LEN_GCM = 16
_DEFAULT_GZIP_COMPRESSLEVEL = 6

__all__ = [
    "DEFAULT_PBKDF2_ITERATIONS",
    "ENCRYPTION_KEY_ENV",
    "ENVELOPE_FORMAT_VERSION",
    "SIGNATURE_META_KEY",
    "SIGNING_KEY_ENV",
    "SUPPORTED_ENCRYPTION_ALGS",
    "decrypt_bytes",
    "encrypt_bytes",
    "is_encrypted_cassette_path",
    "is_encrypted_envelope",
    "resolve_encryption_key",
    "resolve_signing_key",
    "sign_canonical_payload",
    "verify_canonical_signature",
]


def _coerce_key_bytes(key: object, *, missing_msg: str) -> bytes:
    if isinstance(key, bool) or not isinstance(key, (str, bytes)):
        raise TypeError(f"Key must be str or bytes, got {type(key).__name__}")
    raw = key.encode("utf-8") if isinstance(key, str) else key
    if not raw:
        raise TapeError(missing_msg)
    return raw


def resolve_encryption_key(key: str | bytes | None = None) -> bytes:
    """Resolve cassette encryption key from explicit argument or RHINOTAPE_ENCRYPTION_KEY."""
    if key is not None:
        return _coerce_key_bytes(
            key,
            missing_msg=(
                "Encryption key must not be empty; pass encryption_key=... or set "
                f"{ENCRYPTION_KEY_ENV}."
            ),
        )
    env_val = os.environ.get(ENCRYPTION_KEY_ENV, "")
    if not env_val:
        raise TapeError(
            f"Missing encryption key: pass encryption_key=... or set {ENCRYPTION_KEY_ENV}."
        )
    return env_val.encode("utf-8")


def resolve_signing_key(key: str | bytes | None = None) -> bytes:
    """Resolve cassette HMAC signing key from explicit arg, RHINOTAPE_SIGNING_KEY, or enc key."""
    if key is not None:
        return _coerce_key_bytes(
            key,
            missing_msg=(
                "Signing key must not be empty; pass key=... or set "
                f"{SIGNING_KEY_ENV} / {ENCRYPTION_KEY_ENV}."
            ),
        )
    env_val = os.environ.get(SIGNING_KEY_ENV, "") or os.environ.get(ENCRYPTION_KEY_ENV, "")
    if not env_val:
        raise TapeError(
            f"Missing signing key: pass key=... or set {SIGNING_KEY_ENV} or {ENCRYPTION_KEY_ENV}."
        )
    return env_val.encode("utf-8")


def is_encrypted_cassette_path(path_name: str) -> bool:
    """Return True if a filename uses an encrypted rhinotape cassette extension."""
    lower = path_name.lower()
    return lower.endswith(
        (
            ".tape.json.enc",
            ".tape.json.gz.enc",
            ".tape.jsonl.enc",
            ".tape.jsonl.gz.enc",
        )
    )


def is_encrypted_envelope(raw_bytes: bytes) -> bool:
    """Return True if raw_bytes is a JSON object containing the rhinotape_encrypted marker."""
    stripped = raw_bytes.lstrip()
    if not stripped.startswith(b"{") or b'"rhinotape_encrypted"' not in stripped:
        return False
    try:
        parsed = json.loads(stripped.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return False
    return isinstance(parsed, dict) and "rhinotape_encrypted" in parsed


def _canonical_aad(
    *,
    version: int,
    alg: str,
    kdf: str,
    iterations: int,
    inner_encoding: str,
    salt_b64: str,
    nonce_b64: str,
) -> bytes:
    header = {
        "rhinotape_encrypted": version,
        "alg": alg,
        "kdf": kdf,
        "iter": iterations,
        "inner_encoding": inner_encoding,
        "salt": salt_b64,
        "nonce": nonce_b64,
    }
    return json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "ascii"
    )


def _derive_keys(key_bytes: bytes, salt: bytes, iterations: int) -> tuple[bytes, bytes]:
    dk = hashlib.pbkdf2_hmac("sha256", key_bytes, salt, iterations, dklen=64)
    return dk[:32], dk[32:]


def _xor_sha256_ctr(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    num_blocks = (n + 31) // 32
    prefix = enc_key + nonce
    sha256 = hashlib.sha256
    keystream = b"".join(
        sha256(prefix + idx.to_bytes(8, "big")).digest() for idx in range(num_blocks)
    )[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(keystream, "big")).to_bytes(n, "big")


def _validate_iterations(iterations: int) -> int:
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise ValueError(f"PBKDF2 iterations must be an integer, got {iterations!r}")
    if iterations < _MIN_PBKDF2_ITERATIONS or iterations > _MAX_PBKDF2_ITERATIONS:
        raise ValueError(
            f"PBKDF2 iterations must be in [{_MIN_PBKDF2_ITERATIONS}, {_MAX_PBKDF2_ITERATIONS}], "
            f"got {iterations}"
        )
    return iterations


def _decode_b64_field(env: dict[str, Any], name: str, *, expected_len: int | None = None) -> bytes:
    raw = env.get(name)
    if not isinstance(raw, str):
        raise CorruptCassetteError(f"Encrypted cassette field {name!r} must be a base64 string.")
    try:
        decoded = base64.b64decode(raw.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise CorruptCassetteError(f"Encrypted cassette field {name!r} is invalid base64.") from exc
    if expected_len is not None and len(decoded) != expected_len:
        raise CorruptCassetteError(
            f"Encrypted cassette field {name!r} has invalid length {len(decoded)} "
            f"(expected {expected_len})."
        )
    return decoded


def encrypt_bytes(
    plaintext: bytes,
    key: str | bytes | None = None,
    *,
    alg: str = "auto",
    compress_inner: bool = True,
    iterations: int = DEFAULT_PBKDF2_ITERATIONS,
    indent: int | None = 2,
) -> bytes:
    """Encrypt raw cassette bytes into an authenticated JSON envelope."""
    key_bytes = resolve_encryption_key(key)
    checked_iter = _validate_iterations(iterations)
    chosen_alg = "stdlib-etm-sha256" if alg == "auto" else alg
    if chosen_alg not in SUPPORTED_ENCRYPTION_ALGS:
        valid = ", ".join(SUPPORTED_ENCRYPTION_ALGS)
        raise ValueError(f"Unsupported encryption algorithm {alg!r}; expected 'auto' or: {valid}")

    inner_encoding = "gzip" if compress_inner else "raw"
    inner_bytes = (
        gzip.compress(plaintext, compresslevel=_DEFAULT_GZIP_COMPRESSLEVEL, mtime=0)
        if compress_inner
        else plaintext
    )

    salt = os.urandom(_SALT_LEN)
    nonce = os.urandom(_NONCE_LEN_GCM if chosen_alg == "aes-256-gcm" else _NONCE_LEN_STDLIB)
    enc_key, mac_key = _derive_keys(key_bytes, salt, checked_iter)

    salt_b64 = base64.b64encode(salt).decode("ascii")
    nonce_b64 = base64.b64encode(nonce).decode("ascii")
    aad = _canonical_aad(
        version=ENVELOPE_FORMAT_VERSION,
        alg=chosen_alg,
        kdf="pbkdf2-hmac-sha256",
        iterations=checked_iter,
        inner_encoding=inner_encoding,
        salt_b64=salt_b64,
        nonce_b64=nonce_b64,
    )

    if chosen_alg == "aes-256-gcm":
        try:
            aead_mod = importlib.import_module("cryptography.hazmat.primitives.ciphers.aead")
            aesgcm_cls = aead_mod.AESGCM
        except ImportError as exc:
            raise TapeError(
                "AES-256-GCM encryption requires optional dependency 'cryptography' "
                "(install with `pip install rhinotape[crypto]`)."
            ) from exc
        combined = bytes(aesgcm_cls(enc_key).encrypt(nonce, inner_bytes, aad))
        ciphertext = combined[:-_TAG_LEN_GCM]
        tag = combined[-_TAG_LEN_GCM:]
    else:
        ciphertext = _xor_sha256_ctr(enc_key, nonce, inner_bytes)
        tag = hmac.new(mac_key, aad + b"." + ciphertext, hashlib.sha256).digest()

    envelope = {
        "rhinotape_encrypted": ENVELOPE_FORMAT_VERSION,
        "alg": chosen_alg,
        "kdf": "pbkdf2-hmac-sha256",
        "iter": checked_iter,
        "inner_encoding": inner_encoding,
        "salt": salt_b64,
        "nonce": nonce_b64,
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
    }
    separators = (",", ":") if indent is None else None
    return (
        json.dumps(envelope, indent=indent, separators=separators, ensure_ascii=True) + "\n"
    ).encode("utf-8")


def decrypt_bytes(
    raw_bytes: bytes,
    key: str | bytes | None = None,
    *,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> bytes:
    """Decrypt and authenticate an encrypted cassette envelope back into plaintext bytes."""
    if len(raw_bytes) > max_bytes:
        raise CorruptCassetteError(
            f"Encrypted cassette exceeds safety size limit ({max_bytes} bytes)."
        )

    def _reject_nonfinite(const: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {const!r} is not allowed")

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CorruptCassetteError(f"Invalid encrypted cassette envelope: {exc}") from exc

    if not isinstance(parsed, dict):
        raise CorruptCassetteError("Encrypted cassette envelope must be a JSON object.")

    version = parsed.get("rhinotape_encrypted")
    if isinstance(version, bool) or version != ENVELOPE_FORMAT_VERSION:
        raise CorruptCassetteError(
            f"Unsupported encrypted cassette version {version!r} "
            f"(expected {ENVELOPE_FORMAT_VERSION})."
        )

    alg = parsed.get("alg")
    if not isinstance(alg, str) or alg not in SUPPORTED_ENCRYPTION_ALGS:
        raise CorruptCassetteError(f"Unsupported cassette encryption algorithm {alg!r}.")

    kdf = parsed.get("kdf")
    if kdf != "pbkdf2-hmac-sha256":
        raise CorruptCassetteError(f"Unsupported cassette KDF {kdf!r}.")

    raw_iter = parsed.get("iter")
    if (
        isinstance(raw_iter, bool)
        or not isinstance(raw_iter, int)
        or raw_iter < _MIN_PBKDF2_ITERATIONS
        or raw_iter > _MAX_PBKDF2_ITERATIONS
    ):
        raise CorruptCassetteError(f"Invalid PBKDF2 iteration count in envelope: {raw_iter!r}.")

    inner_encoding = parsed.get("inner_encoding", "raw")
    if inner_encoding not in {"gzip", "raw"}:
        raise CorruptCassetteError(f"Unsupported inner_encoding {inner_encoding!r}.")

    salt = _decode_b64_field(parsed, "salt", expected_len=_SALT_LEN)
    expected_nonce_len = _NONCE_LEN_GCM if alg == "aes-256-gcm" else _NONCE_LEN_STDLIB
    expected_tag_len = _TAG_LEN_GCM if alg == "aes-256-gcm" else _TAG_LEN_STDLIB
    nonce = _decode_b64_field(parsed, "nonce", expected_len=expected_nonce_len)
    ciphertext = _decode_b64_field(parsed, "ciphertext")
    tag = _decode_b64_field(parsed, "tag", expected_len=expected_tag_len)
    if len(ciphertext) > max_bytes:
        raise CorruptCassetteError(
            f"Encrypted cassette payload exceeds safety size limit ({max_bytes} bytes)."
        )

    key_bytes = resolve_encryption_key(key)
    enc_key, mac_key = _derive_keys(key_bytes, salt, raw_iter)
    aad = _canonical_aad(
        version=ENVELOPE_FORMAT_VERSION,
        alg=alg,
        kdf="pbkdf2-hmac-sha256",
        iterations=raw_iter,
        inner_encoding=inner_encoding,
        salt_b64=str(parsed["salt"]),
        nonce_b64=str(parsed["nonce"]),
    )

    if alg == "aes-256-gcm":
        try:
            exc_mod = importlib.import_module("cryptography.exceptions")
            aead_mod = importlib.import_module("cryptography.hazmat.primitives.ciphers.aead")
            invalid_tag_cls = exc_mod.InvalidTag
            aesgcm_cls = aead_mod.AESGCM
        except ImportError as exc:
            raise TapeError(
                "Decrypting an AES-256-GCM cassette requires optional dependency 'cryptography' "
                "(install with `pip install rhinotape[crypto]`)."
            ) from exc
        try:
            inner_bytes = bytes(aesgcm_cls(enc_key).decrypt(nonce, ciphertext + tag, aad))
        except Exception as exc:
            if isinstance(exc, invalid_tag_cls):
                raise CorruptCassetteError(
                    "Cassette decryption failed: invalid key or tampered ciphertext."
                ) from exc
            raise
    else:
        expected_tag = hmac.new(mac_key, aad + b"." + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_tag, tag):
            raise CorruptCassetteError(
                "Cassette decryption failed: invalid key or tampered ciphertext."
            )
        inner_bytes = _xor_sha256_ctr(enc_key, nonce, ciphertext)

    if inner_encoding == "gzip":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(inner_bytes), mode="rb") as gz:
                plaintext = gz.read(max_bytes + 1)
        except (OSError, gzip.BadGzipFile, EOFError) as exc:
            raise CorruptCassetteError(f"Corrupt encrypted cassette stream: {exc}") from exc
        if len(plaintext) > max_bytes:
            raise CorruptCassetteError(
                f"Decompressed cassette exceeds maximum allowed size ({max_bytes} bytes)."
            )
        return plaintext

    if len(inner_bytes) > max_bytes:
        raise CorruptCassetteError(f"Cassette exceeds safety size limit ({max_bytes} bytes).")
    return inner_bytes


def sign_canonical_payload(canonical_bytes: bytes, key: str | bytes | None = None) -> str:
    """Compute an HMAC-SHA256 integrity signature string for canonical cassette bytes."""
    key_bytes = resolve_signing_key(key)
    digest = hmac.new(key_bytes, canonical_bytes, hashlib.sha256).hexdigest()
    return f"{_SIGNATURE_PREFIX}{digest}"


def verify_canonical_signature(
    canonical_bytes: bytes,
    signature: Any,
    key: str | bytes | None = None,
) -> bool:
    """Verify an HMAC-SHA256 cassette integrity signature in constant time."""
    key_bytes = resolve_signing_key(key)
    if not isinstance(signature, str) or not signature.startswith(_SIGNATURE_PREFIX):
        return False
    digest = hmac.new(key_bytes, canonical_bytes, hashlib.sha256).hexdigest()
    expected = f"{_SIGNATURE_PREFIX}{digest}"
    return hmac.compare_digest(expected, signature)
