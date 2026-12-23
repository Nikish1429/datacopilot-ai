"""Configuration and air-gap security controls for DataCopilot AI."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from urllib.parse import urlparse

PROJECT_NAME = "DataCopilot AI"
PROJECT_SUBTITLE = "Air-Gapped AI Data Copilot & Power BI Generator"
PROJECT_VERSION = "1.0.0"
BATCH_ID = "B475"
INSTITUTION = "SRM Institute of Science & Technology"
SUPERVISOR = "Dr. P. Saravanan"
AUTHORS: tuple[dict[str, str], ...] = (
    {"name": "Karthik Jinkala", "reg_no": "RA2311003011623"},
    {"name": "R. Nikish Kumaran", "reg_no": "RA2311003011668"},
)
BASE_PAPER = (
    "X. Liu et al., 'A Survey of Text-to-SQL in the Era of LLMs: "
    "Where Are We, and Where Are We Going?', IEEE TKDE, "
    "vol. 37, no. 10, pp. 5735-5754, 2025."
)

ALLOWED_LOCAL_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "ollama", "host.docker.internal"}
)


class AirGapViolationError(RuntimeError):
    """Raised when an operation attempts to reach a non-local host."""


def is_local_endpoint(url: str) -> bool:
    """Return True if ``url`` strictly targets a loopback or internal host."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower().strip()
    if not host:
        return False
    if host in ALLOWED_LOCAL_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def assert_airgapped_url(url: str, airgap_strict: bool = True) -> str:
    """Validate that an LLM endpoint satisfies the air-gap policy."""
    if airgap_strict and not is_local_endpoint(url):
        raise AirGapViolationError(
            f"Blocked non-local endpoint '{url}'. "
            "DataCopilot AI enforces zero cloud egress."
        )
    return url.rstrip("/")


@dataclass
class AppConfig:
    """Runtime settings for DataCopilot AI."""

    airgap_strict: bool = field(
        default_factory=lambda: os.getenv("DATACOPILOT_AIRGAP", "true").lower()
        not in {"0", "false", "no"}
    )
    ollama_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3")
    )
    audit_db_path: str = field(
        default_factory=lambda: os.getenv(
            "DATACOPILOT_AUDIT_DB", "data/audit_log.sqlite"
        )
    )
    default_contamination: float = 0.05
    default_pii_mode: str = "auto"
    random_state: int = 42


def get_config() -> AppConfig:
    """Instantiate runtime configuration from environment variables."""
    return AppConfig()
