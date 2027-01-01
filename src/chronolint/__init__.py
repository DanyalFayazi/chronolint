"""chronolint: Fast static analyzer for temporal and target data leakage across SQL and Python."""

from chronolint.config import ChronolintConfig, load_config
from chronolint.models import RULES, Diagnostic, RuleSpec, Severity
from chronolint.python_analyzer import analyze_python
from chronolint.scanner import ScanResult, scan_file, scan_paths
from chronolint.sql_analyzer import analyze_sql

__version__ = "0.3.0"

__all__ = [
    "RULES",
    "ChronolintConfig",
    "Diagnostic",
    "RuleSpec",
    "ScanResult",
    "Severity",
    "__version__",
    "analyze_python",
    "analyze_sql",
    "load_config",
    "scan_file",
    "scan_paths",
]
