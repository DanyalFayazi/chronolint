"""CLI, pyproject.toml configuration, JSON, and SARIF 2.1.0 formatter tests."""

from __future__ import annotations

import json
from pathlib import Path

from chronolint.cli import main


def test_cli_rules_command(capsys) -> None:
    rc = main(["rules"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "CL001" in out
    assert "CL108" in out
    assert "CL109" in out
    assert "CL110" in out
    assert "CL111" in out
    assert "CL112" in out


def test_cli_check_json_and_sarif_output(tmp_path: Path, capsys) -> None:
    bad_sql = tmp_path / "leaky.sql"
    bad_sql.write_text(
        "SELECT ts, LEAD(price, 1) OVER (ORDER BY ts) AS p FROM prices;\n",
        encoding="utf-8",
    )
    good_py = tmp_path / "clean.py"
    good_py.write_text("x = [1, 2, 3]\n", encoding="utf-8")

    # JSON output returns exit code 1 due to error
    rc_json = main(["check", str(tmp_path), "--format", "json"])
    assert rc_json == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["files_scanned"] == 2
    assert parsed["error_count"] == 1
    assert parsed["diagnostics"][0]["rule_id"] == "CL001"

    # SARIF 2.1.0 output validates expected schema fields
    rc_sarif = main(["check", str(tmp_path), "--format", "sarif"])
    assert rc_sarif == 1
    sarif = json.loads(capsys.readouterr().out)
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "chronolint"
    assert sarif["runs"][0]["results"][0]["ruleId"] == "CL001"

    # Ignoring CL001 produces exit code 0
    rc_ign = main(["check", str(tmp_path), "--ignore", "CL001", "--no-color"])
    assert rc_ign == 0
    assert "All checks passed" in capsys.readouterr().out
