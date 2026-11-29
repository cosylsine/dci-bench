"""Unbudgeted document runtime contracts over the frozen v2 candidate pools."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

from dci_bench.protocol.document_pools import get_tier, load_document_pools_v2


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python")
if not PYTHON.exists():
    PYTHON = Path(os.environ.get("PYTHON", "python3"))
V2_PROFILES = ("document-pool-v2-lite", "document-pool-v2-full")
V2_FIELDS = (
    "max_total_model_tokens", "context_window", "max_model_output_tokens",
    "max_final_output_tokens", "sample_timeout_seconds", "execution_policy",
    "max_final_repair_turns", "max_agent_steps", "tool_result_max_bytes",
)


def python_contract(profile: str, token_budget: str | None = None) -> dict:
    code = (
        "import json; "
        "from dci_bench.protocol.contracts import CONTRACT_SHA256, protocol_contract; "
        "print(json.dumps({'sha': CONTRACT_SHA256, 'contract': protocol_contract()}, "
        "ensure_ascii=False, sort_keys=True))"
    )
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "DCI_PROTOCOL_PROFILE": profile}
    environment.pop("DCI_DOCUMENT_TOKEN_BUDGET", None)
    if token_budget is not None:
        environment["DCI_DOCUMENT_TOKEN_BUDGET"] = token_budget
    return json.loads(subprocess.check_output([str(PYTHON), "-c", code], cwd=ROOT, env=environment, text=True))


class DocumentPoolV2BudgetTests(unittest.TestCase):
    def test_lite_full_share_open_bash_prompts_and_preserve_evidence_boundaries(self):
        contracts = [python_contract(profile)["contract"] for profile in V2_PROFILES]
        for field in ("system_prompt", "query_prompt_template", "repair_prompt_template", "tool_definitions"):
            self.assertEqual(contracts[0][field], contracts[1][field])
        for contract in contracts:
            prompts = "\n".join(contract[field] for field in (
                "system_prompt", "query_prompt_template", "repair_prompt_template"))
            for stale in ("First use rg", "Start with rg", "use rg -l -i", "then bounded rg"):
                self.assertNotIn(stale, prompts)
            self.assertIn("no command-name allowlist", contract["system_prompt"])
            self.assertIn("pipelines, loops, and scripts", contract["system_prompt"])
            self.assertIn("read-only", contract["system_prompt"])
            bash = next(tool for tool in contract["tool_definitions"] if tool["name"] == "bash")
            self.assertIn("8192 UTF-8 bytes", bash["description"])
            self.assertIn("no command-name allowlist", bash["description"])
            self.assertEqual(bash["input_schema"]["properties"]["timeout_seconds"]["maximum"], 60)
            self.assertEqual(contract["evidence_policy"]["minimum_nonempty_reads"], 1)
            self.assertFalse(contract["evidence_policy"]["bash_counts_as_evidence"])
            self.assertEqual(contract["tool_allowlist"], ["read", "bash"])
            self.assertIn("If you choose rg", contract["search_policy"]["prompt"])
            self.assertEqual(contract["search_policy"]["ripgrep_config"], "--sort=path\n")
            self.assertNotIn("budget_control", contract)
            self.assertNotIn("cumulative", prompts)
            self.assertIn("Tools remain disabled", contract["repair_prompt_template"])
            self.assertIn("not a separate receipt for every submitted ID", contract["repair_prompt_template"])
            self.assertEqual(contract["benchmark_contract_version"], "dci-document-pool-v3-unbudgeted")
            self.assertNotIn("max_total_model_tokens", contract["context_policy"])

    def test_lite_and_full_have_identical_controls_and_aliases(self):
        lite = get_tier("lite")
        full = get_tier("full")
        self.assertEqual(lite, get_tier("document-pool-v2-lite"))
        self.assertEqual(full, get_tier("document-pool-v2-full"))
        self.assertEqual(lite["capacity"], 200)
        self.assertEqual(full["capacity"], 1000)
        for field in V2_FIELDS:
            self.assertEqual(lite[field], full[field], field)
        self.assertIsNone(lite["max_total_model_tokens"])
        self.assertNotIn("reserve_tokens", lite)
        self.assertEqual(lite["context_window"], 65536)
        self.assertIsNone(lite["max_model_output_tokens"])
        self.assertIsNone(lite["max_final_output_tokens"])
        self.assertEqual(lite["sample_timeout_seconds"], 3600)
        self.assertEqual(lite["execution_policy"], {
            "mode": "unbudgeted",
            "max_trajectory_tokens": 1000000,
            "sample_timeout_seconds": 3600,
            "guardrails": {
                "version": "neutral-guardrails-v1",
                "status_footer": True,
                "soft_repeat_threshold": 2,
                "hard_repeat_threshold": 4,
                "ping_pong_soft_cycles": 2,
                "ping_pong_hard_cycles": 3,
                "context_finalize_ratio": 0.85,
                "max_turns": 120,
                "graceful_finalization": True,
            },
        })
        self.assertNotIn("max_search_turns", lite)
        self.assertNotIn("max_tool_invocations", lite)
        self.assertEqual(lite["max_final_repair_turns"], 1)
        self.assertIsNone(lite["max_agent_steps"])
        self.assertEqual(lite["tool_result_max_bytes"], 8192)

    def test_v2_config_is_sealed_and_v1_loader_remains_separate(self):
        config = load_document_pools_v2()
        self.assertEqual(config["schema_version"], "document-pool-v2")
        self.assertEqual(set(config["tiers"]), {"lite", "full"})
        self.assertEqual(config["tiers"]["lite"]["capacity"], 200)
        self.assertEqual(config["tiers"]["full"]["capacity"], 1000)

    def test_removed_calibration_budget_cannot_silently_change_new_runs(self):
        for invalid in ("32000", "64000", "96000", "0", "64_000"):
            environment = {**os.environ, "PYTHONPATH": str(ROOT),
                           "DCI_PROTOCOL_PROFILE": "document-pool-v2-lite",
                           "DCI_DOCUMENT_TOKEN_BUDGET": invalid}
            process = subprocess.run([str(PYTHON), "-c", "import dci_bench.protocol.contracts"],
                                     cwd=ROOT, env=environment, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0, invalid)
            self.assertIn("was removed", process.stderr)
        environment = {**os.environ, "PYTHONPATH": str(ROOT),
                       "DCI_PROTOCOL_PROFILE": "budgeted", "DCI_DOCUMENT_TOKEN_BUDGET": "64000"}
        process = subprocess.run([str(PYTHON), "-c", "import dci_bench.protocol.contracts"],
                                 cwd=ROOT, env=environment, capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)

    @unittest.skipUnless(shutil.which("node") and (ROOT / "pi-dci/node_modules/tsx").exists(), "Pi dependencies are not installed")
    def test_v2_python_and_pi_contracts_match(self):
        node_code = (
            "const m = await import('./scripts/dci-run.ts'); "
            "console.log(JSON.stringify({sha:m.CONTRACT_SHA256, contract:m.DEFAULT_CONTRACT}));"
        )
        for profile in (*V2_PROFILES, "lite", "full"):
            for token_budget in (None,):
                py = python_contract(profile, token_budget)
                environment = {**os.environ, "DCI_PROTOCOL_PROFILE": profile}
                environment.pop("DCI_DOCUMENT_TOKEN_BUDGET", None)
                if token_budget is not None:
                    environment["DCI_DOCUMENT_TOKEN_BUDGET"] = token_budget
                pi = json.loads(subprocess.check_output(
                    ["node", "--import", "tsx", "--input-type=module", "-e", node_code],
                    cwd=ROOT / "pi-dci", env=environment, text=True,
                ))
                self.assertEqual(pi, py, (profile, token_budget))


if __name__ == "__main__":
    unittest.main()
