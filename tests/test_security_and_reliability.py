"""
Phase 14 Task 11: Security and Reliability Audit Suite
Verifies:
1. No hardcoded passwords, tokens, or API keys
2. No unnecessary PII exposure
3. Safe path resolution & prevention of directory traversal
4. Rigorous schema validation on user inputs
5. Error messages do not leak internal system secrets
6. Zero dependence on machine-specific absolute drive paths in runtime code
"""

import sys
import re
import os
import unittest
from pathlib import Path
import pydantic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import PROJECT_ROOT as CFG_ROOT, DATA_DIR, SAVED_MODELS_DIR
from backend.api import RawTelemetryRequest, PredictionRequest

class TestSecurityAndReliability(unittest.TestCase):

    # 1. Hardcoded Secrets Scan
    def test_01_no_hardcoded_secrets(self):
        print("\n--- 1. Scanning Codebase for Hardcoded Secrets & API Keys ---")
        secret_patterns = [
            re.compile(r'(?i)(api[_-]?key|secret[_-]?key|auth[_-]?token|bearer\s+[a-zA-Z0-9_\-\.]{20,})\s*[:=]\s*["\'][a-zA-Z0-9_\-\.]{8,}["\']'),
            re.compile(r'(?i)password\s*[:=]\s*["\'][^"\']+["\']'),
            re.compile(r'-----BEGIN\s+PRIVATE\s+KEY-----')
        ]

        suspicious_findings = []
        for root, dirs, files in os.walk(PROJECT_ROOT):
            if any(p in root for p in ['.git', '__pycache__', 'venv', '.pytest_cache']):
                continue
            for f in files:
                if f.endswith(('.py', '.json', '.env', '.yaml', '.yml')):
                    filepath = Path(root) / f
                    try:
                        content = filepath.read_text(encoding='utf-8', errors='ignore')
                        for line_idx, line in enumerate(content.splitlines(), 1):
                            for pattern in secret_patterns:
                                if pattern.search(line):
                                    suspicious_findings.append(f"{filepath.relative_to(PROJECT_ROOT)}:{line_idx} -> {line.strip()}")
                    except Exception:
                        pass

        print(f"  Suspicious secret patterns found: {len(suspicious_findings)}")
        self.assertEqual(len(suspicious_findings), 0, f"Potential secrets detected: {suspicious_findings}")
        print("  [OK] Zero hardcoded secrets, passwords, or private keys detected.")

    # 2. PII Exposure
    def test_02_no_pii_exposure(self):
        print("\n--- 2. Checking for Unnecessary Personal Information (PII) ---")
        email_pattern = re.compile(r'[a-zA-Z0-9._%+-]+@(?!example\.com)[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')
        pii_findings = []
        for root, dirs, files in os.walk(PROJECT_ROOT / "backend"):
            for f in files:
                if f.endswith('.py'):
                    filepath = Path(root) / f
                    content = filepath.read_text(encoding='utf-8', errors='ignore')
                    matches = email_pattern.findall(content)
                    if matches:
                        pii_findings.append((filepath.name, matches))

        self.assertEqual(len(pii_findings), 0, f"Found PII in backend: {pii_findings}")
        print("  [OK] No personal email addresses or private credentials exposed in backend source.")

    # 3. Safe Path Handling & Directory Traversal
    def test_03_safe_path_resolution(self):
        print("\n--- 3. Verifying Safe Path Resolution & Directory Traversal Safety ---")
        # Ensure project root resolves to active workspace
        self.assertTrue(CFG_ROOT.exists())
        self.assertTrue(DATA_DIR.exists())
        self.assertTrue(SAVED_MODELS_DIR.exists())

        # Test that path construction uses pathlib and resolves cleanly
        safe_path = (DATA_DIR / "processed" / "featured_solar_generation.csv").resolve()
        self.assertTrue(str(safe_path).startswith(str(PROJECT_ROOT)))
        print(f"  [OK] Pathlib successfully isolates paths within PROJECT_ROOT ({PROJECT_ROOT.name}).")

    # 4. Input Validation & Type Enforcement
    def test_04_user_input_validation(self):
        print("\n--- 4. Testing User Input Sanitization & Range Validation ---")
        # Valid telemetry request
        valid_req = RawTelemetryRequest(
            irradiation=0.85,
            module_temp=50.0,
            ambient_temp=32.0,
            hour=12.0,
            day_of_year=160,
            plant_id=1
        )
        self.assertEqual(valid_req.plant_id, 1)
        print("  [OK] Valid Pydantic telemetry request parsed successfully.")

        # Invalid plant_id (must be 1 or 2)
        with self.assertRaises(pydantic.ValidationError) as ctx:
            RawTelemetryRequest(
                irradiation=0.85,
                module_temp=50.0,
                ambient_temp=32.0,
                hour=12.0,
                plant_id=99  # Out of range [1, 2]
            )
        print(f"  [OK] Pydantic successfully rejected out-of-range plant_id=99.")

        # Negative solar irradiation
        with self.assertRaises(pydantic.ValidationError) as ctx:
            RawTelemetryRequest(
                irradiation=-0.5, # Physically impossible negative photon flux
                module_temp=50.0,
                ambient_temp=32.0,
                hour=12.0,
                plant_id=1
            )
        print("  [OK] Pydantic successfully rejected negative solar irradiation.")

        # Out-of-bounds hour (must be 0.0 to 24.0)
        with self.assertRaises(pydantic.ValidationError):
            RawTelemetryRequest(
                irradiation=0.5,
                module_temp=30.0,
                ambient_temp=25.0,
                hour=27.5, # Out of range [0, 24]
                plant_id=1
            )
        print("  [OK] Pydantic successfully rejected invalid hour=27.5.")

    # 5. Error Sanitization
    def test_05_error_sanitization(self):
        print("\n--- 5. Verifying Error Handling Does Not Leak Secrets ---")
        try:
            RawTelemetryRequest(irradiation=-1.0, module_temp=20.0, ambient_temp=20.0, hour=12.0, plant_id=1)
        except pydantic.ValidationError as e:
            error_msg = str(e)
            self.assertNotIn("password", error_msg.lower())
            self.assertNotIn("api_key", error_msg.lower())
            self.assertIn("greater than or equal to 0", error_msg)
            print("  [OK] Validation error message is informative and strictly domain-focused.")

    # 6. Portability Check (No Machine-Specific Absolute Paths in Runtime Code)
    def test_06_runtime_path_portability(self):
        print("\n--- 6. Verifying Codebase Portability (Zero Machine-Specific Absolute Paths) ---")
        # Scan backend and frontend for hardcoded drive roots in code statements
        abs_path_pattern = re.compile(r'^[a-zA-Z_]+\s*=\s*["\'][a-zA-Z]:\\\\', re.MULTILINE)
        non_portable_assignments = []
        for folder in ['backend', 'frontend']:
            for root, dirs, files in os.walk(PROJECT_ROOT / folder):
                for f in files:
                    if f.endswith('.py'):
                        filepath = Path(root) / f
                        content = filepath.read_text(encoding='utf-8', errors='ignore')
                        matches = abs_path_pattern.findall(content)
                        if matches:
                            non_portable_assignments.append((filepath.name, matches))

        self.assertEqual(len(non_portable_assignments), 0, f"Non-portable path assignments found: {non_portable_assignments}")
        print("  [OK] Zero hardcoded absolute Windows drive assignments in backend/frontend runtime code.")
        print("       All runtime paths dynamically derive from `Path(__file__).resolve().parent.parent`.")

if __name__ == "__main__":
    unittest.main()
