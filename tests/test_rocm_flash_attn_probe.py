"""Contract checks without CK installation; CPU results are never a HIP pass."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tools import rocm_flash_attn_probe as ck

CLI = Path(__file__).resolve().parents[1] / "tools/rocm_flash_attn_probe.py"


class CpuFlashProbeTests(unittest.TestCase):
    def test_cpu_cli_refuses_and_preserves_a_failure_report(self):
        if torch.version.hip:
            self.skipTest("requires non-HIP test interpreter")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"report.json"
            args = [sys.executable, str(CLI), "--report", str(path)]
            p = subprocess.run(args, capture_output=True, timeout=30, text=True)
            self.assertEqual(p.returncode, 1, p.stderr)
            report = json.loads(path.read_text())
            self.assertEqual(json.loads(p.stdout), report)
            self.assertEqual(report["status"], "failed")
            self.assertIn("no HIP runtime", report["error"])
            self.assertNotIn("cases", report)
            self.assertNotEqual(subprocess.run(args, capture_output=True, timeout=30).returncode, 0)
            self.assertEqual(json.loads(path.read_text()), report)

    def test_wrong_hip_arch_and_wrong_extension_are_rejected(self):
        fake = SimpleNamespace(
            version=SimpleNamespace(hip="6.2.4"),
            device=torch.device,
            cuda=SimpleNamespace(is_available=lambda: True, current_device=lambda: 0,
                                 get_device_properties=lambda _: SimpleNamespace(gcnArchName="gfx1151:sramecc+")),
        )
        with self.assertRaisesRegex(RuntimeError, "gfx942"):
            ck.hip_device(fake)
        origin = json.dumps({"url":ck.SOURCE,"vcs_info":{"vcs":"git","commit_id":ck.COMMIT}})
        dist = SimpleNamespace(version="2.7.3",read_text=lambda _: origin)
        with patch.object(ck.metadata, "distribution", return_value=dist), patch.object(
            ck, "import_module", return_value=SimpleNamespace(flash_attn_gpu=SimpleNamespace(
                __name__="flash_attn.flash_attn_triton_amd.interface_fa",__file__="interface_fa.py"))):
            with self.assertRaisesRegex(RuntimeError, "Triton does not count"):
                ck.require_pinned_ck()
        dist.read_text = lambda _: origin.replace(ck.COMMIT, "bad")
        with patch.object(ck.metadata, "distribution", return_value=dist):
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                ck.require_pinned_ck()

    def test_math_ragged_reference_does_not_mix_adjacent_sequences(self):
        q = torch.zeros(3, 1, 8, dtype=torch.bfloat16)
        k = torch.zeros(4, 1, 8, dtype=torch.bfloat16)
        v = torch.tensor([1, 3, 30, 50], dtype=k.dtype).view(-1,1,1).expand_as(k)
        actual = ck.ragged_math(torch, q, k, v, (1, 2), (2, 2))
        expected = torch.tensor([2.,40.,40.]).view(-1,1,1).expand_as(actual)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(ck.prefix_lengths(torch, (5, 1, 37), "cpu"),
                                   torch.tensor([0,5,6,43], dtype=torch.int32))
        with self.assertRaises(ValueError):
            ck.prefix_lengths(torch, (5, 0, 7), "cpu")

    def test_case_matrix_signatures_with_reference_only_not_a_hip_check(self):
        def dense(q,k,v, **kwargs):
            self.assertEqual(kwargs, {"dropout_p":0.0, "causal":False})
            return ck.dense_math(torch,q,k,v).to(q.dtype)

        def dense_packed(qkv, **kwargs):
            return dense(*qkv.unbind(2), **kwargs)

        def dense_pair(q, kv, **kwargs):
            return dense(q, *kv.unbind(2), **kwargs)

        def ragged(q,k,v,cq,ckv,mq,mk, **kwargs):
            self.assertEqual(kwargs, {"dropout_p":0.0, "causal":False})
            self.assertEqual((cq.dtype, ckv.dtype),(torch.int32, torch.int32))
            sq, sk = tuple(cq.diff().tolist()), tuple(ckv.diff().tolist())
            self.assertEqual((mq,mk),(max(sq), max(sk)))
            return ck.ragged_math(torch,q,k,v,sq,sk).to(q.dtype)

        def ragged_packed(qkv, cu, m, **kwargs):
            return ragged(*qkv.unbind(1), cu, cu, m, m, **kwargs)

        def ragged_pair(q, kv, cq, cv, mq, mk, **kwargs):
            return ragged(q, *kv.unbind(1), cq, cv, mq, mk, **kwargs)

        cpu = torch.device("cpu")
        api = SimpleNamespace(flash_attn_func=dense, flash_attn_qkvpacked_func=dense_packed,
                              flash_attn_kvpacked_func=dense_pair, flash_attn_varlen_func=ragged,
                              flash_attn_varlen_qkvpacked_func=ragged_packed,
                              flash_attn_varlen_kvpacked_func=ragged_pair)
        seen = set()
        for dtype in (torch.float16, torch.bfloat16):
            for name, actual, ref in ck.make_cases(torch, api, dtype, cpu):
                seen.add((name,dtype))
                row = ck.compare(torch,name,actual,ref,dtype,cpu)
                self.assertLess(row["max_abs"], row["atol"])
        self.assertEqual(len(seen), 12)
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            ck.compare(torch,"bad",torch.ones(1).half(),torch.zeros(1),torch.float16,cpu)
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            ck.compare(torch,"bad",torch.full((1,),float("nan")).half(),torch.zeros(1),torch.float16,cpu)


if __name__ == "__main__":
    unittest.main()
