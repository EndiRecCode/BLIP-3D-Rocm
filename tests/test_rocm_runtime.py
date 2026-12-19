"""ROCm launcher and allocator contracts, without a GPU, Torch, weights or networking."""
from pathlib import PurePosixPath, Path
from contextlib import redirect_stdout
import io
import json
import runpy
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from blip3d.rocm.observability import Reporter
from blip3d import utils

CLI = Path(__file__).resolve().parents[1] / "tools" / "rocm.py"


class RuntimeTests(unittest.TestCase):
    def test_scoped_peak_does_not_confuse_idle_memory_with_run_peak(self):
        calls, events = [], []
        cuda = types.SimpleNamespace(
            synchronize=lambda: calls.append("sync"),
            reset_peak_memory_stats=lambda: calls.append("reset"),
            memory_allocated=lambda: 285,
            max_memory_allocated=lambda: 2048,
            max_memory_reserved=lambda: 3072,
        )
        tick = iter(range(20)).__next__
        observer = Reporter(cuda, events.append, tick)
        with observer.stage("shape_1024", "gpu"):
            calls.append("sample")
        with observer.stage("cpu_atlas", "cpu"):
            calls.append("bake")
        with self.assertRaisesRegex(ValueError, "synthetic bad frame"):
            with observer.stage("encode_rejected", "gpu"):
                raise ValueError("synthetic bad frame")
        self.assertEqual(calls, ["sync","reset","sample","sync","bake","sync","reset"])
        self.assertEqual([x["event"] for x in events], ["start","done","start","done","start","failed"])
        self.assertEqual(events[1]["gpu_start_allocated_bytes"], 285)
        self.assertEqual(events[1]["gpu_peak_allocated_bytes"], 2048)
        self.assertEqual(events[1]["gpu_peak_reserved_bytes"], 3072)
        self.assertNotIn("gpu_peak_allocated_bytes", events[3])
        self.assertNotIn("gpu_peak_allocated_bytes", events[5])

    def test_hip_and_arch_guards_fail_before_decoder_imports(self):
        env = runpy.run_path(str(CLI))
        cuda = types.SimpleNamespace(is_available=lambda: True, get_device_properties=lambda _i:
                                     types.SimpleNamespace(gcnArchName="gfx1100:sramecc+"))
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(version=types.SimpleNamespace(hip=None),cuda=cuda)}):
            with self.assertRaisesRegex(RuntimeError, "ROCm PyTorch"):
                env["preflight"]()
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(version=types.SimpleNamespace(hip="6.2"),cuda=cuda)}):
            with self.assertRaisesRegex(RuntimeError, "gfx1100"):
                env["preflight"]()

    def test_preflight_has_actionable_no_torch_and_no_visible_gpu_errors(self):
        p=subprocess.run([sys.executable,"-I","-S","-B",str(CLI),"preflight"],
                         capture_output=True,text=True,timeout=10)
        self.assertEqual(p.returncode,1)
        self.assertIn("PyTorch is missing",p.stderr)
        self.assertIn("docs/ROCM.md",p.stderr)
        self.assertNotIn("Traceback",p.stderr)
        cli=runpy.run_path(str(CLI))
        fake=types.SimpleNamespace(version=types.SimpleNamespace(hip="6.2"),
                                   cuda=types.SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules,{"torch":fake}):
            with self.assertRaisesRegex(RuntimeError,"No visible ROCm GPU"):
                cli["preflight"]()
        import_original=__import__
        def inner_import(name,*args,**kwargs):
            if name=="torch":
                raise ModuleNotFoundError("example broken Torch extension",name="torch._C")
            return import_original(name,*args,**kwargs)
        with patch("builtins.__import__",inner_import):
            with self.assertRaisesRegex(ModuleNotFoundError,"broken Torch extension"):
                cli["preflight"]()

    def test_gfx942_hip_preflight_uses_torch_cuda_device_and_synchronizes(self):
        env = runpy.run_path(str(CLI))
        calls = []

        class FakeTensor:
            def __matmul__(self, _): calls.append("matmul"); return self
            def __eq__(self, result): calls.append(("expected",result)); return self
            def all(self): return self
            def item(self): return True

        cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: calls.append("sync"),
            get_device_properties=lambda i: types.SimpleNamespace(name="AMD Instinct MI300X VF",
                                                                gcnArchName="gfx942:sramecc+"))
        dtype = object()
        def ones(*dims, **opts):
            self.assertEqual(dims, (32,32))
            self.assertEqual(opts, {"device":"cuda","dtype":dtype})
            return FakeTensor()
        pkgs = {name: types.ModuleType(name) for name in (
            "trellis2", "trellis2.models", "trellis2.models.sc_vaes", "trellis2.modules")}
        for pkg in pkgs.values(): pkg.__path__ = []
        backend=types.SimpleNamespace(setup=lambda mode: calls.append(mode))
        with patch.object(utils,"backend",backend,create=True), patch.dict(sys.modules, {**pkgs,
            "torch": types.SimpleNamespace(version=types.SimpleNamespace(hip="6.2.fake"),cuda=cuda,
                                           __version__="2.6.fake",bfloat16=dtype,ones=ones),
            "blip3d.utils.backend": backend,
            "trellis2.models.sc_vaes.fdg_vae": types.SimpleNamespace(FlexiDualGridVaeDecoder=object),
            "trellis2.modules.sparse": types.SimpleNamespace(config=types.SimpleNamespace(CONV="portable",ATTN="sdpa")),
            "trellis2.modules.image_feature_extractor": types.SimpleNamespace(DinoV3FeatureExtractor=object),
            "transformers": types.SimpleNamespace(AutoModelForImageTextToText=object,AutoProcessor=object),
        }), redirect_stdout(io.StringIO()) as stdout:
            env["preflight"]()
        self.assertIn("AMD Instinct MI300X VF; gfx942; HIP 6.2.fake;", stdout.getvalue())
        self.assertEqual(calls, ["eval","matmul",("expected",32),"sync"])

    def test_command_distinguishes_512_and_official_1024(self):
        env = runpy.run_path(str(CLI))
        inputs = types.SimpleNamespace(resolution=None,text="-край", image=None,seed=19)
        low = env["infer_command"](inputs, Path("/local/fake"))
        inputs.resolution = 1024
        high = env["infer_command"](inputs, Path("/local/fake"))
        self.assertIn("--text=-край", low)
        self.assertEqual(low[low.index("--separate")+1:low.index("--separate")+4],
                         ["ss_ema","shape_ema","tex_ema"])
        self.assertEqual(high[high.index("--cascade-1024")+1:high.index("--cascade-1024")+7],
                         ["ss_ema","shape_ema","shape_1024_ema","tex_1024_ema","--resolution","1024"])
        self.assertNotIn("--separate", high)

    def test_prepare_decoder_recovery_uses_no_tower_or_encoder_cache(self):
        env = runpy.run_path(str(CLI))
        prepare = env["prepare"]
        calls, written = [], []
        class FakeCache(PurePosixPath):
            def expanduser(self): return self
            def resolve(self): return self
            def is_file(self): return True
            def stat(self): return types.SimpleNamespace(st_size=1)
            def write_text(self, body): written.append((self, json.loads(body)))
            def replace(self, target): self.output = target
        def snapshot(repo, **kw):
            calls.append((repo, kw))
            return "/cached/" + repo.rsplit("/", 1)[-1]
        with patch.dict(prepare.__globals__, {"Path": FakeCache}), patch.dict(sys.modules, {
            "huggingface_hub": types.SimpleNamespace(snapshot_download=snapshot),
            "yaml": types.SimpleNamespace(safe_dump=json.dumps),
            "transformers": None,
        }):
            result = prepare("/scratch", True, decoders_only=True)
        self.assertEqual(str(result), "/scratch/blip3d-decoder-paths.yaml")
        self.assertEqual([repo for repo, _ in calls], ["microsoft/TRELLIS.2-4B", "microsoft/TRELLIS-image-large"])
        self.assertTrue(all(kw["local_files_only"] for _, kw in calls))
        self.assertEqual([len(kw["allow_patterns"]) for _, kw in calls], [4, 2])
        self.assertEqual(written[0][1]["runs"], "")
        self.assertEqual(written[0][1]["trellis2_ckpt"], "/cached/TRELLIS.2-4B")

    def test_glb_summary_counts_shared_position_once_and_each_draw(self):
        env = runpy.run_path(str(CLI))
        doc = {"accessors": [{"count":7},{"count":6},{"count":3},{"count":4}],
               "materials": [{},{"alphaMode":"BLEND"}], "textures": [{},{}],
               "meshes": [{"primitives": [
                   {"attributes":{"POSITION":0,"NORMAL":0},"indices":1,"material":0},
                   {"attributes":{"POSITION":0,"NORMAL":0},"indices":2,"material":1},
               ]},{"primitives": [
                   {"attributes":{"POSITION":3},"mode":5},
               ]}]}
        self.assertEqual(env["glb_summary"](doc, 1234), {
            "size_bytes":1234,"triangles":5,"position_records":11,"mesh_count":2,"texture_count":2,
            "primitive_count":3,"primitives_with_normals":2,"alpha_modes":["BLEND","OPAQUE"],
        })

    def test_invalid_resume_or_512_only_cache_stops_before_gpu_children(self):
        env=runpy.run_path(str(CLI))
        run=env["run"]
        statuses, reads, subprocesses=[], [], []
        present={"/paths.yaml":100,"/empty.safetensors":0}
        present.update({f"/repo/towers/{tower}/{name}":12
                        for tower in ("ss_ema","shape_ema","tex_ema")
                        for name in ("config.json","model.safetensors")})
        class FakePath(PurePosixPath):
            def expanduser(self): return self
            def resolve(self): return self
            def mkdir(self, **kw): pass
            def is_file(self): return str(self) in present
            def stat(self): return types.SimpleNamespace(st_size=present[str(self)])
            def read_text(self,encoding=None):
                reads.append(str(self))
                self.assert_manifest()
                return "runs: towers"
            def assert_manifest(self):
                assert str(self)=="/paths.yaml", "must never read checkpoint bytes in input guard"
            def write_text(self,body,encoding=None): statuses.append(json.loads(body))
            def replace(self,target): pass
        yaml=types.SimpleNamespace(safe_load=lambda _:{"runs":"towers"},YAMLError=ValueError)
        common=dict(minutes=48,out="/fake-out",paths="/paths.yaml",text="chair",image=None,seed=0)
        with (patch.dict(run.__globals__,{"Path":FakePath,"ROOT":FakePath("/repo")}),
              patch.dict(sys.modules,{"yaml":yaml}), patch.object(subprocess,"Popen",subprocesses.append)):
            for name in ("/missing.safetensors","/empty.safetensors"):
                with self.subTest(latents=name), self.assertRaisesRegex(ValueError,"missing or empty --resume-latents"):
                    run(types.SimpleNamespace(**common,resolution=None,resume_latents=name))
            with self.assertRaisesRegex(ValueError,"1024 checkpoint cache incomplete") as e:
                run(types.SimpleNamespace(**common,resolution=1024,resume_latents=None))
        for tower in ("shape_1024_ema","tex_1024_ema"):
            self.assertIn(tower+"/config.json",str(e.exception))
            self.assertIn(tower+"/model.safetensors",str(e.exception))
        self.assertEqual(reads,["/paths.yaml"])
        self.assertFalse(subprocesses)
        self.assertEqual([x["phase"] for x in statuses if x["status"]=="failed"], ["starting"]*3)

    def test_running_heartbeat_and_failed_export_keep_atomic_checkpoint(self):
        env=runpy.run_path(str(CLI))
        run=env["run"]
        args=types.SimpleNamespace(minutes=48,out="/fake-out",paths="/paths.yaml",
                                   text="testing",image=None,seed=0,resolution=512,resume_latents=None)
        states, log, process_args, files = [], bytearray(), [], {"/paths.yaml"}
        def terminal(path):
            return str(path).endswith(".partial")
        class FakePath(PurePosixPath):
            def expanduser(self): return self
            def resolve(self): return self
            def mkdir(self, **kw): pass
            def is_file(self): return str(self) in files
            def write_text(self, body, encoding=None):
                assert terminal(self)
                states.append(json.loads(body))
            def replace(self, target):
                assert terminal(self) and target.name == "status.json"
            def open(self,*a,**kw):
                class Log(io.BytesIO):
                    def write(self, data):
                        log.extend(data)
                        return super().write(data)
                return Log()
        def child(argv, **kw):
            process_args.append(argv)
            if len(process_args)==1:
                return types.SimpleNamespace(wait=lambda timeout: 0)
            waits=0
            def wait(timeout):
                nonlocal waits
                waits+=1
                if waits==1:
                    files.add(argv[argv.index("--save-latents")+1])
                    raise subprocess.TimeoutExpired(argv,timeout)
                return 1
            return types.SimpleNamespace(wait=wait)
        with patch.dict(run.__globals__, {"Path":FakePath}), patch.object(subprocess,"Popen",child):
            with self.assertRaisesRegex(RuntimeError, "command exited 1"):
                run(args)
        self.assertEqual(states[0]["status"],"running")
        self.assertEqual(states[-1]["status"],"failed")
        self.assertEqual(states[-1]["recoverable_checkpoint"],"latents.safetensors")
        self.assertNotIn("artifacts",states[-1])
        self.assertIn(b"process running (not GPU utilization)",log)


if __name__ == "__main__":
    unittest.main()
