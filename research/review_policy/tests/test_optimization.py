"""Fabricated-input checks; all writes are confined to temporary directories."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MODULE_DIRS = tuple(str(ROOT / p) for p in ("scripts", "analysis", "experiments"))
sys.path[:0] = MODULE_DIRS


class PreservationTests(unittest.TestCase):
    def test_controller_import_is_read_only(self):
        code = '''
import sys
def deny(event, args):
    if event in ("os.mkdir", "os.rename", "os.remove"):
        raise AssertionError(event)
    if event == "open" and isinstance(args[2], int) and args[2] & 0x3:
        raise AssertionError("write")
sys.addaudithook(deny)
import control
'''
        with tempfile.TemporaryDirectory() as temp:
            env = dict(os.environ, HOME=temp, G6_PROJECT_ROOT=temp,
                       PYTHONPATH=os.pathsep.join(MODULE_DIRS))
            proc = subprocess.run([sys.executable, "-B", "-c", code], env=env,
                                  capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_dump_preserves_existing_destination(self):
        control = importlib.import_module("control")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "receipt.json"
            path.write_bytes(b"prior evidence")
            with self.assertRaises(FileExistsError):
                control.dump(path, {"new": True})
            self.assertEqual(path.read_bytes(), b"prior evidence")


class PublicationTests(unittest.TestCase):
    def setUp(self):
        import control
        self.c = control

    def test_reports_and_occupied_publication(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(self.c, 'CHECKS', Path(temp)):
            first = self.c.publish_report('readiness', {'old': 1})
            prior = (first / 'readiness.json').read_bytes()
            second = self.c.publish_report('readiness', {'new': 2})
            self.assertNotEqual(first, second)
            self.assertEqual((first / 'readiness.json').read_bytes(), prior)
            stage = self.c.staging(Path(temp), 'collision')
            occupied = Path(temp) / 'occupied'
            occupied.mkdir()
            with self.assertRaises(FileExistsError):
                self.c.publish(stage, occupied)
            self.assertTrue(stage.is_dir())
            self.assertEqual(list(occupied.iterdir()), [])

    def test_diagnostics_late_mismatch_does_not_publish(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            refs = root / 'analysis/reference'
            refs.mkdir(parents=True)
            replies = []
            for i, (name, marker) in enumerate(self.c.MARKERS.items()):
                (refs / (name + '.json')).write_text('{"value": 1}')
                value = 2 if i == 3 else 1
                replies.append(SimpleNamespace(stdout=marker + json.dumps({'value': value}) + 'ENDG6'))
            with patch.object(self.c, 'ROOT', root), \
                 patch.object(self.c.subprocess, 'run', side_effect=replies):
                with self.assertRaisesRegex(ValueError, 'differs from reference'):
                    self.c.diagnostics()
            self.assertFalse(any(p.name[0] != '.' for p in (root / 'results/diagnostics').iterdir()))

    def test_baseline_late_failure_and_repeat(self):
        for count in (31, 32):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                pkg, run = root / 'pkg', root / 'runtime/baseline'
                data = run / 'data'
                groups = [('E4', 'data', data / 'e4_capacity_validation/work'),
                          ('E4', 'tables', None), ('E5', 'results', run / 'E5/results'),
                          ('E5', 'tables', run / 'E5/tables')]
                for stage, kind, source in groups:
                    (pkg / 'evidence' / stage / kind).mkdir(parents=True)
                    if source is not None:
                        source.mkdir(parents=True)
                for i in range(count):
                    name = f'{i}.json'
                    (pkg / 'evidence/E4/data' / name).write_text(str(i))
                    (groups[0][2] / name).write_text(str(i))
                (run / 'g6-reproduction.json').write_text('{}')

                def fake_call(*args):
                    if '--out' in args:
                        out = args[args.index('--out') + 1]
                        (out / 'e5_matched_dates.csv').write_text('fabricated\n')

                with patch.multiple(self.c, ROOT=root, PKG=pkg, RUN=run, DATA=data), \
                     patch.object(self.c, 'call', side_effect=fake_call):
                    if count == 31:
                        with self.assertRaisesRegex(ValueError, '32 regenerated'):
                            self.c.publish_baseline()
                        self.assertFalse(any(p.name[0] != '.' for p in (root / 'results/baseline').iterdir()))
                    else:
                        self.c.publish_baseline()
                        first = next((root / 'results/baseline').glob('baseline-*/artifacts'))
                        prior = {str(p.relative_to(first)): p.read_bytes() for p in first.rglob('*') if p.is_file()}
                        self.c.publish_baseline()
                        self.assertEqual(len(list((root / 'results/baseline').glob('baseline-*/artifacts'))), 2)
                        self.assertEqual(prior, {str(p.relative_to(first)): p.read_bytes() for p in first.rglob('*') if p.is_file()})

    def test_writer_collision_and_empty_staging(self):
        import e6
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            late = out / 'residual.joblib'
            late.write_bytes(b'prior model')
            with self.assertRaises(FileExistsError):
                e6.write_outputs(out, {}, [{'day': 1}], [], None)
            self.assertEqual(list(out.iterdir()), [late])
            self.assertEqual(late.read_bytes(), b'prior model')
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            e6.write_outputs(out, {}, [{'day': 1}], [], None)
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            with self.assertRaises(FileExistsError):
                e6.write_outputs(out, {}, [{'day': 2}], [], None)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})


class AttemptTests(unittest.TestCase):
    def test_failures_interruptions_and_completion(self):
        import control as c
        import e6
        for failure in ('preparation', 'readiness', 'fitting', 'serialization',
                        'transfer', 'transfer_corruption', 'interruption', 'source_change', 'receipt', None):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                original = KeyboardInterrupt() if failure == 'interruption' else RuntimeError('injected')
                provenance = {'code_and_protocol': {'source': 'before'}, 'paths': {}}
                actual_dump, actual_copytree = c.dump, c.shutil.copytree

                def prepare():
                    if failure == 'preparation':
                        raise original

                def ready():
                    self.assertTrue(list((root / 'results/e6-attempts').glob('*/provenance.json')))
                    if failure == 'readiness':
                        raise original

                def experiment(pkg, data, work):
                    (work / 'daily.csv').write_text('partial or complete')
                    if failure in ('fitting', 'serialization', 'interruption'):
                        raise original
                    for name in ('result.json', 'exchanges.csv', 'residual.joblib', 'decisions.npz'):
                        (work / name).write_text('fabricated')
                    return {'windows': {'combined': {'net_tp': 0}}}

                def transfer(source, dest, **kwargs):
                    self.assertEqual(source.stat().st_mode & 0o777, 0o700)
                    self.assertEqual(dest.stat().st_mode & 0o777, 0o700)
                    actual_copytree(source, dest, **kwargs)
                    if failure == 'transfer':
                        raise original
                    if failure == 'transfer_corruption':
                        (source / 'daily.csv').write_text('changed during transfer')
                        (dest / 'daily.csv').write_text('changed during transfer')

                def write(path, value):
                    if failure == 'receipt' and path.name == 'terminal.json':
                        raise original
                    return actual_dump(path, value)

                hashes = [provenance['code_and_protocol']] * 3
                if failure == 'source_change':
                    hashes[-1] = {'source': 'after'}
                with patch.multiple(c, ROOT=root, RUN=root / 'runtime/baseline'), \
                     patch.object(c, 'prepare_cache', side_effect=prepare), \
                     patch.object(c, 'capture_provenance', return_value=provenance), \
                     patch.object(c, 'source_hashes', side_effect=hashes), \
                     patch.object(c, 'check', side_effect=ready), \
                     patch.object(c, 'dump', side_effect=write), \
                     patch.object(c.shutil, 'copytree', side_effect=transfer), \
                     patch.object(e6, 'experiment', side_effect=experiment):
                    if failure is None:
                        c.run_e6()
                    elif failure == 'source_change':
                        with self.assertRaisesRegex(ValueError, 'changed during the attempt'):
                            c.run_e6()
                    elif failure == 'transfer_corruption':
                        with self.assertRaisesRegex(ValueError, 'transfer mismatch'):
                            c.run_e6()
                    else:
                        with self.assertRaises(type(original)) as caught:
                            c.run_e6()
                        self.assertIs(caught.exception, original)
                attempts = list((root / 'results/e6-attempts').iterdir())
                self.assertEqual(len(attempts), 1)
                attempt = attempts[0]
                self.assertTrue((attempt / '00-started.json').is_file())
                terminal = attempt / 'terminal.json'
                if failure == 'receipt':
                    self.assertFalse(terminal.exists())  # Incomplete even if publication finished.
                    continue
                status = json.loads(terminal.read_text())
                expected = 'complete' if failure is None else ('interrupted' if failure == 'interruption' else 'failed')
                self.assertEqual(status['status'], expected)
                finals = list((root / 'results/e6').glob('*/artifacts'))
                self.assertEqual(len(finals), int(failure is None))
                if failure is None:
                    self.assertEqual(finals[0].stat().st_mode & 0o777, 0o700)
                    self.assertEqual((finals[0] / 'exchanges.csv').stat().st_mode & 0o777, 0o600)
                    saved = json.loads((finals[0] / 'provenance.json').read_text())
                    for name, digest in saved['outputs_sha256'].items():
                        self.assertEqual(c.sha(finals[0] / name), digest)
                if failure in ('fitting', 'serialization', 'interruption'):
                    self.assertEqual((root / 'runtime' / attempt.name / 'daily.csv').read_text(), 'partial or complete')

    def test_provenance_is_allowlisted_and_pre_execution(self):
        import control as c
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for rel in c.CODE_PATHS:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('fabricated source')
            pkg, run = root / 'pkg', root / 'run'
            (pkg / 'environment').mkdir(parents=True)
            run.mkdir()
            for p in (pkg / 'SHA256SUMS', pkg / 'environment/requirements.txt', run / 'g6-reproduction.json'):
                p.write_text('fabricated receipt')
            with patch.multiple(c, ROOT=root, PKG=pkg, RUN=run, DATA=run / 'data'), \
                 patch.object(c.subprocess, 'check_output', side_effect=['head', 'branch', ' M source']), \
                 patch.object(c, 'version', return_value='pinned'), \
                 patch.object(c.platform, 'processor', return_value='fabricated CPU'), \
                 patch.dict(os.environ, {'UNRELATED_CREDENTIAL': 'must-not-appear', 'OMP_NUM_THREADS': '1'}):
                info = c.capture_provenance()
                self.assertEqual(set(info['environment']), set(c.ENV_ALLOWLIST))
                self.assertNotIn('must-not-appear', json.dumps(info))
                self.assertEqual(info['environment']['OMP_NUM_THREADS'], '1')
                self.assertEqual(info['git']['status'], 'M source')
                for field in ('hardware', 'packages', 'paths', 'model', 'baseline_receipt_sha256', 'package_lock_sha256'):
                    self.assertIn(field, info)
                (root / c.CODE_PATHS[0]).write_text('changed')
                with self.assertRaisesRegex(ValueError, 'changed during the attempt'):
                    c.verify_sources(info['code_and_protocol'])


class IsolationTests(unittest.TestCase):
    def test_launcher_prepares_cache_before_non_run_actions(self):
        import control as c
        for action, handler in (('check', 'check'), ('diagnostics', 'diagnostics'),
                                ('publish-baseline', 'publish_baseline')):
            order = []
            with self.subTest(action=action), patch.object(sys, 'argv', ['control.py', action]), \
                 patch.object(c, 'prepare_cache', side_effect=lambda: order.append('prepare')), \
                 patch.object(c, handler, side_effect=lambda: order.append('action')):
                c.main()
            self.assertEqual(order, ['prepare', 'action'])

    def test_numerical_checks_without_writes_or_fitting_imports(self):
        code = '''
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('scipy', 'sklearn', 'joblib'):
            raise AssertionError('fitting/serialization import: ' + fullname)
sys.meta_path.insert(0, Block())
def deny(event, args):
    if event in ('os.mkdir', 'os.rename', 'os.remove'):
        raise AssertionError(event)
    if event == 'open' and args[2] & 3:
        raise AssertionError('write')
sys.addaudithook(deny)
from g6_paths import locations
locations()
from check_e6 import numerical_test
numerical_test()
'''
        with tempfile.TemporaryDirectory() as temp:
            env = dict(os.environ, HOME=temp, G6_PROJECT_ROOT=temp,
                       PYTHONPATH=os.pathsep.join(MODULE_DIRS))
            proc = subprocess.run([sys.executable, '-B', '-c', code], env=env,
                                  capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cache_preparation_validates_before_extraction(self):
        import g6_paths as paths
        import zipfile
        import control as c
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'baseline').mkdir()
            archive = root / 'baseline' / (paths.PACKAGE_NAME + '.zip')
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr(paths.PACKAGE_NAME + '/marker', 'fabricated')
            with patch.dict(os.environ, {'HOME': temp, 'G6_PROJECT_ROOT': temp}), \
                 patch.object(paths, 'ARCHIVE_SHA256', 'wrong'):
                release, _ = paths.locations()
                self.assertFalse(release.parent.exists())
                with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                    paths.prepare_cache()
                self.assertFalse(release.exists())
            with patch.dict(os.environ, {'HOME': temp, 'G6_PROJECT_ROOT': temp}), \
                 patch.object(paths, 'ARCHIVE_SHA256', c.sha(archive)):
                self.assertEqual(paths.prepare_cache()[0], release)
                self.assertEqual((release / 'marker').read_text(), 'fabricated')
                self.assertEqual(paths.prepare_cache()[0], release)


class MetadataTests(unittest.TestCase):
    def test_requirement_references_and_integrity_scope(self):
        import hashlib
        manifest = json.loads((ROOT / 'DATA_MANIFEST.json').read_text())
        tracked = None
        if (ROOT / ".git").exists() or (ROOT.parents[1] / ".git").exists():
            tracked = set(subprocess.check_output(
                ["git", "--no-optional-locks", "-C", str(ROOT), "ls-files"],
                text=True).splitlines())
        self.assertEqual(manifest['status'], 'REQUIREMENTS_INVENTORIED_ASSETS_UNVERIFIED')
        for group in ('datasets', 'models', 'restricted_assets', 'runtime_requirements'):
            self.assertTrue(manifest[group])
            for entry in manifest[group]:
                self.assertIn('availability', entry)
                for ref in entry['references']:
                    if tracked is not None:
                        self.assertIn(ref, tracked)
                    self.assertTrue((ROOT / ref).is_file())
                if group != 'runtime_requirements':
                    for field in ('access', 'license', 'redistribution'):
                        self.assertEqual(entry[field], 'unknown')
                    self.assertIsNone(entry['independently_verified_sha256'])
        self.assertEqual(manifest['sealed_evaluation'], [])
        baseline = ROOT / 'baseline' / 'G6_DeviceGuard_Reproduction_EN'
        entries = {}
        for line in (baseline / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            entries[name.strip()] = digest
        files = [p for p in baseline.rglob('*') if p.is_file()
                 and p != baseline / 'SHA256SUMS' and '__pycache__' not in p.parts]
        self.assertGreater(len(files), 75)
        for path in files:
            name = path.relative_to(baseline).as_posix()
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entries[name], name)



if __name__ == '__main__':
    unittest.main()
