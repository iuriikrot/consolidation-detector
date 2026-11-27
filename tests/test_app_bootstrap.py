"""Deployment migrations run in subprocesses so pytest's imports stay intact."""

from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

from app_bootstrap import reset_derived_session


ROOT = Path(__file__).resolve().parents[1]


class AppBootstrapTests(unittest.TestCase):
    def isolated(self, program):
        result = subprocess.run([sys.executable, "-c", textwrap.dedent(program), str(ROOT)],
                                cwd=ROOT, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_migration_discards_old_renderers_and_keeps_one_coherent_close_chart(self):
        self.isolated("""
            import importlib
            from pathlib import Path
            import sys
            import types
            from app_bootstrap import load_local_package
            import pandas
            import consolidation_detector.ui as ui
            import consolidation_detector.ui.traffic_chart as traffic_chart

            root = Path(sys.argv[1])
            old_package = sys.modules['consolidation_detector']
            pandas_before = sys.modules['pandas']
            foreign = types.ModuleType('unrelated_application_module')
            sys.modules[foreign.__name__] = foreign
            obsolete = 'consolidation_detector.ui.block_chart'
            sys.modules[obsolete] = types.ModuleType(obsolete)

            def old_interactive(view, traffic, *, show_candidates=False, calendar_axis=False, candidates=None):
                raise AssertionError('The old renderer must never be a fallback.')
            def old_svg(view, traffic, *, show_candidates=False, candidates=None):
                raise AssertionError('The old SVG renderer must never be a fallback.')
            traffic_chart.interactive_traffic_chart = ui.interactive_traffic_chart = old_interactive
            traffic_chart.render_traffic_chart = ui.render_traffic_chart = old_svg
            for call in (ui.interactive_traffic_chart, ui.render_traffic_chart):
                try:
                    call({}, {}, chart_type='line')
                except TypeError as exc:
                    assert 'chart_type' in str(exc)
                else:
                    raise AssertionError('The stale-signature regression did not reproduce.')

            package, revision = load_local_package(root)
            assert package is not old_package
            assert obsolete not in sys.modules
            assert sys.modules['pandas'] is pandas_before
            assert sys.modules[foreign.__name__] is foreign
            renderer = importlib.import_module('consolidation_detector.ui.traffic_chart')
            from tests.test_ui_fixtures import synthetic_case
            from consolidation_detector.ui import compose_view, build_traffic
            sample = synthetic_case()
            cutoff = sample['bars'][49]['available_at']
            view = compose_view([sample], cutoff)
            traffic = build_traffic([sample], cutoff, view)
            spec = renderer.interactive_traffic_chart(view, traffic, chart_type='line').to_dict()
            layers = spec['vconcat'][0]['layer']
            assert any(layer.get('mark', {}).get('type') == 'line'
                       and layer.get('encoding', {}).get('y', {}).get('field') == 'close'
                       for layer in layers)
            assert any(layer.get('encoding', {}).get('y', {}).get('field') == 'phase_low'
                       for layer in layers)
            assert not any(layer.get('encoding', {}).get('y', {}).get('field') == 'block_low'
                           for layer in layers)
            svg = renderer.render_traffic_chart(view, traffic, chart_type='line')
            assert 'traffic-phase-frame' in svg and 'full-block-frame' not in svg
            old_class, old_function = package.AnalysisResult, renderer.interactive_traffic_chart
            again, again_revision = load_local_package(root)
            assert again is package and again_revision == revision
            assert again.AnalysisResult is old_class
            assert sys.modules['consolidation_detector.ui.traffic_chart'].interactive_traffic_chart is old_function
        """)

    def test_revision_covers_nested_sources_and_same_size_same_timestamp_hot_changes(self):
        self.isolated("""
            from pathlib import Path
            import importlib
            import os
            import sys
            import tempfile
            import types
            from app_bootstrap import load_local_package

            with tempfile.TemporaryDirectory() as folder:
                project = Path(folder)
                package_root = project / 'src' / 'consolidation_detector'
                package_root.mkdir(parents=True)
                (package_root / '__init__.py').write_text('from .logic import answer\\nclass Result: pass\\n')
                logic = package_root / 'logic.py'
                logic.write_text('def answer(): return 11\\n')
                nested = package_root / 'nested'
                nested.mkdir()
                unused = nested / 'unused.py'
                unused.write_text('VALUE = 1\\n')
                package, first_revision = load_local_package(project)
                assert package.answer() == 11
                old_class = package.Result
                old_logic = importlib.import_module('consolidation_detector.logic')
                same, same_revision = load_local_package(project)
                assert same is package and same_revision == first_revision
                assert same.Result is old_class

                stat = logic.stat()
                logic.write_text('def answer(): return 22\\n')
                os.utime(logic, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                fresh, second_revision = load_local_package(project)
                assert second_revision != first_revision
                assert fresh is not package and fresh.Result is not old_class
                assert fresh.answer() == 22
                assert sys.modules['consolidation_detector.logic'] is not old_logic
                stable, stable_revision = load_local_package(project)
                assert stable is fresh and stable_revision == second_revision

                unused.write_text('VALUE = 2\\n')
                newer, third_revision = load_local_package(project)
                assert third_revision != second_revision
                assert newer is not fresh and newer.answer() == 22
                assert sys.path[0] == str((project / 'src').resolve())
        """)

    def test_foreign_origin_cannot_reuse_matching_revision_and_local_source_stays_first(self):
        self.isolated("""
            from pathlib import Path
            import sys
            import tempfile
            import types
            from app_bootstrap import load_local_package

            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                package_root = root / 'src' / 'consolidation_detector'
                package_root.mkdir(parents=True)
                (package_root / '__init__.py').write_text('VALUE = "local"\\n')
                package, revision = load_local_package(root)
                fake = types.ModuleType('consolidation_detector')
                fake.__file__ = str(root / 'foreign' / '__init__.py')
                fake.__source_revision__ = revision
                sys.modules['consolidation_detector'] = fake
                sys.modules['consolidation_detector.foreign'] = types.ModuleType('consolidation_detector.foreign')
                unrelated = types.ModuleType('another_application')
                sys.modules[unrelated.__name__] = unrelated
                sys.path.insert(0, str(root / 'foreign'))
                sys.path.append(str((root / 'src').resolve()))
                loaded, loaded_revision = load_local_package(root)
                assert loaded is not fake and loaded.VALUE == 'local'
                assert loaded_revision == revision
                assert 'consolidation_detector.foreign' not in sys.modules
                assert sys.modules[unrelated.__name__] is unrelated
                source = (root / 'src').resolve()
                assert sys.path[0] == str(source)
                assert sum(Path(entry).resolve() == source for entry in sys.path) == 1
        """)

    def test_completely_cold_import_does_not_require_bytecode_cleanup(self):
        self.isolated("""
            from pathlib import Path
            import sys
            import tempfile
            from unittest.mock import patch
            from app_bootstrap import load_local_package

            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                package_root = root / 'src' / 'consolidation_detector'
                package_root.mkdir(parents=True)
                (package_root / '__init__.py').write_text('VALUE = 7\\n')
                assert not any(name == 'consolidation_detector' or name.startswith('consolidation_detector.') for name in sys.modules)
                with patch('app_bootstrap._discard_bytecode', side_effect=AssertionError('Cold import must not unlink caches.')):
                    package, revision = load_local_package(root)
                assert package.VALUE == 7 and len(revision) == 64
        """)

    def test_first_migration_and_revision_change_clear_only_derived_session_objects(self):
        uploaded = object()
        state = {"result": object(), "input_identity": "old-input", "replay_scope": ("old",),
                 "uploaded_csv": uploaded, "history": 80, "calendar_axis": True,
                 "calculation_serial": 4, "replay_generation": 9}
        self.assertTrue(reset_derived_session(state, "revision-one"))
        self.assertEqual(state["_package_source_revision"], "revision-one")
        for key in ("result", "input_identity", "replay_scope"):
            self.assertNotIn(key, state)
        self.assertIs(state["uploaded_csv"], uploaded)
        self.assertEqual((state["history"], state["calendar_axis"], state["calculation_serial"], state["replay_generation"]),
                         (80, True, 4, 9))
        result = object()
        state["result"] = result
        self.assertFalse(reset_derived_session(state, "revision-one"))
        self.assertIs(state["result"], result)
        self.assertTrue(reset_derived_session(state, "revision-two"))
        self.assertNotIn("result", state)
        self.assertIs(state["uploaded_csv"], uploaded)
        self.assertEqual(state["replay_generation"], 9)


if __name__ == "__main__":
    unittest.main()
