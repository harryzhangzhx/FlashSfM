"""CPU-only regression tests for build_hip.sh directory handling."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "build_hip.sh"
MARKER = ".flashsfm-hip-build"
MARKER_VALUE = "flashsfm-hip-build-v1"

FAKE_TOOL = """#!/bin/bash
set -euo pipefail
out=
shared=0
prev=
for arg in "$@"; do
  if [ "$arg" = "-shared" ]; then shared=1; fi
  if [ "$prev" = "-o" ]; then out=$arg; fi
  prev=$arg
done
tool=$(basename "$0")
printf '%s\\n' "$tool" >> "$FAKE_LOG"
if [ "${FAKE_FAIL_MODE:-}" = "$tool" ] || { [ "${FAKE_FAIL_MODE:-}" = "link" ] && [ "$shared" = 1 ]; }; then
  exit 1
fi
[ -n "$out" ] || exit 2
: > "$out"
"""


class BuildDirTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="flashsfm build dirs "))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo root"
        (self.repo / "csrc").mkdir(parents=True)
        (self.repo / "flashsfm").mkdir()
        shutil.copy2(SCRIPT, self.repo / "build_hip.sh")
        os.chmod(self.repo / "build_hip.sh", 0o755)
        (self.repo / "csrc" / "a.cu").write_text("// stub\n")
        (self.repo / "csrc" / "ra.cpp").write_text("// stub\n")

        binary_dir = self.tmp / "bin"
        binary_dir.mkdir()
        for name in ("hipcc", "g++"):
            path = binary_dir / name
            path.write_text(FAKE_TOOL)
            os.chmod(path, 0o755)
        self.log = self.tmp / "tool.log"
        self.env = os.environ.copy()
        self.env.update({
            "PATH": f"{binary_dir}:{os.environ['PATH']}",
            "HIP_ARCH": "gfx1103",
            "HIPCC": str(binary_dir / "hipcc"),
            "FAKE_LOG": str(self.log),
        })

    def run_build(self, build_dir=None, **extra):
        env = self.env.copy()
        if build_dir is not None:
            env["BUILD_DIR"] = str(build_dir)
        env.update(extra)
        return subprocess.run(
            [str(self.repo / "build_hip.sh")], cwd=self.tmp, env=env,
            capture_output=True, text=True, timeout=30,
        )

    def assert_built(self, build_dir):
        result = self.run_build(build_dir)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.repo / "flashsfm" / "libflashsfm_hip.so").is_file())
        marker = Path(build_dir) / MARKER
        self.assertTrue(marker.is_file())
        self.assertEqual(marker.read_text().strip(), MARKER_VALUE)

    def assert_no_temp_artifacts(self, build_dir, ignore=()):
        parent = Path(build_dir).parent
        leftovers = [p for p in parent.glob(f"{Path(build_dir).name}.tmp.*") if p not in ignore]
        leftovers += list((self.repo / "flashsfm").glob("*.tmp.*"))
        self.assertEqual(leftovers, [])

    def test_unmanaged_directories_and_symlinks_are_preserved(self):
        victim = self.tmp / "victim with space"
        victim.mkdir()
        (victim / "keep.txt").write_text("keep")
        link = self.tmp / "victim-link"
        link.symlink_to(victim, target_is_directory=True)
        regular_file = self.tmp / "regular-file"
        regular_file.write_text("keep")
        empty_dir = self.tmp / "empty-dir"
        empty_dir.mkdir()

        for build_dir in (victim, link, regular_file, empty_dir, self.repo / "csrc", "."):
            result = self.run_build(build_dir)
            self.assertNotEqual(result.returncode, 0, build_dir)
            self.assertRegex(result.stderr, r"refusing to replace|Invalid BUILD_DIR")
            self.assertFalse(self.log.exists(), f"should fail before compiling: {build_dir}")

        self.assertEqual((victim / "keep.txt").read_text(), "keep")
        self.assertTrue(link.is_symlink())
        self.assertTrue(link.is_dir())
        self.assertEqual(regular_file.read_text(), "keep")
        self.assertEqual(list(empty_dir.iterdir()), [])
        self.assertTrue((self.repo / "csrc" / "a.cu").is_file())
        self.assertTrue((self.repo / "flashsfm").is_dir())

        bad_marker = self.tmp / "wrong-marker"
        bad_marker.mkdir()
        (bad_marker / MARKER).write_text("something else\n")
        (bad_marker / "keep.txt").write_text("keep")
        result = self.run_build(bad_marker)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((bad_marker / "keep.txt").read_text(), "keep")

        marker_link_dir = self.tmp / "marker-link"
        marker_link_dir.mkdir()
        target = self.tmp / "marker-target"
        target.write_text(MARKER_VALUE + "\n")
        (marker_link_dir / MARKER).symlink_to(target)
        result = self.run_build(marker_link_dir)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((marker_link_dir / MARKER).is_symlink())

    def test_spaced_build_dir_repeat_build_and_stale_temp_preserved(self):
        build_dir = self.tmp / "nested parent" / "build dir with space" / "hip arch"
        stale = build_dir.parent / f"{build_dir.name}.tmp.stale"
        stale.mkdir(parents=True)
        (stale / "keep.txt").write_text("keep")

        self.assert_built(build_dir)
        self.assertTrue((build_dir / "a.o").is_file())
        self.assertTrue((build_dir / "ra.o").is_file())
        self.assertEqual((stale / "keep.txt").read_text(), "keep")
        self.assert_no_temp_artifacts(build_dir, ignore=(stale,))

        (build_dir / "old-marker.txt").write_text("old")
        self.assert_built(build_dir)
        self.assertFalse((build_dir / "old-marker.txt").exists())
        self.assertEqual((stale / "keep.txt").read_text(), "keep")
        self.assert_no_temp_artifacts(build_dir, ignore=(stale,))

        result = self.run_build(f"{build_dir}/")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((stale / "keep.txt").read_text(), "keep")
        self.assert_no_temp_artifacts(build_dir, ignore=(stale,))

    def test_default_build_dir_repeats(self):
        self.assert_built(self.repo / "build" / "hip-gfx1103")
        self.assert_built(self.repo / "build" / "hip-gfx1103")
        self.assert_no_temp_artifacts(self.repo / "build" / "hip-gfx1103")

    def test_failed_build_preserves_previous_artifacts_and_cleans_temp(self):
        build_dir = self.tmp / "owned build"
        self.assert_built(build_dir)
        library = self.repo / "flashsfm" / "libflashsfm_hip.so"
        library.write_bytes(b"previous library")
        (build_dir / "previous.txt").write_text("previous")

        for fail_mode in ("hipcc", "g++", "link"):
            result = self.run_build(build_dir, FAKE_FAIL_MODE=fail_mode)
            self.assertNotEqual(result.returncode, 0, fail_mode)
            self.assertEqual(library.read_bytes(), b"previous library")
            self.assertEqual((build_dir / "previous.txt").read_text(), "previous")
            self.assert_no_temp_artifacts(build_dir)

    def test_failed_first_build_leaves_no_output_or_build_dir(self):
        build_dir = self.tmp / "fresh build"
        result = self.run_build(build_dir, FAKE_FAIL_MODE="link")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(build_dir.exists())
        self.assertFalse((self.repo / "flashsfm" / "libflashsfm_hip.so").exists())
        self.assert_no_temp_artifacts(build_dir)


if __name__ == "__main__":
    unittest.main()
