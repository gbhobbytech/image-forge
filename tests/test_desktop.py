"""App icon files and the Linux launcher (installed into a temp folder)."""

import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from imageforge import cli, desktop


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", data[16:24])


class IconFileTests(unittest.TestCase):
    def test_every_size_rendered(self):
        for size in desktop.ICON_SIZES:
            self.assertEqual(png_size(desktop.icon_path(size)), (size, size))
        self.assertTrue((desktop.ASSETS / "icon.svg").is_file())
        ico = (desktop.ASSETS / "imageforge.ico").read_bytes()
        self.assertEqual(ico[:4], b"\x00\x00\x01\x00")      # ICO header
        self.assertGreaterEqual(struct.unpack("<H", ico[4:6])[0], 5)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data = Path(self._tmp.name) / "share"
        self._env = mock.patch.dict(os.environ,
                                    {"XDG_DATA_HOME": str(self.data)})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_install_and_remove(self):
        written = desktop.install_desktop(Path("/opt/My Apps/imageforge.sh"))
        entry = self.data / "applications" / "imageforge.desktop"
        self.assertIn(entry, written)
        text = entry.read_text()
        self.assertIn('Exec="/opt/My Apps/imageforge.sh" gui\n', text)
        self.assertIn("Icon=imageforge\n", text)
        self.assertIn(f"StartupWMClass={desktop.WM_CLASS}\n", text)
        for size in desktop.ICON_SIZES:
            self.assertTrue((self.data / "icons" / "hicolor" /
                             f"{size}x{size}" / "apps" /
                             "imageforge.png").is_file())
        self.assertTrue((self.data / "icons" / "hicolor" / "scalable" /
                         "apps" / "imageforge.svg").is_file())
        removed = desktop.remove_desktop()
        self.assertEqual(set(removed), set(written))
        self.assertFalse(entry.exists())

    def test_exec_quoting(self):
        self.assertEqual(desktop._exec_quote("/usr/bin/x"), "/usr/bin/x")
        self.assertEqual(desktop._exec_quote('/a b/$x"y'),
                         '"/a b/\\$x\\"y"')
        self.assertIn("Exec=/p/100%%/imageforge.sh gui",
                      desktop.desktop_entry(Path("/p/100%/imageforge.sh")))

    @unittest.skipUnless(desktop.supported(), "Linux only")
    def test_cli_command(self):
        with mock.patch("sys.stdout"):
            self.assertEqual(cli.main(["install-desktop"]), 0)
            self.assertTrue(desktop.desktop_file_path().exists())
            self.assertEqual(cli.main(["install-desktop", "--remove"]), 0)
        self.assertFalse(desktop.desktop_file_path().exists())


class WindowIconTests(unittest.TestCase):
    def test_window_icon_loads(self):
        try:
            import tkinter as tk
            root = tk.Tk(className=desktop.TK_CLASS_NAME)
            root.withdraw()
        except Exception as exc:  # noqa: BLE001 - no display available
            self.skipTest(f"no display: {exc}")
        try:
            # What docks match against StartupWMClass.
            self.assertEqual(root.winfo_class(), desktop.WM_CLASS)
            self.assertTrue(desktop.set_window_icon(root))
            self.assertEqual(len(root._imageforge_icons),
                             len(desktop.WINDOW_ICON_SIZES))
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
