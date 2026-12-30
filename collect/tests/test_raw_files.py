"""Use only disposable directories for RAW editing and archive publication."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from collect.ui.dataset_viewer import DatasetViewer, export_zip, load_meta, save_meta


class TestRawFiles(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = root / 'raw'
        self.ep = self.raw / 'episode_001'
        self.ep.mkdir(parents=True)
        self.dest = root / 'data.zip'
        save_meta(self.ep, {'language': '原指令'})

    def test_failed_edits_preserve_original(self):
        with patch('collect.ui.dataset_viewer.os.replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                save_meta(self.ep, {'language': '新指令'})
        self.assertEqual(load_meta(self.ep)['language'], '原指令')
        self.assertEqual([p.name for p in self.ep.iterdir()], ['meta.json'])

    def test_old_editor_cannot_replace_new_recording(self):
        ui = Mock(_cur_ep_dir=self.ep, _cur_meta={'language': '原指令'})
        save_meta(self.ep, {'language': '原指令', 'recording_id': 'replacement'})
        with patch('collect.ui.dataset_viewer.messagebox.showerror') as error:
            DatasetViewer._save_meta(ui)
        error.assert_called_once()
        self.assertEqual(load_meta(self.ep)['recording_id'], 'replacement')

    def test_archive_is_separate_and_atomic(self):
        with self.assertRaises(ValueError):
            export_zip(self.raw, [self.ep.name], self.ep / 'self.zip')
        export_zip(self.raw, [self.ep.name], self.dest)
        with zipfile.ZipFile(self.dest) as archive:
            self.assertEqual(archive.namelist(), ['episode_001/meta.json'])
        before = self.dest.read_bytes()
        with self.assertRaises(FileNotFoundError):
            export_zip(self.raw, [self.ep.name, 'episode_missing'], self.dest)
        self.assertEqual(self.dest.read_bytes(), before)
