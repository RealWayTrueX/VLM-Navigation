"""Synthetic archive/HTTP tests; no authorized source or real dataset is used."""
import importlib.util
import io
from pathlib import Path
import stat
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

spec = importlib.util.spec_from_file_location('mp3d_download', Path(__file__).resolve().parents[1] / 'scripts/prepare_mp3d.py')
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)
SCENE = 'A' * 11


def archive_bytes(extra=None):
    output = io.BytesIO()
    glb = b'glTF' + struct.pack('<II', 2, 25) + b'synthetic-glb'
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f'mp3d/{SCENE}/{SCENE}.glb', glb)
        archive.writestr(f'mp3d/{SCENE}/{SCENE}.navmesh', b'synthetic-navigation-mesh')
        if extra:
            archive.writestr(extra, b'unrequested')
    return output.getvalue()


class Response(io.BytesIO):
    def __init__(self, data, status, headers, url='https://example.invalid/archive'):
        super().__init__(data)
        self.status, self.headers, self.url = status, headers, url


class OfficialServer:
    def __init__(self, data, prefix_size=0):
        self.data, self.ranges = data, []
        self.prefix_size = prefix_size
        self.bad_status = None
        self.bad_range = None
        self.bad_etag = None
        self.truncate = False

    def __call__(self, request, timeout):
        size = self.prefix_size + len(self.data)
        headers = {'Content-Length': str(size), 'ETag': '"fixture-v1"', 'Last-Modified': 'fixture'}
        if request.get_method() == 'HEAD':
            return Response(b'', 200, headers)
        start, end = map(int, request.get_header('Range').removeprefix('bytes=').split('-'))
        self.ranges.append((start, end))
        assert request.get_header('If-range') == '"fixture-v1"'
        assert request.get_header('If-match') == '"fixture-v1"'
        left_pad = max(0, min(end + 1, self.prefix_size) - start)
        content = b'\0' * left_pad + self.data[max(0, start - self.prefix_size):max(0, end + 1 - self.prefix_size)]
        headers.update({'Content-Length': str(len(content)), 'Content-Range': f'bytes {start}-{end}/{size}'})
        if self.bad_range:
            headers['Content-Range'] = self.bad_range
        if self.bad_etag:
            headers['ETag'] = self.bad_etag
        if self.truncate:
            content = content[:len(content) // 2]
        return Response(content, self.bad_status or 206, headers)


class Mp3dDownloadTests(unittest.TestCase):
    def source(self, data):
        server = OfficialServer(data)
        return mp.RangeSource('https://example.invalid/archive', opener=server), server

    def infos(self, data):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return archive.infolist()

    def test_original_python2_resource_constants_without_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / 'authorized_script.py'
            script.write_text("BASE_URL = 'https://example.invalid/'\nRELEASE_TASKS = 'tasks/'\nTASK_FILES = {\n 'habitat': ['fixture.zip']\n}\nprint 'Python 2 syntax'\nraise RuntimeError('must not execute')\n")
            self.assertEqual(mp.official_habitat_url(script), 'https://example.invalid/tasks/fixture.zip')

    def test_exact_scene_selection_and_missing_asset(self):
        infos = self.infos(archive_bytes())
        self.assertEqual(len(mp.select_members(infos, [SCENE])[SCENE]), 2)
        with self.assertRaises(ValueError):
            mp.select_members(infos, ['B' * 11])
        with self.assertRaises(ValueError):
            mp.select_members(infos[:1], [SCENE])

    def test_unsafe_paths_duplicates_and_symlinks_rejected(self):
        for name in ['../escape', '/absolute', 'mp3d/../escape', 'folder\\escape']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                mp.select_members(self.infos(archive_bytes(name)), [SCENE])
        infos = self.infos(archive_bytes())
        with self.assertRaises(ValueError):
            mp.select_members(infos + [infos[0]], [SCENE])
        bad = zipfile.ZipInfo('unselected-link')
        bad.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaises(ValueError):
            mp.select_members(infos + [bad], [SCENE])

    def test_remote_zip_directory_and_conditional_ranges(self):
        data = archive_bytes()
        source, server = self.source(data)
        with zipfile.ZipFile(mp.RemoteZipFile(source)) as archive:
            self.assertEqual(len(archive.infolist()), 2)
        self.assertTrue(server.ranges)
        for name, value in [('bad_status', 200), ('bad_range', 'bytes 1-2/3'), ('bad_etag', '"changed"')]:
            setattr(server, name, value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                source.read(0, 10)
            setattr(server, name, None)

    def test_resume_uses_exact_compressed_offset(self):
        data = archive_bytes()
        source, server = self.source(data)
        info = self.infos(data)[0]
        start = mp.member_offset(source, info)
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'member.compressed'
            partial = cache.with_suffix('.compressed.part')
            partial.write_bytes(data[start:start + 5])
            mp.download_member(source, info, cache, retries=1)
            self.assertEqual(server.ranges[-1], (start + 5, start + info.compress_size - 1))
            self.assertEqual(cache.read_bytes(), data[start:start + info.compress_size])
            self.assertFalse(partial.exists())

    def test_zip64_metadata_and_offsets_above_four_gib(self):
        # Force ZIP64 metadata, then prepend a virtual prefix without creating
        # a multi-gigabyte fixture. zipfile adjusts concatenated archive offsets.
        with patch.object(zipfile, 'ZIP64_LIMIT', 1):
            data = archive_bytes()
        self.assertIn(b'PK\x06\x06', data)
        prefix = 2 ** 32 + 123
        server = OfficialServer(data, prefix_size=prefix)
        source = mp.RangeSource('https://example.invalid/archive', opener=server)
        with zipfile.ZipFile(mp.RemoteZipFile(source)) as archive:
            infos = mp.select_members(archive.infolist(), [SCENE])[SCENE]
        self.assertGreater(infos[0].header_offset, 2 ** 32)
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'member.compressed'
            mp.download_member(source, infos[0], cache, retries=1)
            result = mp.inflate_member(cache, infos[0], Path(folder) / 'scene.glb')
            self.assertTrue(result['crc_verified'])

    def test_range_ignored_does_not_append_to_partial(self):
        data = archive_bytes()
        source, server = self.source(data)
        info = self.infos(data)[0]
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'member.compressed'
            partial = cache.with_suffix('.compressed.part')
            partial.write_bytes(b'keep')
            start = mp.member_offset(source, info)
            server.bad_status = 200
            with patch.object(mp, 'member_offset', return_value=start), self.assertRaises(ValueError):
                mp.download_member(source, info, cache, retries=1)
            self.assertEqual(partial.read_bytes(), b'keep')
            self.assertFalse(cache.exists())

    def test_short_response_does_not_mark_compressed_complete(self):
        data = archive_bytes()
        source, server = self.source(data)
        info = self.infos(data)[0]
        start = mp.member_offset(source, info)
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'member.compressed'
            server.truncate = True
            with patch.object(mp, 'member_offset', return_value=start), self.assertRaises(OSError):
                mp.download_member(source, info, cache, retries=1)
            self.assertFalse(cache.exists())
            self.assertTrue(cache.with_suffix('.compressed.part').exists())

    def test_crc_failure_leaves_no_visible_scene(self):
        data = archive_bytes()
        source, _ = self.source(data)
        infos = mp.select_members(self.infos(data), [SCENE])[SCENE]
        infos[1].CRC ^= 1
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            private, report = root / 'private', root / 'reports'
            report.mkdir()
            with self.assertRaises(ValueError):
                mp.install_scene(source, SCENE, infos, root, private, report)
            self.assertFalse((root / 'data/scene_datasets/mp3d' / SCENE).exists())
            self.assertFalse((report / (SCENE + '.json')).exists())
            self.assertEqual(list((root / 'data/scene_datasets/mp3d').iterdir()), [])

    def test_atomic_scene_install_and_verified_reuse(self):
        data = archive_bytes()
        source, _ = self.source(data)
        infos = mp.select_members(self.infos(data), [SCENE])[SCENE]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            private, report = root / 'private', root / 'reports'
            report.mkdir()
            result = mp.install_scene(source, SCENE, infos, root, private, report)
            self.assertTrue(result['complete'])
            self.assertEqual({x['sha256_source'] for x in result['files']}, {'local_computed'})
            self.assertEqual(mp.install_scene(source, SCENE, infos, root, private, report), result)
            asset = root / 'data/scene_datasets/mp3d' / SCENE / (SCENE + '.glb')
            asset.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                mp.install_scene(source, SCENE, infos, root, private, report)
            self.assertEqual(asset.read_bytes(), b'changed')

    def test_symlink_destination_parent_is_rejected(self):
        data = archive_bytes()
        source, _ = self.source(data)
        infos = mp.select_members(self.infos(data), [SCENE])[SCENE]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            outside = root / 'outside'
            outside.mkdir()
            (root / 'data').symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                mp.install_scene(source, SCENE, infos, root, root / 'private', root / 'reports')
            self.assertEqual(list(outside.iterdir()), [])

    def test_symlink_cache_and_report_parents_are_rejected(self):
        data = archive_bytes()
        source, _ = self.source(data)
        infos = mp.select_members(self.infos(data), [SCENE])[SCENE]
        for link_name in ('private', 'reports'):
            with self.subTest(link_name=link_name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                outside = root / 'outside'
                outside.mkdir()
                (root / link_name).symlink_to(outside, target_is_directory=True)
                with self.assertRaises(ValueError):
                    mp.install_scene(source, SCENE, infos, root, root / 'private', root / 'reports')
                self.assertEqual(list(outside.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
