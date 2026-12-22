"""Small CPU tests of runtime restoration safety and recovery; no GPU allocation."""
import io
import json
from pathlib import Path
import tarfile
import pytest
from runpod_runtime import checksum, restore


def archive_at(root, member='bin/python', body=b'placeholder executable'):
    path = root / 'runtime.tar.gz'
    with tarfile.open(path, 'w:gz') as tf:
        info = tarfile.TarInfo(member)
        info.size = len(body)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(body))
    return path, checksum(path)


def test_restore_and_reuse_after_pod_root_is_lost(tmp_path):
    archive, sha = archive_at(tmp_path)
    workspace = tmp_path / 'workspace'; workspace.mkdir()
    prefix = tmp_path / 'original/conda'
    target = restore(archive, sha, workspace, prefix)
    assert prefix.resolve() == target
    assert (prefix / 'bin/python').read_bytes() == b'placeholder executable'
    assert json.loads((target / '.biel_runtime.json').read_text())['archive_sha256'] == sha
    prefix.unlink()  # emulate a new Pod with the same network volume
    archive.unlink()  # a completed runtime must not depend on a second transfer
    assert restore(archive, sha, workspace, prefix) == target


def test_hash_mismatch_does_not_extract(tmp_path):
    archive, _ = archive_at(tmp_path)
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        restore(archive, '0' * 64, tmp_path, tmp_path / 'prefix')
    assert not (tmp_path / 'prefix').exists()


def test_separate_teacher_runtime_scope(tmp_path):
    archive,sha=archive_at(tmp_path)
    target=restore(archive,sha,tmp_path,tmp_path/'teacher-prefix',label='attention_pass',scope='teachers')
    assert target.name.startswith('attention_pass-')
    assert json.loads((target/'.biel_runtime.json').read_text())['scope']=='teachers'


def test_preserve_foreign_environment_and_unknown_partial(tmp_path):
    archive, sha = archive_at(tmp_path)
    prefix = tmp_path / 'prefix'; prefix.mkdir()
    sentinel = prefix / 'existing'; sentinel.write_text('keep')
    with pytest.raises(ValueError, match='preserving existing environment'):
        restore(archive, sha, tmp_path, prefix)
    assert sentinel.read_text() == 'keep'
    partial = tmp_path / 'environments' / ('baukultur_vpr-' + sha[:16] + '.partial')
    partial.mkdir(parents=True)
    with pytest.raises(ValueError, match='unrecognized partial'):
        restore(archive, sha, tmp_path, tmp_path / 'another-prefix')
    assert partial.is_dir()


def test_recover_owned_interruption_and_reject_path_escape(tmp_path):
    archive, sha = archive_at(tmp_path)
    partial = tmp_path / 'environments' / ('baukultur_vpr-' + sha[:16] + '.partial')
    partial.mkdir(parents=True)
    (partial / '.biel_restore_owner').write_text(sha)
    (partial / 'interrupted').write_text('partial bytes')
    target = restore(archive, sha, tmp_path, tmp_path / 'prefix')
    assert not (target / 'interrupted').exists()
    bad_root = tmp_path / 'bad'; bad_root.mkdir()
    bad, bad_sha = archive_at(bad_root, '../../escaped')
    with pytest.raises(tarfile.FilterError):
        restore(bad, bad_sha, bad_root, bad_root / 'prefix')
    assert not (bad_root / 'escaped').exists()
    assert not (tmp_path / 'escaped').exists()
