"""Transfer recomputed receiver tables onto the original seed-17 sample population."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build(original, updated, dest):
    old_manifest = original / 'manifest.json'
    if sha(old_manifest) != 'dc3f78071382092513bbcb1b47b38c5b17d5e0e977b1f09b85b5e6ef39d7ac51':
        raise ValueError('Expected the published seed-17 5 cm bank')
    old = json.loads(old_manifest.read_text())
    new = json.loads((updated / 'manifest.json').read_text())
    assert new['coherent_two_packet'] and old['selector_sha256'] == new['selector_sha256']
    dest.mkdir(parents=True, exist_ok=False)
    rows = np.load(original / 'row.npy')
    rebuilt = np.load(updated / 'row.npy')
    order = np.flatnonzero(np.isin(rebuilt, rows))
    np.testing.assert_array_equal(rows, rebuilt[order])
    for key, digest in old['sha256'].items():
        fname = key + '.npy'
        assert sha(original / fname) == digest and sha(updated / fname) == new['sha256'][key]
        a = np.load(original / fname, mmap_mode='r')
        b = np.load(updated / fname, mmap_mode='r')
        derived = key in ('tables', 'revision')
        if derived:
            target = np.lib.format.open_memmap(dest / fname, 'w+', dtype=a.dtype, shape=a.shape)
            changed = 0
        for i in range(0, len(rows), 1024):
            part = slice(i, i + 1024)
            replacement = b[order[part]]
            if derived:
                target[part] = replacement
                changed += np.any((replacement != a[part]).reshape(len(replacement), -1), axis=1).sum()
            else:
                np.testing.assert_array_equal(a[part], replacement, err_msg=key)
        if derived:
            target.flush()
            del target
            old['sha256'][key] = sha(dest / fname)
            print(key, 'changed rows:', int(changed))
        else:
            shutil.copyfile(original / fname, dest / fname)
    old['coherent_two_packet'] = True
    old['stages'].update(parent_5cm=sha(old_manifest), coherent_repack=sha(updated/'manifest.json'))
    (dest / 'manifest.json').write_bytes((json.dumps(old, indent=2) + '\n').encode())
    print('training rows:', len(rows), 'manifest:', sha(dest/'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('original','updated','dest'):
        parser.add_argument(key, type=Path)
    args=parser.parse_args()
    build(args.original, args.updated, args.dest)
