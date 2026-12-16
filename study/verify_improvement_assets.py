"""Verify frozen data and encoder assets, or restore missing files from the baseline revision."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
REVISION = 'fb163a442b08c82b05c8fedb403e469c26fb0ef0'
ORIGIN = 'https://raw.githubusercontent.com/harsh1243/Federated-Text-to-SPARQL'


def sha256(file):
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(download):
    checksums = json.loads((ROOT / 'checksums.json').read_bytes())
    assets = {path: digest for path, digest in checksums.items()
              if path.startswith(('data/', 'encoder/', 'benchmark_results/'))}
    for path, digest in sorted(assets.items()):
        file = ROOT / path
        if not file.exists() and download:
            file.parent.mkdir(parents=True, exist_ok=True)
            staged = file.with_suffix(file.suffix + '.download')
            with urlopen(f'{ORIGIN}/{REVISION}/study/{path}', timeout=90) as source, staged.open('wb') as out:
                shutil.copyfileobj(source, out)
            if sha256(staged) != digest:
                raise ValueError(f'Download checksum mismatch for {path}')
            staged.replace(file)
        if not file.is_file():
            raise FileNotFoundError(f'{path}. Run again with --download-missing to restore the verified asset.')
        if sha256(file) != digest:
            raise ValueError(f'Checksum mismatch for {path}')
    print(f'Verified {len(assets)} frozen assets at {REVISION}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-missing', action='store_true')
    verify(parser.parse_args().download_missing)
