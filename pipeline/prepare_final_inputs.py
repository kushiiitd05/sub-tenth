"""Copy existing public competition inputs into a new bundle and verify all hashes."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.target / 'bundle_manifest.json').read_text())
    for relative, expected in manifest['sha256'].items():
        rel = Path(relative)
        target = args.target / rel
        if not target.exists():
            source = args.existing / rel
            if rel.parts[0] not in ('data', 'external') or not source.exists() or sha(source) != expected:
                raise ValueError('Missing or mismatching original input: ' + relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        if sha(target) != expected:
            raise ValueError('Bundle hash mismatch: ' + relative)
    print('ALL FINAL BUNDLE HASHES VERIFIED', len(manifest['sha256']), flush=True)


if __name__ == '__main__':
    main()
