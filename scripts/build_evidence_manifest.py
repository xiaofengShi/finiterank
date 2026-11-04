"""Hash every evidence and protocol file named in a paper's claims.csv, or verify an existing manifest.

results/runs/ is not under version control, so the committed manifest is what lets a later
reader check that the files behind each claim are byte-identical to those the paper reports.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def claim_files(claims):
    rows = list(csv.DictReader(claims.open()))
    files = {}
    for row in rows:
        paths = [p for column in ('evidence', 'protocol') for p in row[column].split(';') if p]
        missing = [p for p in paths if not (ROOT / p).is_file()]
        if missing:
            raise FileNotFoundError(f'{row["claim_id"]}: {missing}')
        files[row['claim_id']] = paths
    return files


def build(claims):
    files = claim_files(claims)
    paths = sorted({p for group in files.values() for p in group})
    return dict(claims=str(claims.relative_to(ROOT)), claims_sha256=sha(claims),
                files={p: dict(sha256=sha(ROOT / p), bytes=(ROOT / p).stat().st_size) for p in paths},
                by_claim=files)


def verify(manifest):
    recorded = json.loads(manifest.read_text())
    changed = [p for p, entry in recorded['files'].items()
               if not (ROOT / p).is_file() or sha(ROOT / p) != entry['sha256']]
    if sha(ROOT / recorded['claims']) != recorded['claims_sha256']:
        changed.append(recorded['claims'])
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--claims', type=Path, default=ROOT / 'paper/r18_consolidated_20261030_v1/claims.csv')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'paper/r18_consolidated_20261030_v1/evidence_manifest.json')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        changed = verify(args.manifest)
        if changed:
            raise SystemExit('Changed or missing since the manifest was built:\n' + '\n'.join(changed))
        print(f'{len(json.loads(args.manifest.read_text())["files"])} files match {args.manifest.name}')
        return
    manifest = build(args.claims.resolve())
    args.manifest.write_text(json.dumps(manifest, indent=1) + '\n')
    print(f'{len(manifest["files"])} files for {len(manifest["by_claim"])} claims -> {args.manifest}')


if __name__ == '__main__':
    main()
