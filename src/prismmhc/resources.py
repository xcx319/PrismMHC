"""Project-local model resources and integrity verification."""
from pathlib import Path
import hashlib,json,os

def project_root():
    return Path(__file__).resolve().parents[2]

def asset_root():
    return Path(os.environ.get('PRISMMHC_ASSETS',project_root()/'assets')).resolve()

def resource(name):
    root=asset_root();p=(root/name).resolve()
    if not p.is_relative_to(root):raise ValueError('Resource outside asset root')
    if not p.exists():raise FileNotFoundError(f'Model resource unavailable: {name}')
    return p

def load_allele_sequences():
    """Load supported MHC-I sequences from assets/ with fallback to config/allele_sequences.json."""
    try:
        return json.loads(resource('structure/sequences.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        fallback = project_root() / 'config/allele_sequences.json'
        if fallback.is_file():
            return json.loads(fallback.read_text(encoding='utf-8'))
        raise

def verify_assets():
    manifest=json.loads(resource('manifest.json').read_text())
    for item in manifest['files']:
        path=resource(item['path']);h=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8<<20),b''):h.update(chunk)
        if path.stat().st_size!=item['bytes'] or h.hexdigest()!=item['sha256']:
            raise ValueError(f"Resource checksum mismatch: {item['path']}")
    return len(manifest['files'])
