"""Verify the public source/metric file manifest without loading a model."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    manifest=json.loads((ROOT/'provenance/public_files.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        path=(ROOT/item['path']).resolve()
        if not path.is_relative_to(ROOT) or path.suffix in ('.safetensors','.bin','.pt','.pth','.zip'):
            raise ValueError('Unexpected public asset path')
        data=path.read_bytes()
        if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
            raise ValueError('Release file differs: '+item['path'])
        if path.suffix=='.py':ast.parse(data.decode('utf-8'),filename=item['path'])
    print(json.dumps({'verified':True,'files':len(manifest['files']),'model_loaded':False,
                      'task_program_executed':False}))


if __name__=='__main__':main()
