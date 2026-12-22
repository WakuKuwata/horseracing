"""Fixed existing runtime and loaded-origin guard; no acquisition or fitting."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = 'artifacts/highhit-forward-db-preliminary-20261108/runtime-first.json'
REFERENCE_SHA = '7f5caebdee193c9881256050a00036df74f538fe5a106210b9e743b295866829'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def require(value, code):
    if not value:
        raise ValueError(code)


def resolve(relative):
    path = Path(relative)
    require(not path.is_absolute() and '..' not in path.parts, 'runtime-relative-input')
    result = (ROOT / path).resolve()
    require(result.is_relative_to(ROOT) and result.is_file(), 'runtime-input-scope')
    return result


def verify(protocol):
    bindings = protocol['inputs_and_source_sha256']
    require(protocol['runtime_path'] == REFERENCE and bindings.get(REFERENCE) == REFERENCE_SHA,
            'runtime-reference-fixed')
    bound = {}
    for name, expected in bindings.items():
        path = resolve(name)
        require(sha(path) == expected, 'runtime-repo-input-SHA')
        bound[path] = expected
    runtime = json.loads(resolve(REFERENCE).read_text())
    require(set(runtime) == {'python_executable', 'files_sha256', 'expected_version_recipe'},
            'runtime-reference-schema')
    require(str(Path(sys.executable).resolve()) == runtime['python_executable'], 'runtime-python')
    files = runtime['files_sha256']
    for filename, expected in files.items():
        path = Path(filename)
        require(path.is_absolute() and path.is_file() and sha(path) == expected, 'runtime-file-SHA')
    origins = set()
    for module in tuple(sys.modules.values()):
        origin = getattr(module, '__file__', None)
        if origin is None:
            continue
        path = Path(origin)
        if path.suffix == '.pyc':
            path = Path(importlib.util.source_from_cache(str(path)))
        path = path.resolve()
        require(str(path) in files or path in bound, 'runtime-unknown-module-origin')
        origins.add(str(path))
    require(sys.platform == 'darwin', 'runtime-fixed-platform')
    library = ctypes.CDLL(None)
    library._dyld_image_count.restype = ctypes.c_uint32
    library._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    library._dyld_get_image_name.restype = ctypes.c_char_p
    images = set()
    for index in range(library._dyld_image_count()):
        raw = library._dyld_get_image_name(index)
        if raw:
            path = Path(os.fsdecode(raw)).resolve()
            if not str(path).startswith(('/System/Library/', '/usr/lib/')):
                require(str(path) in files, 'runtime-unknown-native-image')
                images.add(str(path))
    return {'runtime_reference_sha256': REFERENCE_SHA, 'repo_bindings': len(bound),
            'runtime_files': len(files), 'loaded_module_origins': sorted(origins),
            'non_system_native_images': sorted(images), 'all_fixed_SHA_and_origins_verified': True}
