# SPDX-License-Identifier: GPL-3.0-only
"""Run with Python, passing the Blender binary. A missing success marker fails the test.

python3 tests/mac_rust.py /path/to/Blender.app/Contents/MacOS/Blender
"""
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

if 'bpy' not in sys.modules and __name__ == '__main__':
    import subprocess
    # Blender's --python-exit-code does not cover asynchronous timer errors.
    proc = subprocess.run([sys.argv[1], '--factory-startup', '--addons',
                           'bl_ext.user_default.rust_blender_mcp', '--python-exit-code', '1',
                           '--python', str(Path(__file__).resolve())],
                          stdout=subprocess.PIPE, text=True, timeout=60)
    print(proc.stdout)
    sys.exit(proc.returncode or int('MAC_RUST_PASS' not in proc.stdout.splitlines()))

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay import mcp
from MRelay.mcp import rust

assert '--factory-startup' in sys.argv and not bpy.data.filepath and not bpy.app.background
assert rust.MAC_ARM and not rust.unavailable(), rust.unavailable()
name = rust.NAME


def exercise():
    with patch.dict(os.environ, MRELAY_RUST_BIN='~invalid/not-a-binary'):
        assert rust.unavailable()
    with patch.dict(os.environ, MRELAY_RUST_BIN=bpy.app.binary_path):
        try:
            rust.start()
        except ValueError as exc:
            assert '校验失败' in str(exc)
        else:
            raise AssertionError('Unverified binary accepted')
    with patch.dict(sys.modules):
        for key in tuple(sys.modules):
            if key.startswith('bl_ext.') and key.endswith('.rust_blender_mcp.bmcp_bridge'):
                sys.modules[key] = None
        assert rust.unavailable()
    for write in (False, True):
        mcp.connect(name, native_write=write, clean_worker=not write)
        while name in mcp.busy:
            yield .1
        client = mcp.servers[name]
        assert client.status == 'ready', mcp.results.get(name)
        args = client.args
        assert args[args.index('--pid') + 1] == str(os.getpid())
        assert args[args.index('--exec') + 1] == 'off'
        assert args[args.index('--blender') + 1] == bpy.app.binary_path
        assert ('--factory-startup' in args) != write
        assert ('--read-only' in args) != write
        mcp.invoke(name, 'look', dict(view='angles', targets=['Cube'], size=256))
        while name in mcp.busy:
            yield .1
        assert mcp.responses[name].images, mcp.results.get(name)
        if write:
            mcp.invoke(name, 'object', dict(action='create', kind='cube', name='MacTest'))
            while name in mcp.busy:
                yield .1
            assert bpy.context.scene.objects.get('MacTest') is not None, mcp.results.get(name)
        mcp.disconnect(name)
        assert not rust.unavailable(), 'Disconnect stopped the independent extension'


steps = exercise()
deadline = time.monotonic() + 30


def tick():
    try:
        if time.monotonic() > deadline:
            raise TimeoutError('Rust did not respond')
        return next(steps)
    except StopIteration:
        print('MAC_RUST_PASS', flush=True)
    except Exception:
        traceback.print_exc()
        mcp.disconnect(name)
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=.3)
