# SPDX-License-Identifier: GPL-3.0-only
import os, sys, hashlib, base64, tempfile, platform
from pathlib import Path

NAME = 'MRelay Rust 0.5.7'
ROOT = Path(__file__).parent / 'native'
MAC_ARM = sys.platform == 'darwin' and platform.machine() == 'arm64'
EXE = ROOT / 'rust-blender-mcp.exe'
bridge = None
presets = [
    ('交付前联检','batch',{'steps':[
        {'op':'scene','args':{}},
        {'op':'measure','args':{'action':'check'}},
        {'op':'measure','args':{'action':'overlaps'}}]}),
    ('场景概览','scene',{}),
    ('世界包围盒','measure',{'action':'bounds'}),
    ('表面相交','measure',{'action':'overlaps'}),
    ('网格体检','measure',{'action':'check'}),
    ('四视图','look',{'view':'angles'}),
    ('批量预检','batch',{'dry_run':True,'steps':[{'op':'scene','args':{}}]}),
]

def shortcuts(write, selected):
    for label,tool,params in presets:
        if selected and tool=='measure':
            params=dict(params,objects=selected)
            label='选中 · '+label
        elif selected and tool=='look':
            params=dict(params,targets=selected,isolate=True)
            label='选中 · '+label
        yield label,tool,params
    if write:
        yield '联网搜索 · Poly Haven','assets',{'action':'search','source':'polyhaven','query':'wood'}
        yield '联网导入 · 填写资产 ID','assets',{'action':'import','source':'polyhaven','id':''}
        yield '材质列表','material',{'action':'list'}
        yield '节点查询','nodes',{'action':'search','query':'noise'}
        yield '渲染设置','render',{'action':'settings'}
        if selected:
            yield '选中 · 智能 UV','uv',{'method':'smart','objects':selected}
            yield '首件 · 烘焙 AO','bake',{'object':selected[0],'kind':'ao','size':512}
            yield '首件 · 动画通道','animate',{'action':'get','target':'object:'+selected[0]}
            yield '选中 · 修改器列表','modifier',{'action':'list','objects':selected}
        yield '批量建模示例 · 创建两件','batch',{'atomic':True,'steps':[
            {'op':'object','args':{'action':'create','kind':kind,'location':[x,0,1]}}
            for kind,x in [('cube',-2),('sphere',2)]]}


def _mac_bridge():
    # Blender owns this bridge. Never put it in our stop() slot.
    for name in tuple(sys.modules):
        if not (name.startswith('bl_ext.') and name.endswith('.rust_blender_mcp.bmcp_bridge')):
            continue
        mod = sys.modules.get(name)
        if getattr(mod, '__version__', None) != '0.5.7':
            continue
        path = getattr(mod, '__file__', None)
        connections = getattr(mod, 'connection_count', None)
        if not path or not callable(connections):
            continue
        try:
            if connections() is not None and Path(path).is_file():
                return Path(path)
        except (OSError, RuntimeError, TypeError, ValueError):
            # The extension may be unloading while the panel redraws.
            continue
    raise ValueError('请启用 Blender MCP (Rust) 0.5.7 扩展')


def _components():
    if MAC_ARM:
        configured = os.environ.get('MRELAY_RUST_BIN', '').strip()
        exe = Path(configured) if configured else (
            Path.home() / 'Library/Application Support/rust-blender-mcp/bin/rust-blender-mcp')
        if not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK):
            raise ValueError('请用 MRELAY_RUST_BIN 指定 Rust 0.5.7 可执行文件的绝对路径')
        return exe, _mac_bridge()
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise ValueError('Rust 支持 Windows x64 和 Apple 芯片 Mac')
    native = ROOT / 'bmcp_bridge.pyd'
    if not EXE.is_file() or not native.is_file():
        raise ValueError('请检查 Windows Rust 组件是否完整')
    return EXE, native


def unavailable():
    try:
        _components()
    except (OSError, RuntimeError, ValueError) as exc:
        return str(exc)
    return ''


def start(write=False, clean_worker=True):
    global bridge
    if os.getenv('BMCP_CONNECT') or os.getenv('BMCP_TCP_LISTEN'):
        raise ValueError('本地模式请移除 BMCP_CONNECT 和 BMCP_TCP_LISTEN')
    exe, native = _components()
    if MAC_ARM:
        files = [(exe, 'a795d386dcef2c4686eb9d9bae0b7a82148cb8c3536dd2d26a5406dd7563f408'),
                 (native, '522499ec6195a77603602be2ccb5da5af30df728cf915c9e34b06ebaea4efba3')]
    else:
        files = [(exe, '930f051db01f6a9ca9c04cab37e97afdbb63b0573db018dc5b7cc9d10f630f20'),
                 (native, '8dc4bd4fcd042643af66e8e95b76f213fe3cfc8c289f692c26e7e013afe1b3bb')]
    for path,digest in files:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Rust 组件校验失败 '+path.name)
    if not MAC_ARM and bridge is None:
        if any(k.endswith('.bmcp_bridge') and getattr(v,'connection_count',lambda:None)() is not None
               for k,v in tuple(sys.modules.items())):
            raise ValueError('请先关闭独立 Blender MCP 扩展')
        from .native import bmcp_bridge
        bmcp_bridge.start()
        bridge = bmcp_bridge
    args = ('--pid',str(os.getpid()),'--exec','off')
    if MAC_ARM:
        import bpy
        args += ('--blender', bpy.app.binary_path)
    if clean_worker:
        args+=('--factory-startup',)
    return str(exe), args if write else args+('--read-only',)

def stop():
    global bridge
    if bridge is not None:
        bridge.stop()
        bridge = None

def preview(result):
    import bpy
    for item in result.images:
        ext={'image/png':'.png','image/jpeg':'.jpg','image/webp':'.webp'}.get(item.mime_type)
        if not ext or len(item.data)>45000000:
            raise ValueError('不支持的预览格式或图片过大')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/('Rust Preview'+ext)
            path.write_bytes(base64.b64decode(item.data,validate=True))
            image=bpy.data.images.load(str(path),check_existing=False)
            image.pack()
            for area in bpy.context.screen.areas:
                if area.type=='IMAGE_EDITOR':
                    area.spaces.active.image=image
                    break
    bpy.ops.ed.undo_push(message='MRelay Rust Preview')
