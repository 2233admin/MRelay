# SPDX-License-Identifier: GPL-3.0-only
import os, sys, base64, tempfile
from pathlib import Path

NAME = 'MRelay Rust 0.5.7'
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


def _host():
    # Loaded through sys.modules: tools/MRelay.py imports this package without the rest of the extension.
    package = __name__.split('.infheart.')[0]
    return sys.modules.get(package + '.agent.rust_host')


def unavailable():
    host = _host()
    if host is None:
        return '请安装并启用完整的 MRelay 扩展'
    try:
        host.components()
    except (OSError, RuntimeError, ValueError) as exc:
        return str(exc)
    return ''


def start(write=False, clean_worker=True):
    if os.getenv('BMCP_CONNECT') or os.getenv('BMCP_TCP_LISTEN'):
        raise ValueError('本地模式请移除 BMCP_CONNECT 和 BMCP_TCP_LISTEN')
    reason = unavailable()
    if reason:
        raise ValueError(reason)
    host = _host()
    exe, _ = host.components()
    host.start()
    args = ('--pid',str(os.getpid()),'--exec','off')
    if clean_worker:
        args+=('--factory-startup',)
    return str(exe), args if write else args+('--read-only',)

def stop():
    """The bridge also serves outside agents, so it stays; closing the client is enough."""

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
