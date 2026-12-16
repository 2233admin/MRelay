# SPDX-License-Identifier: GPL-3.0-only
"""Only explicitly connected stdio programs can be restarted within a session."""
import json
import threading
import atexit
from pathlib import Path
from .client import MCPServerProcess

from . import rust
responses={}
servers={}
config={}
base=None
agent={}
results={}
busy=set()
lock=threading.RLock()

def disconnect(name):
    from . import bridge
    bridge.revoke(name)
    with lock:
        item=servers.pop(name,None)
        if item:
            item.stop()
        results.pop(name,None)
        responses.pop(name,None)
        if name==rust.NAME:
            rust.stop()
            config.pop(name,None)

def shutdown():
    from . import bridge
    bridge.revoke()
    for name in list(servers):
        disconnect(name)

def background(name,fn):
    if name in busy:
        raise ValueError('请等待当前操作完成')
    busy.add(name)
    def run():
        try:
            value=fn()
        except Exception as exc:
            value=str(exc)
        finally:
            with lock:
                if servers.get(name) is proc:
                    responses.pop(name,None)
                    if hasattr(value,'images'):
                        responses[name]=value
                        results[name]=value.text
                    else:
                        results[name]=value
                busy.discard(name)
    proc=servers[name]
    threading.Thread(target=run,daemon=True).start()

def connect(name, native_write=None, clean_worker=True):
    if name in busy:
        raise ValueError('请等待当前操作完成')
    disconnect(name)
    if name==rust.NAME:
        if native_write is None:
            raise ValueError('请明确选择 Rust 模式')
        config[name]=rust.start(native_write,clean_worker)
    cmd,args=config[name]
    p=servers[name]=MCPServerProcess(name,cmd,args)
    def start():
        p.start(12)
        if servers.get(name) is not p:
            p.stop()
        return ''
    background(name,start)

def reload_config(root,data):
    global base,config,agent
    raw=data.get('mcpServers',{})
    settings=data.get('agent',{})
    if not isinstance(raw,dict) or not isinstance(settings,dict):
        raise ValueError('请检查 agent 和 mcpServers')
    new={}
    for k,v in raw.items():
        if k==rust.NAME or not isinstance(v,dict) or v.get('disabled') or not v.get('command'):
            continue
        cmd,args=v['command'],v.get('args',[])
        if not isinstance(cmd,str) or not isinstance(args,list) or not all(isinstance(a,str) for a in args):
            raise ValueError('请检查 MCP 参数 '+k)
        new[k]=(cmd,tuple(args))
    root=Path(root).resolve()
    restart=[n for n in servers if root==base and n in new and config[n]==new[n] and n not in busy]
    shutdown()
    base,config,agent=root,new,settings.copy()
    for name in restart:
        connect(name)

def invoke(name,tool,params,internal=False):
    if name==rust.NAME and not internal:
        from .. import automation
        if automation.active and 'client' in automation.active:
            raise ValueError('制作期间 Rust 由计划独占')
    p=servers[name]
    if not isinstance(params,dict) or tool not in [t['name'] for t in p.tools]:
        raise ValueError('请检查工具与 JSON 对象参数')
    if name==rust.NAME and tool in ('exec','session'):
        raise ValueError('本地连接不提供脚本和会话切换')
    background(name,lambda:p.call_tool(tool,params,300 if name==rust.NAME else 30))

def register():
    from .. import skills
    from . import ui
    skills.set_reload_hook(reload_config)
    ui.register()
    atexit.register(shutdown)

def unregister():
    from .. import skills
    from . import ui
    skills.set_reload_hook(None)
    atexit.unregister(shutdown)
    shutdown()
    config.clear()
    agent.clear()
    ui.unregister()
