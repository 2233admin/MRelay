# SPDX-License-Identifier: GPL-3.0-only
"""Only explicitly connected stdio programs can be restarted within a session."""
import json
import threading
import atexit
from pathlib import Path
from .client import MCPServerProcess

servers={}
config={}
base=None
agent={}
results={}
busy=set()
lock=threading.RLock()

def disconnect(name):
    with lock:
        item=servers.pop(name,None)
        if item:
            item.stop()
        results.pop(name,None)

def shutdown():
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
                    results[name]=value
                busy.discard(name)
    proc=servers[name]
    threading.Thread(target=run,daemon=True).start()

def connect(name):
    cmd,args=config[name]
    if name in busy:
        raise ValueError('请等待当前操作完成')
    disconnect(name)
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
        if not isinstance(v,dict) or v.get('disabled') or not v.get('command'):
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

def invoke(name,tool,params):
    p=servers[name]
    if not isinstance(params,dict) or tool not in [t['name'] for t in p.tools]:
        raise ValueError('请检查工具与 JSON 对象参数')
    background(name,lambda:p.call_tool(tool,params,30).text[:8000])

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
