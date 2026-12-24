# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS src/studio/agent/acp/scene.py, 2026-12-14.
# Forward only authorized tools of already-connected project MCP processes.
"""No MCP executable, environment or launch arguments cross the ACP boundary."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import re
import threading

from .builtin_server import BuiltinMCPServer
from .client import MCPToolResult

_grants={}
_lock=threading.RLock()
_secret=re.compile(r'(?i)\b(?:bearer\s+\S+|sk-[\w-]{8,}|gh[pousr]_[\w]{12,}|'
                   r'(?:api[_-]?key|password|authorization|token|secret|access[_-]?key)\b[\s"\x27]*[:=])')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def _sensitive(text):
    return bool(_secret.search(text)) or any(
        len(v)>=8 and re.search('TOKEN|SECRET|PASSWORD|API_?KEY',k,re.I) and v in text
        for k,v in os.environ.items())


def _descriptor(process,tool):
    match=[t for t in process.tools if t.get('name')==tool]
    if len(match)!=1 or not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',tool):
        raise ValueError('工具名称无效或重复')
    data=dict(name=tool,description=str(match[0].get('description',''))[:1500],
              parameters=match[0].get('inputSchema') or {'type':'object','properties':{}})
    raw=json.dumps(data,ensure_ascii=False)
    if len(raw)>65536 or _sensitive(raw):
        raise ValueError('此工具说明过长或包含敏感字段，不能共享')
    return data


@dataclass(frozen=True,eq=False)
class Grant:
    name:str
    tool:str
    client:object
    binding:str
    signature:str

    def valid(self):
        from . import base,config,servers
        with _lock:
            if (_grants.get((self.name,self.tool)) is not self or not base or
                servers.get(self.name) is not self.client or self.client.status!='ready'):
                return False
            try:
                return self.signature==digest((str(base),self.name,config[self.name],
                    _descriptor(self.client,self.tool),self.binding))
            except (KeyError,ValueError,TypeError):
                return False


def propose(settings,name,tool):
    """Bind the confirmation to the exact process, project, agent and schema."""
    from . import base,config,servers,busy
    root,program,args=settings
    if not program or Path(root).resolve()!=base:
        raise ValueError('请先配置外部 ACP 并重载当前项目')
    if not Path(program).is_absolute() or not Path(program).is_file():
        raise ValueError('请先选择可信的外部 ACP 程序')
    proc=servers.get(name)
    if not proc or proc.status!='ready' or name in busy:
        raise ValueError('请先手动连接并等待服务就绪')
    data=_descriptor(proc,tool)
    binding=digest((str(base),program,args))
    sig=digest((str(base),name,config[name],data,binding))
    return Grant(name,tool,proc,binding,sig)


def allow(settings,grant):
    current=propose(settings,grant.name,grant.tool)
    if current.signature!=grant.signature or current.client is not grant.client:
        raise ValueError('配置已变化，请重新确认')
    with _lock:
        _grants[grant.name,grant.tool]=grant


def revoke(name=None,tool=None):
    with _lock:
        for k in list(_grants):
            if (name is None or k[0]==name) and (tool is None or tool==k[1]):
                del _grants[k]


def selected(settings):
    root,program,args=settings
    binding=digest((str(Path(root).resolve()),program,args))
    with _lock:
        return tuple(g for _,g in sorted(_grants.items()) if g.binding==binding and g.valid())


def expire(settings):
    with _lock:
        valid=selected(settings)
        for k,g in list(_grants.items()):
            if g not in valid:
                del _grants[k]
        return bool(_grants)


class ToolBridge:
    """One authenticated HTTP transport per conversation and source service."""
    def __init__(self,grants):
        self.grants={g.tool:g for g in grants}
        self.server=BuiltinMCPServer(tools=self)
        self._active=None
        self._calls=threading.Lock()

    def specification(self):
        if not self.server.start(preferred_port=0):
            raise ValueError('本机 MCP 桥接端口不可用')
        first=next(iter(self.grants.values()))
        return {'type':'http','name':'mrelay_'+digest(first.name)[:12],
                'url':self.server.endpoint,
                'headers':[{'name':'Authorization','value':'Bearer '+self.server.token}]}

    def get_openai_tools(self,session):
        return [{'function':_descriptor(g.client,g.tool)} for g in self.grants.values() if g.valid()]

    def get_file_param_descriptors(self,tool_name):
        return {}

    def begin(self,active):
        self._active=active

    def end(self):
        self._active=None

    def close(self):
        self.end()
        self.server.stop()

    def call(self,session,tool_name,arguments_json,cancel,*,timeout=None):
        owner=self._active
        grant=self.grants.get(tool_name)
        denied=MCPToolResult('工具未获授权、已撤销或不在当前提问中',is_error=True)
        def active():
            return (owner is not None and owner is self._active and owner() and not cancel.is_set()
                    and grant and grant.valid())
        if not active() or not self._calls.acquire(blocking=False):
            return denied
        try:
            args=json.loads(arguments_json)
            if not isinstance(args,dict) or _sensitive(arguments_json) or not active():
                return denied
            result=grant.client.call_tool(tool_name,args,30)
            if not active():
                return denied
            if result.is_error or _sensitive(result.text) or self.server.token in result.text:
                return MCPToolResult('调用失败或结果含敏感信息，已阻止转发',is_error=True)
            return MCPToolResult(result.text[:8000])
        except Exception:
            return MCPToolResult('本机 MCP 调用失败',is_error=True)
        finally:
            self._calls.release()
