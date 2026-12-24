# SPDX-License-Identifier: GPL-3.0-only
"""Bounded pen-event fanout. HTTP workers never access Blender state."""
import json
import queue
import re
import secrets
import threading
import time


def points(data,minimum=2):
    return isinstance(data,list) and minimum<=len(data)<=4096 and all(
        isinstance(p,list) and len(p)==3 and all(type(x) in (int,float) and 0<=x<=1 for x in p) for p in data)


def note(value):
    if not isinstance(value,dict):
        raise ValueError('Invalid note')
    kind=value.get('kind')
    data=value.get('points')
    width=value.get('width',.005)
    color=value.get('color','#f25a2d')
    text=value.get('text','')
    if kind not in ('pen','erase','text') or not points(data,1 if kind=='text' else 2):
        raise ValueError('Invalid stroke')
    if not isinstance(color,str) or not re.fullmatch('#[a-fA-F0-9]{6}',color):
        raise ValueError('Invalid color')
    if type(width) not in (int,float) or not .0001<=width<=.25:
        raise ValueError('Invalid width')
    if not isinstance(text,str) or len(text)>256 or (kind=='text' and (len(data)!=1 or not text.strip())):
        raise ValueError('Invalid text')
    text.encode('utf-8')
    ident=value.get('id') or secrets.token_hex(12)
    if not isinstance(ident,str) or not re.fullmatch('[a-fA-F0-9]{12,64}',ident):
        raise ValueError('Invalid identifier')
    return dict(id=ident,kind=kind,points=data,color=color,width=width,text=text)


def dumps(data):
    return json.dumps(data,ensure_ascii=True,separators=(',',':'),allow_nan=False)


class Channel:
    def __init__(self):
        self.lock=threading.RLock()
        self.subscribers=set()
        self.canvas=''
        self.notes=[]
        self.epoch=secrets.token_hex(12)
        self.revision=0
        self.frame=0

    def snapshot(self):
        with self.lock:
            return dict(type='snapshot',canvas=self.canvas,notes=self.notes[:],epoch=self.epoch,
                        revision=self.revision,frame=self.frame)

    def publish(self,kind,**fields):
        with self.lock:
            self.revision+=1
            packet=dict(type=kind,epoch=self.epoch,revision=self.revision,**fields)
            for sub in self.subscribers:
                try:
                    sub.put_nowait(packet if kind!='snapshot' else self.snapshot())
                except queue.Full:
                    while True:
                        try:sub.get_nowait()
                        except queue.Empty:break
                    sub.put_nowait(self.snapshot())

    def stream(self,handler):
        with self.lock:
            if len(self.subscribers)>=8:
                return handler.reply(429)
            sub=queue.Queue(16)
            self.subscribers.add(sub)
            sub.put(self.snapshot())
        try:
            handler.send_response(200)
            handler.send_header('Content-Type','text/event-stream; charset=utf-8')
            handler.send_header('Cache-Control','no-store')
            handler.send_header('Connection','close')
            handler.end_headers()
            while handler.server.active and time.monotonic()<handler.server.until:
                try:
                    event=sub.get(timeout=1)
                    line='data: '+dumps(event)+'\n\n'
                except queue.Empty:
                    line=': keepalive\n\n'
                handler.wfile.write(line.encode())
                handler.wfile.flush()
        finally:
            with self.lock:
                self.subscribers.discard(sub)
