# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in, short-lived camera-annotation bridge. No command or file access."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from . import tablet_sync as sync
import ipaddress
import json
import math
import queue
import secrets
import threading
import time
from pathlib import Path
import bpy
from .art_ops import camera_ink

_server=None
def _page():
    return Path(__file__).with_name('tablet.html').read_bytes()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def setup(self):
        super().setup()
        self.connection.settimeout(3)

    def reply(self,status,content=b'',mime='text/plain'):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src blob:")
        self.end_headers()
        self.wfile.write(content)

    def authorized(self):
        key=self.headers.get('Authorization','')
        return time.monotonic()<self.server.until and secrets.compare_digest(key.encode(),self.server.key)

    def do_GET(self):
        if self.path=='/':
            return self.reply(200,self.server.page,'text/html; charset=utf-8')
        if not self.authorized():return self.reply(403)
        if self.path=='/events':return self.server.channel.stream(self)
        if self.path=='/notes':return self.reply(200,sync.dumps(self.server.channel.snapshot()).encode(),'application/json')
        if self.path!='/frame':
            return self.reply(403)
        if not self.server.frame:return self.reply(204)
        return self.reply(200,self.server.frame,'image/png')

    def do_POST(self):
        if self.path not in ('/stroke','/preview','/note','/history') or not self.authorized():return self.reply(403)
        channel=self.server.channel
        epoch=channel.epoch
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=200000:return self.reply(413)
            data=json.loads(self.rfile.read(size))
            if not self.authorized():return self.reply(403)
            with channel.lock:
                if epoch!=channel.epoch or self.headers.get('X-Canvas-Epoch',epoch)!=epoch:
                    return self.reply(409)
                if self.path=='/history':
                    if not channel.canvas or self.headers.get('X-Canvas-Epoch')!=epoch:return self.reply(409)
                    if data not in ('undo','redo'):return self.reply(400)
                    self.server.pending.put_nowait((epoch,channel.canvas,dict(history=data,id=secrets.token_hex(12))))
                    return self.reply(202)
                if self.path=='/preview':
                    if data!=[] and not sync.points(data):return self.reply(400)
                    self.server.preview=(time.monotonic(),data) if data else None
                    return self.reply(202)
                if self.path=='/note':
                    if not channel.canvas:return self.reply(409)
                    item=sync.note(data)
                else:
                    if not sync.points(data):return self.reply(400)
                    item=sync.note(dict(kind='pen',points=data))
                if channel.canvas:
                    if len(channel.notes)>=1024 or self.server.bytes_used+size>8000000:
                        return self.reply(413)
                    if any(n['id']==item['id'] for n in channel.notes):
                        return self.reply(200)
                if not channel.canvas and not self.server.camera:return self.reply(409)
                self.server.pending.put_nowait((epoch,channel.canvas,item))
                if channel.canvas:self.server.bytes_used+=size
                device=self.headers.get('X-MRelay-Input','unknown')
                if device not in ('pen','mouse','touch'):device='unknown'
                pressure=[v[2] for v in item['points'] if v[2]>0]
                self.server.last_input=dict(reported_type=device,loopback=ipaddress.ip_address(self.client_address[0]).is_loopback,
                                            samples=len(item['points']),positive_levels=len(set(pressure)),
                                            min_pressure=min(pressure,default=0),max_pressure=max(pressure,default=0))
                self.server.preview=None
        except queue.Full:return self.reply(429)
        except (ValueError,TypeError,OSError,RecursionError):return self.reply(400)
        self.reply(202)


class Bridge(ThreadingHTTPServer):
    daemon_threads=True
    request_queue_size=20

    def process_request(self,request,addr):
        if not self.slots.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request,addr)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self,request,addr):
        try:
            super().process_request_thread(request,addr)
        finally:
            self.slots.release()

    def get_request(self):
        client,addr=super().get_request()
        client.settimeout(3)
        return client,addr

    def handle_error(self,*args):pass


def _active_points(server):
    snapshot=server.preview
    if snapshot and time.monotonic()-snapshot[0]<2.0:
        return snapshot[1]
    return None


def _overlay():
    server=_server
    if not server or not server.camera or server.channel.canvas or bpy.context.scene.session_uid!=server.scene_uid:
        return
    points=_active_points(server)
    cam=bpy.context.scene.objects.get(server.camera)
    if not points or not cam or cam.type!='CAMERA':
        return
    import gpu
    from gpu_extras.batch import batch_for_shader
    from mathutils import Vector
    frame=cam.data.view_frame(scene=bpy.context.scene)
    xmin,xmax=min(p.x for p in frame),max(p.x for p in frame)
    ymin,ymax=min(p.y for p in frame),max(p.y for p in frame)
    scale=server.distance/abs(frame[0].z) if cam.data.type=='PERSP' else 1
    matrix=cam.matrix_world.copy()
    pts=[matrix@Vector(((xmin+x*(xmax-xmin))*scale,(ymin+y*(ymax-ymin))*scale,-server.distance)) for x,y,_ in points]
    colors=[(1,.12+.55*(1-p),.08,1) for _,_,p in points]
    shader=gpu.shader.from_builtin('SMOOTH_COLOR')
    batch=batch_for_shader(shader,'LINE_STRIP',{'pos':pts,'color':colors})
    shader.bind()
    batch.draw(shader)


def _redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type=='VIEW_3D':
                area.tag_redraw()


def _pump():
    server=_server
    if not server:return None
    if time.monotonic()>=server.until or bpy.context.scene.session_uid!=server.scene_uid:
        stop()
        return None
    now=_active_points(server)
    if now is not server.shown:
        server.shown=now
        _redraw()
    if bpy.context.scene.get('mr_canvas_active','')!=server.channel.canvas:
        refresh_canvas()
    _flush(server,4)
    return .08


def history(scene,canvas,action):
    """Move one complete note between the current drawing and its persistent redo stack."""
    key='mr_ink_'+canvas
    other='mr_redo_'+canvas
    notes=json.loads(scene.get(key,'[]'))
    redo=json.loads(scene.get(other,'[]'))
    if action not in ('undo','redo') or not isinstance(notes,list) or not isinstance(redo,list):
        raise ValueError('Invalid canvas history')
    src,dst=(notes,redo) if action=='undo' else (redo,notes)
    if not src:return False
    dst.append(sync.note(src.pop()))
    raw=sync.dumps(notes)
    if len(notes)+len(redo)>1024 or len(raw)>8000000:raise ValueError('Canvas full')
    scene[key]=raw
    scene[other]=sync.dumps(redo)
    return True


def _flush(server,count):
    channel=server.channel
    for _ in range(count):
        try:epoch,canvas,item=server.pending.get_nowait()
        except queue.Empty:break
        try:
            if canvas:
                scene=bpy.context.scene
                key='mr_ink_'+canvas
                if key not in scene and canvas!=scene.get('mr_canvas_active',''):
                    continue
                with channel.lock:
                    if epoch!=channel.epoch:continue
                    if 'history' in item:
                        if history(scene,canvas,item['history']):
                            channel.notes=json.loads(scene[key])
                            server.bytes_used=len(scene[key])+sum(len(sync.dumps(n)) for _,_,n in list(server.pending.queue))
                            channel.publish('snapshot')
                            _redraw()
                        continue
                    if any(n['id']==item['id'] for n in channel.notes):continue
                    raw=sync.dumps(channel.notes+[item])
                    if len(raw)>8000000 or len(channel.notes)>=1024:raise ValueError('Canvas full')
                    scene[key]=raw
                    scene.pop('mr_redo_'+canvas,None)
                    channel.notes.append(item)
                    channel.publish('append',note=item)
                _redraw()
            else:
                result=camera_ink(bpy.context,item['points'],server.camera,server.distance,server.width)
                server.completed.append(result['operation']['object'])
        except Exception as e:
            server.error=str(e)
            channel.publish('rejected',id=item['id'])


def refresh_canvas():
    server=_server
    if not server:return
    scene=bpy.context.scene
    if scene.session_uid!=server.scene_uid:return
    channel=server.channel
    with channel.lock:
        current=scene.get('mr_canvas_active','')
        if not current:
            cam=scene.camera
            server.camera=cam.name if cam else ''
        if current!=channel.canvas:
            _flush(server,16)
        else:
            while not server.pending.empty():
                server.pending.get_nowait()
        raw=scene.get('mr_ink_'+current,'[]') if current else '[]'
        if not isinstance(raw,str) or len(raw)>8000000:raise ValueError('Invalid canvas')
        notes=json.loads(raw)
        if not isinstance(notes,list) or len(notes)>1024:raise ValueError('Invalid canvas')
        channel.notes=[sync.note(n) for n in notes]
        channel.canvas=current
        channel.epoch=secrets.token_hex(12)
        server.bytes_used=len(raw)
        server.preview=None
        server.frame=b''
        channel.frame+=1
        channel.publish('snapshot')


def start(host='127.0.0.1',port=0,seconds=600,distance=1.,width=.002):
    """Use only on a trusted network. The returned URL includes a one-session key."""
    global _server
    if _server:raise ValueError('已有笔迹连接，请先停止')
    addr=ipaddress.IPv4Address(host)
    if not (addr.is_loopback or any(addr in ipaddress.ip_network(block) for block in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16'))):
        raise ValueError('只允许回环地址或指定的局域网地址')
    scene=bpy.context.scene
    cam=scene.camera
    if not scene.get('mr_canvas_active') and (not cam or cam.data.type not in ('ORTHO','PERSP') or not cam.data.clip_start<distance<cam.data.clip_end):
        raise ValueError('请选择活动相机与可见距离')
    if not 1<=seconds<=1800 or not 0<width<1:raise ValueError('无效的会话参数')
    page=_page()
    server=Bridge((str(addr),port),Handler)
    try:
        token=secrets.token_urlsafe(32)
        server.page=page
        server.frame=b''
        server.key=('Bearer '+token).encode()
        server.slots=threading.BoundedSemaphore(20)
        server.last_input=None
        server.channel=sync.Channel()
        server.camera=cam.name if cam else ''
        server.scene_uid=scene.session_uid
        server.width=width
        server.distance=distance
        server.until=time.monotonic()+seconds
        server.preview=None
        server.shown=None
        server.overlay=None
        server.pending=queue.Queue(16)
        server.completed=[]
        server.error=None
        server.timeout=.15
        server.active=True
        def run():
            try:
                while server.active and time.monotonic()<server.until:
                    server.handle_request()
            finally:
                server.server_close()
        server.worker=threading.Thread(target=run,name='MRelay pen',daemon=True)
        server.worker.start()
        _server=server
        refresh_canvas()
        if scene.get('mr_canvas_active'):
            from .canvases import share_active
            try:share_active(bpy.context)
            except ValueError:
                if scene.get('mr_image_'+scene['mr_canvas_active']) is not None:raise
        if not bpy.app.background:
            server.overlay=bpy.types.SpaceView3D.draw_handler_add(_overlay,(),'WINDOW','POST_VIEW')
        bpy.app.timers.register(_pump,first_interval=.1)
        return f'http://{addr}:{server.server_port}/#{token}'
    except Exception:
        if getattr(server,'overlay',None):
            bpy.types.SpaceView3D.draw_handler_remove(server.overlay,'WINDOW')
        server.active=False
        server.server_close()
        _server=None
        raise


def share_png(path):
    if not _server:raise ValueError('请先开始笔迹会话')
    src=Path(path)
    if not src.is_file() or src.stat().st_size>16000000:raise ValueError('PNG 不存在或超过 16 MB')
    buf=src.read_bytes()
    if not buf.startswith(bytes([137,80,78,71,13,10,26,10])):raise ValueError('需要 PNG')
    with _server.channel.lock:
        _server.frame=buf
        _server.channel.frame+=1
        _server.channel.publish('frame',frame=_server.channel.frame)


def status():
    if not _server:return {'active':False}
    return dict(active=_server.worker.is_alive(),last_input=_server.last_input,pending=_server.pending.qsize(),canvas=_server.channel.canvas,notes=len(_server.channel.notes),devices=len(_server.channel.subscribers),
                completed=list(_server.completed),error=_server.error,preview_points=len(_active_points(_server) or ()))


def stop():
    global _server
    server,_server=_server,None
    if server:
        server.active=False
        server.until=0
        if server.channel.canvas and bpy.context.scene.session_uid==server.scene_uid:
            _flush(server,16)
        if server.overlay:
            bpy.types.SpaceView3D.draw_handler_remove(server.overlay,'WINDOW')
            server.overlay=None
            _redraw()
        server.worker.join(timeout=3.5)
        server.frame=b''
        server.key=b'disabled'
    if bpy.app.timers.is_registered(_pump):
        bpy.app.timers.unregister(_pump)


@bpy.app.handlers.persistent
def on_load(_):
    stop()


def register():
    if on_load not in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.append(on_load)


def unregister():
    stop()
    if on_load in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.remove(on_load)
