# SPDX-License-Identifier: GPL-3.0-only
"""python tests/test_conversation.py --local (requires localhost:8917)."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

HERE = Path(__file__).resolve()
sys.path.insert(0,str(HERE.parents[2]/'src/mrelay/infheart/native'/'conversation'))
from acp_bridge import Conversation, run, search, discover, file_key, load, fork


def fake():
    session = 'sample001'
    count = 0
    def send(**payload):
        print(json.dumps(dict(jsonrpc='2.0',**payload)),flush=True)
    for line in sys.stdin.buffer:
        msg = json.loads(line)
        method = msg.get('method')
        if method == 'initialize':
            result = dict(protocolVersion=1,agentCapabilities=dict(loadSession=True))
        elif method == 'session/new':
            result = dict(sessionId=session)
        elif method == 'session/load':
            assert msg['params']['sessionId']==session
            count = 20
            result = {}
        elif method == 'session/prompt':
            assert msg['params']['sessionId']==session
            prompt = msg['params']['prompt'][0]['text']
            if prompt=='wait':
                assert json.loads(sys.stdin.buffer.readline())['method']=='session/cancel'
                send(id=msg['id'],result=dict(stopReason='cancelled'))
                continue
            count+=1
            send(method='session/request_permission',id=900,params=dict(sessionId=session))
            assert json.loads(sys.stdin.buffer.readline())['result']['outcome']['outcome']=='cancelled'
            send(method='session/update',params=dict(sessionId=session,update=dict(
                sessionUpdate='agent_message_chunk',content=dict(type='text',text=f'{count} {prompt}'))))
            result=dict(stopReason='end_turn')
        else:
            return
        send(id=msg['id'],result=result)


class TestChat(unittest.TestCase):
    def test_stdio(self):
        args = (sys.executable,json.dumps(['-I','-B',str(HERE),'--fake']))
        with tempfile.TemporaryDirectory() as root:
            with Conversation(root,*args) as chat:
                self.assertIn('参考',chat.ask('一','参考')['answer'])
                self.assertEqual(chat.ask('二')['answer'],'2 二')
                ident = chat.record['id']
            self.assertEqual(search(root,'参考')[0][1],ident)
            with Conversation(root,*args,ident=ident) as chat:
                self.assertEqual(chat.ask('三')['answer'],'21 三')
                timer=threading.Timer(.25,chat.cancel.set)
                timer.start()
                with self.assertRaisesRegex(RuntimeError,'Cancelled'):
                    chat.ask('wait')
                timer.join()
                self.assertEqual(len(chat.record['turns']),3)
            self.assertEqual(run(root,'兼容',*args)['answer'],'1 兼容')

    def test_queue_history(self):
        args = (sys.executable,json.dumps(['-I','-B',str(HERE),'--fake']))
        with tempfile.TemporaryDirectory() as root:
            filename=Path(root)/"scene_A.blend"
            with Conversation(root,*args) as chat:
                chat.record.update(owner=file_key(filename),filename=filename.name)
                chat.ask("alpha")
                chat.enqueue("beta","attached")
                chat.enqueue("remove")
                self.assertEqual(chat.withdraw()["text"],"remove")
                ident=chat.record["id"]
            self.assertEqual(discover(root,"alpha attached",filename,"current")[0].identifier,ident)
            self.assertFalse(discover(root,"",Path(root)/"scene_B.blend","current"))
            with Conversation(root,*args,ident=ident) as chat:
                entry=chat.record["pending"][0]
                chat.ask(entry["text"],entry["context"],entry_id=entry["id"])
                self.assertFalse(load(root,ident)["pending"])
            old=load(root,ident)
            new=fork(root,old,Path(root)/"scene_B.blend")
            self.assertNotEqual(old["id"],new["id"])
            self.assertFalse(new["session"])
            self.assertEqual(len(search(root,"alpha beta")),2)
            self.assertEqual(discover(root,"",filename)[0].identifier,ident)
            self.assertEqual(load(root,ident),old)

    def test_local(self):
        if not LOCAL:
            self.skipTest("pass --local to use an existing local model on 8917")
        with tempfile.TemporaryDirectory() as root:
            with Conversation(root) as chat:
                a=chat.ask('请记住本次的六位编号为 375126。只回复这个编号。')
                b=chat.ask('我刚刚给你的六位编号是什么？只回复编号。')
                self.assertEqual(a['session'],b['session'])
                print('8917 same process:',repr(b['answer'][:80]),flush=True)
                self.assertIn('375126',b['answer'])
                ident=chat.record['id']
            with Conversation(root,ident=ident) as chat:
                c=chat.ask('本次的六位编号是什么？只回复编号。')
                print('8917 resumed:',repr(c['answer'][:80]),flush=True)
                self.assertIn('375126',c['answer'])


LOCAL = '--local' in sys.argv


def blender_check():
    """Run from a factory Blender background session with the local model active."""
    import bpy
    import time
    sys.path.insert(0,str(HERE.parents[2]/'tools'))
    import MRelay
    from MRelay import conversation as cv
    MRelay.register()
    if cv not in MRelay.modules:
        cv.register()
    with tempfile.TemporaryDirectory() as root:
        try:
            wm=bpy.context.window_manager
            wm.mrelay.root=root
            ui=wm.mr_chat
            ui.scene_info=True
            ui.reference='记录来源'
            ui.question='本次编号是 376921，请只重复编号。'
            assert bpy.ops.mrelay.chat(mode='send')=={'FINISHED'}
            ui.question='我刚才告诉你的编号是多少？只回复编号。'
            assert bpy.ops.mrelay.chat(mode='send')=={'FINISHED'}
            assert ui.busy and len(ui.waiting)==1 and not ui.question
            ui.question='撤回'
            assert bpy.ops.mrelay.chat(mode='send')=={'FINISHED'}
            assert bpy.ops.mrelay.chat(mode='withdraw')=={'FINISHED'}
            assert ui.question=='撤回' and len(ui.waiting)==1
            ui.question=''
            deadline=time.time()+180
            while ui.busy:
                assert time.time()<deadline,ui.status
                cv.tick()
                time.sleep(.1)
            assert not ui.waiting and ui.total==2,(ui.status,ui.total)
            assert '376921' in ui.reply,ui.reply
            assert bpy.ops.mrelay.chat(mode='all')=={'FINISHED'}
            assert len(ui.hits)==1
            assert bpy.ops.mrelay.chat(mode='new')=={'FINISHED'}
            ui.keyword='记录来源'
            assert bpy.ops.mrelay.chat(mode='find')=={'FINISHED'}
            assert len(ui.hits)==1
            assert bpy.ops.mrelay.chat(mode='open')=={'FINISHED'}
            assert ui.total==2 and ui.index==0
            assert bpy.ops.mrelay.chat(mode='brief')=={'FINISHED'}
            assert wm.mr_studio.brief==ui.reply
        finally:
            if cv not in MRelay.modules:
                cv.unregister()
            MRelay.unregister()
    print('BLENDER_CHAT_PASS')


if __name__=='__main__':
    if '--fake' in sys.argv:
        fake()
    elif 'bpy' in sys.modules:
        blender_check()
    else:
        if LOCAL:
            sys.argv.remove('--local')
        unittest.main()

