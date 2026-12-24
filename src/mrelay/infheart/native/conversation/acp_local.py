# SPDX-License-Identifier: GPL-3.0-only
"""Small, single-session ACP v1 agent backed by a local OpenAI-compatible model."""
from pathlib import Path
import sys,json,uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"production"))
from local_worker import req

def send(**kwargs):
    sys.stdout.buffer.write((json.dumps(dict(jsonrpc='2.0',**kwargs))+'\n').encode())
    sys.stdout.buffer.flush()

def main():
    session=uuid.uuid4().hex
    history=[]
    for line in sys.stdin.buffer:
        msg=json.loads(line)
        method=msg['method']
        if 'id' not in msg:continue
        try:
            if method=='initialize':
                result=dict(protocolVersion=1,agentInfo=dict(name='MRelay',version='0.1'),agentCapabilities={},authMethods=[])
            elif method=='session/new':
                history.clear()
                session=uuid.uuid4().hex
                result=dict(sessionId=session)
            elif method=='session/close':
                send(id=msg['id'],result={})
                break
            elif method=='session/prompt' and msg['params']['sessionId']==session:
                prompt=''.join(b['text'] for b in msg['params']['prompt'] if b['type']=='text')
                model=req(8917,'/v1/models')['data'][0]['id']
                data=req(8917,'/v1/chat/completions',dict(model=model,temperature=.2,max_tokens=680,messages=[
                    dict(role='system',content='你是 Blender 5.3 制作助手，简洁回答。依据实际提供的上下文回答问题。无法直接操作场景，不声称完成了操作。'),
                    *history,dict(role='user',content=prompt)]))
                text=data['choices'][0]['message']['content']
                history.extend([dict(role='user',content=prompt),dict(role='assistant',content=text)])
                while len(history)>2 and sum(len(t['content']) for t in history)>6000:
                    del history[:2]
                send(method='session/update',params=dict(sessionId=session,update=dict(sessionUpdate='agent_message_chunk',content=dict(type='text',text=text))))
                result=dict(stopReason='end_turn')
            else:
                send(id=msg['id'],error=dict(code=-32601,message='Unknown method'))
                continue
            send(id=msg['id'],result=result)
        except Exception as e:
            send(id=msg['id'],error=dict(code=-32603,message=str(e)[:300]))

if __name__=='__main__':main()

