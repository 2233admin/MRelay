"""Run from source root with python -m optional."""
import argparse,getpass,json,os
from MRelay import relay
from . import cloud

def main():
    parser=argparse.ArgumentParser(description='MRelay · 离线队列与可选 Tripo 生成')
    parser.add_argument('--root',default=relay.DEFAULT)
    parser.add_argument('command',choices=['list','ingest','text3d','image3d','run'])
    parser.add_argument('value',nargs='?',default='')
    parser.add_argument('--region',choices=['cn','global'],default='global')
    a=parser.parse_args()
    if a.command=='list': result=relay.jobs(a.root)
    elif a.command=='ingest': result=relay.ingest(a.root)
    elif a.command=='text3d': result=relay.submit(a.root,a.command,prompt=a.value)
    elif a.command=='image3d': result=relay.submit(a.root,a.command,source=a.value)
    else:
        j=relay.get(a.root,a.value)
        if j['status'] not in ('queued','remote'):
            raise ValueError('当前状态禁止提交')
        os.environ['TRIPO_REGION']=a.region
        print('Tripo',a.region,j['id'],j['kind'])
        if j['status']=='queued':
            print('将发送以下内容，可能产生费用。价格与数据保留按服务商规则执行。')
            print(repr(j['source'] or j['prompt']),j['sha256'])
        else:
            print('仅查询已有任务并下载完成的模型',j['remote_id'])
        if input('输入完整任务 ID 确认联网，回车取消 > ').strip()!=j['id']: return
        if not os.getenv('TRIPO_API_KEY'):
            os.environ['TRIPO_API_KEY']=getpass.getpass('Tripo API Key（仅本进程）> ')
        result=cloud.run(a.root,j['id'],True)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    try: main()
    except Exception as e: raise SystemExit(str(e))
