import sys,time,tempfile
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from MRelay import mcp,skills

def wait():
    deadline=time.monotonic()+10
    while mcp.busy and time.monotonic()<deadline:time.sleep(.05)
    assert not mcp.busy
    assert mcp.servers['local'].status=='ready',mcp.results

with tempfile.TemporaryDirectory() as directory:
    root=Path(directory)
    data={'agent':{'instructions':'test'},'mcpServers':{'local':{'command':sys.executable,'args':[str(base/'mrelay_mcp.py'),'--root',directory]}}}
    skills.set_reload_hook(mcp.reload_config)
    skills.reload(root,data)
    assert not mcp.servers and mcp.agent['instructions']=='test'
    mcp.connect('local')
    wait()
    p=mcp.servers['local']
    mcp.invoke('local','job_summary',{})
    wait()
    assert '"total":0' in mcp.results['local'],mcp.results
    skills.reload(root,data)
    wait()
    assert mcp.servers['local'] is not p
    data['mcpServers']['local']['args'].append('--help')
    skills.reload(root,data)
    assert not mcp.servers
    print('MCP_CLIENT_PASS')
