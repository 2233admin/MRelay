import sys,tempfile,os
from pathlib import Path
from unittest.mock import patch
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'outputs'),str(base)]
from optional import cloud,tripo
from MRelay import relay
with tempfile.TemporaryDirectory() as root,patch.dict(os.environ,TRIPO_API_KEY='TEST',TRIPO_REGION='global'):
    i=relay.submit(root,'text3d','stone')['id']
    with patch.object(tripo,'create',return_value='fake') as create,patch.object(tripo,'poll',return_value=False):
        try: cloud.run(root,i)
        except PermissionError: pass
        else: raise AssertionError()
        assert not create.called
        assert cloud.run(root,i,True)['status']=='remote'
        assert cloud.run(root,i,True)['remote_id']=='fake'
        create.assert_called_once()
    j=relay.submit(root,'text3d','lamp')['id']
    with patch.object(tripo,'create',side_effect=TimeoutError()) as create:
        for step in range(2):
            try: cloud.run(root,j,True)
            except (TimeoutError,ValueError): pass
            else: raise AssertionError()
        create.assert_called_once()
        assert relay.get(root,j)['status']=='uncertain'
print('CLOUD_MOCK_PASS')
