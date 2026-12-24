from pathlib import Path
from tempfile import TemporaryDirectory
import bpy,sys
from pxr import Usd,UsdGeom
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay import composition as comp
with TemporaryDirectory() as temp:
    folder=Path(temp)
    for n,geo in [('A',UsdGeom.Cube),('B',UsdGeom.Sphere)]:
        s=Usd.Stage.CreateNew(str(folder/(n+'.usda')))
        s.SetDefaultPrim(geo.Define(s,'/Part').GetPrim())
        s.GetRootLayer().Save()
    for mode in ('REFERENCE','PAYLOAD','VARIANT'):
        out=comp.compose(folder/mode,folder/'A.usda',folder/'B.usda',mode)
        s=comp.opened(out)
        assert not s.GetCompositionErrors()
        if mode=='VARIANT':
            assert s.GetPrimAtPath('/World/Asset').GetTypeName()=='Cube'
            s.GetDefaultPrim().GetVariantSet('design').SetVariantSelection('B')
            assert s.GetPrimAtPath('/World/Asset').GetTypeName()=='Sphere'
        else:
            assert s.GetPrimAtPath('/World/Asset_2').GetTypeName()=='Sphere'
            if mode=='PAYLOAD':
                s.Unload('/World/Asset_2')
                assert not s.GetPrimAtPath('/World/Asset_2').IsLoaded()
        del s
    print('COMPOSITION_PASS')
