# MRelay 0.1 · USD 宿主入口

三份脚本均在宿主的 Python 环境里调用。每次新建独立入口，保留既有几何和连接。不会主动保存工程、覆盖原始 USD、启用插件或修改启动配置。请使用可信的 .usd、.usda、.usdc 文件，将外部子层、贴图和载荷按原相对路径一起保留。加载后对 USD 图层的手工编辑仍可能写回源文件，建议使用单独的覆盖层。

## 调用

将示例中的脚本和 USD 路径替换为本机实际位置，在对应宿主的 Python 控制台运行单行代码。

**Houdini · Solaris**　在 Houdini Python Shell 输入。脚本在 /stage 新建独立的 Sublayer LOP，不连接已有节点。在 Solaris 中显示这个节点，按需连接到后续编辑节点。子层组合保留源 Prim 路径。若 upAxis 或 metersPerUnit 与目标舞台不同，控制台会提示，需要在下游显式校正。

```python
import runpy

print(
    runpy.run_path("D:/MRelay/src/mrelay/delivery/bridges/USD/houdini_usd.py")["attach"](
        "D:/Shot/scene.usdc"
    ).path()
)
```

**Maya · MayaUSD**　在插件管理器加载 mayaUsdPlugin，在 Script Editor 的 Python 页签运行。脚本创建新变换节点和 mayaUsdProxyShape，在支持的版本关闭共享舞台，并连接时间。打开 USD Layer Editor 查看根图层。

```python
import runpy

print(runpy.run_path("D:/MRelay/src/mrelay/delivery/bridges/USD/maya_usd.py")["attach"]("D:/Shot/scene.usdc"))
```

**Unreal Engine 5.6 · 编辑器**　需要 USD Importer 与 Python Editor Script Plugin。在 Output Log 的 Python 模式运行。脚本在当前关卡原点新建 USD Stage Actor 并设置根层，随后恢复原选择。请到 USD Stage 面板和 Output Log 核对实际载入结果。它不执行 Content Browser 资产导入或打包。

```python
import runpy

print(
    runpy.run_path("D:/MRelay/src/mrelay/delivery/bridges/USD/unreal_usd.py")["attach"]("D:/Shot/scene.usdc")
)
```

## 验证边界

- Houdini 22.0.466 的 hython 实测通过。使用临时 USD 立方体分别对 .usda、.usdc、.usd 重复挂接两次，验证节点独立、组合后尺寸值为 3.5、源文件逐字节不变、拒绝无效扩展名并清理测试节点。可在独立进程运行 `hython -m pytest tests/blender/test_bridge_houdini_usd.py` 复验。
- Maya 与 UE 脚本已通过 Python 语法解析，未在对应宿主运行。尚未验证跨软件材质、动画、贴图、复杂引用及坐标转换。首次交换请用已知尺寸和朝向的非对称模型核对。

宿主接口参考 [SideFX Sublayer](https://www.sidefx.com/docs/houdini/nodes/lop/sublayer.html)、[Autodesk MayaUSD Stage 属性](https://help.autodesk.com/cloudhelp/2025/CHS/Maya-USD/files/USD-for-Maya/USD-in-the-Maya-Interface/GUID-5355AFE8-D39C-4950-A7BB-19407D59C626.html) 和 [Epic UsdStageActor](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/UsdStageActor?application_version=5.6)。
