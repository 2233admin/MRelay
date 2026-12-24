# MRelay 0.1 · 跨软件交换

Blender 中打开 **3D 视图 → N → MRelay → 跨软件交换**。在物体模式选择要传递的对象，点目标软件，再点“打开上次导出目录”。默认项目是 `~/MRelayProjects/default`，也可以在主面板换成自己的项目目录。每次生成 `exchange/目标软件/批次号/`，其中 `manifest.json` 记录源场景、当前帧、对象名、输出文件及坐标系或图层边界。未完成批次带 `.partial` 后缀，不能作为交付文件。

**实测范围**　Blender 5.3 工厂设置下，已验证静态网格 OBJ、两种 FBX 文件输出、相机逐对象渲染、透明 PNG、PSD 二进制结构和图层名。Houdini、UE、Maya、Live2D Cubism 内的实际导入尚待验证。首次请在空工程中用已知尺寸的非对称模型核对朝向、单位、法线和位置。脚本只在主动运行时读写本地文件，导入前检查文件及外部引用是否可信。

## Houdini 22

在 Houdini 工具架新建工具，把 `src/mrelay/delivery/bridges/Houdini.py` 全文粘到 Script，语言选 Python。也可以在 Python Source Editor 中运行一次。脚本本身不联网、不启动其他进程、不保存 HIP。

1. 导出时选中一个 SOP 或有显示节点的 Geometry 对象，点击工具，选「导出 OBJ」。选择项目根目录或已有的 inbox。默认从 `~/MRelayProjects/default` 打开，目录尚未创建时从用户主目录打开。
2. 文件写到该项目的 `inbox/houdini_<随机编号>.obj`。先在子目录写完再移入。可在 Blender 直接导入 OBJ，或用 MRelay 的本地资产导入功能归档。放入文件夹本身不会触发生成。
3. 回到 Houdini，运行同一工具，选「导入几何」，选择 OBJ、GLB 或 glTF。脚本在 /obj 下新建独立几何对象和读取节点。可用一次撤销移除，原有节点不重接。导入采用文件引用，请保留源文件及 glTF 外部贴图和二进制文件。

OBJ 仅传当前帧的 SOP 局部几何。对象级变换需事先在副本中烘焙，坐标轴和单位需在导入端核对。材质、动画和骨骼不在此交换范围。请仅载入可信的本地文件。已做脚本检查，实际节点名称、显示和撤销还需在 Houdini 内验证。

Blender 导出的 OBJ 在 `exchange/Houdini`。采用 Y 向上、−Z 向前，按场景单位比例折算成米，包含当前帧网格和修改器效果，不附带 MTL。非默认项目需要手动切换目录。

## Unreal Engine 5

Blender 的 UE 按钮输出静态三角网格 FBX，Z 向上、−Y 向前。用 UE 内容浏览器的“导入”直接选择 FBX 即可。需要脚本时，在已启用 Python Editor Script Plugin 的编辑器中，打开输出日志的 Python 控制台，按实际路径执行这两行。

```python
import runpy

runpy.run_path(r"D:\MRelay\src\mrelay\delivery\bridges\Unreal.py")["import_fbx"](
    r"D:\项目\exchange\UE\批次号\文件名.fbx"
)
```

导入目标是新的 `/Game/MRelay/B_随机编号`。请在导入对话框确认静态网格和单位转换，按需关闭材质及贴图导入。脚本不覆盖已有资产，不请求保存，不自动放入关卡。部分 UE 版本异步处理导入，请在内容浏览器和输出日志检查结果。

## Maya

在 Maya 脚本编辑器的 Python 页运行 `src/mrelay/delivery/bridges/Maya.py`，选择 `exchange/Maya` 下的 FBX。脚本按需加载 Maya 自带的 fbxmaya 插件（仅允许固定名单中的名称，见脚本内断言），使用新命名空间导入，不保存场景。也可直接用 Maya 的“文件 → 导入”。Maya 版使用 Y 向上、−Z 向前，保留网格多边形。两种 FBX 都以静态网格为目标，单位信息随 FBX 写入，不烘焙动画、不导出骨架、不内嵌纹理，材质需在目标软件核对。

## Live2D Cubism

“Level 2D”暂按 Live2D Cubism 处理。先在 Blender 设置相机和当前帧，按部件拆分对象，名称前加等宽数字，例如 `01_后发`、`02_脸`、`03_前发`。名称升序从底到顶，顺序由名称决定，与相机距离无关。选择要输出的网格、曲线、文字、曲面或蜡笔对象，点击 Live2D。每个对象单独渲染一次，建议先用低分辨率预览。透明图层若完全不可见会中止输出。

- 在 Cubism Editor 中导入 `Artwork.psd`，检查分层和遮挡，在编辑器内创建网格、变形器和参数。输出是 8 位 RGB 普通图层，未包含绑定、动作或 .moc3。
- 每张 `layer_*.png` 都保留完整相机画幅。若目标软件对 PSD 兼容不佳，可将这些 PNG 按清单中的 `layers_bottom_first` 顺序从下到上放在同尺寸透明画布原点，保留独立图层，另存为 PSD。清单中的边界顺序是上、左、下、右，以左上角为原点。
- 相机分层临时关闭合成器、视频序列、裁切、多视图和画面水印，保留灯光。相互投影、反射、依赖其他对象的修改器、实例和隐藏动画可能改变分层结果。逐层渲染不会自动补全几何缺口。总画幅上限为 4096 × 4096 像素，未压缩 PSD 须小于 2 GiB。

## 源码说明

桥接脚本（`src/mrelay/delivery/bridges/`）与 `src/mrelay/delivery/ops.py` 按 GPL-3.0-only 分发。PSD 图层记录结构参考并改写自 Tripo 的 InfHeartOS `src/studio/image_edit/psd.py`，改动日期 2026-12-14，新增逐层裁切、透明图合成与流式写入。许可证见插件目录内的 LICENSE。
