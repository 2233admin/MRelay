# 单张参考图到可编辑角色

当前支持有头饰、长发、围裙和短裙的 Q 版女仆。头部、头发、服装、饰品均由参数化网格生成。先核对角色类别，超出模板范围时列出需要新建的部件，不把固定模板报告为自动识别结果。

## 输入与推断

1. 保留原图，读出完整角色的左右边界、头顶最高点、脚底、下巴位置和头发主色。原图能看清时直接用。像素不足、遮挡或透视严重时先用图像工具做清晰设定图。不要把生成细节当作原图证据。
2. 以正面为基准生成或收集同尺度正交侧面、背面。统一头顶、眼线、下巴、肩、裙摆和鞋底。真实参考标 observed，补画标 inferred。可用一张设定表的不同裁切框。只有实际观察的侧面才优先用于决定厚度，没有侧面时使用默认深度。
3. Blender 图片编辑器加载参考图。按图像左上角为原点，X 右、Y 下，归一化到 0 至 1，bounds 依次是左、上、右、下，chin 是全图下巴 Y，swatches.hair 是发色采样位置。不要使用画布底部为原点的 UV 坐标。

## 原生执行

F3 搜索「MRelay · 参考图生成 Q 版女仆」可直接从已载入的正面图生成。Studio 使用 mrelay_model_step 的 reference_character 操作。先查询 describe，再传 params。下方的数值只是示例。

~~~json
{
  "image":"front.png",
  "bounds":[0.128,0.092,0.875,0.938],
  "chin":0.552,
  "swatches":{"hair":[0.455,0.265]},
  "views":{
    "right":{"image":"sheet.png","origin":"inferred","bounds":[0.378,0.083,0.64,0.88]},
    "back":{"image":"sheet.png","origin":"inferred","bounds":[0.65,0.083,0.967,0.88]}
  }
}
~~~

正面控制宽高比、头身比和颜色。侧面框控制厚度，depth 可在 0.75 至 1.25 内显式覆盖。背面图记录为复核依据，不会自动识别饰品。可选 colors 以 #RRGGBB 覆盖 hair、shade、light、iris、skin、white、ink。

在有权限的独立 Blender 进程也可以直接执行下列命令。把上面的 JSON 保存为 brief.json，图像路径相对于它所在的目录。使用新输出目录。

~~~text
blender -b --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 -P tools/build_character.py -- brief.json character-output
~~~

## 复核

核对 operation.brief.uncertain、operation.names 和 routing.tasks。按同一个模型的前、后、左、右和斜视图检查比例、遮挡、悬空饰品与穿插。预算、退化、封闭性、材质、UV、骨架或权重失败时先修复。命令行导出前会拦截失败项，并将 GLB 重新导入验证。检查 inspection.json 中的 glb_readback 和非阻断提醒。

当前为分件模型，刚性分区骨骼和 Blink 形态键只提供基础动作。FaceTiles 是逐面局部 UV，不是全身纹理图集。未执行全身动作穿插修复、物理、VRM 人形映射、MToon 或 PBR 贴图烘焙。不得以单帧几何检查替代上述验收。
