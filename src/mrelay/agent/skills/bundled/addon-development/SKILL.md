---
name: addon-development
description: "编写、审阅或规划 Blender 插件源码，包括目录、注册与卸载、打包与安装验证。MRelay 不加载或重载插件，本技能不调用 MRelay 操作，只给出源码与人工验证步骤。"
license: GPL-3.0-only
metadata:
  display_name: "插件开发"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 插件开发

## 何时使用
- 新建或修改 Blender 插件源码，或审阅已有插件的注册与卸载逻辑。
- 不用于场景制作。场景操作请使用其他技能。

## 工作方式
1. 确认插件所在的项目目录与目标 Blender 版本。扩展格式需要 4.2 及以上。
2. 按 `references/addon-architecture.md` 规划目录：`__init__.py` 只负责注册，功能分到操作、面板和属性模块，纯计算函数不依赖 Blender，便于脱离 Blender 测试。
3. 按 `references/api-pitfalls.md` 逐条检查属性声明、操作返回值、bmesh 释放、上下文覆盖、线程与处理器的卸载。
4. 每次修改后给出人工验证步骤（安装或启用、执行、观察结果），参见 `references/verification.md`。

## 验收
- 注册与卸载成对出现，卸载后没有残留的类、属性或处理器。
- 由用户在 Blender 中安装并运行一次，报告观察到的结果。未运行的部分标为未验证。

## 边界
- MRelay 不执行任意 Python，也不重载插件。安装与启用由用户完成。
- 不修改 MRelay 自身的插件目录。
