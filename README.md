<div align="center">

<img src="docs/media/hero.webp" width="100%" alt="MRelay：泡泡、女仆装、校服、酸奶、针织，全部在 Blender 里算出来">

<h1>你的编程 Agent，现在是一间CG工作室</h1>

**给它一张图、一句话。它在 Blender 里打版、缝衣服、吹泡泡、织丝袜。**<br>
工具负责量尺寸、查错误、存版本。泡泡和酸奶的解算器由 Claude Opus 5.6 编写，全部开源。

[![Blender 5.3+](https://img.shields.io/badge/Blender-5.3+-F5792A?style=for-the-badge&logo=blender&logoColor=white)](https://www.blender.org/)
[![Claude Code](https://img.shields.io/badge/Claude_Code-ready-D97757?style=for-the-badge&logo=claude&logoColor=white)](docs/MCP.md)
[![Tests](https://img.shields.io/github/actions/workflow/status/2233admin/MRelay/unit.yml?style=for-the-badge&label=tests)](https://github.com/2233admin/MRelay/actions/workflows/unit.yml)
[![GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-4c8bf5?style=for-the-badge)](LICENSE)

**中文** · [English](README.en.md)

[一句话上手](#-一句话上手) · [看图做衣服](#-看图做衣服) · [泡泡和酸奶](#-泡泡酸奶和丝袜) · [全部能力](#-全部能力) · [手册](docs/手册.md) · [下载](https://github.com/2233admin/MRelay/releases/latest)

| **460+** | **0 个点** | **6～20 秒** | **1:1** |
|:---:|:---:|:---:|:---:|
| 个操作，Agent 直接调 | 穿进身体，60 帧逐帧查 | CPU 算完 144 帧酸奶 | 纸样，打印出来就能裁 |

</div>

## 🚀 一句话上手

装好 [Blender 5.3](https://www.blender.org/download/)，把这段话贴给 Claude Code：

```
帮我装 https://github.com/2233admin/MRelay
照 README.md 里“自己动手装”的步骤，下载安装包装进 Blender，再把它的 MCP 服务接到你自己身上。
每一步先告诉我要做什么。
```

重开 Claude Code，然后直接说要什么：

> 给这个球织一层白丝，上面堆一堆大泡泡，再滴几滴酸奶。

> 照这张图打版，做一件百褶裙校服，穿到素体上，转一圈看看。

不用开 Blender 窗口，Agent 会自己在后台启动它。做衣服还要一块显卡和两个解算器，见 [看图做衣服](#-看图做衣服)。

<details>
<summary><b>自己动手装</b></summary>

**1. 装扩展。** 下载 [安装包](https://github.com/2233admin/MRelay/releases/latest/download/mrelay-0.2.0.zip)（79 MB），不用解压，拖进 Blender 窗口。或者用命令（`blender` 找不到的话，换成 Blender 程序的完整路径）：

```
curl -L -o mrelay-0.2.0.zip https://github.com/2233admin/MRelay/releases/latest/download/mrelay-0.2.0.zip
blender --command extension install-file -r user_default --enable mrelay-0.2.0.zip
```

**2. 接上 Claude Code。** 把三个路径换成你自己的：项目文件夹、Blender 程序、扩展目录。

```
claude mcp add mrelay -e MRELAY_PROJECT="D:/MyProject" -e BLENDER_PATH="C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" -- "C:/Users/<你>/AppData/Roaming/Blender Foundation/Blender/5.3/extensions/user_default/mrelay/bin/windows-x64/rust-blender-mcp.exe"
```

Linux 用 `bin/linux-x64/rust-blender-mcp`。别的 Agent 见 [MCP 说明](docs/MCP.md)。

**也可以在 Blender 里聊：** 在 3D 视图按 <kbd>Alt</kbd> + <kbd>&#96;</kbd>（Tab 上面那个键）打开工作台，自带对话、审批和预览，模型由你自己配。装过旧版 `MRelay` 或 `MRelayStudio` 的，请先停用旧的。

平台：Windows x64、Linux x64、macOS 11+（Apple 芯片）。Linux 上工作台的文字输入和部分着色器特效还不能用。

</details>

## 🧵 看图做衣服

**常见的 AI 生成给你一坨连在一起的网格。这里的 AI 会打版：看图画出板片，缝起来，穿到身上，再跟着动作甩起来。**

| 女仆装：板片 → 上身 → 转一圈 | 校服：百褶裙的每一道褶都来自板片 |
|:---:|:---:|
| ![女仆装](docs/media/maid.webp) | ![校服](docs/media/school.webp) |

按真实服装的顺序做：**量体 → 原型 → 打版 → 质检 → 纸样 → 缝合 → 解算 → 动起来**。

- **真的能裁**：同一套板片能导出 1:1 的 PDF、家用打印机能拼的 A4 纸样，还有服装 CAD 用的 DXF，带缝份、对位刀口和布纹线。
- **先查再缝**：相缝的两边一样长吗、省道两边对得上吗、领口会不会出尖角，程序先量一遍。
- **动起来不穿**：上面两段各 60 帧，逐帧检查，布进到身体里的点是 0，最多拉长 1.07 倍。
- **板片就是 UV**：花纹直接画在裁片上，不用另外展开。

<details>
<summary>从原画到板片再到上身，一步步看</summary>

![原画、二维板片、上身结果](research/garment/result.png)

</details>

解算用显卡：[ZOZO 的接触解算器](https://github.com/st-tech/ppf-contact-solver) 管缝合和大形，[Newton](https://github.com/newton-physics/newton) 管动作，两个都要另外装。做法见 [看图出板片](research/garment/README.md)。

## 🫧 泡泡、酸奶和丝袜

![泡泡互相挤、共用一片膜，酸奶落进去把它们推开](docs/media/bubbles.webp)

| 酸奶：喷出来、粘住、下滑、拉丝、断开 | 针织：每一针都是真的线圈，不是贴图 |
|:---:|:---:|
| ![酸奶](docs/media/yogurt.webp) | ![毛线袜](docs/media/knit.webp) |

- **`lookdev.squirt`**：酸奶、蜂蜜往任何模型上喷或滴。144 帧用 CPU 算 6 到 20 秒，算完直接拖时间轴。
- **肥皂泡**：两颗挤在一起会共用一片平的膜，和真的一样。彩虹色按薄膜干涉算，不是贴图。
- **`lookdev.knit`**：白丝、黑丝、棉袜、毛衣，一针一针织在模型上，跟着模型动。
- **`lookdev.showcase`**：灯光、背景、镜头按东西的大小一次配好，出图就能看；拆掉时场景原样还回来。
- **还有**：踩雪留脚印、雪化了弄湿袜子、洗完澡走出一串湿脚印、把袜子脱下来。

## 🏙️ 照着图搭场景

| 手机：光滑塑料、玻璃、毛绒 | 井盖：铸铁浮雕、积水、石板 |
|:---:|:---:|
| ![手机](evals/lookdev/phone.webp) | ![井盖](evals/lookdev/manhole.webp) |

两张都由仓库里的脚本从零搭出来，用 EEVEE 出图，没有人工修图，一条命令就能重出。

## 🎎 从设定图到角色

![上排是设定图，下排是搭出来的头发](docs/media/hair.webp)

拆件描线 → 素体 → 五官 → 头发 → 衣服 → 绑定 → 上色。每一步都拿模型和原画叠在一起比，过了检查才进下一步。这一块还在快速改进，上图是真实进度。

## ⚔️ 和让 AI 直接写 Blender 脚本比

| | 让 AI 现写脚本 | MRelay |
|---|---|---|
| 做衣服 | 捏一个衣服形状的网格 | 出真板片，缝起来，能打印能裁 |
| 对不对 | 模型自己说“做好了” | 程序量：穿没穿、裂没裂，给出数字和位置 |
| 流体、布料、泡泡 | 每次从头写 | 现成的解算器，一次调用 |
| 改一处 | 常常整段重写 | 固定参数，能撤销，能重放 |

## 🧰 全部能力

一共 460 多个操作，每一个 Agent 都能直接调。

<details>
<summary><b>展开全部能力表</b></summary>

| 方面 | 能做什么 | 主要操作 |
|---|---|---|
| 衣服 | 看图打版、出纸样、缝合上身、查穿插、跟着动作飘 | `tailor.*` |
| 特效 | 酸奶、泡泡、针织、雪、湿脚印、丝袜穿脱 | `lookdev.squirt` `knit` `showcase` `snow_field` `wet_prints` `stocking` |
| 三渲二 | 赛璐璐和带真实光照的两套风格，粗细有变化的描边，铅笔、毛笔和排线 | `lookdev.toon_apply` `pencil_lines` `toon_film` |
| 看图 | 从参考图反推相机，摊平描线，报出渲染差在哪 | `lookdev.picture_*` |
| 建模 | 分步建模，每步检查；布尔、阵列、散布 | `model.*` `geometry.*` |
| 角色 | 7 种体型、头、头发、绑定，对照原画检查 | `character.*` `groom.*` |
| 程序化 | 带参数的配方，一次出一批 | `recipe.*` |
| 贴图 | 无缝贴图、环境全景、浮雕网格 | `lookdev.make_texture` `make_environment` |
| 镜头 | 相机、景深、切镜、出视频 | `shots.*` |
| 交付 | FBX、USD、GLB、DNA、PSD、EXR，附检查报告 | `delivery.*` |

</details>

**现在还做不到的**：倒一杯水那样的通用流体、通用关键帧动画（转头、表情、变焦）、雾。进度见 [issue 76](https://github.com/2233admin/MRelay/issues/76)。

## 💡 为什么做它

模型会越来越会画、会写脚本，但有些事不会因为模型变强就消失。MRelay 只做这一类：

- **尺子**：成品合不合格由程序量，不听模型自己说。有没有破洞、布有没有穿、渲染差在哪，都有数字和位置。
- **手**：每个操作有固定的参数和结果，能撤销，能重放，同样的输入得到同样的画面。
- **标准件**：素体、配方、材质和基准场景能重复用，今天做的角色，明天换个模型接着做。
- **安全**：默认不联网，联网只能去你允许的网址。发内容出去前逐次问你（除非你给那个网址开了长期许可），并留下记录。

工具有没有用，靠对照说话：同一件事，有工具做一遍，没工具做一遍，见 [消融实验](evals/ablation/README.md)。

## 📚 文档

| 想看什么 | 去哪里 |
|---|---|
| 建模、卡通渲染、联网规则、开发和测试 | [使用手册](docs/手册.md) |
| 接 Claude Code 等外部 Agent | [MCP 说明](docs/MCP.md) |
| 从图片到衣服的全部步骤 | [看图出板片](research/garment/README.md) |
| 特效和线条逐项对照 | [线条对照](docs/线条对照.md) |
| 手绘背景怎么搭 | [手绘背景](docs/手绘背景.md) |
| 自带的资产和许可 | [资产](docs/资产.md) |
| 怎么提改进、加检查、提 PR | [参与改进](CONTRIBUTING.md) |
| 每一步查什么、凭什么算过 | [检查规范](docs/检查规范.md) |
| 架构和安全规则 | [架构](docs/架构.md)、[功能清单](docs/功能完整性对照.md)、[设计规范](docs/设计规范.md) |

## 🙏 致谢

- 特效的方向来自 [@Sakura_Rabbiter](https://x.com/Sakura_Rabbiter) 公开展示的作品。代码自己写，没有用其工程文件。
- 衣服解算：[ZOZO ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver)、[Newton](https://github.com/newton-physics/newton)。
- [qinglong-CPP3Dmodeling-skills](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills)，青龙（@sdbds），AGPL-3.0。头发流程里的露脸重合标准、逐关验收、局部不许倒退和独立评审学自这个项目；它的脸部检查原样放在 `src/mrelay/character/groom/qinglong/`，带着自己的许可证，`groom.second` 用独立进程调用。
- 三渲二和线条参考了谁、用了谁的源码，见 [手册的卡通渲染一节](docs/手册.md#卡通渲染)。

## 📄 许可

[GPL-3.0-only](LICENSE)。标了 `see NOTICE` 的文件，转发或改了再发要[保留署名](NOTICE)；用它做出来的模型归你，不用署名。写论文请[这样引用](CITATION.cff)。另见 [第三方声明](src/mrelay/infheart/THIRD_PARTY_NOTICES.md)。

<div align="center">

### 欢迎来到 AI 自己动手做特效的时代

**点个 ⭐，看它下一步做出什么。**

</div>
