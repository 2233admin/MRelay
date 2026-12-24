# MRelay 0.1 的 MCP 工具

MCP 客户端通过标准输入输出启动本地 Python 进程。每个 Agent 可独立启动一个进程，共用一个项目目录。每份提案都有独立文件名。无需 Blender 后台常驻、网络端口、API Key 或第三方包。

## 接入

在 Blender 的「本机服务与出网 · Agent 接入」里点「复制客户端配置」，粘贴到支持 stdio MCP 的客户端。

```json
{"mcpServers": {"mrelay": {"command": "<扩展目录>/bin/windows-x64/rust-blender-mcp.exe", "env": {"MRELAY_PROJECT": "D:/Studio/ProjectA"}}}}
```

它连上已打开的 Blender；没有打开的，Agent 可自己启动一个没有窗口的（`session` 的 `launch`）。MRelay 的操作都在 `mrelay` 工具里，先用 `query` 查找。已打开的 Blender 按权限档限制它：「需确认」时只读。Python 执行始终关闭。

没有 Rust 组件的平台改用下面的 Python 代理。

```json
{
  "mcpServers": {
    "mrelay": {
      "command": "C:/Program Files/Blender Foundation/Blender 5.3/5.3/python/bin/python.exe",
      "args": [
        "C:/Users/you/AppData/Roaming/Blender Foundation/Blender/5.3/extensions/user_default/mrelay/agent/mcp_proxy.py",
        "--project",
        "D:/Studio/ProjectA"
      ]
    }
  }
}
```

代理文件 `src/mrelay/agent/mcp_proxy.py` 只用标准库，可以单独运行：`python <路径>/mcp_proxy.py --project <目录>`。它只连接 127.0.0.1 上的本机 Blender 服务，服务未运行时退回到待审核提案队列。`tools/mcp_server.py` 只是转发到上述文件的兼容入口，新配置请直接指向代理文件。

客户端通过标准输入输出启动代理进程，代理再经本机 HTTP 转发给 Blender。直接在终端运行会等待客户端发来 JSON-RPC 消息。离线检查可在源码根目录运行 `uv run --no-project --with pytest pytest tests/unit/test_mcp_server.py`。

## 给 Agent 的任务示例

> 用 scene_report 检查最近快照中的负缩放和孤立点。把相应对象交给 propose_scene_action，使用 SELECT 提交一份仅选中建议。告诉我提案文件名。不要调用其他操作。

| 工具 | 输入与结果 |
|---|---|
| scene_report | 按文件名读取 reports 下最近一份导出报告。返回场景名、对象名、类型、面数、尺寸、选中状态、问题分类和缺图数量。 |
| job_summary | 汇总 jobs 下本地账本中的编号、任务类型、时间与状态。省略提示词、用户文件名、路径、远端编号和错误文本。 |
| propose_scene_action | 只接受 scene、action、objects 三个字段。要求与最近报告匹配，在 proposals 下新建 JSON 文件。 |

前两项可传 offset 和 limit，默认从 0 起取 100 条，每页最多 256 条。报告上限为 16 MiB。提案上限为 64 KiB，包含 1 至 256 个互异对象名。允许的操作为 SELECT、GRID、ROW、COLUMN、GROUND、SCATTER、DECIMATE、SMOOTH、TRIANGULATE、SUBSURF。除 SELECT 外只接受网格。

```json
{"scene":"样板间","action":"SELECT","objects":["座椅","座椅.001"]}
```

回到 Blender，在「本地 MCP · 待审核提案」刷新并读取提案，核对对象与参数后手动确认。服务不会执行提案、改动场景或提交云端任务。场景有变化时请重新导出报告。

**分享范围**　为便于匹配对象，场景名与部分对象名会传给客户端。程序过滤含路径分隔符、控制字符和部分密钥特征的名称，但无法识别所有个人信息。接入远端 Agent 前请移除名称中的敏感内容。仅连接可信的本地项目，勿让其他进程同时替换其目录。ACP 会话配置独立于本工具。

协议参考 [MCP 生命周期](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)、[stdio 传输](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) 与 [工具接口](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)。
