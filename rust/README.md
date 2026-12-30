# rust

MRelay 的 Blender 通道：`crates/server` 是给 Agent 的 MCP 服务，`crates/bridge` 是装进 Blender 的原生模块。

来自 [EL4CTEO/rust-blender-mcp](https://github.com/EL4CTEO/rust-blender-mcp) 0.5.7（提交 `96989a4`，Apache-2.0）。MRelay 的改动：

- `mrelay` 工具：同一条连接调用 MRelay 自己的操作（`bridge/src/host.rs`）。
- Blender 一侧能限制只读和 Python 执行，客户端改不了。
- Python 执行默认关闭。

```sh
python tools/build_rust.py    # 编译并放进扩展
```

扩展发出去的是仓库里提交的程序。改了 `rust/` 就要连三个平台的程序一起更新，否则 `tests/unit` 报错：开 PR 等 rust 工作流编完，`gh run download <运行号> -D <空目录>`，再 `python tools/build_rust.py --from <该目录>`。
