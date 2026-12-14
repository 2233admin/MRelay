# Windows 本地服务

在本目录打开 Windows PowerShell 5.1 或 PowerShell 7。脚本按需管理两个前台程序，无须安装为系统服务。只使用本机回环地址。首次运行建议先查看状态。

```powershell
.\services.ps1 -Action Status
.\services.ps1 -Action Start
.\services.ps1 -Action Status
```

| 服务 | 默认地址 | 使用的本地文件 |
| --- | --- | --- |
| Llama | `127.0.0.1:8917` | `F:\models\llama\llama-server.exe` 和 `D:\models\Qwen3.8-4B-Distill\Qwen3.8-4B-Q4_K_M.gguf` |
| Comfy | `127.0.0.1:8192` | `F:\AI\ComfyUI_windows_portable` 内的 `python_embeded\python.exe` 和 `ComfyUI\main.py` |

Llama 启用离线模式，模型别名为 `mrelay-local`，上下文 8192，两个并行槽。Comfy 使用内存数据库，关闭自动打开浏览器、API 节点和所有自定义节点，子进程开启 Hugging Face 与 Transformers 离线模式。模型、Python 环境和权重均需提前准备。脚本不安装依赖、不修改启动项。

## 只运行一个服务

```powershell
.\services.ps1 -Action Start -Service Llama
.\services.ps1 -Action Status -Service Llama
.\services.ps1 -Action Stop -Service Llama
```

省略 `-Service` 时操作两个服务。启动时端口被任何程序占用都会跳过该项。脚本发现同一服务已有登记且进程仍在初始化，也会跳过。状态中的 `occupied=True` 只表示端口已有监听。模型加载进度请查看日志。

## 修改本机路径和端口

用同一组参数执行启动、状态查询及停止，应用端也要改为对应的端口。

```powershell
$config = @{
    LlamaExe = 'E:\llama\llama-server.exe'
    Model = 'E:\models\assistant.gguf'
    ComfyRoot = 'E:\ComfyUI_windows_portable'
    StateDir = 'E:\MRelayData\services'
    LlamaPort = 8917
    ComfyPort = 8192
}
.\services.ps1 @config -Action Start
.\services.ps1 @config -Action Status
```

默认状态目录为 `%LOCALAPPDATA%\MRelay\services`，每次启动都会分配独立的标准输出及错误日志。Comfy 的输入、输出和临时文件分别放在该目录的 `comfy\input`、`comfy\output`、`comfy\temp`。停止服务会保留图片和日志。

## 接管自己已经启动的实例

仅在确认该进程确实由你专为 MRelay 启动时使用。请从原启动记录取得 PID，逐个登记。端口占用本身不能证明进程归属。

```powershell
$llamaId = [int](Read-Host 'Llama PID')
.\services.ps1 -Action Register -Service Llama -ProcessId $llamaId
$comfyId = [int](Read-Host 'Comfy PID')
.\services.ps1 -Action Register -Service Comfy -ProcessId $comfyId
.\services.ps1 -Action Status
```

登记会检查监听进程、回环地址、程序路径、模型或脚本入口及关键启动参数。登记只记录身份，不会更改现有进程的环境、日志和输入输出路径。若启动期间身份记录失败，先查日志和终端输出中的 PID，确认归属并等待端口监听后再登记。

## 停止

确认没有运行中的推理或图片生成任务后再停止。此操作会直接终止匹配的进程，未完成任务会中断。

```powershell
.\services.ps1 -Action Stop
```

脚本只处理自己启动或你明确登记的进程。停止前核对 PID、UTC 创建时间、程序路径、命令行 SHA-256 和服务参数，持有进程句柄避免 PID 复用。未登记的进程保持运行。不要从他人处导入状态文件，也不要把状态目录放在共享可写目录中。
