# 派活给写代码的模型

```
python tools/worker/worker.py run 文件夹 --needs 成品.blend,思考.md --try "bash 放.sh 时间线.json 起 头 0" --image 原画.png
python tools/worker/worker.py how 文件夹
```

开工前先在同一个沙盒里把 Python、写文件、要用的命令都试一遍，有一样不行就不开工，并说明是哪样。文件夹里放 `任务.txt`。
环境变量：`MRELAY_VENV` 有 bpy 的环境，`MRELAY_WORKER_MODEL`、`MRELAY_WORKER_PROVIDER` 用哪个模型，`MRELAY_SEATS` 排队用的文件夹，`MRELAY_SEAT_COUNT` 最多几个 Blender（默认 2）。

- 沙盒不关：模型只能写自己的文件夹和排队用的文件夹。
- 谁 `import bpy` 谁自动排队，进程一结束位子自动让出来。
- 中途断了会接着做一次，不从头来。交的东西没更新，不算做完。
- 工具在开工时复制一份到 `.repo`，这一单从头到尾用它，命令里写 `$MRELAY_REPO/tools/…`。仓库这边照常改，碰不到正在跑的。
- `--then "命令"` 是验收：交齐了还要这条命令过，没过就把它说的话交回去接着做。头发一律带上
  `--then "python .repo/tools/rewire/rewire.py check 成品.blend 发,刘海"`。
