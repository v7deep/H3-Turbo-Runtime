# H3 Turbo HTTP API

用一个 HTTP 服务向单张 NVIDIA 显卡提交任务。适用于 Linux 和 WSL2。服务直接导入 ComfyUI 的 Python 推理模块，无需启动 ComfyUI、安装界面节点或提交工作流 JSON。原有 CLI 和节点入口仍可独立使用。

## 安装和启动

在仓库根目录运行。需要可用的 NVIDIA 驱动、`uv`、`git`、`ffmpeg` 和 `ffprobe`。下面是新环境的准备步骤。如果已有指定版本的源码和权重，可以复用已有路径。

```bash
uv sync --locked
mkdir -p workbench
git clone --filter=blob:none https://github.com/Comfy-Org/ComfyUI.git workbench/ComfyUI
git -C workbench/ComfyUI checkout 0263e48806e5be43fa926d3961caac29cd268d84
git clone https://github.com/nicolab28/ComfyUI-ClipProj.git workbench/ClipProj
git -C workbench/ClipProj checkout c01ba8fb8f41b4f2094dbd0b185cdc238fb6134c

# 默认 FL2VA 及提示词编码，共约 23.67 GB。已有权重可用 --check 离线检查。
uv run python scripts/fetch_weights.py --fetch
uv run python deploy.py check --comfy workbench/ComfyUI --models weights
uv run python -m h3_api
```

只验证预编码的 Nora 示例时，可省去 ClipProj 和两个编码权重，在下载命令中加 `--skip-conditioning`。自定义提示词和媒体输入需要完整的编码环境。参考图、音色或参考视频还要另取 Ref2VA 权重，运行 `uv run python scripts/fetch_weights.py --fetch --variant ref2va`。

已有部署可指定 `--comfy`、`--models` 和 `--workbench`，或设置 `H3_RUNTIME_COMFY`、`H3_RUNTIME_MODELS`、`H3_RUNTIME_WORKBENCH`。工作目录下须有 `ClipProj/` 和 `condition-models/`。所有路径在服务启动时解析。更新权重或代码后重启服务。

默认监听本机回环地址的 8030 端口。其他地址须先用环境变量 `H3_API_KEY` 设置密钥，并在所有请求中发送 `Authorization: Bearer <key>`。仅供受信任的客户端调用，跨机器使用时请配合内网和 TLS。每张卡运行一个服务实例，可用 `CUDA_VISIBLE_DEVICES` 选卡，多实例应指定不同的 `--port` 和 `--out`。同一输出目录有进程锁。

## 提交并下载

另开终端运行以下示例。默认取本地地址，设置了服务密钥时也在客户端导出同一个 `H3_API_KEY`。

```bash
export H3_API_URL="${H3_API_URL:-http://127.0.0.1:8030}"
api() {
  curl -fsS -H "Authorization: Bearer ${H3_API_KEY:-}" "$@"
}
read_id() {
  uv run python -c 'import json,sys; print(json.load(sys.stdin)["id"])'
}

api "$H3_API_URL/health"
id=$(api "$H3_API_URL/v1/videos" -H 'Content-Type: application/json' \
  -d '{"prompt":"一只小猫趴在雨夜的窗边，听到雨滴声后慢慢抬头。","width":832,"height":480,"duration":5,"steps":4,"seed":4106,"strategy":"fast"}' | read_id)
api "$H3_API_URL/v1/videos/$id"

# 状态变成 completed 后下载
api "$H3_API_URL/v1/videos/$id/content" -o "$id.mp4"
```

`POST /v1/videos` 返回 HTTP 202 和任务 ID。轮询 `GET /v1/videos/{id}` 可看到排队位置、当前阶段、采样步数和最终耗时。状态为 `queued`、`running`、`cancelling`、`cancelled`、`failed` 或 `completed`。失败后按任务 ID 查看服务端的 `worker.log`，其中保留原始错误。显存不足或内核失败时不会自动更换后端。

| 请求 | 行为 |
|---|---|
| `GET /health` | 服务是否在运行，排队数和当前任务。首次任务才初始化 CUDA 和权重 |
| `GET /v1/gpu` | nvidia-smi 可见显卡的显存用量、容量和利用率，显存单位 MiB |
| `POST /v1/assets` | 上传单个文件的原始字节，最多 256 MiB，返回内容 ID |
| `POST /v1/videos` | 提交 JSON，最大 1 MiB，带 Content-Length。队列满返回 429 |
| `GET /v1/videos/{id}` | 查询状态，完成时返回 `content_url`、`wall_s` 和分阶段结果 |
| `DELETE /v1/videos/{id}` | 撤销排队或运行中的任务。已完成的成片会保留 |
| `GET /v1/videos/{id}/content` | 下载 MP4，支持 Range，尚未完成返回 409 |
| `GET /openapi.json` | 获取机器可读的接口定义 |

### 首尾帧和时间轴

先上传素材，后续只传 ID。建议图片用 PNG 或 JPEG，视频用 MP4 或 WebM，声音用 WAV 或 MP3。请传完整媒体文件，播放列表不能作为素材。API 不读取客户端指定的本地路径，也不会代为下载任意 URL。首帧和尾帧都可以单独使用。

```bash
upload() {
  api "$H3_API_URL/v1/assets" -H 'Content-Type: application/octet-stream' --data-binary "@$1" | read_id
}
first=$(upload first.png)
last=$(upload last.png)
api "$H3_API_URL/v1/videos" -H 'Content-Type: application/json' \
  -d "{\"prompt\":\"镜头缓缓推进，窗外传来鸟鸣。\",\"first_frame\":\"$first\",\"last_frame\":\"$last\"}"
```

可加入 `guides`，例如 `[{"at_seconds":2,"image":"<图片ID>"}]`。每项用 `at_seconds` 或 `frame_idx` 定位，视觉素材选 `image`、`images`、`video` 之一，可搭配 `audio`，也可仅使用声音。请提前裁切需要的媒体片段，源文件会按原始尺寸解码。

使用 `references` 会选择 Ref2VA 主干，默认 8 步。示例如下，尖括号内容替换为上传返回的 ID。

```json
{
  "prompt": "参考角色站在窗前，用参考音色轻声说话。",
  "references": {
    "images": ["<图片ID>"],
    "audios": ["<声音ID>"],
    "videos": [{"path": "<视频ID>", "audio": true}],
    "image_size": "match"
  },
  "steps": 8,
  "strategy": "fast"
}
```

### 任务参数

- 默认 FL2VA、832×480、5 秒、24 fps、4 步，种子 4106。宽高须为 16 的倍数。支持 4 或 8 步。原生帧数由 H3 自动对齐，`output_fps` 只改变导出帧率。
- `audio: false` 省去声音解码和混流，联合去噪仍会计算声音潜变量。
- `strategy` 默认 `fast`。长镜头可显式试 `stream`，仅此后端接收 `head_group`，默认 7。
- `reserve_vram` 按 GiB 计。缺省沿用 Fast 的 4.5 或 Stream 的 1.1。传 0 表示显式预留 0 GiB。
- `lora_cache_mib` 默认 0。在一次采样的多步之间缓存部分 FP16 LoRA 权重，按张量字节数限制预算。分配器开销和中间张量另计。查看 `result.weight_cache` 下的 `bytes`、`hits` 确认效果。

## RTX 4080 SUPER 对照测试

先让服务独占一张卡。下面的命令会实际生成三条有声视频。预热一次后，以相同的 Nora 条件分别测试 0 和 512 MiB LoRA 缓存。首次验证可省去自定义提示词编码。比较多轮时增大 `--runs`，脚本会轮换顺序，计算中位数。

```bash
uv run python scripts/bench_api.py --runs 1 --cache-mib 0 512
```

脚本会核对标准示例的音视频潜变量哈希。如果不匹配，请检查设备、依赖版本、权重和采样配置。基准针对 5 秒 Fast 4 步，结果不代表其他配置。可以固定缓存后单独比较 `--reserve-vram`。本分支没有 4080 SUPER 实卡跑分。

- `wall_s` 从开始处理到生成文件，不含排队。首条任务包括进程启动和模型加载。各阶段 `peak_torch_mib` 是 PyTorch 分配量，整卡峰值要单独采集。
- 同一主干、后端、预留显存配置复用进程和主模型对象。各阶段结束后释放 GPU 上的模型，主模型对象留在主机侧。上次编码输入完全相同（含种子、尺寸和素材 ID）时复用条件文件。通过 `backbone_reused`、`condition_reused` 查看是否命中。用 `--cold` 可在每条任务结束时回收进程。
- 单卡串行处理，`--queue-size` 默认 8。取消运行中的任务将结束 GPU 进程和子进程。失败或取消后下一条任务重新初始化。排队信息保存在内存，重启不会重新执行中断的任务。
- 默认输出目录为 `runs/api`。其中 `assets/` 保存上传内容，每个任务目录保存结果、日志和必要的中间文件，可能含提示词和素材信息。已完成任务重启后仍可查询。服务不自动清理历史文件，请在停服后按需清理。
