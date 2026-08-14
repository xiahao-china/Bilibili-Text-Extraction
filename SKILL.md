---
name: "bili2text"
description: "B站视频转MP3+文字稿：yt-dlp下载、ffmpeg抽音频、faster-whisper GPU转写，输出带时间戳TXT。"
---

# bili2text — B站视频 → MP3 + 文字稿

把 B 站视频转成 MP3 音频和带时间戳的文字稿(TXT)。链路：yt-dlp 下载 → ffmpeg 抽音频(MP3 192kbps) → faster-whisper GPU 转写。

本目录即完整 skill 项目：`SKILL.md`（本文件）+ `bili2text.py`（主脚本）+ `requirements.txt` + `README.md`。

## 何时使用

- 用户给一个 B 站视频/短链(如 `https://b23.tv/xxx`、`BV1xxxxx`)，想要音频文件或文字稿
- 视频内容整理、字幕生成、口播稿提取等

## 调用方式

**本机实际位置**：`~/.openclaw/workspace/bili2text/`（venv 已建好）。在项目目录下运行：

```bash
cd ~/.openclaw/workspace/bili2text && \
.venv/bin/python bili2text.py <视频链接> [选项]
```

或 clone 到新环境后先建 venv（见 README.md「安装」），再同样调用。

**不要**重新建 venv、**不要**重新装依赖、**不要**用系统 python 跑（依赖都在 venv 里）。

### 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `-o, --outdir` | `output/`（脚本 cwd 下） | 输出目录，建议显式传 |
| `--model` | `small` | tiny/base/small/medium。**本机 2GB 显存固定用 small**，medium 会 OOM |
| `--lang` | `zh` | zh/en/ja...；留空自动检测 |
| `--device` | `cuda` | cuda/cpu；无显卡或 OOM 时 `--device cpu`（慢很多） |
| `--compute-type` | `int8` | 2GB 显存固定 int8 |
| `--no-vad` | 关 | 纯音乐/嘈杂场景必须加（否则 VAD 滤光内容输出空 TXT） |
| `--no-timestamps` | 关 | 输出纯文本不带时间戳 |
| `--quiet` | 关 | 静默模式 |

## 标准流程（claw 实操）

1. **先解析短链**（如 `https://b23.tv/qmgSS2p`）：
   ```bash
   curl -sI -o /dev/null -w '%{url_effective}\n' -L 'https://b23.tv/qmgSS2p'
   ```
   拿到真实 BV 号/标题，确认内容。
2. **跑转写**，输出到固定目录（按视频标题）：
   ```bash
   cd ~/.openclaw/workspace/bili2text && \
   .venv/bin/python bili2text.py '<链接>' -o output/<视频名>/
   ```
3. **读取结果**：`output/<视频名>/` 下有同名 `.mp3` 和 `.txt`（带时间戳 `[00:01:04] 文本`）。
4. **汇报**：给用户摘要（视频时长、文本行数、输出路径），附上 txt 关键内容；如需发文件用 `MEDIA:` 附 mp3/txt 路径。

## 环境事实（重要，别踩坑）

- **显卡**: GTX 1050 Mobile 2GB 显存 → 只跑 `small + int8`；medium 会 OOM
- **模型下载**: 脚本内置 `HF_ENDPOINT=https://hf-mirror.com` + `HF_HUB_DISABLE_XET=1`，无需代理；缓存于 `~/.cache/huggingface`
- **CUDA 库**: 脚本首次运行自动注入 pip 的 `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` 库路径并自重启，属正常现象
- **网络**: GitHub 直连超时，pypi 正常；本机有 clashdl 代理(127.0.0.1:7890)可作备用
- **登录内容**: 1080P 高码率/大会员画质需 cookie（`--cookies-from-browser` 或 `--cookies`），普通清晰度无需登录

## 已知限制（向用户说明时参考）

- **粤语/方言识别差**：small 模型同音字错误多（实测「煤頭肉」→梅头肉）。普通话口播准很多
- **优化方向**（用户暂未选）：medium 模型（2GB 显存 int8 勉强、慢一档）；FunASR paraformer-zh（中文/方言更好，需另装依赖）
- **纯音乐**：默认 VAD 会滤光 → 必须加 `--no-vad`
- 转写耗时长（GPU 上 1 分钟视频约十几秒到几十秒），长视频用 exec 后台跑 + process 轮询

## 维护

- 源码即本仓库（git，remote: `git@github.com:xiahao-china/Bilibili-Text-Extraction.git`）
- 本机 skill 默认读取位 `~/.openclaw/workspace/skills/bili2text/SKILL.md` 是指向本文件的软链接，**改内容只改本文件**，提交后即可同步
- 修改脚本后无需改本 SKILL.md，除非入口/参数变化
- 测试产物在 `output/test/`、`output/冬菇蒸肉饼/`、`output/skill-verify/`，可清理
