---
name: "bili2text"
description: "B站视频转MP3+文字稿：yt-dlp下载、ffmpeg抽音频、faster-whisper GPU转写，输出带时间戳TXT。"
---

# bili2text — B站视频 → MP3 + 文字稿 / 画面文字识别(OCR)

把 B 站视频转成 MP3 音频和带时间戳的文字稿(TXT)，或逐秒抽帧识别画面文字(字幕)，或直接下载视频封面图。
链路：yt-dlp 下载 → ffmpeg 抽音频/抽帧 → faster-whisper 语音转写 / PaddleOCR 画面识别。

**封面图能力（原生支持，零额外依赖）**：yt-dlp 原生 `writethumbnail + skip_download`，实测 B 站封面为 1600x1000 JPG，秒下；无需下载视频/音频本体。用 `--cover` 参数即可。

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
| `--model` | `small` | whisper 语音模型。**本机 2GB 显存固定用 small**，medium 会 OOM |
| `--lang` | `zh` | 语音识别语言；留空自动检测 |
| `--device` | `cuda` | cuda/cpu；无显卡或 OOM 时 `--device cpu`（慢很多） |
| `--compute-type` | `int8` | 2GB 显存固定 int8 |
| `--no-vad` | 关 | 纯音乐/嘈杂场景必须加（否则 VAD 滤光内容输出空 TXT） |
| `--no-timestamps` | 关 | 输出纯文本不带时间戳 |
| `--quiet` | 关 | 静默模式 |
| `--cover` | 关 | **只下载视频封面图**（yt-dlp 原生 writethumbnail+skip_download，不下视频/音频，秒完成） |
| `--ocr` | 关 | **画面文字识别模式**：抽帧 PaddleOCR，输出 `*_ocr.txt` |
| `--ocr-interval` | `1.0` | OCR 抽帧间隔秒数：默认 1.0（一秒一张），设 `0.5` 则每秒 2 张（卡点短视频/字幕切得快时用） |
| `--ocr-fps` | 由 interval 决定 | OCR 每秒抽几帧（旧参数，与 `--ocr-interval` 二选一；两者都设时优先 fps） |
| `--ocr-no-dedup` | 关 | OCR 不合并连续相同帧，逐秒输出 |
| `--ocr-lang` | `ch` | OCR 识别语言（ch/en 等） |
| `--ocr-model` | `mobile` | mobile(快,PP-OCRv4) / medium(准,慢,PP-OCRv6) |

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
   要画面字幕时加 `--ocr`（输出 `*_ocr.txt`，与语音稿互补）。
3. **读取结果**：`output/<视频名>/` 下有同名 `.mp3` + `.txt`（语音，带时间戳 `[00:01:04] 文本`）；`--ocr` 时另有 `*_ocr.txt`（画面文字）。
4. **汇报**：给用户摘要（视频时长、文本行数、输出路径），附上 txt 关键内容；如需发文件用 `MEDIA:` 附 mp3/txt 路径。
5. **封面图**（用户要求时）：`--cover` 只下封面（jpg），不占空间；可与转写分开跑。

> 注：`--ocr` 模式下载的是完整视频（不转音频），文件较大；语音模式只留 MP3。

## 环境事实（重要，别踩坑）

- **显卡**: GTX 1050 Mobile 2GB 显存 → 语音只跑 `small + int8`；medium 会 OOM；**OCR 走 CPU**（本机 paddle 为 CPU 版）
- **模型下载**: 语音模型脚本内置 `HF_ENDPOINT=https://hf-mirror.com` + `HF_HUB_DISABLE_XET=1`；OCR 模型自动下载到 `~/.paddlex/official_models/`，均无需代理
- **CUDA 库**: 语音脚本首次运行自动注入 pip 的 `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` 库路径并自重启，属正常现象
- **⚠️ paddle oneDNN bug**: paddle 3.3 的 mkldnn 路径会崩(`ConvertPirAttribute2RuntimeAttribute not support`)，脚本已用 `enable_mkldnn=False` 绕开；若重装 paddle 后报此错，检查该参数是否还在
- **网络**: GitHub 直连超时，pypi 正常；本机有 clashdl 代理(127.0.0.1:7890)可作备用
- **登录内容**: 1080P 高码率/大会员画质需 cookie（`--cookies-from-browser` 或 `--cookies`），普通清晰度无需登录
- **OCR 性能**: CPU 上 mobile 约 2-4s/帧、medium 约 15-20s/帧；1 分钟视频 mobile 约 2-3 分钟

## 已知限制（向用户说明时参考）

- **粤语/方言识别差**：语音 small 模型同音字错误多（实测「煤頭肉」→梅头肉）。普通话口播准很多；**画面字幕 OCR 通常比粤语语音转写更准**（实测同一视频 OCR 识别「梅头肉」正确）
- **OCR 噪音**：画面水印/角标会被识别（已过滤 bilibili 角标变体），up 主 ID、装饰单字（草/福/?）等会残留，属正常
- **优化方向**（用户暂未选）：语音 medium 模型（2GB 显存 int8 勉强、慢一档）；FunASR paraformer-zh（中文/方言更好，需另装依赖）
- **纯音乐**：语音默认 VAD 会滤光 → 必须加 `--no-vad`
- 语音转写耗时长（GPU 上 1 分钟视频约十几秒到几十秒）；OCR 长视频用 exec 后台跑 + process 轮询

## 维护

- 源码即本仓库（git，remote: `git@github.com:xiahao-china/Bilibili-Text-Extraction.git`）
- 本机 skill 默认读取位 `~/.openclaw/workspace/skills/bili2text/SKILL.md` 是指向本文件的软链接，**改内容只改本文件**，提交后即可同步
- 修改脚本后无需改本 SKILL.md，除非入口/参数变化
- 测试产物在 `output/test/`、`output/冬菇蒸肉饼/`、`output/skill-verify/`，可清理
