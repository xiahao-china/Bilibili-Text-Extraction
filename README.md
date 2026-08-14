# bili2text

B 站视频 → MP3 音频 + 文字稿(TXT)。基于 yt-dlp + ffmpeg + faster-whisper。

## 环境要求

- Linux,Python 3.10+
- ffmpeg(`sudo apt install ffmpeg`)
- NVIDIA 显卡(可选,没有则用 `--device cpu`,速度慢很多)

## 安装

```bash
cd bili2text
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

依赖说明:ctranslate2 需要 CUDA 12 runtime 库(libcublas/cudnn),已通过
`nvidia-cublas-cu12` / `nvidia-cudnn-cu12` 随 pip 安装,脚本首次运行会自动
注入库路径并自重启,无需手动配置。

模型从 HuggingFace 下载,脚本已内置国内镜像 `hf-mirror.com` 并禁用 xet 协议,
无需代理。首次运行会自动下载所选模型(缓存于 `~/.cache/huggingface`)。

## 用法

```bash
.venv/bin/python bili2text.py <B站视频链接> [-o 输出目录] [选项]
```

输出:同名的 `.mp3` + `.txt`(带时间戳,如 `[00:01:04] 文本`)。

### 常用选项

| 选项 | 默认 | 说明 |
|---|---|---|
| `-o, --outdir` | `output/` | 输出目录 |
| `--model` | `small` | tiny / base / small / medium。2GB 显存推荐 small,int8 |
| `--lang` | `zh` | 语言代码(zh/en/ja...),留空自动检测 |
| `--device` | `cuda` | cuda / cpu |
| `--compute-type` | `int8` | int8 / float16 / float32。2GB 显存推荐 int8 |
| `--no-vad` | 开 | 关闭静音过滤(纯音乐/嘈杂场景;默认开可提速去幻觉) |
| `--no-timestamps` | 开 | 输出纯文本不带时间戳 |
| `--quiet` | 关 | 静默模式 |

### 示例

```bash
# 默认:small 模型,中文,GPU
.venv/bin/python bili2text.py https://www.bilibili.com/video/BVxxxxxxxxxx

# 快速转写(英文/短内容)
.venv/bin/python bili2text.py <链接> --model base --lang en

# 更高质量,但更慢、更吃显存
.venv/bin/python bili2text.py <链接> --model medium --compute-type float16
```

## 已知限制

- 1080P 高码率/大会员画质需要登录 cookie(yt-dlp 提示时用
  `--cookies-from-browser` 或 `--cookies` 传入),普通清晰度无需登录。
- 2GB 显存跑 medium 模型可能 OOM,若报错改用 `--model small --device cpu`。
- 纯音乐视频默认 VAD 会滤掉全部内容导致空 TXT,请加 `--no-vad`。
