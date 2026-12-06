# voice-hub

轻量级普通话语音转文字（ASR）与多语种互译（中文 / 英语 / 日语 / 韩语）服务。内置免密钥握手防滥用协议（`VHP-v1`）与空闲模型自动卸载机制，适配低内存云主机持久化运行。

## 快速部署

```bash
curl -fsSLO https://raw.githubusercontent.com/yellowdking/voice-hub/main/docker-compose.yml
docker compose pull && docker compose up -d
docker exec voice-hub voice-hub preload
```

健康检查：`curl http://127.0.0.1:18630/health`

## 接口概览

- `GET /health`：服务探针
- `POST /v1/handshake`：`VHP-v1` 无状态票据握手
- `POST /v1/transcribe?lang=zh`：上传音频字节流（支持 `m4a/mp4`、`webm`、`ogg`、`mp3`、`wav`），返回完整文本与时间戳分段
- `POST /v1/translate`：支持 `zh`、`en`、`ja`、`ko` 互译与自动语种检测
