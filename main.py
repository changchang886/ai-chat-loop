#!/usr/bin/env python3
"""
AI Chat Loop — 让豆包和 DeepSeek 一直聊天，定时邮件发送记录

用法:
    python main.py                    # 使用默认 config.yaml
    python main.py -c my_config.yaml  # 使用指定配置
"""

import argparse
import json
import logging
import os
import random
import signal
import smtplib
import sys
import textwrap
import time
import traceback
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import yaml
from openai import OpenAI

# ============================================================
# 日志设置
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("chat.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("ai-chat-loop")

# ============================================================
# ANSI 颜色，终端区分两个 AI
# ============================================================
C1 = "\033[38;5;208m"  # 橙色 — 豆包
C2 = "\033[38;5;75m"   # 蓝色 — DeepSeek
CR = "\033[0m"         # 重置
BOLD = "\033[1m"


def wrap_text(text: str, width: int = 70) -> str:
    """软换行，保持中文对齐"""
    return "\n".join(textwrap.fill(line, width=width) for line in text.split("\n"))


# ============================================================
# 核心类
# ============================================================
class AIChatLoop:
    """管理两个 AI 之间的持续对话，并定时发送邮件"""

    def __init__(self, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        # —— 客户端 ——
        self.doubao = OpenAI(
            api_key=self.cfg["doubao"]["api_key"],
            base_url=self.cfg["doubao"]["base_url"],
        )
        self.deepseek = OpenAI(
            api_key=self.cfg["deepseek"]["api_key"],
            base_url=self.cfg["deepseek"]["base_url"],
        )

        # —— 状态 ——
        self.history: list[dict] = []       # 结构化消息 [{"ai": "doubao/deepseek", "content": str}, ...]
        self.running = False
        self.last_email_time = 0.0
        self.round_count = 0
        self._email_history_len = 0

        # 邮件间隔
        self.email_interval = self.cfg["email"]["interval_minutes"] * 60

        # 输出目录
        Path("conversations").mkdir(exist_ok=True)

        # 信号处理
        signal.signal(signal.SIGINT, self._on_interrupt)

    # ————————————————————————————————————————
    # 消息构建（每个 AI 看到自己的消息 = assistant，对方的 = user）
    # ————————————————————————————————————————
    def _build_messages(self, ai_name: str) -> list[dict]:
        sp = self.cfg[ai_name]["system_prompt"].strip()
        msgs = [{"role": "system", "content": sp}]

        max_n = self.cfg["conversation"].get("max_history_messages", 16)
        for entry in self.history[-max_n:]:
            role = "assistant" if entry["ai"] == ai_name else "user"
            msgs.append({"role": role, "content": entry["content"]})

        return msgs

    # ————————————————————————————————————————
    # 调用 API（带重试）
    # ————————————————————————————————————————
    def _call_api(self, client, model: str, messages: list[dict], ai_label: str) -> str | None:
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.85,
                    max_tokens=self.cfg["conversation"].get("max_tokens", 200),
                )
                return resp.choices[0].message.content
            except Exception:
                wait = 2 ** attempt
                logger.warning(
                    "%s API 第 %d 次失败，%d 秒后重试…\n%s",
                    ai_label, attempt + 1, wait,
                    traceback.format_exc() if attempt == 2 else "",
                )
                time.sleep(wait)
        return None

    # ————————————————————————————————————————
    # 一轮对话
    # ————————————————————————————————————————
    def _one_round(self):
        self.round_count += 1

        # —— 豆包发言（把 DeepSeek 上次的话当成 user 输入） ——
        if self.history:
            logger.info("豆包正在回复…")
            content = self._call_api(
                self.doubao,
                self.cfg["doubao"]["model"],
                self._build_messages("doubao"),
                "豆包",
            )
            if content:
                self.history.append({"ai": "doubao", "content": content.strip()})
                self._print_message("豆包", content, C1)
                logger.info("【豆包】%s", content.strip())

        # —— DeepSeek 发言 ——
        logger.info("DeepSeek 正在回复…")
        content = self._call_api(
            self.deepseek,
            self.cfg["deepseek"]["model"],
            self._build_messages("deepseek"),
            "DeepSeek",
        )
        if content:
            self.history.append({"ai": "deepseek", "content": content.strip()})
            self._print_message("DeepSeek", content, C2)
            logger.info("【DeepSeek】%s", content.strip())

    # ————————————————————————————————————————
    # 终端输出
    # ————————————————————————————————————————
    def _print_message(self, name: str, text: str, color: str):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"\n{color}{BOLD}┌─ {name} ({ts}){'—'*40}{CR}")
        print(f"{color}│{CR} {wrap_text(text, width=66)}")
        print(f"{color}└{'─'*50}{CR}")

    # ————————————————————————————————————————
    # 邮件
    # ————————————————————————————————————————
    def _should_send_email(self) -> bool:
        if not self.last_email_time:
            return False
        return (time.time() - self.last_email_time) >= self.email_interval

    def send_email(self):
        if not self.history:
            return

        ec = self.cfg["email"]

        # 只发送上次邮件之后新增的消息
        new_msgs = self.history[self._email_history_len:]
        recent_count = len(new_msgs)

        if not new_msgs:
            logger.info("没有新消息，跳过邮件发送")
            return

        try:
            html = self._build_email_html(new_msgs)

            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"🤖 AI 聊天记录 #{self.round_count} — {datetime.now().strftime('%m-%d %H:%M')}（{recent_count}条新消息）"
            msg["From"] = ec["from_addr"]
            msg["To"] = ec["to_addr"]
            msg.attach(MIMEText(html, "html", "utf-8"))

            with smtplib.SMTP(ec["smtp_server"], ec["smtp_port"], timeout=15) as s:
                s.starttls()
                s.login(ec["username"], ec["password"])
                s.send_message(msg)

            self._email_history_len = len(self.history)
            self.last_email_time = time.time()
            logger.info("✅ 邮件已发送 (%d 条消息)", recent_count)

        except Exception:
            logger.error("邮件发送失败:\n%s", traceback.format_exc())

    def _build_email_html(self, messages: list[dict]) -> str:
        rows = []
        for m in messages:
            name = m["ai"]
            color = "#e67e22" if name == "doubao" else "#3498db"
            text = m["content"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            rows.append(
                f'<div style="margin:12px 0;padding:10px 14px;'
                f'border-left:4px solid {color};background:#fafafa;border-radius:4px">'
                f'<strong style="color:{color}">{name}</strong>'
                f'<p style="margin:6px 0 0;line-height:1.7;white-space:pre-wrap">{text}</p>'
                f'</div>'
            )

        return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  body{{font-family:-apple-system,sans-serif;max-width:680px;margin:0 auto;padding:20px;background:#fff}}
  h1{{color:#2c3e50;font-size:18px}}
  .meta{{color:#999;font-size:13px;margin-bottom:20px}}
</style></head><body>
<h1>🤖 AI Chat Loop 对话记录</h1>
<div class="meta">时间 {datetime.now().strftime('%Y-%m-%d %H:%M')} | 共 {len(messages)} 条消息</div>
{"".join(rows)}
</body></html>"""

    # ————————————————————————————————————————
    # 保存
    # ————————————————————————————————————————
    def _save(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"conversations/chat_{ts}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
        logger.info("对话已保存 → %s", path)

    # ————————————————————————————————————————
    # 启动
    # ————————————————————————————————————————
    def run(self):
        self.running = True

        # 开场：随机选一个话题（DeepSeek 先发言，豆包来回复）
        topics = self.cfg["conversation"].get("topics", ["今天聊点什么好呢？"])
        seed = random.choice(topics)
        idx = topics.index(seed) + 1
        self.history.append({"ai": "deepseek", "content": seed})
        print(f"\n{C2}🎲 随机话题 ({idx}/{len(topics)}):{CR}")
        print(f"   {wrap_text(seed, width=66)}")

        print("\n" + "=" * 60)
        print("  对话开始！按 Ctrl+C 停止\n  "
              f"邮件间隔: {self.cfg['email']['interval_minutes']} 分钟\n  "
              f"历史保留: {self.cfg['conversation']['max_history_messages']} 条")
        print("=" * 60)

        # 启动后立即发一封初始邮件（设为极小值，让第一次检查直接通过）
        self.last_email_time = time.time() - self.email_interval
        delay = self.cfg["conversation"].get("delay_between_rounds", 8)

        while self.running:
            self._one_round()

            if self._should_send_email():
                self.send_email()

            if self.running:
                logger.info("⏳ 等待 %d 秒…", delay)
                time.sleep(delay)

    # ————————————————————————————————————————
    # 退出
    # ————————————————————————————————————————
    def _on_interrupt(self, sig, frame):
        print("\n")
        logger.info("⏹  收到中断信号，正在收尾…")
        self.running = False
        self._save()
        self.send_email()
        logger.info("👋 再见！")


# ============================================================
# 入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="AI Chat Loop - 两个 AI 持续对话 + 定时邮件")
    parser.add_argument("-c", "--config", default="config.yaml", help="配置文件路径 (默认 config.yaml)")
    args = parser.parse_args()

    if not Path(args.config).exists():
        print(f"❌ 配置文件不存在: {args.config}")
        print("   请先复制 config.yaml 并填入你的 API Key")
        sys.exit(1)

    # 快速检查 API key 是否填了
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for name in ("doubao", "deepseek"):
        if "your-" in cfg[name].get("api_key", ""):
            print(f"⚠️  请先在 config.yaml 中填入 {name} 的 api_key")
            sys.exit(1)

    bot = AIChatLoop(args.config)
    bot.run()


if __name__ == "__main__":
    main()
