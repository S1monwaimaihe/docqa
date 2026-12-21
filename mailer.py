"""轻量 SMTP 邮件发送（标准库 smtplib）；未配置 SMTP 时返回 False 并记录日志。"""

from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

from config import settings

logger = logging.getLogger("docqa.mailer")


def smtp_configured() -> bool:
    return bool(settings.smtp_host and (settings.smtp_from or settings.smtp_username))


def send_email(to: str, subject: str, body: str) -> bool:
    if not settings.smtp_host or not to:
        logger.warning("SMTP 未配置或收件人为空，跳过邮件发送 subject=%s", subject)
        return False
    sender = settings.smtp_from or settings.smtp_username
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    try:
        with smtplib.SMTP(settings.smtp_host, int(settings.smtp_port), timeout=15) as client:
            if settings.smtp_starttls:
                client.starttls()
            if settings.smtp_username:
                client.login(settings.smtp_username, settings.smtp_password)
            client.send_message(msg)
        logger.info("邮件已发送 to=%s subject=%s", to, subject)
        return True
    except Exception:
        logger.warning("邮件发送失败 to=%s subject=%s", to, subject, exc_info=True)
        return False
