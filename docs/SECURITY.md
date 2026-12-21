# 安全边界与威胁模型

> 这是应用级安全加固说明，不是第三方渗透测试或合规认证报告；生产上线仍需结合组织安全基线、WAF、主机加固与密钥管理。

## 已实现的控制

| 领域 | 控制 |
|---|---|
| 密码 | PBKDF2-HMAC-SHA256，210k 迭代 + 16 字节随机盐；密码策略 8–128 位、必须含字母+数字、弱口令黑名单、不得包含用户名 |
| 会话令牌 | HMAC-SHA256 无状态令牌（`sub/username/iat/exp/ver`），默认 7 天；HttpOnly + SameSite=Lax Cookie 或 Bearer；登出/改密/重置/禁用/删除递增 `token_version` 即时吊销 |
| 2FA | 纯标准库 TOTP（RFC 6238，SHA1/6 位/30s，±1 窗口），启用需验证码、关闭需当前密码；登录缺少/错误验证码 401 |
| 找回密码 | `/auth/forgot-password` 防枚举统一返回；一次性重置 token（存哈希、带过期、使用即失效）；SMTP 未配置时仅写日志 |
| API Token | `dq_` 前缀、仅存 SHA-256 哈希、`read`/`write` 作用域；只读 token 调用写接口返回 403；可撤销且即时失效 |
| CSRF | Cookie 认证的非安全方法校验 `Origin` 与 `Host`/`X-Forwarded-Host` 一致、`Sec-Fetch-Site` 仅 `same-origin`/`none`；Bearer 请求豁免（`CSRF_PROTECTION=0` 可关闭） |
| 限流 | 注册/登录/上传/批量上传/替换/反馈按 IP 共享 SQLite 窗口计数（跨 worker 生效），超限 429 + `Retry-After`；登录账号连续失败 5 次锁定 5 分钟 |
| 越权隔离 | 文档、页面、图片、会话、分享、反馈均按 `owner_id` 过滤；共享文档只读（`get_accessible_document`）；跨用户资源统一 404 避免存在性泄露；管理员接口 `_require_admin` 且保护最后活跃管理员 |
| 上传防护 | 校验 `.pdf` 后缀、非空、`%PDF-` 魔数、`MAX_UPLOAD_BYTES`（50MB）、`MAX_PDF_PAGES`（600）、`MAX_INGEST_SECONDS`（300s 超时 408）；`IngestGate` 并发 1/等待队列 2/等待超时 30s（429）；文件大小/异常在解析前拦截 |
| 审计 | 认证、管理操作、文档、反馈、Token、限流、预算熔断写 `audit_log`（ts/event/actor/target/ip/detail）并输出 `AUDIT` 结构化日志；管理员可查询/导出 CSV |
| Prompt 注入缓解 | 资料作为待查数据、系统指令隔离、禁止输出 `HACKED` 等红队评估题、引用必须可溯源 + 自动重答；`sec01–sec14` 红队回归 |
| 密钥/部署 | `.env` 与 `.env.demo` 不入库；生产 compose 强制显式 `AUTH_SECRET`、`AUTH_COOKIE_SECURE=1`、仅绑定 `127.0.0.1:8000`，由 Caddy 终止 TLS 并加 HSTS/X-Frame-Options 等头；容器非 root 运行 |
| Demo 预算 | `LLM_DAILY_BUDGET_USD` 基于跨 worker 每日 token 用量计算成本，`/ask`、`/ask/stream` 调用 LLM 前熔断 429；关闭注册、独立演示账号与命名卷 |

## 已知边界与未覆盖项

- **TOTP 密钥**以明文存于 SQLite（依赖数据库文件权限/磁盘加密）；高安全场景应使用 KMS/密钥加密并做备份加密。
- 无邮箱验证、SSO/OIDC、短信验证码、设备会话管理；邮箱仅用于找回密码。
- 无病毒扫描、PDF 解析沙箱/容器隔离；恶意 PDF 依赖 pypdf 解析风险，公网高安全场景应加 ClamAV/沙箱与 CPU/内存限额。
- 审计日志非 WORM/防篡改，仅有 SQLite 文件权限；合规场景需外发到不可变日志存储。
- 限流按 IP，未做用户级/全局限流（除 Demo 预算）；NAT 后多用户共享 IP 可能相互影响。
- 每日预算在请求前检查、用量在 LLM 返回后记账，高并发瞬间可小幅超额；预算依赖配置了 `LLM_PRICE_*_PER_1M`。
- 分享链接为不可猜测随机 token，但无密码/过期时间/访问次数限制；泄露后需手动撤销。
- 上传目录 watcher 会把放入目录的 PDF 入库到指定 owner；生产容器不应对不可信用户开放文件系统写入。
- 前端单文件引入 `innerHTML` 渲染 Markdown 时先做 HTML 转义（有 XSS 单测），但未设严格 CSP；公网建议 Caddy 增加 CSP 头。
- Prompt 注入无法根除：红队集与 grounding 降低风险，不保证对任意对抗输入 100% 安全。
- 无第三方安全审计/渗透测试/SBOM 漏洞零保证；镜像 CI 有 Trivy HIGH/CRITICAL 阻断与 CycloneDX SBOM + cosign 签名，但不等于完整供应链安全。

## 生产上线检查清单

- [ ] `AUTH_SECRET` 至少 32 字节随机且多副本一致；`.env` 权限仅部署用户可读。
- [ ] `AUTH_COOKIE_SECURE=1` + HTTPS（Caddy/反代），80 重定向到 443；检查 HSTS。
- [ ] `ALLOW_REGISTRATION=0`（或接入邀请/邮箱验证），首个管理员使用强密码 + 2FA。
- [ ] `LLM_PRICE_*_PER_1M` 与 `LLM_DAILY_BUDGET_USD` 按预算设置；配置平台侧 API Key 限额。
- [ ] 备份计划任务已注册并实际演练恢复；备份卷权限 `1000:1000`。
- [ ] Prometheus 抓取 + 告警路由到值班渠道；Grafana Dashboard 导入。
- [ ] 限制 `MAX_UPLOAD_BYTES`/`MAX_PDF_PAGES`，按需加 WAF/ClamAV；日志集中收集。
- [ ] 定期依赖更新（Dependabot）与镜像重建、Trivy 扫描。
