# ADK Playground

面向 [ADK-Rust](https://github.com/zavora-ai/adk-rust)（Rust 智能体开发工具包）的示例、在线演示与文档验证仓库。

## 在线体验

探索 ADK-Rust 最快的方式——无需任何本地配置：

👉 **[playground.adk-rust.com](https://playground.adk-rust.com)**

81 个精选示例，覆盖 22 个分类：智能体、工具、思考/推理、工作流、会话、RAG、支付、多智能体系统等。支持移动端。

| | |
|---|---|
| ![编辑器](docs/screenshots/playground-editor.png) | ![输出](docs/screenshots/playground-output.png) |
| 代码编辑器，81 个示例横跨 22 个分类 | 流式输出，显示模型、Token 与费用 |
| ![跟踪](docs/screenshots/playground-trace.png) | ![明亮主题](docs/screenshots/playground-light.png) |
| 执行跟踪，LLM 用量明细 | 明亮与暗色主题支持 |

功能特性：
- 实时代码编辑器，支持语法高亮
- 智能体运行时流式输出
- 执行跟踪——完整展示智能体 → LLM → 工具调用链路
- 每次请求的 Token 用量与费用估算
- 暗色、明亮与跟随系统主题
- 思考/推理内容展示（Anthropic、DeepSeek、Gemini、OpenAI、xAI）
- TTS 与实时语音示例的音频播放
- 移动端自适应布局
- 深度链接——通过 URL 哈希分享任意示例（例如 `#quickstart`）

### 本地运行

```bash
# 构建前端
cd playground/frontend && npm install && npm run build && cd ../..

# 启动后端（提供前端服务 + 运行示例）
cd playground/backend && cargo run --release
```

然后打开 http://localhost:9876。

## 全部示例

每个示例直接链接到在线演示。点击即可打开。

### 入门指南

| 示例 | 说明 |
|------|------|
| [快速开始](https://playground.adk-rust.com/#quickstart) | 基于 Gemini 的基础 LLM 智能体——最简单的 ADK 程序 |
| [指令模板](https://playground.adk-rust.com/#template) | 使用会话状态占位符的动态指令 |
| [结构化输出](https://playground.adk-rust.com/#structured_output) | 强制输出符合 schema 的 JSON 响应 |

### 函数工具

| 示例 | 说明 |
|------|------|
| [基础函数工具](https://playground.adk-rust.com/#function_tool) | 带有类型化函数工具与 Schema 验证的智能体 |
| [多工具](https://playground.adk-rust.com/#multi_tools) | 集成天气、计算器与单位换算工具的智能体 |
| [多轮对话](https://playground.adk-rust.com/#multi_turn) | 带购物车的购物助手——工具上下文跨 3 轮对话保持 |

### 智能体

| 示例 | 说明 |
|------|------|
| [智能体即工具](https://playground.adk-rust.com/#agent_tool) | 将专业智能体封装为可调用工具，供协调智能体使用 |
| [客户服务](https://playground.adk-rust.com/#customer_service) | 账单问题 → 智能体升级 → 管理员批准——完整处理流程 |
| [LLM 条件路由](https://playground.adk-rust.com/#conditional_router) | LLM 分类查询并路由至专业智能体 |

### 回调

| 示例 | 说明 |
|------|------|
| [日志回调](https://playground.adk-rust.com/#callbacks_logging) | 在 before/after 回调中记录智能体交互 |
| [输入护栏](https://playground.adk-rust.com/#callbacks_guardrails) | 使用 before_callback 护栏阻止不当内容 |

### 工作流

| 示例 | 说明 |
|------|------|
| [顺序流水线](https://playground.adk-rust.com/#sequential) | 在多步骤流水线中串联智能体（研究 → 撰写 → 编辑） |
| [并行分析](https://playground.adk-rust.com/#parallel) | 并发运行多个智能体并合并结果 |
| [迭代循环](https://playground.adk-rust.com/#loop_workflow) | 在循环中优化内容，直到满足质量阈值 |

### 图

| 示例 | 说明 |
|------|------|
| [图流水线](https://playground.adk-rust.com/#graph_workflow) | 分析师 → 写手 → 编辑智能体构成顺序图 |
| [条件路由](https://playground.adk-rust.com/#graph_conditional) | LLM 分类器通过条件边将工单路由至专业智能体 |
| [ReAct 模式](https://playground.adk-rust.com/#react_pattern) | 在图循环中使用工具进行迭代推理 |
| [监督路由](https://playground.adk-rust.com/#supervisor_routing) | 监督智能体将任务委派给专业智能体节点 |

### 会话与状态

| 示例 | 说明 |
|------|------|
| [会话与状态](https://playground.adk-rust.com/#session_state) | 使用 Runner 和状态管理对话会话 |
| [PostgreSQL 会话](https://playground.adk-rust.com/#postgres_sessions) | 基于 PostgreSQL 的 ACID 兼容会话持久化 |
| [MongoDB 会话](https://playground.adk-rust.com/#mongodb_sessions) | 基于 MongoDB 的 Schema 灵活文档会话 |
| [Neo4j 会话](https://playground.adk-rust.com/#neo4j_sessions) | 基于 Neo4j 的图驱动会话关系 |

### 模型提供商

| 示例 | 说明 |
|------|------|
| [OpenAI](https://playground.adk-rust.com/#openai_quickstart) | Responses API——o4-mini 推理，可配置推理力度 + 工具使用 |
| [Anthropic](https://playground.adk-rust.com/#anthropic_quickstart) | Claude Sonnet 4.5，支持扩展思考（10K 预算）+ 代码审查 |
| [DeepSeek](https://playground.adk-rust.com/#deepseek_quickstart) | DeepSeek Reasoner，思维链用于数学与逻辑 |
| [Mistral](https://playground.adk-rust.com/#mistral_quickstart) | Mistral Medium——多语言翻译 + 情感分析工具 |
| [xAI (Grok)](https://playground.adk-rust.com/#xai_quickstart) | Grok-3-mini-fast 调试助手，支持工具使用 |
| [Azure AI](https://playground.adk-rust.com/#azure_ai_quickstart) | Azure AI Inference 端点——文本分类 + 摘要 |
| [AWS Bedrock](https://playground.adk-rust.com/#bedrock_quickstart) | Amazon Bedrock + Claude——通过 IAM 认证的云架构设计 |
| [OpenRouter](https://playground.adk-rust.com/#openrouter_quickstart) | 多提供商 AI 网关——200+ 模型，自动回退 |

### 音频

| 示例 | 说明 |
|------|------|
| [诗歌 → 语音](https://playground.adk-rust.com/#poem_tts) | LLM 随机创作诗歌，Gemini TTS 合成为音频 |
| [实时语音](https://playground.adk-rust.com/#realtime_audio) | OpenAI Realtime API——通过 WebSocket 将文本提示转换为富有表现力的语音音频 |
| [实时会话更新](https://playground.adk-rust.com/#realtime_session_update) | 会话中途切换角色——通用助手 → 旅行代理 |
| [实时工具](https://playground.adk-rust.com/#realtime_tools) | 语音中的函数调用——天气、计算器与时间工具 |
| [Gemini Live 工具](https://playground.adk-rust.com/#gemini_live_tools) | Gemini Live 语音智能体，集成天气 + 时间工具 |
| [Gemini Live 上下文切换](https://playground.adk-rust.com/#gemini_live_context) | 通过会话恢复实现会话中途角色切换 |

### 扩展

| 示例 | 说明 |
|------|------|
| [技能发现](https://playground.adk-rust.com/#skill_discovery) | 发现、解析、评分并将 agentskills.io 技能文件注入提示 |
| [插件系统](https://playground.adk-rust.com/#plugin_system) | 智能体生命周期钩子——消息、模型、工具与运行回调 |

### 编码

| 示例 | 说明 |
|------|------|
| [代码执行](https://playground.adk-rust.com/#code_execution) | 带真实性能力模型的类型化沙箱——策略验证与 CodeTool |
| [CLI 启动器](https://playground.adk-rust.com/#cli_launcher) | 将智能体部署为交互式 REPL 或流式 HTTP 服务器 |

### RAG

| 示例 | 说明 |
|------|------|
| [多集合 RAG](https://playground.adk-rust.com/#rag_multi_collection) | 领域隔离的知识库，支持跨集合搜索 |
| [自定义嵌入器](https://playground.adk-rust.com/#rag_custom_embedder) | 实现 EmbeddingProvider trait——TF-IDF 示例，余弦相似度 |

### 思考 / 推理

| 示例 | 说明 |
|------|------|
| [推理力度（OpenAI）](https://playground.adk-rust.com/#thinking_openai) | o4-mini——低/中/高推理力度 + 详细摘要 |
| [扩展思考（Anthropic）](https://playground.adk-rust.com/#thinking_anthropic) | Claude 的内部推理，10K Token 预算 |
| [思维链（DeepSeek）](https://playground.adk-rust.com/#thinking_deepseek) | 可见的思维链——观察模型如何思考数学问题 |
| [Grok 思考（xAI）](https://playground.adk-rust.com/#thinking_xai) | Grok-3-mini 使用工具进行费米估算思考 |
| [思考签名（Gemini）](https://playground.adk-rust.com/#thinking_gemini) | 原生思考轨迹 + 工具调用上的 thought_signature |

### 高级

| 示例 | 说明 |
|------|------|
| [工件存储](https://playground.adk-rust.com/#artifact_agent) | 带版本化文件存储的智能体——保存、加载和列出工件 |
| [长期记忆](https://playground.adk-rust.com/#memory_agent) | 跨会话记忆召回——智能体记住过往对话 |
| [高级护栏](https://playground.adk-rust.com/#guardrails_advanced) | PII 编辑、内容过滤与 GuardrailSet |
| [RBAC 访问控制](https://playground.adk-rust.com/#auth_rbac) | 基于角色的工具权限——分析师 vs 管理员访问 |

### 安全

| 示例 | 说明 |
|------|------|
| [类型化身份](https://playground.adk-rust.com/#auth_identity) | 防注入的身份系统——经验证 ID、多租户隔离 |
| [审计追踪](https://playground.adk-rust.com/#auth_audit) | 防篡改访问日志——RBAC、AuditSink、AuthMiddleware |
| [SSO 与 JWT](https://playground.adk-rust.com/#auth_sso) | 企业级身份——Google/Azure/Okta SSO、JWT 验证、OIDC |

### 内置工具

| 示例 | 说明 |
|------|------|
| [Google 搜索（Gemini）](https://playground.adk-rust.com/#builtin_gemini) | GoogleSearchTool——服务端搜索，附带基础元数据 |
| [Web 搜索（Anthropic）](https://playground.adk-rust.com/#builtin_anthropic) | 面向 Claude 的 WebSearchTool——服务端搜索，配合本地工具 |
| [Web 搜索（OpenAI）](https://playground.adk-rust.com/#builtin_openai) | OpenAIWebSearchTool——托管搜索，配合本地函数工具 |

### 支付

| 示例 | 说明 |
|------|------|
| [结账智能体](https://playground.adk-rust.com/#payments_checkout) | AI 驱动的结账生命周期——会话、履行、授权 |
| [支付护栏](https://playground.adk-rust.com/#payments_guardrails) | 金额阈值、商户白名单、卡号/PII 编辑 |
| [购物智能体](https://playground.adk-rust.com/#payments_agent) | 带结账工具的 LLM 智能体——浏览、购物车、受护栏保护的支付 |

### 竞争性

| 示例 | 说明 |
|------|------|
| [自动提供商 + 加密](https://playground.adk-rust.com/#competitive_auto_provider) | provider_from_env() 自动检测 API 密钥 + AES-256-GCM 加密会话 |
| [持久化图恢复](https://playground.adk-rust.com/#competitive_graph_resume) | MemoryCheckpointer——崩溃后从检查点恢复 |
| [工具搜索过滤](https://playground.adk-rust.com/#competitive_tool_search) | ToolSearchConfig 正则表达式——对 LLM 隐藏危险工具 |

### Anthropic 特性

| 示例 | 说明 |
|------|------|
| [提示缓存](https://playground.adk-rust.com/#anthropic_caching) | 多轮对话——创建缓存（25% 附加费）→ 缓存命中（90% 折扣） |
| [视觉智能体](https://playground.adk-rust.com/#anthropic_vision) | 图像分析——Claude 通过 URL 查看图像，生成结构化观察 |
| [结构化提取](https://playground.adk-rust.com/#anthropic_structured) | 从非结构化文本中提取类型化 JSON |
| [流式 + 工具](https://playground.adk-rust.com/#anthropic_streaming) | 实时流式输出，支持流中工具调用 |
| [Token 计数与模型](https://playground.adk-rust.com/#anthropic_token_counting) | 模型发现、预检 Token 计数、费用估算 |
| [多工具智能体](https://playground.adk-rust.com/#anthropic_multi_tool) | 旅行助手——并行工具编排 |
| [思考图](https://playground.adk-rust.com/#anthropic_thinking_graph) | StateGraph 中的扩展思考——思考者 → 摘要器流水线 |

### 动作节点

| 示例 | 说明 |
|------|------|
| [数据丰富](https://playground.adk-rust.com/#action_set_transform) | SET + TRANSFORM 动作节点预处理数据供 LLM 智能体使用 |
| [智能工单路由](https://playground.adk-rust.com/#action_switch_loop) | LLM 分类器 + SWITCH 路由 + 专业智能体 |
| [内容流水线](https://playground.adk-rust.com/#action_workflow) | SET → 研究 → TRANSFORM → 写手 → SWITCH → 编辑 |

### v0.7+ 特性

| 示例 | 说明 |
|------|------|
| [DeepSeek V4 思考](https://playground.adk-rust.com/#deepseek_v4_thinking) | ThinkingMode、ReasoningEffort——V4 Flash/Pro，可见思维链 |
| [项目级记忆](https://playground.adk-rust.com/#project_scoped_memory) | project_id 按项目隔离记忆——零跨项目泄漏 |
| [有界执行](https://playground.adk-rust.com/#bounded_execution) | RunConfig 的 history_max_events 与 max_tool_concurrency |
| [AWP 智能体发现](https://playground.adk-rust.com/#awp_discovery) | 智能体 Web 协议——能力清单、信任等级、速率限制 |
| [最小层级智能体](https://playground.adk-rust.com/#minimal_agent) | adk_rust::run() 单行调用——v0.8 最小层级使构建体积缩小 32% |

### v0.8+ 特性

| 示例 | 说明 |
|------|------|
| [Schema 规范化](https://playground.adk-rust.com/#schema_normalization) | 感知提供商的 MCP Schema 转换——Gemini、OpenAI、Anthropic 各有不同规范化方式（无需 API 密钥） |
| [ACP 服务器](https://playground.adk-rust.com/#acp_server) | 通过 Agent Client Protocol 暴露 ADK 智能体——IDE 连接（Kiro、VS Code、Claude Code） |
| [重试与反思](https://playground.adk-rust.com/#retry_reflect) | 插件使用指数退避和反思提示处理工具失败 |

## 环境变量

创建 `.env` 文件或在 shell 中设置以下变量：

```
GOOGLE_API_KEY=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
DEEPSEEK_API_KEY=...
XAI_API_KEY=...
MISTRAL_API_KEY=...
OPENROUTER_API_KEY=...
```

## 系统要求

- Rust 1.85+（2024 版）
- Node.js 18+（用于 Playground 前端）
- 所需提供商对应的 API 密钥

## 请求示例

想看到某个特定示例？请使用示例请求模板[提交 Issue](https://github.com/zavora-ai/adk-playground/issues/new?template=example_request.yml)。

## 许可证

Apache-2.0
