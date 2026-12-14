# 集成问答系统（Integrated QA System）

一个融合 **MySQL FAQ 精确问答** 与 **RAG 检索增强生成** 的智能问答系统。系统先通过 BM25 在 FAQ 库中查找高置信度答案，命中则直接返回；未命中时自动回退到 RAG 流程，经过查询分类、检索策略选择、向量混合检索、重排序后，由大模型流式生成答案。

项目提供 FastAPI HTTP/WebSocket 服务、开箱即用的 Web 页面、对话历史管理，以及文档入库、模型训练、RAG 评估等配套脚本。

---

## 目录

- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [目录结构](#目录结构)
- [技术栈](#技术栈)
- [环境准备](#环境准备)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [API 文档](#api-文档)
- [前端页面](#前端页面)
- [数据与模型](#数据与模型)
- [已知问题与注意事项](#已知问题与注意事项)
- [常见问题排查](#常见问题排查)

---

## 核心特性

- **两级问答回退**：BM25 + Redis 缓存优先命中 FAQ；置信度不足时自动走 RAG。
- **意图识别**：基于本地 BERT 二分类模型区分「通用知识」与「专业咨询」，通用问题直接交给 LLM，避免无意义的检索。
- **多检索策略**：由 LLM 自动选择直接检索、HyDE（假设答案）、子查询、回溯问题四种策略。
- **混合检索 + 重排序**：BGE-M3 同时生成稠密/稀疏向量，在 Milvus 中做加权混合检索，再用 bge-reranker-large 精排。
- **父块 / 子块分层切分**：子块负责精准召回，返回时映射回父块，兼顾召回精度与上下文完整性。
- **多轮对话**：最近 5 轮问答写入 MySQL `conversations` 表，生成答案时作为上下文传入。
- **流式输出**：WebSocket 逐 token 推送，前端呈现打字机效果。
- **多格式文档入库**：支持 TXT、Markdown、PDF、DOCX、PPT/PPTX、图片，扫描件通过 OCR 提取文字。
- **可观测与评估**：统一日志（控制台 + 文件）、健康检查接口、基于 RAGAS 的离线评估脚本。

---

## 系统架构

```mermaid
flowchart TD
    U[用户提问] --> G{问候语?}
    G -- 是 --> R1[返回预设回复]
    G -- 否 --> B[BM25 检索 FAQ<br/>softmax 阈值 0.85]
    B -- 命中 --> C1[Redis 缓存 / MySQL jpkb<br/>直接返回答案]
    B -- 未命中 --> Q[BERT 查询分类]
    Q -- 通用知识 --> L1[直接调用 LLM]
    Q -- 专业咨询 --> S[LLM 选择检索策略<br/>直接 / HyDE / 子查询 / 回溯]
    S --> M[BGE-M3 稠密 + 稀疏向量<br/>Milvus 混合检索]
    M --> RR[bge-reranker-large 重排序]
    RR --> L2[拼接上下文 + 最近 5 轮历史<br/>qwen-plus 流式生成]
    C1 --> H[(conversations 表)]
    L1 --> H
    L2 --> H
```

**一次请求的处理顺序：**

1. 命中内置问候语正则 → 直接返回固定话术，不进入检索。
2. `BM25Search.search()`：先查 Redis 缓存 `answer:{query}`；未命中则用 jieba 分词 + BM25 + softmax 归一化计算相似度。
3. 最高分 ≥ `0.85` → 从 MySQL `jpkb` 表取答案并回写 Redis，直接返回。
4. 否则进入 RAG：
   - BERT 分类器判断为「通用知识」→ 跳过检索，直接调用 LLM。
   - 判断为「专业咨询」→ LLM 选择检索策略 → 混合检索 → 重排序 → 取前 `candidate_m` 个父块作为上下文。
5. 拼装 Prompt（上下文 + 历史 + 问题 + 客服电话）调用 DashScope（OpenAI 兼容接口）流式生成。
6. 问答对写入 `conversations` 表，同一会话只保留最近 5 轮。
7. 若 BM25 判定无需 RAG 且未命中 FAQ，返回兜底话术。

---

## 目录结构

```text
integrated_qa_system/
├── app.py                          # FastAPI 服务入口（HTTP + WebSocket + 静态资源）
├── new_main.py                     # V2 集成问答系统：历史对话 + 流式输出
├── old_main.py                     # V1 集成问答系统：一次性返回完整答案
├── config.example.ini              # 配置模板（复制为 config.ini 后修改）
├── .gitignore                      # 忽略本地配置、日志与模型权重
├── requirements.txt                # 当前环境的 pip freeze（核心依赖不全，见下文）
├── base/
│   ├── __init__.py                 # 路径注入，导出 Config 与 logger
│   ├── config.py                   # INI 解析，并支持同名环境变量覆盖
│   └── logger.py                   # 控制台 + 文件双输出日志
├── mysql_qa/
│   ├── db/mysql_client.py          # MySQL 连接、jpkb 表与 FAQ 查询
│   ├── cache/redis_client.py       # 答案缓存、BM25 语料缓存
│   ├── retrieval/bm25_search.py    # BM25 检索与阈值判定
│   ├── utils/preprocess.py         # jieba 分词预处理
│   ├── data/JP学科知识问答.csv      # FAQ 数据源
│   └── main.py                     # MySQL 子系统命令行入口
├── rag_qa/
│   ├── core/
│   │   ├── document_processor.py   # 文档加载 + 父/子块分层切分
│   │   ├── vector_store.py         # BGE-M3 向量化、Milvus 混合检索、重排序
│   │   ├── rag_system.py           # RAG V1（无历史、非流式）
│   │   ├── new_rag_system.py       # RAG V2（历史对话、流式）
│   │   ├── query_classifier.py     # BERT 意图分类（通用知识 / 专业咨询）
│   │   ├── strategy_selector.py    # LLM 检索策略选择
│   │   └── prompts.py              # RAG / HyDE / 子查询 / 回溯 Prompt 模板
│   ├── edu_document_loaders/       # PDF / DOCX / PPT / 图片 OCR 加载器
│   ├── edu_text_spliter/           # 中文递归切分器、模型切分器
│   ├── classify_data/              # 分类训练数据与提示词
│   ├── rag_assessment/             # RAGAS 离线评估脚本
│   ├── data/                       # 知识库原始文档（按 <学科>_data 组织）
│   ├── models/                     # 本地模型目录（需完整保留）
│   └── main.py                     # 向量库构建 / 交互式查询入口
├── static/
│   ├── index.html                  # 当前前端页面（原生 JS + WebSocket）
│   ├── old_index.html              # 旧版页面
│   └── src/App.jsx                 # React 草稿，未接入当前后端
└── logs/app.log                    # 运行日志
```

---

## 技术栈

| 层次 | 技术 |
| --- | --- |
| Web 服务 | FastAPI、Uvicorn、WebSocket、Pydantic |
| 关键词问答 | BM25Okapi、jieba、Redis、MySQL |
| 意图识别 | Transformers + BERT 中文序列分类（本地微调） |
| 向量检索 | Milvus、BGE-M3（稠密 + 稀疏混合检索）、bge-reranker-large |
| 文档解析 | PyMuPDF、python-docx、python-pptx、RapidOCR、Unstructured |
| 文本切分 | LangChain Text Splitters（含中文递归切分） |
| 大模型 | DashScope OpenAI 兼容接口（默认 `qwen-plus`） |
| 评估 | RAGAS + Ollama / OpenAI |
| 前端 | 原生 HTML/CSS/JS、marked.js、Font Awesome |

---

## 环境准备

### 1. Python

推荐 **Python 3.10**（项目缓存文件即为 cpython-310）。建议使用虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
```

### 2. 基础设施

| 组件 | 默认地址 | 说明 |
| --- | --- | --- |
| MySQL | `localhost:3306` | 需存在数据库 `subjects_kg` |
| Redis | `localhost:6379` | 默认配置带密码 `1234`，按需修改 |
| Milvus | `localhost:19530` | 建议 Standalone 模式（Docker Compose） |

Milvus 需提前创建数据库 `itcast`（集合 `edurag_final` 会在首次运行时自动创建）：

```powershell
python -c "from pymilvus import MilvusClient; c=MilvusClient(uri='http://localhost:19530'); 'itcast' in c.list_databases() or c.create_database('itcast')"
```

MySQL 只需先建库，`jpkb` / `conversations` 表由脚本创建：

```sql
CREATE DATABASE IF NOT EXISTS subjects_kg DEFAULT CHARACTER SET utf8mb4;
```

### 3. 安装依赖

> `requirements.txt` 是作者环境的完整 `pip freeze`，**并未包含** `openai`、`fastapi`、`pymilvus`、`torch` 等核心运行依赖，直接安装无法启动服务。建议先按下面的清单安装：

```powershell
# Web 服务
pip install fastapi "uvicorn[standard]" pydantic

# MySQL / Redis / BM25
pip install pymysql pandas redis rank-bm25 jieba numpy

# 向量检索与模型推理
pip install "pymilvus[model]" FlagEmbedding sentence-transformers torch transformers scikit-learn

# 文档解析与切分
pip install langchain-core langchain-community langchain-text-splitters "unstructured[md]" markdown
pip install python-docx python-pptx pymupdf opencv-python pillow tqdm

# OCR（CPU 版；有 CUDA 可改用 rapidocr-paddle）
pip install rapidocr-onnxruntime

# 可选：RAGAS 评估
pip install ragas datasets langchain-ollama
```

> 若只使用 TXT / Markdown 建库，可暂不安装 OCR 相关依赖；但 `document_processor.py` 会导入 OCR 加载器，缺失时会直接报 `ImportError`。

### 4. 模型文件

`rag_qa/models/` 需保留以下本地模型，代码不会自动下载：

| 模型目录 | 用途 |
| --- | --- |
| `bge-m3` | 文档 / 查询向量化（稠密 + 稀疏） |
| `bge-reranker-large` | 检索结果重排序 |
| `bert-base-chinese` | BERT 基础权重 |
| `bert_query_classifier` | 意图分类微调模型 |
| `nlp_bert_document-segmentation_chinese-base` | 文档分段（可选） |

模型权重不随仓库分发。请从对应模型页面获取权重并放入上述目录；其中：

- `bge-m3` 对应 `BAAI/bge-m3`
- `bge-reranker-large` 对应 `BAAI/bge-reranker-large`
- `bert-base-chinese` 对应 `bert-base-chinese`
- `bert_query_classifier` 可使用仓库内的训练数据按本文后续步骤微调得到
- 文档分段模型可按需放置 `nlp_bert_document-segmentation_chinese-base`

---

## 快速开始

### 步骤 1：修改配置

先复制配置模板，再按本机环境修改 MySQL、Redis 和 Milvus 连接信息：

```powershell
Copy-Item config.example.ini config.ini
```

不要在 `config.ini` 中保存真实 Key。通过环境变量注入 DashScope API Key：

```powershell
$env:DASHSCOPE_API_KEY = "your-dashscope-api-key"
```

### 步骤 2：初始化 FAQ 数据

确认 MySQL 中已存在 `subjects_kg` 库，然后执行：

```powershell
python -c "from mysql_qa import MySQLClient; c = MySQLClient(); c.create_table(); c.insert_data('mysql_qa/data/JP学科知识问答.csv'); c.close()"
```

CSV 表头需为 `学科名称,问题,答案`。`insert_data()` 为追加写入，重复执行会产生重复数据。

### 步骤 3：构建向量库（首次或知识库更新后）

知识库目录按学科组织，目录名形如 `ai_data`、`java_data`：

```text
rag_qa/data/
├── ai_data/
├── java_data/
└── ...
```

```powershell
python -m rag_qa.main --data-processing --data-dir rag_qa/data
```

脚本只会处理 `[app] valid_sources` 中列出的学科（默认 `ai/java/test/ops/bigdata`）。当前仓库仅附带 `ai_data`，其余目录不存在时会跳过。

### 步骤 4：启动 Web 服务

```powershell
python app.py
```

- 前端页面：<http://localhost:8080/>
- Swagger 文档：<http://localhost:8080/docs>
- 健康检查：<http://localhost:8080/health>

可通过环境变量修改监听地址与端口：

```powershell
$env:HOST = "0.0.0.0"
$env:PORT = "8080"
python app.py
```

### 步骤 5（可选）：命令行运行

```powershell
python new_main.py     # V2：带历史对话 + 流式输出
python old_main.py     # V1：一次性返回完整答案
python -m rag_qa.main  # 纯 RAG 交互式查询
```

---

## 配置说明

配置文件：`config.ini`（解析逻辑见 `base/config.py`）。

| 节点 | 键 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `[mysql]` | `host` / `user` / `password` / `database` | `localhost` / `root` / `123456` / `subjects_kg` | FAQ 库与对话历史库 |
| `[redis]` | `host` / `port` / `password` / `db` | `localhost` / `6379` / `1234` / `0` | 答案与 BM25 语料缓存 |
| `[milvus]` | `host` / `port` / `database_name` / `collection_name` | `localhost` / `19530` / `itcast` / `edurag_final` | 向量库连接 |
| `[llm]` | `model` | `qwen-plus` | DashScope 模型名 |
| | `dashscope_api_key` | — | DashScope API Key（建议改用环境变量） |
| | `dashscope_base_url` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | OpenAI 兼容接口地址 |
| `[retrieval]` | `parent_chunk_size` | `1200` | 父块长度 |
| | `child_chunk_size` | `300` | 子块长度 |
| | `chunk_overlap` | `50` | 切分重叠长度 |
| | `retrieval_k` | `3` | 混合检索 Top-K |
| | `candidate_m` | `2` | 重排序后送入 LLM 的父块数 |
| `[app]` | `valid_sources` | `["ai","java","test","ops","bigdata"]` | 合法学科列表 |
| | `customer_service_phone` | `12345678` | 兜底回复中的客服电话 |
| `[logger]` | `log_file` | `logs/app.log` | 该项会被 `base/config.py` 强制覆盖为 `logs/app.log`，配置修改不生效 |

**支持的环境变量覆盖**（优先级高于 INI）：

```text
MYSQL_HOST  MYSQL_USER  MYSQL_PASSWORD  MYSQL_DATABASE
REDIS_HOST  REDIS_PORT  REDIS_PASSWORD  REDIS_DB
MILVUS_HOST  MILVUS_PORT  MILVUS_DATABASE_NAME  MILVUS_COLLECTION_NAME
DASHSCOPE_API_KEY
HOST  PORT
```

PowerShell 示例：

```powershell
$env:DASHSCOPE_API_KEY = "sk-xxxxxxxx"
$env:MYSQL_PASSWORD = "your-password"
python app.py
```

---

## API 文档

服务启动后可直接访问 `/docs` 查看交互式文档。所有接口均无鉴权，生产部署前请自行补充。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 返回 `static/index.html` |
| `GET` | `/static/*` | 静态资源 |
| `GET` | `/health` | 健康检查，返回 `{"status":"healthy"}` |
| `POST` | `/api/create_session` | 创建会话，返回 `session_id`（UUID） |
| `GET` | `/api/sources` | 获取合法学科列表 |
| `POST` | `/api/query` | 非流式查询（仅问候语 + MySQL FAQ） |
| `WS` | `/api/stream` | 流式查询（问候语 + MySQL + RAG） |
| `GET` | `/api/history/{session_id}` | 获取最近 5 轮对话 |
| `DELETE` | `/api/history/{session_id}` | 清空指定会话历史 |

### `POST /api/query`

请求：

```json
{
  "query": "Python 好学吗",
  "source_filter": "ai",
  "session_id": "可选，不传则服务端生成"
}
```

响应：

```json
{
  "answer": "……",
  "is_streaming": false,
  "session_id": "b4c1…",
  "processing_time": 0.083
}
```

当 FAQ 未命中、需要 RAG 时，接口不会直接生成答案，而是返回：

```json
{
  "answer": "请使用WebSocket接口获取流式响应",
  "is_streaming": true,
  "session_id": "b4c1…",
  "processing_time": 0.02
}
```

客户端应据此切换到 WebSocket 接口。

### `WS /api/stream`

连接地址：`ws://localhost:8080/api/stream`

发送：

```json
{
  "query": "AI 学科的课程内容是什么",
  "source_filter": "ai",
  "session_id": "b4c1…"
}
```

服务端依次推送：

```json
{"type": "start", "session_id": "b4c1…"}
{"type": "token", "token": "人工智能", "session_id": "b4c1…"}
{"type": "token", "token": "是……", "session_id": "b4c1…"}
{"type": "end", "is_complete": true, "session_id": "b4c1…", "processing_time": 12.34}
```

出错时推送：

```json
{"type": "error", "error": "错误信息"}
```

> WebSocket 连接建立后可以连续发送多条消息；前端每次提问会新建一个连接。

### `GET /api/history/{session_id}`

```json
{
  "session_id": "b4c1…",
  "history": [
    {"question": "什么是人工智能？", "answer": "人工智能是……"}
  ]
}
```

历史来自 MySQL `conversations` 表，按时间正序返回，最多 5 轮。

---

## 前端页面

`static/index.html` 是当前实际使用的页面，由 FastAPI 直接托管，无需构建：

- 侧边栏支持学科筛选、会话创建、历史加载与清空、深色模式。
- 提交问题后先调用 `POST /api/query`；若 `is_streaming` 为 `true`，自动改用 WebSocket 流式渲染。
- 依赖 CDN 上的 Font Awesome 与 marked.js，离线环境需自行下载或替换。

`static/old_index.html` 为旧版页面；`static/src/App.jsx` 是早期的 React 草稿，调用的是 `/query`、`/history/{id}` 等旧接口，学科列表也写死为数学/物理等，与当前后端不匹配，**未被 `index.html` 引用**，仅作留档。

---

## 数据与模型

| 路径 | 内容 |
| --- | --- |
| `mysql_qa/data/JP学科知识问答.csv` | FAQ 数据，列为 `学科名称,问题,答案` |
| `rag_qa/data/<学科>_data/` | 知识库原始文档，支持 txt / md / pdf / docx / ppt / pptx / jpg / png |
| `rag_qa/classify_data/model_generic_5000.json` | BERT 分类训练集（JSON Lines 格式，字段 `query`、`label`） |
| `rag_qa/classify_data/提示词模块.txt` | 分类任务提示词草稿 |
| `rag_qa/rag_assessment/rag_evaluate_data.json` | RAGAS 评估样本 |
| `rag_qa/models/` | 本地模型权重 |

### 重新训练意图分类模型

在项目根目录执行（训练完成后会覆盖 `rag_qa/models/bert_query_classifier`）：

```powershell
python -c "from rag_qa.core.query_classifier import QueryClassifier; QueryClassifier('rag_qa/models/bert_query_classifier').train_model('rag_qa/classify_data/model_generic_5000.json')"
```

注意两点：

- `train_model()` 的默认文件名是 `training_dataset_hybrid_5000.json`，与仓库中的 `model_generic_5000.json` 不同，必须显式传路径。
- `QueryClassifier` 的默认 `model_path` 是相对路径 `../models/bert_query_classifier`，只在 `rag_qa/core` 目录下成立；从项目根目录启动时请显式传入模型路径。

直接运行 `python rag_qa/core/query_classifier.py` 只会执行一次分类预测，不会训练。

### RAG 效果评估

```powershell
cd rag_qa/rag_assessment
python rag_as.py
```

评估使用本地 Ollama（默认 `qwen:0.5b`，地址 `http://localhost:11434`），指标为忠实度、答案相关性、上下文精确率与上下文召回率。也可改回 `langchain_openai` 的模型实现。

---

## 已知问题与注意事项

1. **本地配置不进入版本控制**
   `config.ini`、`.env`、日志与模型权重已加入 `.gitignore`。请从 `config.example.ini` 创建本地配置，并始终通过环境变量或未提交的本地配置提供密钥。

2. **模型目录需与代码结构保持一致**
   `rag_qa/core/new_rag_system.py` 会按项目目录加载 `rag_qa/models/bert-base-chinese`。如果移动模型目录，需要同步调整模型路径解析逻辑。

3. **`requirements.txt` 不完整**
   它是完整环境快照（包含 Jupyter 等无关包），但缺少 `fastapi`、`uvicorn`、`openai`、`pymilvus`、`milvus-model`、`torch`、`transformers`、`sentence-transformers`、`langchain-*`、`pymysql`、`redis`、`rank-bm25`、`jieba` 等核心依赖，请按[安装依赖](#3-安装依赖)补充。

4. **`POST /api/query` 不生成 RAG 答案**
   该接口只处理问候语和 FAQ 命中；需要 RAG 时返回 `is_streaming: true`，客户端必须改用 WebSocket。自研客户端接入时注意这一约定。

5. **Redis 缓存不会自动失效，且读写编码不一致**
   BM25 答案缓存键为 `answer:{查询原文}`，未设置 TTL；更新 FAQ 后可能出现旧答案。另外写入时使用 `json.dumps`，读取时却直接返回原字符串，缓存命中的答案可能带有多余的引号/转义符。可在更新数据后清理缓存，必要时把 `RedisClient.get_answer()` 改为 `json.loads` 解码：

   ```powershell
   python -c "from mysql_qa import RedisClient; c=RedisClient().client; [c.delete(k) for k in c.scan_iter('answer:*')]; c.delete('qa_original_questions','qa_tokenized_questions')"
   ```

   注意：Redis `DEL` 不支持通配符，因此用 `scan_iter` 逐个删除；不要用 `FLUSHDB` 误删其他业务数据。

6. **会话历史长度有限**
   每个 `session_id` 仅保留最近 5 轮问答，插入新记录时会自动删除更早的数据，因此不适合作为审计日志。

7. **CORS 配置过于宽松**
   `allow_origins=["*"]` 且 `allow_credentials=True`，生产环境应改为具体前端域名。

8. **Milvus 数据库需预建**
   `VectorStore` 直接以 `db_name=itcast` 连接，不会自动创建数据库；集合不存在时会自动建表和索引。

9. **前端草稿未维护**
   `static/src/App.jsx` 的接口路径、学科列表与后端不一致，修改前端请以 `static/index.html` 为准。

10. **许可证**
    仓库当前未附带 LICENSE 文件，如需对外分发请补充许可证声明。

---

## 常见问题排查

| 现象 | 可能原因与处理 |
| --- | --- |
| 启动报 `ModuleNotFoundError: fastapi/openai/pymilvus` | 依赖未安装，按[安装依赖](#3-安装依赖)补齐 |
| 启动时卡在加载 BGE-M3 / reranker | 模型较大，首次加载慢；确认 `rag_qa/models/` 完整，有 GPU 时自动使用 CUDA |
| `Lost connection to MySQL server during query` | 长连接被服务端回收；重启服务或调大 MySQL `wait_timeout`，也可在异常后重连 |
| Redis 报 `NOAUTH` / 密码错误 | `config.ini` 中 Redis 密码与实际不一致，无密码时留空 |
| Milvus 连接失败 | 检查 19530 端口与 `itcast` 数据库是否存在 |
| 检索结果为空 | 未执行建库步骤，或文档目录名不是 `<学科>_data` |
| 所有问题都走 RAG | FAQ 未导入、BM25 阈值 0.85 偏高，或 Redis 缓存了空语料 |
| PDF/DOCX 入库报 `ImportError` | 缺少 `pymupdf`、`python-docx`、`rapidocr-onnxruntime` 等解析依赖 |
| LLM 返回 401 / 超时 | DashScope Key 无效、额度不足或网络不通；检查 `dashscope_base_url` |
| 日志出现中文乱码 | 日志文件为 UTF-8，用支持 UTF-8 的编辑器或 `Get-Content -Encoding UTF8` 查看 |
| 分类模型报路径不存在 | 确认 `rag_qa/models/bert_query_classifier` 存在，并在项目根目录启动 |

---

> 如需接入生产环境，请完成鉴权、限流、密钥管理、CORS 收敛、日志脱敏与数据备份等改造。
