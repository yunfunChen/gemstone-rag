# GemStone Expert - 企業級寶石知識RAG系統

一個基於LangChain和OpenAI的企業級檢索增強生成(RAG)系統，專門提供寶石相關的知識問答服務。

## 功能特點

- 🔍 **智能檢索**: 混合檢索策略結合向量相似度和關鍵字匹配
- 🧠 **RAG架構**: 檢索增強生成，提供準確且有據可查的答案
- 📊 **企業級評估**: 全面的評估框架，包含多項性能指標
- 🎨 **直觀介面**: Streamlit構建的用戶友好介面
- 🔧 **模組化設計**: 易於擴展和維護的架構設計
- 📈 **性能監控**: 完整的評估和監控體系

## 技術棧

- **後端**: Python, LangChain, OpenAI API
- **向量資料庫**: ChromaDB
- **前端**: Streamlit
- **評估框架**: RAGAS, DeepEval
- **部署**: Docker, Docker Compose

## 專案結構

```
gemstone_rag/
├── src/
│   ├── core/                  # 核心RAG邏輯
│   │   ├── rag_engine.py
│   │   └── query_processor.py
│   ├── data/                  # 資料處理
│   │   ├── document_processor.py
│   │   └── web_scraper.py
│   ├── retrieval/             # 檢索策略
│   │   ├── vector_store.py
│   │   └── hybrid_retriever.py
│   ├── evaluation/            # 評估框架
│   │   ├── evaluator.py
│   │   └── metrics.py
│   └── ui/                    # 使用者介面
│       ├── streamlit_app.py
│       └── components.py
├── config/                    # 配置檔案
├── tests/                     # 測試
├── data/                      # 資料目錄
├── docs/                      # 文檔
└── requirements.txt
```

## 快速開始

### 環境需求

- Python 3.9+
- OpenAI API Key

### 安裝步驟

1. **克隆專案**
   ```bash
   git clone <repository-url>
   cd gemstone_rag
   ```

2. **建立虛擬環境**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **安裝依賴項**
   ```bash
   pip install -r requirements.txt
   ```

4. **設置環境變數**
   ```bash
   cp .env.example .env
   # 編輯 .env 檔案，填入您的 OpenAI API Key
   ```

5. **啟動應用**
   ```bash
   streamlit run src/ui/streamlit_app.py
   ```

### Docker 部署

```bash
# 使用 Docker Compose 快速部署
docker-compose up -d

# 或者建構自定義映像
docker build -t gemstone-rag .
docker run -p 8501:8501 gemstone-rag
```

## 使用指南

### 基本使用

1. 在瀏覽器中打開 `http://localhost:8501`
2. 上傳寶石相關文檔或使用預置資料
3. 在問答介面輸入您的問題
4. 系統將提供基於文檔的準確答案

### API 使用

```python
from src.core.rag_engine import RAGEngine

# 初始化RAG引擎
rag = RAGEngine()

# 載入文檔
rag.load_documents("data/raw/")

# 提問
response = rag.query("什麼是翡翠的分級標準？")
print(response.answer)
```

## 配置說明

### 主要配置檔案

- `config/config.yaml`: 系統主要配置
- `config/prompts.yaml`: 提示詞模板
- `.env`: 環境變數和API金鑰

### 模型配置

預設使用 OpenAI GPT-3.5-turbo，可在 `config/config.yaml` 中調整：

```yaml
llm:
  provider: "openai"
  model: "gpt-3.5-turbo"
  temperature: 0.1
  max_tokens: 1000
```

## 評估與監控

系統內建完整的評估框架：

```bash
# 執行評估
python -m src.evaluation.evaluator --config config/evaluation.yaml

# 查看評估報告
streamlit run src/evaluation/dashboard.py
```

## 測試

```bash
# 執行所有測試
pytest

# 執行特定測試模組
pytest tests/test_core.py

# 生成覆蓋率報告
pytest --cov=src --cov-report=html
```

## 開發指南

### 程式碼風格

專案使用以下工具確保程式碼品質：

```bash
# 格式化程式碼
black src/ tests/

# 檢查程式碼風格
flake8 src/ tests/

# 型別檢查
mypy src/
```

### 貢獻指南

1. Fork 本專案
2. 建立功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交變更 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 開啟 Pull Request

## 許可證

本專案採用 MIT 許可證 - 詳見 [LICENSE](LICENSE) 檔案

## 支援與聯絡

如有問題或建議，請透過以下方式聯絡：

- 提交 Issue
- 發送郵件至: [your-email@example.com]
- 查看文檔: [docs/](docs/)

## 更新日誌

查看 [CHANGELOG.md](CHANGELOG.md) 了解詳細的版本更新記錄。