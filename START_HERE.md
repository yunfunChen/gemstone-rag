# 🚀 GemStone Expert - 快速開始指南

> **好消息**: 系統已完全實現RAG功能，可以立即回答寶石問題！

## 📋 回答您的問題

### ✅ **可以直接提問，無需上傳文檔！**

GemStone RAG系統支援兩種回答模式：

1. **📚 基於預載知識庫** - 系統已內建寶石專業知識
2. **🤖 LLM智能回答** - 基於AI預訓練知識  
3. **📄 基於上傳文檔** - 更精準的專業回答 (可選)

## 🎯 三種使用方式

### 方式1: 快速測試 (立即可用)
```bash
python quick_test.py
```
- ✅ 無需安裝額外依賴
- ✅ 立即看到系統回答寶石問題
- ✅ 驗證功能是否正常

### 方式2: 命令行聊天 (推薦)
```bash
python gemstone_chat_demo.py
```
- ✅ 互動式問答體驗
- ✅ 預載寶石知識庫
- ✅ 支援連續對話

### 方式3: Web界面 (最佳體驗)
```bash
python setup_and_run.py
```
- ✅ 自動安裝Streamlit
- ✅ 美觀的Web界面
- ✅ 文檔上傳功能
- ✅ 視覺化結果展示

## 💡 常見問題示例

您可以直接提問這些問題：

### 🔸 基礎知識
- "鑽石的硬度是多少？"
- "什麼是4C標準？"
- "紅寶石和藍寶石有什麼區別？"

### 🔸 鑑定評估  
- "如何判斷翡翠的品質？"
- "祖母綠的價值因素有哪些？"
- "什麼是鴿血紅？"

### 🔸 產地起源
- "最好的鑽石來自哪裡？"
- "緬甸翡翠有什麼特點？"
- "克什米爾藍寶石為什麼珍貴？"

## 🔧 系統狀態

✅ **LLM整合**: 完全實現，支援OpenAI和Mock模式  
✅ **向量資料庫**: ChromaDB整合完成  
✅ **文檔處理**: 支援PDF、Word、TXT等格式  
✅ **RAG檢索鏈**: 完整檢索→生成流程  
✅ **Web界面**: Streamlit應用就緒  

## 🔑 API密鑰配置 (可選)

如果您有OpenAI API密鑰，可以獲得更佳體驗：

1. 編輯 `.env` 文件
2. 設置: `OPENAI_API_KEY=your_api_key_here`
3. 重新啟動系統

**沒有API密鑰也完全沒問題！** 系統會自動使用Mock模式。

## 🆘 遇到問題？

### Streamlit未安裝
```bash
pip install streamlit
```

### 缺少其他依賴
```bash  
pip install -r requirements.txt
```

### 模組導入錯誤
確保在 `gemstone_rag` 目錄中運行腳本

## 🎉 開始使用

**最快開始方式：**
1. 打開命令提示符
2. 進入 `gemstone_rag` 目錄
3. 運行：`python gemstone_chat_demo.py`
4. 開始提問寶石問題！

**完整Web體驗：**
1. 運行：`python setup_and_run.py`
2. 等待瀏覽器自動打開
3. 開始使用Web界面！

---
💎 **GemStone Expert** - 您的專業寶石AI顧問