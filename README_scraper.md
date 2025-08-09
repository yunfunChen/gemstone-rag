# 增強型 Web 爬蟲使用說明

## 概述

這是一個專為獲取寶石相關資料而設計的增強型網頁爬蟲，具備以下特色：

- **安全爬取**: 遵守 robots.txt，實現請求間隔和重試機制
- **多來源支持**: 支持維基百科、GIA、寶石教育網站等多個來源
- **資料品質控制**: 內容清洗、去重、結構化提取和驗證
- **智能提取**: 針對不同網站的特定資料提取策略

## 主要功能

### 1. 安全爬蟲機制
- **Robots.txt 檢查**: 自動檢查並遵守網站的 robots.txt 規則
- **請求間隔**: 隨機延遲 (1-3 秒) 模擬人類瀏覽行為
- **錯誤重試**: 指數退避重試機制，最多重試 3 次
- **請求限制**: 可配置的超時時間和並發控制

### 2. 多來源資料獲取
- **維基百科**: 寶石礦物相關詞條和列表頁面
- **GIA**: 美國寶石學院公開教育資源
- **寶石學會**: 專業寶石教育內容
- **地質網站**: 礦物和寶石相關資訊

### 3. 資料品質控制
- **內容去重**: 使用 MD5 雜湊檢測重複內容
- **內容清洗**: 移除無關標籤、整理格式
- **內容驗證**: 檢查是否包含寶石相關關鍵詞
- **結構化提取**: 提取硬度、顏色、成分等結構化資料

## 使用方式

### 基本使用

```python
from src.data.web_scraper import EnhancedWebScraper, create_scraper_example

# 使用預設配置
scraper = create_scraper_example()

# 爬取單個 URL
document = scraper.scrape_url("https://en.wikipedia.org/wiki/Diamond")

# 爬取多個 URLs
urls = [
    "https://en.wikipedia.org/wiki/Ruby",
    "https://en.wikipedia.org/wiki/Sapphire"
]
documents = scraper.scrape_multiple_urls(urls)
```

### 自定義配置

```python
config = {
    "user_agent": "MyBot/1.0",
    "min_delay": 2.0,        # 最小延遲秒數
    "max_delay": 5.0,        # 最大延遲秒數
    "max_pages": 100,        # 最大頁面數
    "max_retries": 3,        # 最大重試次數
    "timeout": 30,           # 請求超時時間
    "respect_robots": True,  # 是否遵守 robots.txt
    "allowed_domains": [     # 允許的域名列表
        "en.wikipedia.org",
        "www.gia.edu"
    ]
}

scraper = EnhancedWebScraper(config)
```

### 全面爬取

```python
# 爬取所有預定義來源的寶石資料
documents = scraper.scrape_all_gemstone_sources()

# 匯出為 JSON
scraper.export_data_to_json(documents, "gemstone_data.json")

# 查看統計資訊
stats = scraper.get_scraping_stats()
print(f"爬取了 {stats['total_urls_scraped']} 個 URL")
print(f"獲得 {stats['unique_content_pieces']} 個獨特內容")
```

## 運行範例

### 方法1: 直接運行主腳本

```bash
cd gemstone_rag
python src/data/web_scraper.py
```

### 方法2: 運行範例腳本

```bash
cd gemstone_rag
python examples/web_scraper_usage.py
```

### 方法3: 作為模組使用

```python
from src.data.web_scraper import create_scraper_example

scraper = create_scraper_example()
documents = scraper.scrape_all_gemstone_sources()
```

## 輸出格式

### 文檔結構

每個爬取的文檔包含以下資訊：

```python
Document(
    page_content="頁面的主要文字內容...",
    metadata={
        "source": "https://example.com/page",
        "title": "頁面標題",
        "scrape_date": "2024-01-01 12:00:00",
        "content_length": 1500,
        "domain": "example.com",
        "gemstone_data": {
            "hardness": "9",
            "color": "colorless, yellow, brown",
            "crystal_system": "cubic",
            "composition": "C"
        }
    }
)
```

### JSON 匯出格式

```json
[
  {
    "content": "頁面內容文字...",
    "metadata": {
      "source": "https://en.wikipedia.org/wiki/Diamond",
      "title": "Diamond - Wikipedia",
      "scrape_date": "2024-01-01 12:00:00",
      "content_length": 15000,
      "domain": "en.wikipedia.org",
      "gemstone_data": {
        "hardness": "10",
        "color": "colorless",
        "composition": "C"
      }
    }
  }
]
```

## 配置選項

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `user_agent` | "GemStone-RAG-Bot/2.0" | 用戶代理字串 |
| `min_delay` | 2.0 | 請求間最小延遲（秒） |
| `max_delay` | 5.0 | 請求間最大延遲（秒） |
| `max_pages` | 50 | 最大爬取頁面數 |
| `max_retries` | 3 | 失敗時最大重試次數 |
| `timeout` | 30 | HTTP 請求超時時間（秒） |
| `respect_robots` | True | 是否檢查並遵守 robots.txt |
| `allowed_domains` | [] | 允許爬取的域名列表（空表示不限制） |

## 注意事項

### 使用限制

1. **遵守使用條款**: 請確保遵守各網站的使用條款和 robots.txt
2. **合理使用**: 不要過於頻繁地請求，避免對網站造成負擔
3. **資料用途**: 僅用於教育和研究目的，不用於商業用途

### 最佳實踐

1. **設定合適的延遲**: 根據網站負載調整請求間隔
2. **限制爬取範圍**: 使用 `max_pages` 參數控制爬取數量
3. **處理錯誤**: 使用 try-catch 處理可能的網路錯誤
4. **定期更新**: 網站結構可能變更，定期檢查並更新提取邏輯

### 故障排除

#### 常見問題

1. **無法訪問網站**
   - 檢查網路連接
   - 確認網站是否正常運行
   - 檢查防火牆設置

2. **Robots.txt 阻擋**
   - 設置 `respect_robots: False` (不推薦)
   - 聯繫網站管理員請求許可

3. **內容提取失效**
   - 網站可能更新了結構
   - 檢查並更新 CSS 選擇器

4. **請求被限制**
   - 增加延遲時間
   - 更換 user_agent
   - 使用代理服務器

## 日誌和監控

爬蟲會生成詳細的日誌，包括：
- 成功/失敗的請求
- robots.txt 檢查結果
- 內容驗證狀態
- 錯誤和重試資訊

日誌檔案位置：
- 主腳本: `scraper.log`
- 範例腳本: `scraper_example.log`

## 開發和擴展

### 添加新的資料來源

1. 在 `gemstone_sources` 中添加新來源
2. 實現對應的 `_extract_*_data` 方法
3. 更新 `_extract_gemstone_data` 方法

### 自定義資料提取

```python
def _extract_custom_site_data(self, soup):
    data = {}
    # 實現特定網站的資料提取邏輯
    return data
```

### 擴展驗證邏輯

```python
def _validate_content(self, content):
    # 添加自定義驗證規則
    return True
```

這個增強型爬蟲為寶石知識庫提供了可靠的資料獲取基礎，支援多種來源和智能化的資料處理。