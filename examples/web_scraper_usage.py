#!/usr/bin/env python3
"""
Web Scraper 使用範例
展示如何使用改善後的 web_scraper.py 來獲取寶石資料
"""

import sys
import os
import logging
from pathlib import Path

# 添加 src 路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.web_scraper import EnhancedWebScraper, create_scraper_example


def setup_logging():
    """設定日誌"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('scraper_example.log', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )


def example_basic_usage():
    """基本使用範例"""
    print("=== 基本使用範例 ===")
    
    # 創建爬蟲實例
    scraper = create_scraper_example()
    
    # 單個URL爬取範例
    test_urls = [
        "https://en.wikipedia.org/wiki/Diamond",
        "https://en.wikipedia.org/wiki/Ruby"
    ]
    
    print("正在爬取測試URLs...")
    documents = scraper.scrape_multiple_urls(test_urls)
    
    print(f"成功爬取 {len(documents)} 個文檔")
    
    # 顯示第一個文檔的內容摘要
    if documents:
        doc = documents[0]
        print(f"\n文檔範例:")
        print(f"標題: {doc.metadata.get('title', '未知')}")
        print(f"來源: {doc.metadata.get('source', '未知')}")
        print(f"內容長度: {doc.metadata.get('content_length', 0)}")
        print(f"內容預覽: {doc.page_content[:200]}...")
        
        # 顯示提取的寶石資料
        gemstone_data = doc.metadata.get('gemstone_data', {})
        if gemstone_data:
            print(f"\n提取的寶石資料:")
            for key, value in gemstone_data.items():
                print(f"  {key}: {value}")


def example_comprehensive_scraping():
    """綜合爬取範例"""
    print("\n=== 綜合爬取範例 ===")
    
    # 使用自定義配置
    config = {
        "user_agent": "GemStone-Research-Bot/1.0",
        "min_delay": 1.0,
        "max_delay": 3.0,
        "max_pages": 10,  # 為了演示，限制頁面數量
        "max_retries": 2,
        "timeout": 20,
        "respect_robots": True,
        "allowed_domains": [
            "en.wikipedia.org",
            "www.gia.edu",
            "www.gemsociety.org"
        ]
    }
    
    scraper = EnhancedWebScraper(config)
    
    print("開始全面爬取寶石資料...")
    print("注意：這可能需要幾分鐘時間...")
    
    try:
        # 爬取所有來源
        documents = scraper.scrape_all_gemstone_sources()
        
        print(f"\n爬取結果:")
        print(f"總共獲取 {len(documents)} 個文檔")
        
        # 顯示統計資訊
        stats = scraper.get_scraping_stats()
        print(f"唯一URL數量: {stats['total_urls_scraped']}")
        print(f"唯一內容數量: {stats['unique_content_pieces']}")
        
        # 按來源分類顯示
        sources = {}
        for doc in documents:
            domain = doc.metadata.get('domain', '未知')
            if domain not in sources:
                sources[domain] = 0
            sources[domain] += 1
        
        print(f"\n按來源分類:")
        for domain, count in sources.items():
            print(f"  {domain}: {count} 個文檔")
        
        # 匯出資料
        output_dir = Path("data/examples")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        import time
        filename = output_dir / f"example_gemstone_data_{time.strftime('%Y%m%d_%H%M%S')}.json"
        scraper.export_data_to_json(documents, str(filename))
        
        print(f"\n資料已匯出到: {filename}")
        
    except KeyboardInterrupt:
        print("\n爬取被用戶中斷")
    except Exception as e:
        print(f"\n爬取過程中發生錯誤: {e}")
        logging.exception("Comprehensive scraping failed")


def example_custom_sources():
    """自定義來源爬取範例"""
    print("\n=== 自定義來源爬取範例 ===")
    
    scraper = create_scraper_example()
    
    # 自定義URL列表
    custom_urls = [
        "https://en.wikipedia.org/wiki/Emerald",
        "https://en.wikipedia.org/wiki/Sapphire",
        "https://en.wikipedia.org/wiki/Amethyst",
        "https://en.wikipedia.org/wiki/Jade",
    ]
    
    print(f"正在爬取 {len(custom_urls)} 個自定義URL...")
    
    documents = []
    for url in custom_urls:
        print(f"正在處理: {url}")
        doc = scraper.scrape_url_with_retry(url)
        if doc:
            documents.append(doc)
            print(f"  成功! 內容長度: {len(doc.page_content)}")
        else:
            print(f"  失敗!")
    
    print(f"\n成功爬取 {len(documents)} / {len(custom_urls)} 個URL")
    
    # 分析內容品質
    valid_docs = 0
    for doc in documents:
        content = doc.page_content
        if len(content) > 500 and any(keyword in content.lower() 
                                     for keyword in ['gemstone', 'mineral', 'crystal']):
            valid_docs += 1
    
    print(f"高質量內容文檔: {valid_docs} / {len(documents)}")


def example_error_handling():
    """錯誤處理範例"""
    print("\n=== 錯誤處理範例 ===")
    
    scraper = create_scraper_example()
    
    # 測試無效URL
    invalid_urls = [
        "https://invalid-domain-12345.com/test",
        "https://httpbin.org/status/404",  # 404錯誤
        "https://httpbin.org/delay/10",    # 超時測試
    ]
    
    print("測試錯誤處理機制...")
    
    for url in invalid_urls:
        print(f"測試URL: {url}")
        doc = scraper.scrape_url_with_retry(url)
        if doc:
            print(f"  意外成功: {doc.metadata.get('title', '無標題')}")
        else:
            print(f"  按預期失敗")
    
    print("錯誤處理測試完成")


def main():
    """主函數"""
    setup_logging()
    
    print("Web Scraper 使用範例")
    print("=" * 50)
    
    try:
        # 運行各種範例
        example_basic_usage()
        example_custom_sources() 
        example_error_handling()
        
        # 詢問是否運行全面爬取（耗時較長）
        response = input("\n是否運行全面爬取範例？(y/N): ").lower().strip()
        if response in ['y', 'yes']:
            example_comprehensive_scraping()
        else:
            print("跳過全面爬取範例")
            
    except KeyboardInterrupt:
        print("\n程序被用戶中斷")
    except Exception as e:
        print(f"\n程序執行錯誤: {e}")
        logging.exception("Main execution failed")
    
    print("\n範例執行完成!")


if __name__ == "__main__":
    main()