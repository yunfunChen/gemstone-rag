"""
Web爬蟲模組
用於從網頁抓取寶石相關資訊
"""

import logging
from typing import List, Dict, Any, Optional, Set
import time
import requests
from bs4 import BeautifulSoup
from langchain.schema import Document
import hashlib
import re
import json
from urllib.parse import urljoin, urlparse, urlunparse, parse_qs
from urllib.robotparser import RobotFileParser
from dataclasses import dataclass
import random


logger = logging.getLogger(__name__)


@dataclass
class GemstonData:
    """寶石資料結構"""
    name: str
    hardness: Optional[str] = None
    color: Optional[str] = None
    crystal_system: Optional[str] = None
    composition: Optional[str] = None
    origin: Optional[str] = None
    description: Optional[str] = None
    properties: Optional[Dict[str, Any]] = None
    source_url: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典"""
        return {
            k: v for k, v in self.__dict__.items() 
            if v is not None
        }


# 向後相容性 - 保留舊的類名
WebScraper = None  # 將在檔案末尾設定


class EnhancedWebScraper:
    """增強型Web爬蟲類 - 支持多來源寶石資料抓取"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化爬蟲
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 爬蟲配置
        self.user_agent = self.config.get("user_agent", "GemStone-RAG-Bot/1.0")
        self.min_delay = self.config.get("min_delay", 1.0)
        self.max_delay = self.config.get("max_delay", 3.0)
        self.max_pages = self.config.get("max_pages", 100)
        self.allowed_domains = self.config.get("allowed_domains", [])
        self.max_retries = self.config.get("max_retries", 3)
        self.timeout = self.config.get("timeout", 30)
        self.respect_robots = self.config.get("respect_robots", True)
        
        # 設置請求頭
        self.headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }
        
        # 資料品質控制
        self.scraped_urls: Set[str] = set()
        self.content_hashes: Set[str] = set()
        self.robots_cache: Dict[str, RobotFileParser] = {}
        
        # 預定義的寶石來源
        self.gemstone_sources = {
            'wikipedia': {
                'base_url': 'https://en.wikipedia.org',
                'search_patterns': [
                    '/wiki/List_of_minerals',
                    '/wiki/Gemstone',
                    '/wiki/Precious_stone'
                ]
            },
            'gia': {
                'base_url': 'https://www.gia.edu',
                'search_patterns': [
                    '/gem-encyclopedia'
                ]
            },
            'gemological': {
                'base_url': 'https://www.gemsociety.org',
                'search_patterns': [
                    '/article/'
                ]
            }
        }
        
        logger.info("Enhanced web scraper initialized")
    
    def can_fetch(self, url: str) -> bool:
        """
        檢查是否可以爬取指定 URL
        
        Args:
            url: 目標 URL
            
        Returns:
            bool: 是否允許爬取
        """
        if not self.respect_robots:
            return True
            
        try:
            parsed_url = urlparse(url)
            base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
            
            if base_url not in self.robots_cache:
                robots_url = urljoin(base_url, '/robots.txt')
                rp = RobotFileParser()
                rp.set_url(robots_url)
                try:
                    rp.read()
                    self.robots_cache[base_url] = rp
                except Exception as e:
                    logger.warning(f"Failed to read robots.txt from {robots_url}: {e}")
                    # 如果無法讀取 robots.txt，假設允許爬取
                    return True
            
            rp = self.robots_cache[base_url]
            return rp.can_fetch(self.user_agent, url)
            
        except Exception as e:
            logger.warning(f"Error checking robots.txt for {url}: {e}")
            return True
    
    def _generate_content_hash(self, content: str) -> str:
        """生成內容雜湊值"""
        return hashlib.md5(content.encode('utf-8')).hexdigest()
    
    def _is_duplicate_content(self, content: str) -> bool:
        """檢查是否為重複內容"""
        content_hash = self._generate_content_hash(content)
        if content_hash in self.content_hashes:
            return True
        self.content_hashes.add(content_hash)
        return False
    
    def _random_delay(self) -> None:
        """隨機延遲以模擬人類行為"""
        delay = random.uniform(self.min_delay, self.max_delay)
        time.sleep(delay)
    
    def scrape_url_with_retry(self, url: str) -> Optional[Document]:
        """
        帶重試機制的URL抓取
        
        Args:
            url: 目標URL
            
        Returns:
            Optional[Document]: 抓取的文檔，如果失敗則返回None
        """
        for attempt in range(self.max_retries):
            try:
                document = self.scrape_url(url)
                if document:
                    return document
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed for {url}: {e}")
                if attempt < self.max_retries - 1:
                    # 指數式退避
                    backoff_delay = (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(backoff_delay)
        
        logger.error(f"All {self.max_retries} attempts failed for {url}")
        return None
    
    def scrape_url(self, url: str) -> Optional[Document]:
        """
        抓取單個URL的內容
        
        Args:
            url: 目標URL
            
        Returns:
            Optional[Document]: 抓取的文檔，如果失敗則返回None
        """
        try:
            # 檢查是否已經抓取過
            if url in self.scraped_urls:
                logger.info(f"URL already scraped: {url}")
                return None
            
            # 檢查 robots.txt
            if not self.can_fetch(url):
                logger.warning(f"Robots.txt disallows fetching: {url}")
                return None
            
            # 檢查域名白名單
            if self.allowed_domains:
                domain = self._extract_domain(url)
                if domain not in self.allowed_domains:
                    logger.warning(f"Domain not allowed: {domain}")
                    return None
            
            # 發送請求
            response = requests.get(
                url, 
                headers=self.headers, 
                timeout=self.timeout,
                allow_redirects=True
            )
            response.raise_for_status()
            
            # 解析HTML
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 提取內容
            content = self._extract_content(soup)
            
            if not content.strip():
                logger.warning(f"No content extracted from {url}")
                return None
            
            # 檢查重複內容
            if self._is_duplicate_content(content):
                logger.info(f"Duplicate content detected for: {url}")
                return None
            
            # 清洗內容
            cleaned_content = self._clean_content(content)
            
            # 驗證內容品質
            if not self._validate_content(cleaned_content):
                logger.warning(f"Content validation failed for: {url}")
                return None
            
            # 記錄已抓取的URL
            self.scraped_urls.add(url)
            
            # 創建文檔
            document = Document(
                page_content=cleaned_content,
                metadata={
                    "source": url,
                    "title": self._extract_title(soup),
                    "scrape_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "content_length": len(cleaned_content),
                    "domain": self._extract_domain(url),
                    "gemstone_data": self._extract_gemstone_data(soup, url)
                }
            )
            
            logger.info(f"Successfully scraped: {url}")
            return document
            
        except requests.RequestException as e:
            logger.error(f"Request failed for {url}: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to scrape {url}: {e}")
            return None
    
    def _extract_domain(self, url: str) -> str:
        """提取域名"""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        return parsed.netloc
    
    def _clean_content(self, content: str) -> str:
        """清洗內容"""
        # 移除多餘的空白字元
        content = re.sub(r'\s+', ' ', content)
        
        # 移除特殊字元
        content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', content)
        
        # 整理段落
        lines = [line.strip() for line in content.split('\n')]
        lines = [line for line in lines if line and len(line) > 10]  # 過濾太短的行
        
        return '\n'.join(lines)
    
    def _validate_content(self, content: str) -> bool:
        """驗證內容品質"""
        if not content or len(content.strip()) < 100:
            return False
        
        # 檢查是否包含寶石相關關鍵詞
        gemstone_keywords = [
            'gemstone', 'gem', 'mineral', 'crystal', 'jewelry', 'jewellery',
            'hardness', 'mohs', 'carat', 'facet', 'precious', 'semi-precious',
            '寶石', '石頭', '水晶', '翡翠', '鑽石', '红寶石', 
            '藍寶石', '綠寶石', '珍珠', '瑪瑙'
        ]
        
        content_lower = content.lower()
        keyword_count = sum(1 for keyword in gemstone_keywords if keyword in content_lower)
        
        return keyword_count >= 2
    
    def _extract_content(self, soup: BeautifulSoup) -> str:
        """提取頁面主要內容"""
        # 移除不需要的標籤
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "button"]):
            tag.decompose()
        
        # 嘗試找到主要內容區域
        main_content = None
        
        # 常見的主要內容選擇器
        content_selectors = [
            "main",
            "article", 
            ".content",
            ".main-content",
            "#content",
            ".post-content",
            ".entry-content",
            ".mw-parser-output",  # Wikipedia
            ".gem-article",      # GIA
            ".article-body"      # 其他新聞網站
        ]
        
        for selector in content_selectors:
            element = soup.select_one(selector)
            if element:
                main_content = element
                break
        
        # 如果沒有找到特定的內容區域，使用body
        if not main_content:
            main_content = soup.find("body")
        
        if not main_content:
            return ""
        
        # 提取文本並清理
        text = main_content.get_text(separator="\n", strip=True)
        
        # 清理多餘的空白行
        lines = [line.strip() for line in text.split("\n")]
        lines = [line for line in lines if line]
        
        return "\n".join(lines)
    
    def _extract_gemstone_data(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """提取結構化寶石資料"""
        gemstone_data = {}
        
        try:
            # 根據不同網站提取特定資料
            if 'wikipedia.org' in url:
                gemstone_data.update(self._extract_wikipedia_data(soup))
            elif 'gia.edu' in url:
                gemstone_data.update(self._extract_gia_data(soup))
            elif 'gemsociety.org' in url:
                gemstone_data.update(self._extract_gemsociety_data(soup))
            
            # 通用資料提取
            gemstone_data.update(self._extract_general_gemstone_data(soup))
            
        except Exception as e:
            logger.warning(f"Failed to extract gemstone data from {url}: {e}")
        
        return gemstone_data
    
    def _extract_wikipedia_data(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """提取維基百科寶石資料"""
        data = {}
        
        # 嘗試找到資訊盒
        infobox = soup.find('table', {'class': 'infobox'})
        if infobox:
            rows = infobox.find_all('tr')
            for row in rows:
                cells = row.find_all(['th', 'td'])
                if len(cells) == 2:
                    key = cells[0].get_text(strip=True).lower()
                    value = cells[1].get_text(strip=True)
                    
                    # 映射常見屬性
                    if 'hardness' in key or 'mohs' in key:
                        data['hardness'] = value
                    elif 'color' in key or 'colour' in key:
                        data['color'] = value
                    elif 'crystal system' in key:
                        data['crystal_system'] = value
                    elif 'composition' in key or 'formula' in key:
                        data['composition'] = value
        
        return data
    
    def _extract_gia_data(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """提取GIA資料"""
        data = {}
        
        # GIA網站的特定結構
        gem_specs = soup.find('div', {'class': 'gem-specifications'})
        if gem_specs:
            specs = gem_specs.find_all('div', {'class': 'spec-item'})
            for spec in specs:
                label = spec.find('span', {'class': 'spec-label'})
                value = spec.find('span', {'class': 'spec-value'})
                if label and value:
                    key = label.get_text(strip=True).lower()
                    val = value.get_text(strip=True)
                    
                    if 'hardness' in key:
                        data['hardness'] = val
                    elif 'refractive' in key:
                        data['refractive_index'] = val
                    elif 'specific gravity' in key:
                        data['specific_gravity'] = val
        
        return data
    
    def _extract_gemsociety_data(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """提取寶石學會資料"""
        data = {}
        
        # 尋找寶石屬性表
        properties_table = soup.find('table', string=re.compile(r'properties|characteristics', re.I))
        if properties_table:
            rows = properties_table.find_all('tr')
            for row in rows:
                cells = row.find_all(['td', 'th'])
                if len(cells) >= 2:
                    key = cells[0].get_text(strip=True).lower()
                    value = cells[1].get_text(strip=True)
                    
                    if any(prop in key for prop in ['hardness', 'mohs']):
                        data['hardness'] = value
                    elif 'color' in key:
                        data['color'] = value
        
        return data
    
    def _extract_general_gemstone_data(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """提取通用寶石資料"""
        data = {}
        text = soup.get_text().lower()
        
        # 使用正則表示式提取硬度資訊
        hardness_pattern = r'(?:hardness|mohs)[:\s]*([\d\.\-\s]+)(?:on|mohs|scale)?'
        hardness_match = re.search(hardness_pattern, text)
        if hardness_match:
            data['hardness'] = hardness_match.group(1).strip()
        
        # 提取顏色資訊
        color_pattern = r'(?:color|colour)[:\s]*([a-zA-Z\s,]+)(?:\.|;|,|\n)'
        color_match = re.search(color_pattern, text)
        if color_match:
            colors = color_match.group(1).strip()
            if len(colors) < 100:  # 避免過長的描述
                data['color'] = colors
        
        return data
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """提取頁面標題"""
        title_tag = soup.find("title")
        if title_tag:
            title = title_tag.get_text(strip=True)
            # 清理標題，移除網站名稱
            title = re.sub(r'\s*[-|]\s*[^-|]*$', '', title)
            return title
        
        # 嘗試h1標籤
        h1_tag = soup.find("h1")
        if h1_tag:
            return h1_tag.get_text(strip=True)
        
        return "未知標題"
    
    def scrape_multiple_urls(self, urls: List[str]) -> List[Document]:
        """
        抓取多個URL
        
        Args:
            urls: URL列表
            
        Returns:
            List[Document]: 成功抓取的文檔列表
        """
        documents = []
        
        for i, url in enumerate(urls[:self.max_pages]):
            if i > 0:
                self._random_delay()  # 隨機延遲
            
            document = self.scrape_url_with_retry(url)
            if document:
                documents.append(document)
            
            logger.info(f"Progress: {i+1}/{min(len(urls), self.max_pages)}")
        
        logger.info(f"Scraped {len(documents)} documents from {len(urls)} URLs")
        return documents
    
    def scrape_wikipedia_gemstones(self) -> List[Document]:
        """抓取維基百科寶石資料"""
        logger.info("Starting Wikipedia gemstone scraping")
        
        base_urls = [
            "https://en.wikipedia.org/wiki/List_of_minerals",
            "https://en.wikipedia.org/wiki/Gemstone",
            "https://en.wikipedia.org/wiki/Precious_stone",
            "https://en.wikipedia.org/wiki/Semi-precious_stone",
            "https://en.wikipedia.org/wiki/Diamond",
            "https://en.wikipedia.org/wiki/Ruby",
            "https://en.wikipedia.org/wiki/Sapphire",
            "https://en.wikipedia.org/wiki/Emerald",
            "https://en.wikipedia.org/wiki/Amethyst",
            "https://en.wikipedia.org/wiki/Quartz",
            "https://en.wikipedia.org/wiki/Jade",
            "https://en.wikipedia.org/wiki/Turquoise",
            "https://en.wikipedia.org/wiki/Opal",
            "https://en.wikipedia.org/wiki/Garnet",
            "https://en.wikipedia.org/wiki/Topaz",
        ]
        
        # 获取相關連结
        all_urls = set(base_urls)
        
        try:
            # 先抓取列表頁面以獲取更多連结
            list_response = requests.get(
                "https://en.wikipedia.org/wiki/List_of_minerals", 
                headers=self.headers,
                timeout=self.timeout
            )
            if list_response.status_code == 200:
                soup = BeautifulSoup(list_response.text, 'html.parser')
                links = soup.find_all('a', href=re.compile(r'/wiki/[A-Z][a-z]+(?:_[a-z]+)*$'))
                
                for link in links[:50]:  # 限制數量
                    href = link.get('href')
                    if href:
                        full_url = urljoin("https://en.wikipedia.org", href)
                        all_urls.add(full_url)
        
        except Exception as e:
            logger.warning(f"Failed to get additional Wikipedia links: {e}")
        
        return self.scrape_multiple_urls(list(all_urls))
    
    def scrape_gia_gemstones(self) -> List[Document]:
        """抓取GIA寶石資料"""
        logger.info("Starting GIA gemstone scraping")
        
        # GIA公開資訊頁面
        gia_urls = [
            "https://www.gia.edu/gems-gemology/what-is-gemstone",
            "https://www.gia.edu/birthstones",
            "https://www.gia.edu/diamond",
            "https://www.gia.edu/colored-stones",
            "https://www.gia.edu/pearl",
        ]
        
        # 嘗試獲取更多 GIA 鏈結
        try:
            for base_url in gia_urls[:2]:  # 只檢查前兩個
                response = requests.get(base_url, headers=self.headers, timeout=self.timeout)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')
                    # 尋找寶石相關連结
                    gem_links = soup.find_all('a', href=re.compile(r'/(gem|diamond|birthstone|colored-stone)'))
                    
                    for link in gem_links[:10]:  # 限制數量
                        href = link.get('href')
                        if href and href.startswith('/'):
                            full_url = urljoin("https://www.gia.edu", href)
                            gia_urls.append(full_url)
        
        except Exception as e:
            logger.warning(f"Failed to get additional GIA links: {e}")
        
        return self.scrape_multiple_urls(list(set(gia_urls)))
    
    def scrape_gemstone_education_sites(self) -> List[Document]:
        """抓取寶石教育網站"""
        logger.info("Starting gemstone education sites scraping")
        
        education_urls = [
            # 寶石學會
            "https://www.gemsociety.org/article/what-is-a-gemstone/",
            "https://www.gemsociety.org/article/gemstone-hardness-mohs-scale/",
            "https://www.gemsociety.org/article/precious-vs-semi-precious/",
            
            # 其他教育資源
            "https://geology.com/minerals/",
            "https://geology.com/gemstones/",
        ]
        
        # 嘗試獲取更多教育鏈結
        try:
            for base_url in education_urls[:2]:
                response = requests.get(base_url, headers=self.headers, timeout=self.timeout)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')
                    article_links = soup.find_all('a', href=re.compile(r'/article/'))
                    
                    for link in article_links[:15]:
                        href = link.get('href')
                        if href:
                            if href.startswith('/'):
                                full_url = urljoin(base_url, href)
                                education_urls.append(full_url)
                            elif href.startswith('http'):
                                education_urls.append(href)
        
        except Exception as e:
            logger.warning(f"Failed to get additional education links: {e}")
        
        return self.scrape_multiple_urls(list(set(education_urls)))
    
    def scrape_all_gemstone_sources(self) -> List[Document]:
        """抓取所有寶石來源的資料"""
        logger.info("Starting comprehensive gemstone data scraping")
        
        all_documents = []
        
        # 抓取維基百科
        try:
            wiki_docs = self.scrape_wikipedia_gemstones()
            all_documents.extend(wiki_docs)
            logger.info(f"Scraped {len(wiki_docs)} documents from Wikipedia")
        except Exception as e:
            logger.error(f"Wikipedia scraping failed: {e}")
        
        # 隨機延遲
        self._random_delay()
        
        # 抓取GIA
        try:
            gia_docs = self.scrape_gia_gemstones()
            all_documents.extend(gia_docs)
            logger.info(f"Scraped {len(gia_docs)} documents from GIA")
        except Exception as e:
            logger.error(f"GIA scraping failed: {e}")
        
        # 隨機延遲
        self._random_delay()
        
        # 抓取教育網站
        try:
            edu_docs = self.scrape_gemstone_education_sites()
            all_documents.extend(edu_docs)
            logger.info(f"Scraped {len(edu_docs)} documents from education sites")
        except Exception as e:
            logger.error(f"Education sites scraping failed: {e}")
        
        logger.info(f"Total scraped documents: {len(all_documents)}")
        return all_documents
    
    def export_data_to_json(self, documents: List[Document], filename: str) -> None:
        """匯出資料到JSON檔案"""
        data = []
        for doc in documents:
            doc_data = {
                'content': doc.page_content,
                'metadata': doc.metadata
            }
            data.append(doc_data)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Exported {len(documents)} documents to {filename}")
    
    def get_scraping_stats(self) -> Dict[str, Any]:
        """獲取爬取統計資訊"""
        return {
            'total_urls_scraped': len(self.scraped_urls),
            'unique_content_pieces': len(self.content_hashes),
            'robots_cache_size': len(self.robots_cache),
            'scraped_urls': list(self.scraped_urls)
        }


# 向後相容性
WebScraper = EnhancedWebScraper


def create_scraper_example():
    """創建使用範例"""
    # 配置爬蟲
    config = {
        "user_agent": "GemStone-RAG-Bot/2.0",
        "min_delay": 2.0,
        "max_delay": 5.0,
        "max_pages": 50,
        "max_retries": 3,
        "timeout": 30,
        "respect_robots": True,
        "allowed_domains": [
            "en.wikipedia.org",
            "www.gia.edu", 
            "www.gemsociety.org",
            "geology.com"
        ]
    }
    
    scraper = EnhancedWebScraper(config)
    return scraper


if __name__ == "__main__":
    # 使用範例
    import sys
    import os
    
    # 設定日誌
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('scraper.log', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # 創建爬蟲實例
    scraper = create_scraper_example()
    
    try:
        # 抓取所有來源的寶石資料
        print("開始爬取寶石資料...")
        documents = scraper.scrape_all_gemstone_sources()
        
        # 匯出資料
        output_dir = "data/scraped"
        os.makedirs(output_dir, exist_ok=True)
        
        scraper.export_data_to_json(
            documents, 
            f"{output_dir}/gemstone_data_{time.strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        # 顯示統計資訊
        stats = scraper.get_scraping_stats()
        print(f"爬取完成!")
        print(f"總共抓取 {stats['total_urls_scraped']} 個 URL")
        print(f"獨特內容數量: {stats['unique_content_pieces']}")
        print(f"成功處理文檔數量: {len(documents)}")
        
    except KeyboardInterrupt:
        print("爬取被中斷")
    except Exception as e:
        print(f"爬取過程中發生錯誤: {e}")
        logger.exception("Scraping failed")