"""
查詢處理器模組
負責查詢預處理、清理和優化
"""

import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


logger = logging.getLogger(__name__)


@dataclass
class QueryInfo:
    """查詢信息類"""
    original_query: str
    processed_query: str
    tokens: List[str]
    intent: str
    confidence: float
    metadata: Dict[str, Any]


class QueryProcessor:
    """
    查詢處理器
    
    負責查詢文本的預處理、意圖識別和查詢優化
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化查詢處理器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 初始化NLP組件
        self._initialize_nlp_components()
        
        # 寶石相關關鍵詞和同義詞
        self._initialize_gemstone_vocabulary()
        
        # 查詢意圖分類器
        self._initialize_intent_classifier()
        
        logger.info("Query processor initialized")
    
    def _initialize_nlp_components(self) -> None:
        """初始化NLP組件"""
        try:
            # 下載必要的NLTK數據
            nltk_data = ['punkt', 'stopwords', 'averaged_perceptron_tagger']
            for data in nltk_data:
                try:
                    nltk.data.find(f'tokenizers/{data}')
                except LookupError:
                    nltk.download(data, quiet=True)
            
            # 初始化詞幹提取器
            self.stemmer = PorterStemmer()
            
            # 設置停用詞
            try:
                self.stop_words = set(stopwords.words('english'))
            except LookupError:
                nltk.download('stopwords', quiet=True)
                self.stop_words = set(stopwords.words('english'))
                
        except Exception as e:
            logger.warning(f"Failed to initialize NLP components: {e}")
            self.stemmer = None
            self.stop_words = set()
    
    def _initialize_gemstone_vocabulary(self) -> None:
        """初始化寶石相關詞彙"""
        self.gemstone_terms = {
            # 主要寶石類型
            'diamond': ['diamond', 'diamonds', '鑽石', '鑽'],
            'ruby': ['ruby', 'rubies', '紅寶石'],
            'sapphire': ['sapphire', 'sapphires', '藍寶石'],
            'emerald': ['emerald', 'emeralds', '祖母綠', '翡翠'],
            'jade': ['jade', '玉', '翡翠'],
            'pearl': ['pearl', 'pearls', '珍珠'],
            
            # 寶石特性
            'clarity': ['clarity', '淨度', '透明度'],
            'cut': ['cut', '切工', '切割'],
            'color': ['color', 'colour', '顏色', '色彩'],
            'carat': ['carat', 'carats', '克拉', '重量'],
            'hardness': ['hardness', '硬度'],
            'luster': ['luster', 'lustre', '光澤'],
            'transparency': ['transparency', '透明度'],
            
            # 評估和分級
            'grade': ['grade', 'grading', '分級', '等級'],
            'quality': ['quality', '品質', '質量'],
            'certificate': ['certificate', 'certification', '證書', '認證'],
            'appraisal': ['appraisal', '評估', '鑑定'],
            
            # 價格和投資
            'price': ['price', 'pricing', 'cost', '價格', '價位'],
            'value': ['value', 'valuation', '價值'],
            'investment': ['investment', '投資'],
            'market': ['market', '市場'],
            
            # 保養和護理
            'care': ['care', 'maintenance', '保養', '護理'],
            'cleaning': ['cleaning', 'clean', '清潔', '清洗'],
            'storage': ['storage', '存放', '保存'],
            'repair': ['repair', '修復', '維修']
        }
        
        # 創建反向索引
        self.term_to_category = {}
        for category, terms in self.gemstone_terms.items():
            for term in terms:
                self.term_to_category[term.lower()] = category
    
    def _initialize_intent_classifier(self) -> None:
        """初始化意圖分類器"""
        self.intent_patterns = {
            'identification': [
                r'what\s+is\s+this',
                r'identify\s+this',
                r'這是什麼',
                r'識別',
                r'鑑定'
            ],
            'comparison': [
                r'compare\s+.+\s+and',
                r'difference\s+between',
                r'vs\.?',
                r'比較',
                r'差別'
            ],
            'evaluation': [
                r'how\s+much\s+worth',
                r'value\s+of',
                r'appraise',
                r'價值',
                r'值多少'
            ],
            'care_instructions': [
                r'how\s+to\s+clean',
                r'care\s+for',
                r'maintain',
                r'如何保養',
                r'清潔方法'
            ],
            'buying_advice': [
                r'should\s+I\s+buy',
                r'recommend',
                r'best\s+.+\s+for',
                r'推薦',
                r'建議購買'
            ],
            'technical_specs': [
                r'specifications?',
                r'properties',
                r'characteristics',
                r'規格',
                r'特性'
            ]
        }
    
    def process(self, query: str) -> str:
        """
        處理查詢文本
        
        Args:
            query: 原始查詢文本
            
        Returns:
            str: 處理後的查詢文本
        """
        try:
            # 基礎文本清理
            cleaned_query = self._clean_text(query)
            
            # 擴展寶石術語
            expanded_query = self._expand_gemstone_terms(cleaned_query)
            
            # 查詢重寫（如果啟用）
            if self.config.get('enable_query_rewriting', True):
                rewritten_query = self._rewrite_query(expanded_query)
                return rewritten_query
            
            return expanded_query
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return query
    
    def analyze_query(self, query: str) -> QueryInfo:
        """
        分析查詢，提取詳細信息
        
        Args:
            query: 查詢文本
            
        Returns:
            QueryInfo: 查詢信息對象
        """
        try:
            # 預處理
            processed_query = self.process(query)
            
            # 分詞
            tokens = self._tokenize(processed_query)
            
            # 意圖識別
            intent, confidence = self._classify_intent(query)
            
            # 提取寶石相關實體
            entities = self._extract_gemstone_entities(query)
            
            return QueryInfo(
                original_query=query,
                processed_query=processed_query,
                tokens=tokens,
                intent=intent,
                confidence=confidence,
                metadata={
                    'entities': entities,
                    'query_length': len(query),
                    'token_count': len(tokens)
                }
            )
            
        except Exception as e:
            logger.error(f"Query analysis failed: {e}")
            return QueryInfo(
                original_query=query,
                processed_query=query,
                tokens=[],
                intent='unknown',
                confidence=0.0,
                metadata={'error': str(e)}
            )
    
    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 轉換為小寫
        text = text.lower().strip()
        
        # 移除多餘的空格
        text = re.sub(r'\s+', ' ', text)
        
        # 移除特殊字符（保留一些有意義的標點）
        text = re.sub(r'[^\w\s\-\?\!\.]', '', text)
        
        return text
    
    def _tokenize(self, text: str) -> List[str]:
        """分詞"""
        try:
            if self.stemmer:
                tokens = word_tokenize(text)
                # 移除停用詞並進行詞幹提取
                tokens = [
                    self.stemmer.stem(token) 
                    for token in tokens 
                    if token.lower() not in self.stop_words and len(token) > 2
                ]
                return tokens
            else:
                # 簡單的空格分詞
                return [word for word in text.split() if len(word) > 2]
                
        except Exception as e:
            logger.warning(f"Tokenization failed: {e}")
            return text.split()
    
    def _expand_gemstone_terms(self, query: str) -> str:
        """擴展寶石相關術語"""
        words = query.split()
        expanded_words = []
        
        for word in words:
            # 檢查是否為寶石術語
            if word.lower() in self.term_to_category:
                category = self.term_to_category[word.lower()]
                # 添加同義詞
                synonyms = self.gemstone_terms.get(category, [])
                if len(synonyms) > 1:
                    # 添加最相關的同義詞
                    for synonym in synonyms[:2]:
                        if synonym.lower() != word.lower():
                            expanded_words.append(synonym)
            
            expanded_words.append(word)
        
        return ' '.join(expanded_words)
    
    def _classify_intent(self, query: str) -> tuple[str, float]:
        """分類查詢意圖"""
        best_intent = 'general'
        best_score = 0.0
        
        query_lower = query.lower()
        
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    score = len(re.findall(pattern, query_lower))
                    if score > best_score:
                        best_intent = intent
                        best_score = score
        
        # 計算置信度
        confidence = min(best_score / len(query.split()) * 2, 1.0)
        
        return best_intent, confidence
    
    def _extract_gemstone_entities(self, query: str) -> List[Dict[str, Any]]:
        """提取寶石相關實體"""
        entities = []
        query_lower = query.lower()
        
        for category, terms in self.gemstone_terms.items():
            for term in terms:
                if term.lower() in query_lower:
                    entities.append({
                        'entity': term,
                        'category': category,
                        'start': query_lower.find(term.lower()),
                        'end': query_lower.find(term.lower()) + len(term)
                    })
        
        # 按位置排序
        entities.sort(key=lambda x: x['start'])
        return entities
    
    def _rewrite_query(self, query: str) -> str:
        """重寫查詢以提高檢索效果"""
        # 如果查詢太短，添加上下文
        if len(query.split()) < 3:
            # 檢測主要寶石類型
            for category, terms in self.gemstone_terms.items():
                for term in terms:
                    if term.lower() in query.lower():
                        if category in ['diamond', 'ruby', 'sapphire', 'emerald', 'jade']:
                            query += f" {category} gemstone properties characteristics"
                        break
        
        return query
    
    def generate_alternative_queries(self, query: str, num_alternatives: int = 3) -> List[str]:
        """
        生成替代查詢
        
        Args:
            query: 原始查詢
            num_alternatives: 生成的替代查詢數量
            
        Returns:
            List[str]: 替代查詢列表
        """
        alternatives = []
        query_info = self.analyze_query(query)
        
        # 基於意圖生成替代查詢
        intent = query_info.intent
        entities = query_info.metadata.get('entities', [])
        
        if intent == 'identification' and entities:
            for entity in entities[:num_alternatives]:
                alternatives.append(f"what are the properties of {entity['entity']}")
        
        elif intent == 'comparison' and len(entities) >= 2:
            gem1, gem2 = entities[0]['entity'], entities[1]['entity']
            alternatives.extend([
                f"difference between {gem1} and {gem2}",
                f"compare {gem1} vs {gem2} quality",
                f"{gem1} {gem2} characteristics comparison"
            ])
        
        elif intent == 'evaluation' and entities:
            for entity in entities[:num_alternatives]:
                alternatives.append(f"how to evaluate {entity['entity']} quality")
        
        # 如果生成的替代查詢不足，使用通用方法
        while len(alternatives) < num_alternatives:
            # 添加同義詞變體
            alt_query = self._create_synonym_variant(query)
            if alt_query != query and alt_query not in alternatives:
                alternatives.append(alt_query)
            else:
                break
        
        return alternatives[:num_alternatives]
    
    def _create_synonym_variant(self, query: str) -> str:
        """創建同義詞變體"""
        words = query.split()
        variant_words = []
        
        for word in words:
            # 查找同義詞
            if word.lower() in self.term_to_category:
                category = self.term_to_category[word.lower()]
                synonyms = self.gemstone_terms.get(category, [])
                # 選擇不同的同義詞
                for synonym in synonyms:
                    if synonym.lower() != word.lower():
                        variant_words.append(synonym)
                        break
                else:
                    variant_words.append(word)
            else:
                variant_words.append(word)
        
        return ' '.join(variant_words)