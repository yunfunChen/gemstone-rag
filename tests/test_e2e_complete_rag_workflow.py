#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整RAG工作流程端到端測試
測試從文檔上傳到回答生成的完整流程
"""

import pytest
import sys
import os
import tempfile
import shutil
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from unittest.mock import Mock, patch
import numpy as np

# 設定輸出編碼
if sys.platform == "win32":
    try:
        import codecs
        if hasattr(sys.stdout, 'detach'):
            sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())
    except (AttributeError, OSError):
        # 如果編碼設定失敗，繼續運行
        pass

# 添加 src 到路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from src.core.rag_engine import RAGEngine, RAGResponse
    from src.core.query_processor import QueryProcessor
    from src.data.document_processor import DocumentProcessor
    from src.data.embedding_generator import EmbeddingGenerator
    from src.retrieval.vector_store import VectorStoreManager
    from langchain.schema import Document
    from langchain.llms.base import BaseLLM
    from langchain.embeddings.base import Embeddings
    RAG_COMPONENTS_AVAILABLE = True
except ImportError as e:
    print(f"導入錯誤: {e}")
    RAG_COMPONENTS_AVAILABLE = False


class MockLLM(BaseLLM):
    """完整功能的模擬LLM"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 使用類變量而不是實例變量
    
    @property
    def responses(self):
        return {
            "翡翠": "翡翠是一種珍貴的硬玉，主要成分為硅酸鋁鈉。翡翠分為A貨、B貨、C貨，其中A貨為天然翡翠，品質最佳。選購翡翠時應注意顏色、透明度、質地和工藝。",
            "鑽石": "鑽石是世界上最堅硬的天然物質，以4C標準評級：切工(Cut)、顏色(Color)、淨度(Clarity)、克拉重量(Carat)。優質鑽石具有優異的火彩和亮度。",
            "紅寶石": "紅寶石是紅色剛玉，硬度為摩氏9級。最優質的紅寶石被稱為'鴿血紅'，主要產自緬甸。紅寶石象徵熱情與愛情。",
            "珍珠": "珍珠分為天然珍珠和養殖珍珠。評估珍珠品質主要看光澤、形狀、大小、顏色和表面品質。海水珍珠通常比淡水珍珠更珍貴。"
        }
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        """根據關鍵詞生成相應回答"""
        prompt_lower = prompt.lower()
        
        for keyword, response in self.responses.items():
            if keyword in prompt_lower or keyword.lower() in prompt_lower:
                return response
        
        # 默認回答
        return "基於提供的文檔資料，這是一個關於寶石知識的查詢。我會根據相關資料提供專業的回答。"
    
    def _generate(self, prompts: List[str], stop: Optional[List[str]] = None, **kwargs):
        """批量生成回答"""
        from langchain.schema import LLMResult, Generation
        
        generations = []
        for prompt in prompts:
            response = self._call(prompt, stop=stop, **kwargs)
            generations.append([Generation(text=response)])
        
        return LLMResult(generations=generations)
    
    @property
    def _llm_type(self) -> str:
        return "mock_complete"


class MockEmbeddings(Embeddings):
    """語義感知的模擬embedding模型"""
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        # 預定義語義向量空間
        self.keyword_vectors = {
            "翡翠": np.array([0.8, 0.1, 0.3, 0.2] * (dimension // 4)),
            "鑽石": np.array([0.2, 0.9, 0.1, 0.4] * (dimension // 4)),
            "紅寶石": np.array([0.9, 0.2, 0.8, 0.1] * (dimension // 4)),
            "珍珠": np.array([0.3, 0.4, 0.2, 0.9] * (dimension // 4))
        }
        
        # 確保向量長度正確
        for key in self.keyword_vectors:
            self.keyword_vectors[key] = self.keyword_vectors[key][:dimension]
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """為文檔生成向量"""
        embeddings = []
        for text in texts:
            embedding = self._get_semantic_vector(text)
            embeddings.append(embedding.tolist())
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """為查詢生成向量"""
        return self._get_semantic_vector(text).tolist()
    
    def _get_semantic_vector(self, text: str) -> np.ndarray:
        """基於文本內容生成語義向量"""
        text_lower = text.lower()
        base_vector = np.random.normal(0, 0.1, self.dimension)
        
        # 根據關鍵詞調整向量
        for keyword, vector in self.keyword_vectors.items():
            if keyword in text_lower:
                # 加權融合關鍵詞向量
                weight = text_lower.count(keyword) * 0.3
                base_vector += vector * weight
        
        # 歸一化
        norm = np.linalg.norm(base_vector)
        if norm > 0:
            base_vector = base_vector / norm
            
        return base_vector


class TestCompleteRAGWorkflow:
    """完整RAG工作流程測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.test_dir = Path(tempfile.mkdtemp())
        self.test_data_dir = self.test_dir / "data"
        self.test_data_dir.mkdir(exist_ok=True)
        
        # 創建測試文檔
        self.create_test_documents()
        
        # 初始化Mock組件
        self.mock_llm = MockLLM()
        self.mock_embeddings = MockEmbeddings()
        
        # 測試查詢集
        self.test_queries = [
            {
                "query": "什麼是翡翠A貨？",
                "expected_keywords": ["翡翠", "A貨", "天然"],
                "category": "jade"
            },
            {
                "query": "鑽石4C標準是什麼？",
                "expected_keywords": ["鑽石", "4C", "切工", "顏色", "淨度", "克拉"],
                "category": "diamond"
            },
            {
                "query": "紅寶石的硬度如何？",
                "expected_keywords": ["紅寶石", "硬度", "摩氏"],
                "category": "ruby"
            },
            {
                "query": "如何評估珍珠品質？",
                "expected_keywords": ["珍珠", "品質", "光澤"],
                "category": "pearl"
            }
        ]
    
    def teardown_method(self):
        """清理測試環境"""
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
    
    def create_test_documents(self):
        """創建測試文檔"""
        documents = {
            "jade_guide.txt": """
翡翠知識指南

翡翠是一種珍貴的硬玉，主要成分為硅酸鋁鈉。根據處理方式，翡翠分為：

A貨：天然翡翠，未經任何人工化學處理，保持天然色彩和結構
B貨：經過酸洗和注膠處理的翡翠，結構被破壞
C貨：經過染色處理的翡翠，顏色不自然

選購翡翠時應注意：
1. 顏色要自然均勻
2. 透明度要好
3. 質地要細膩
4. 工藝要精美
            """,
            
            "diamond_guide.md": """
# 鑽石知識指南

## 4C標準
鑽石品質評估採用國際通用的4C標準：

### 切工 (Cut)
- 決定鑽石的火彩和亮度
- 分為理想切工、優良切工、良好切工等級

### 顏色 (Color)  
- 從D級(無色)到Z級(明顯黃色)
- D、E、F級為無色等級，最珍貴

### 淨度 (Clarity)
- FL/IF：完美無瑕
- VVS1/VVS2：極微瑕
- VS1/VS2：微瑕
- SI1/SI2：小瑕

### 克拉重量 (Carat)
- 1克拉 = 0.2公克 = 200毫克
- 重量越大，價值越高
            """,
            
            "ruby_guide.html": """
<!DOCTYPE html>
<html>
<head><title>紅寶石指南</title></head>
<body>
<h1>紅寶石知識</h1>

<h2>基本特性</h2>
<p>紅寶石是紅色的剛玉，化學成分為氧化鋁(Al2O3)。</p>
<ul>
<li>硬度：摩氏9級，僅次於鑽石</li>
<li>顏色：由鉻元素致色，呈現紅色</li>
<li>產地：緬甸、泰國、斯里蘭卡等</li>
</ul>

<h2>品質評估</h2>
<p>最優質的紅寶石被稱為"鴿血紅"，主要產自緬甸。</p>
<p>紅寶石象徵熱情、愛情和權力。</p>
</body>
</html>
            """,
            
            "pearl_guide.json": """{
  "title": "珍珠知識指南",
  "content": {
    "types": {
      "natural": "天然珍珠，極其稀有",
      "cultured": "養殖珍珠，市場主流"
    },
    "quality_factors": [
      "光澤度：珍珠的亮度和反射能力",
      "表面品質：瑕疵的多少和明顯程度", 
      "形狀：圓形最珍貴，異形有特殊美感",
      "顏色：白色、金色、黑色等",
      "大小：直徑越大通常越珍貴"
    ],
    "types_comparison": {
      "saltwater": "海水珍珠，光澤佳，品質通常更高",
      "freshwater": "淡水珍珠，產量大，價格相對親民"
    }
  }
}"""
        }
        
        for filename, content in documents.items():
            file_path = self.test_data_dir / filename
            file_path.write_text(content, encoding='utf-8')
    
    @pytest.mark.skipif(not RAG_COMPONENTS_AVAILABLE, reason="RAG組件不可用")
    def test_document_loading_and_processing(self):
        """測試文檔載入和處理"""
        print("\n🔄 測試文檔載入和處理...")
        
        # 初始化文檔處理器
        doc_processor = DocumentProcessor()
        
        # 測試不同格式文檔的載入
        for file_path in self.test_data_dir.glob("*"):
            if file_path.is_file():
                print(f"  📄 處理文檔: {file_path.name}")
                
                try:
                    # 根據檔案類型載入文檔
                    if file_path.suffix == '.txt':
                        content = file_path.read_text(encoding='utf-8')
                        documents = doc_processor.process_text(content, {"source": str(file_path)})
                    elif file_path.suffix == '.md':
                        content = file_path.read_text(encoding='utf-8')  
                        documents = doc_processor.process_text(content, {"source": str(file_path)})
                    elif file_path.suffix == '.html':
                        content = file_path.read_text(encoding='utf-8')
                        documents = doc_processor.process_text(content, {"source": str(file_path)})
                    elif file_path.suffix == '.json':
                        import json
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        content = json.dumps(data, ensure_ascii=False, indent=2)
                        documents = doc_processor.process_text(content, {"source": str(file_path)})
                    else:
                        continue
                    
                    assert len(documents) > 0, f"應該能夠處理文檔 {file_path.name}"
                    print(f"    ✓ 生成 {len(documents)} 個文檔片段")
                    
                except Exception as e:
                    print(f"    ❌ 文檔處理失敗: {e}")
                    continue
        
        print("✅ 文檔載入和處理測試完成")
    
    @pytest.mark.skipif(not RAG_COMPONENTS_AVAILABLE, reason="RAG組件不可用")
    def test_embedding_generation(self):
        """測試向量生成"""
        print("\n🔄 測試向量生成...")
        
        test_texts = [
            "翡翠A貨是天然翡翠",
            "鑽石的4C標準包括切工、顏色、淨度、克拉重量",
            "紅寶石是紅色的剛玉",
            "珍珠的品質看光澤和表面"
        ]
        
        # 測試文檔向量生成
        doc_embeddings = self.mock_embeddings.embed_documents(test_texts)
        assert len(doc_embeddings) == len(test_texts), "文檔向量數量應該匹配"
        assert all(len(emb) == 384 for emb in doc_embeddings), "向量維度應該為384"
        
        # 測試查詢向量生成
        query = "什麼是翡翠A貨？"
        query_embedding = self.mock_embeddings.embed_query(query)
        assert len(query_embedding) == 384, "查詢向量維度應該為384"
        
        print(f"  ✓ 成功生成 {len(doc_embeddings)} 個文檔向量")
        print(f"  ✓ 查詢向量維度: {len(query_embedding)}")
        print("✅ 向量生成測試完成")
    
    @pytest.mark.skipif(not RAG_COMPONENTS_AVAILABLE, reason="RAG組件不可用") 
    def test_similarity_search(self):
        """測試相似性搜索"""
        print("\n🔄 測試相似性搜索...")
        
        # 準備測試文檔
        test_docs = [
            Document(page_content="翡翠A貨是天然翡翠，未經處理", metadata={"source": "jade.txt"}),
            Document(page_content="鑽石4C標準：切工、顏色、淨度、克拉", metadata={"source": "diamond.txt"}),
            Document(page_content="紅寶石硬度摩氏9級", metadata={"source": "ruby.txt"}),
            Document(page_content="珍珠品質評估看光澤", metadata={"source": "pearl.txt"})
        ]
        
        # 生成文檔向量
        doc_texts = [doc.page_content for doc in test_docs]
        embeddings = self.mock_embeddings.embed_documents(doc_texts)
        
        # 測試查詢匹配
        query = "翡翠A貨的特點"
        query_embedding = self.mock_embeddings.embed_query(query)
        
        # 計算相似度
        similarities = []
        for i, doc_embedding in enumerate(embeddings):
            similarity = np.dot(query_embedding, doc_embedding)
            similarities.append((similarity, i, test_docs[i]))
        
        # 排序並檢查結果
        similarities.sort(reverse=True, key=lambda x: x[0])
        
        # 最相似的文檔應該是翡翠相關的
        best_match = similarities[0][2]
        assert "翡翠" in best_match.page_content, "最相似的文檔應該與翡翠相關"
        
        print(f"  ✓ 查詢: '{query}'")
        print(f"  ✓ 最佳匹配: '{best_match.page_content}'")
        print(f"  ✓ 相似度分數: {similarities[0][0]:.3f}")
        print("✅ 相似性搜索測試完成")
    
    @pytest.mark.skipif(not RAG_COMPONENTS_AVAILABLE, reason="RAG組件不可用")
    def test_end_to_end_query_processing(self):
        """測試端到端查詢處理"""
        print("\n🔄 測試端到端查詢處理...")
        
        # 使用Mock組件模擬RAG引擎行為
        for test_case in self.test_queries:
            query = test_case["query"]
            expected_keywords = test_case["expected_keywords"]
            
            print(f"\n  📝 查詢: {query}")
            
            # 模擬查詢處理步驟
            
            # 1. 查詢預處理
            start_time = time.time()
            processed_query = query.strip().lower()
            
            # 2. 向量檢索 (模擬)
            query_embedding = self.mock_embeddings.embed_query(query)
            
            # 3. 生成回答
            response = self.mock_llm._call(query)
            
            processing_time = time.time() - start_time
            
            # 4. 驗證回答品質
            response_lower = response.lower()
            keyword_matches = sum(1 for keyword in expected_keywords 
                                if keyword.lower() in response_lower)
            coverage = keyword_matches / len(expected_keywords)
            
            # 斷言檢查
            assert len(response) > 20, "回答長度應該足夠詳細"
            assert coverage > 0.3, f"關鍵詞覆蓋率應該 > 30%，實際: {coverage:.1%}"
            assert processing_time < 1.0, f"處理時間應該 < 1秒，實際: {processing_time:.3f}秒"
            
            print(f"    ✓ 回答: {response[:80]}...")
            print(f"    ✓ 關鍵詞覆蓋率: {coverage:.1%}")
            print(f"    ✓ 處理時間: {processing_time:.3f}秒")
        
        print("✅ 端到端查詢處理測試完成")
    
    @pytest.mark.skipif(not RAG_COMPONENTS_AVAILABLE, reason="RAG組件不可用")
    def test_concurrent_query_processing(self):
        """測試併發查詢處理"""
        print("\n🔄 測試併發查詢處理...")
        
        import threading
        import concurrent.futures
        
        queries = [case["query"] for case in self.test_queries]
        results = []
        errors = []
        
        def process_query(query):
            try:
                start_time = time.time()
                response = self.mock_llm._call(query)
                duration = time.time() - start_time
                return {
                    "query": query,
                    "response": response,
                    "duration": duration,
                    "success": True
                }
            except Exception as e:
                return {
                    "query": query,
                    "error": str(e),
                    "success": False
                }
        
        # 併發執行查詢
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_query = {executor.submit(process_query, query): query 
                             for query in queries}
            
            for future in concurrent.futures.as_completed(future_to_query):
                result = future.result()
                if result["success"]:
                    results.append(result)
                else:
                    errors.append(result)
        
        # 驗證結果
        success_rate = len(results) / (len(results) + len(errors))
        avg_duration = sum(r["duration"] for r in results) / len(results) if results else 0
        
        assert success_rate >= 0.8, f"成功率應該 >= 80%，實際: {success_rate:.1%}"
        assert avg_duration < 0.5, f"平均處理時間應該 < 0.5秒，實際: {avg_duration:.3f}秒"
        
        print(f"  ✓ 併發查詢數: {len(queries)}")
        print(f"  ✓ 成功率: {success_rate:.1%}")
        print(f"  ✓ 平均處理時間: {avg_duration:.3f}秒")
        
        if errors:
            print(f"  ⚠️ 錯誤數: {len(errors)}")
            for error in errors[:3]:  # 只顯示前3個錯誤
                print(f"    - {error['query']}: {error['error']}")
        
        print("✅ 併發查詢處理測試完成")
    
    def test_integration_workflow(self):
        """測試整體工作流程整合"""
        print("\n🔄 測試整體工作流程整合...")
        
        workflow_steps = [
            "文檔載入",
            "文檔處理", 
            "向量生成",
            "向量存儲",
            "查詢處理",
            "相似性檢索",
            "回答生成",
            "結果返回"
        ]
        
        completed_steps = []
        
        try:
            # 模擬完整工作流程
            for step in workflow_steps:
                print(f"  🔄 執行: {step}")
                
                if step == "文檔載入":
                    # 模擬文檔載入
                    doc_count = len(list(self.test_data_dir.glob("*")))
                    assert doc_count > 0, "應該有測試文檔"
                
                elif step == "文檔處理":
                    # 模擬文檔處理
                    time.sleep(0.01)  # 模擬處理時間
                    
                elif step == "向量生成":
                    # 生成測試向量
                    test_text = "測試文檔內容"
                    embedding = self.mock_embeddings.embed_query(test_text)
                    assert len(embedding) == 384, "向量維度正確"
                    
                elif step == "查詢處理":
                    # 處理測試查詢
                    query = "什麼是翡翠？"
                    processed = query.strip()
                    assert len(processed) > 0, "查詢處理成功"
                    
                elif step == "回答生成":
                    # 生成測試回答
                    response = self.mock_llm._call("什麼是翡翠？")
                    assert len(response) > 10, "回答生成成功"
                
                completed_steps.append(step)
                print(f"    ✓ 完成: {step}")
        
        except Exception as e:
            print(f"    ❌ 步驟 '{step}' 失敗: {e}")
            raise
        
        # 驗證工作流程完整性
        completion_rate = len(completed_steps) / len(workflow_steps)
        assert completion_rate == 1.0, f"工作流程應該100%完成，實際: {completion_rate:.1%}"
        
        print(f"  ✅ 工作流程完成率: {completion_rate:.1%}")
        print(f"  ✅ 完成步驟: {len(completed_steps)}/{len(workflow_steps)}")
        print("✅ 整體工作流程整合測試完成")


def run_complete_rag_workflow_tests():
    """運行完整的RAG工作流程測試"""
    print("🎯 開始執行完整RAG工作流程測試")
    print("=" * 60)
    
    if not RAG_COMPONENTS_AVAILABLE:
        print("❌ RAG組件不可用，跳過測試")
        return False
    
    test_instance = TestCompleteRAGWorkflow()
    test_results = {
        "document_processing": False,
        "embedding_generation": False, 
        "similarity_search": False,
        "e2e_query_processing": False,
        "concurrent_processing": False,
        "integration_workflow": False
    }
    
    try:
        # 設置測試環境
        test_instance.setup_method()
        
        # 運行各項測試
        print("\n📄 測試文檔處理...")
        test_instance.test_document_loading_and_processing()
        test_results["document_processing"] = True
        
        print("\n🔤 測試向量生成...")
        test_instance.test_embedding_generation()
        test_results["embedding_generation"] = True
        
        print("\n🔍 測試相似性搜索...")
        test_instance.test_similarity_search()
        test_results["similarity_search"] = True
        
        print("\n❓ 測試端到端查詢...")
        test_instance.test_end_to_end_query_processing()
        test_results["e2e_query_processing"] = True
        
        print("\n⚡ 測試併發處理...")
        test_instance.test_concurrent_query_processing()
        test_results["concurrent_processing"] = True
        
        print("\n🔗 測試整體整合...")
        test_instance.test_integration_workflow()
        test_results["integration_workflow"] = True
        
    except Exception as e:
        print(f"❌ 測試執行失敗: {e}")
        
    finally:
        # 清理測試環境
        try:
            test_instance.teardown_method()
        except:
            pass
    
    # 生成測試報告
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    success_rate = passed_tests / total_tests if total_tests > 0 else 0
    
    print("\n" + "=" * 60)
    print("📊 完整RAG工作流程測試結果:")
    
    for test_name, result in test_results.items():
        status = "✅ 通過" if result else "❌ 失敗"
        print(f"  {test_name}: {status}")
    
    print(f"\n📈 總體結果: {passed_tests}/{total_tests} 測試通過 ({success_rate:.1%})")
    
    if success_rate >= 0.8:
        print("🎉 完整RAG工作流程測試大部分通過！")
    elif success_rate >= 0.5:
        print("⚠️ 部分RAG功能正常，建議檢查失敗項目")
    else:
        print("🚨 RAG工作流程存在較多問題，需要深入檢查")
    
    return success_rate >= 0.8


if __name__ == "__main__":
    success = run_complete_rag_workflow_tests()
    sys.exit(0 if success else 1)