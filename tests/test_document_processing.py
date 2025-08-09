"""
測試文檔處理功能
驗證各種格式文檔的載入、分割和處理
"""

import pytest
import sys
import json
from pathlib import Path
from typing import List, Dict, Any

# 添加 src 到路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.document_processor import DocumentProcessor
from langchain.schema import Document


class TestDocumentProcessing:
    """文檔處理測試類"""
    
    def setup_method(self):
        """設置測試環境"""
        self.test_data_dir = Path(__file__).parent.parent / "data" / "raw"
        self.processor = DocumentProcessor({
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "supported_formats": ["txt", "md", "html", "pdf", "docx", "json"]
        })
    
    def test_txt_processing(self):
        """測試TXT文檔處理"""
        txt_file = self.test_data_dir / "diamond_4c_guide.txt"
        
        if not txt_file.exists():
            pytest.skip("測試文檔不存在")
        
        documents = self.processor.process_file(txt_file)
        
        # 基本驗證
        assert len(documents) > 0, "應該產生至少一個文檔片段"
        assert all(isinstance(doc, Document) for doc in documents), "所有項目都應該是Document對象"
        
        # 元數據驗證
        first_doc = documents[0]
        assert first_doc.metadata["filename"] == "diamond_4c_guide.txt"
        assert first_doc.metadata["file_type"] == "txt"
        assert "source" in first_doc.metadata
        
        # 內容驗證
        assert len(first_doc.page_content) > 0, "文檔內容不應為空"
        assert "4C" in str([doc.page_content for doc in documents]), "應包含4C相關內容"
        
        print(f"TXT處理結果: {len(documents)}個片段")
        return documents
    
    def test_md_processing(self):
        """測試Markdown文檔處理"""
        md_file = self.test_data_dir / "certification_guide.md"
        
        if not md_file.exists():
            pytest.skip("測試文檔不存在")
        
        documents = self.processor.process_file(md_file)
        
        # 基本驗證
        assert len(documents) > 0
        assert all(isinstance(doc, Document) for doc in documents)
        
        # 元數據驗證
        first_doc = documents[0]
        assert first_doc.metadata["file_type"] == "md"
        assert "證書" in str([doc.page_content for doc in documents])
        
        print(f"MD處理結果: {len(documents)}個片段")
        return documents
    
    def test_html_processing(self):
        """測試HTML文檔處理"""
        html_file = self.test_data_dir / "jade_guide.html"
        
        if not html_file.exists():
            pytest.skip("測試文檔不存在")
        
        documents = self.processor.process_file(html_file)
        
        # 基本驗證
        assert len(documents) > 0
        assert all(isinstance(doc, Document) for doc in documents)
        
        # 內容驗證 - HTML標籤應該被移除
        content = " ".join([doc.page_content for doc in documents])
        assert "翡翠" in content
        assert "<html>" not in content, "HTML標籤應該被移除"
        assert "<div>" not in content, "HTML標籤應該被移除"
        
        print(f"HTML處理結果: {len(documents)}個片段")
        return documents
    
    def test_json_processing(self):
        """測試JSON文檔處理 (當作TXT處理)"""
        json_file = self.test_data_dir / "gemstone_faq.json"
        
        if not json_file.exists():
            pytest.skip("測試文檔不存在")
        
        # 使用TextLoader處理JSON
        documents = self.processor.process_file(json_file)
        
        # 基本驗證
        assert len(documents) > 0
        
        # 驗證JSON內容是否可解析
        with open(json_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        assert "faq" in json_data
        assert len(json_data["faq"]) == 50
        
        print(f"JSON處理結果: {len(documents)}個片段")
        return documents
    
    def test_directory_processing(self):
        """測試目錄批量處理"""
        if not self.test_data_dir.exists():
            pytest.skip("測試數據目錄不存在")
        
        documents = self.processor.process_directory(
            self.test_data_dir, 
            file_types=["txt", "md", "html", "json"]
        )
        
        # 基本驗證
        assert len(documents) > 0, "應該處理出文檔片段"
        
        # 統計不同文件類型
        file_types = {}
        for doc in documents:
            file_type = doc.metadata.get("file_type", "unknown")
            file_types[file_type] = file_types.get(file_type, 0) + 1
        
        print(f"目錄處理統計: {file_types}")
        print(f"總共處理: {len(documents)}個片段")
        
        # 驗證包含各種文件類型
        processed_types = set(file_types.keys())
        expected_types = {"txt", "md", "html"}
        assert expected_types.issubset(processed_types), f"應該包含所有期望的文件類型: {expected_types}"
        
        return documents
    
    def test_chunk_size_effect(self):
        """測試不同chunk_size的效果"""
        txt_file = self.test_data_dir / "diamond_4c_guide.txt"
        
        if not txt_file.exists():
            pytest.skip("測試文檔不存在")
        
        # 小chunk_size
        small_processor = DocumentProcessor({"chunk_size": 500, "chunk_overlap": 100})
        small_docs = small_processor.process_file(txt_file)
        
        # 大chunk_size
        large_processor = DocumentProcessor({"chunk_size": 2000, "chunk_overlap": 200})
        large_docs = large_processor.process_file(txt_file)
        
        # 小chunk應該產生更多片段
        assert len(small_docs) >= len(large_docs), "較小的chunk_size應該產生更多片段"
        
        # 每個片段都不應該太長
        for doc in small_docs:
            assert len(doc.page_content) <= 600, "片段長度不應超過chunk_size太多"
        
        print(f"Chunk大小測試 - 小chunk: {len(small_docs)}片段, 大chunk: {len(large_docs)}片段")
    
    def test_file_stats(self):
        """測試文檔統計功能"""
        documents = self.processor.process_directory(self.test_data_dir)
        
        if len(documents) == 0:
            pytest.skip("沒有處理到文檔")
        
        stats = self.processor.get_file_stats(documents)
        
        # 驗證統計信息結構
        required_keys = ["total_documents", "total_characters", "file_types", "sources", "unique_sources"]
        for key in required_keys:
            assert key in stats, f"統計信息應包含{key}"
        
        # 驗證統計數據合理性
        assert stats["total_documents"] == len(documents)
        assert stats["total_characters"] > 0
        assert stats["unique_sources"] > 0
        assert len(stats["sources"]) == stats["unique_sources"]
        
        print(f"文檔統計: {json.dumps(stats, indent=2, ensure_ascii=False)}")
        return stats
    
    def test_supported_formats(self):
        """測試支持的文件格式"""
        formats = self.processor.get_supported_formats()
        
        expected_formats = ["txt", "md", "html", "pdf", "docx", "json"]
        for fmt in expected_formats[:3]:  # 測試前三種格式
            assert fmt in formats, f"應該支持{fmt}格式"
        
        print(f"支持的格式: {formats}")
    
    def test_file_validation(self):
        """測試文件驗證功能"""
        # 測試存在的文件
        txt_file = self.test_data_dir / "diamond_4c_guide.txt"
        if txt_file.exists():
            assert self.processor.validate_file(txt_file), "存在的txt文件應該通過驗證"
        
        # 測試不存在的文件
        fake_file = self.test_data_dir / "nonexistent.txt"
        assert not self.processor.validate_file(fake_file), "不存在的文件應該不通過驗證"
        
        # 測試不支持的格式
        if txt_file.exists():
            unsupported_file = txt_file.with_suffix(".xyz")
            assert not self.processor.validate_file(unsupported_file), "不支持的格式應該不通過驗證"


class TestTextSplitting:
    """文本分割測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.processor = DocumentProcessor({
            "chunk_size": 100,
            "chunk_overlap": 20
        })
    
    def test_text_splitting_overlap(self):
        """測試文本分割重疊"""
        # 創建測試文檔
        test_content = "這是第一段內容。" * 20 + "\n\n" + "這是第二段內容。" * 20
        test_doc = Document(page_content=test_content, metadata={"source": "test"})
        
        # 分割文檔
        split_docs = self.processor.text_splitter.split_documents([test_doc])
        
        # 驗證分割結果
        assert len(split_docs) > 1, "長文檔應該被分割成多個片段"
        
        # 檢查重疊
        if len(split_docs) >= 2:
            first_end = split_docs[0].page_content[-50:]  # 第一個片段的結尾
            second_start = split_docs[1].page_content[:50]  # 第二個片段的開頭
            
            # 應該有一些重疊內容
            overlap_found = any(word in second_start for word in first_end.split() if len(word) > 3)
            print(f"重疊檢測 - 第一段結尾: {first_end}")
            print(f"重疊檢測 - 第二段開頭: {second_start}")
            print(f"發現重疊: {overlap_found}")


def generate_test_report():
    """生成測試報告"""
    print("\n" + "="*50)
    print("文檔處理測試報告")
    print("="*50)
    
    test_data_dir = Path(__file__).parent.parent / "data" / "raw"
    processor = DocumentProcessor()
    
    # 檢查測試文件
    test_files = {
        "diamond_4c_guide.txt": "鑽石4C指南",
        "certification_guide.md": "證書解讀指南",
        "jade_guide.html": "翡翠知識指南",
        "gemstone_faq.json": "寶石FAQ數據集"
    }
    
    print(f"\n測試數據目錄: {test_data_dir}")
    print(f"處理器配置: chunk_size={processor.chunk_size}, chunk_overlap={processor.chunk_overlap}")
    print("\n文件檢查:")
    
    for filename, description in test_files.items():
        filepath = test_data_dir / filename
        status = "✓ 存在" if filepath.exists() else "✗ 不存在"
        size = f"({filepath.stat().st_size} bytes)" if filepath.exists() else ""
        print(f"  {filename:25} - {description:15} {status} {size}")
    
    # 如果有文件存在，處理並統計
    if any((test_data_dir / f).exists() for f in test_files.keys()):
        print(f"\n開始處理文檔...")
        try:
            all_documents = processor.process_directory(test_data_dir)
            stats = processor.get_file_stats(all_documents)
            
            print(f"\n處理結果統計:")
            print(f"  總文檔片段數: {stats['total_documents']}")
            print(f"  總字符數: {stats['total_characters']:,}")
            print(f"  處理的文件數: {stats['unique_sources']}")
            print(f"  文件類型分布: {stats['file_types']}")
            
            # 顯示每個文件的處理結果
            print(f"\n各文件處理詳情:")
            for source in stats['sources']:
                source_docs = [doc for doc in all_documents if doc.metadata.get('source', '') == source]
                if source_docs:
                    total_chars = sum(len(doc.page_content) for doc in source_docs)
                    filename = Path(source).name
                    print(f"  {filename:25} - {len(source_docs):3}片段, {total_chars:6,}字符")
                    
        except Exception as e:
            print(f"處理過程中發生錯誤: {e}")
    
    print("\n測試完成!")


if __name__ == "__main__":
    # 生成測試報告
    generate_test_report()
    
    # 運行pytest測試
    print(f"\n運行詳細測試...")
    pytest.main([__file__, "-v"])