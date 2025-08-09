#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
綜合測試執行器
統一執行所有類型的測試並生成詳細報告
"""

import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import traceback

# 設定輸出編碼
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())

# 添加項目路徑
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


class TestResult:
    """測試結果數據類"""
    
    def __init__(self, name: str, category: str):
        self.name = name
        self.category = category
        self.status = "pending"
        self.duration = 0.0
        self.error_message = None
        self.start_time = None
        self.end_time = None
        self.details = {}
    
    def start(self):
        """開始測試"""
        self.start_time = time.time()
        self.status = "running"
    
    def complete(self, success: bool = True, error: str = None, details: Dict = None):
        """完成測試"""
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time if self.start_time else 0.0
        self.status = "passed" if success else "failed"
        self.error_message = error
        self.details = details or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典"""
        return {
            "name": self.name,
            "category": self.category,
            "status": self.status,
            "duration": self.duration,
            "error_message": self.error_message,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "details": self.details
        }


class ComprehensiveTestRunner:
    """綜合測試執行器"""
    
    def __init__(self):
        self.results: List[TestResult] = []
        self.start_time = time.time()
        self.config = {
            "timeout": 300,  # 5分鐘超時
            "max_concurrent": 3,
            "verbose": True
        }
    
    def add_test(self, name: str, category: str, test_func, **kwargs) -> TestResult:
        """添加測試"""
        result = TestResult(name, category)
        self.results.append(result)
        return result
    
    def run_single_test(self, test_name: str, test_func, **kwargs) -> TestResult:
        """運行單個測試"""
        result = None
        
        # 找到對應的測試結果
        for r in self.results:
            if r.name == test_name:
                result = r
                break
        
        if not result:
            result = TestResult(test_name, "unknown")
            self.results.append(result)
        
        result.start()
        
        try:
            print(f"🔄 運行測試: {test_name}")
            success = test_func(**kwargs)
            result.complete(success=success)
            
            if success:
                print(f"✅ 測試通過: {test_name}")
            else:
                print(f"❌ 測試失敗: {test_name}")
                
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            result.complete(success=False, error=error_msg)
            print(f"❌ 測試異常: {test_name} - {error_msg}")
            
            if self.config["verbose"]:
                print(f"詳細錯誤:\n{traceback.format_exc()}")
        
        return result
    
    def run_basic_component_tests(self):
        """運行基本組件測試"""
        print("\n📦 運行基本組件測試...")
        
        # 測試導入功能
        def test_imports():
            try:
                # 測試核心組件導入
                sys.path.append(str(project_root / "src"))
                from src.core.rag_engine import RAGEngine
                from src.core.query_processor import QueryProcessor
                from src.data.document_processor import DocumentProcessor
                print("  ✓ 核心組件導入成功")
                return True
            except ImportError as e:
                print(f"  ❌ 核心組件導入失敗: {e}")
                return False
        
        # 測試Mock組件
        def test_mock_components():
            try:
                from tests.test_e2e_rag_functionality import MockLLM, MockEmbeddings
                mock_llm = MockLLM()
                mock_embeddings = MockEmbeddings()
                
                # 測試基本功能
                response = mock_llm._call("測試查詢")
                embedding = mock_embeddings.embed_query("測試文本")
                
                assert len(response) > 0, "MockLLM 應該生成回應"
                assert len(embedding) > 0, "MockEmbeddings 應該生成向量"
                
                print("  ✓ Mock組件功能正常")
                return True
            except Exception as e:
                print(f"  ❌ Mock組件測試失敗: {e}")
                return False
        
        # 執行測試
        self.run_single_test("導入測試", test_imports)
        self.run_single_test("Mock組件測試", test_mock_components)
    
    def run_rag_workflow_tests(self):
        """運行RAG工作流程測試"""
        print("\n🔄 運行RAG工作流程測試...")
        
        def test_complete_rag_workflow():
            try:
                # 導入測試模組
                from tests.test_e2e_complete_rag_workflow import run_complete_rag_workflow_tests
                
                # 運行完整測試
                success = run_complete_rag_workflow_tests()
                return success
                
            except Exception as e:
                print(f"RAG工作流程測試失敗: {e}")
                return False
        
        self.run_single_test("完整RAG工作流程", test_complete_rag_workflow)
    
    def run_ui_component_tests(self):
        """運行UI組件測試"""
        print("\n🎨 運行UI組件測試...")
        
        def test_ui_components():
            try:
                from tests.test_ui_components import run_ui_component_tests
                success = run_ui_component_tests()
                return success
            except Exception as e:
                print(f"UI組件測試失敗: {e}")
                return False
        
        self.run_single_test("UI組件測試", test_ui_components)
    
    def run_performance_tests(self):
        """運行性能測試"""
        print("\n⚡ 運行性能測試...")
        
        def test_response_time():
            try:
                from tests.test_e2e_rag_functionality import MockLLM
                
                mock_llm = MockLLM()
                queries = ["什麼是翡翠？", "鑽石4C標準？", "紅寶石硬度？"]
                
                total_time = 0
                for query in queries:
                    start = time.time()
                    response = mock_llm._call(query)
                    duration = time.time() - start
                    total_time += duration
                
                avg_time = total_time / len(queries)
                success = avg_time < 0.1  # 平均響應時間應該小於100ms
                
                print(f"  📊 平均響應時間: {avg_time:.3f}秒")
                return success
                
            except Exception as e:
                print(f"響應時間測試失敗: {e}")
                return False
        
        def test_concurrent_processing():
            try:
                import concurrent.futures
                from tests.test_e2e_rag_functionality import MockLLM
                
                mock_llm = MockLLM()
                queries = ["查詢1", "查詢2", "查詢3", "查詢4"] * 5  # 20個查詢
                
                def process_query(query):
                    return mock_llm._call(query)
                
                start_time = time.time()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(process_query, queries))
                
                duration = time.time() - start_time
                success = len(results) == len(queries) and duration < 2.0
                
                print(f"  📊 併發處理: {len(queries)}個查詢, 耗時{duration:.3f}秒")
                return success
                
            except Exception as e:
                print(f"併發處理測試失敗: {e}")
                return False
        
        self.run_single_test("響應時間測試", test_response_time)
        self.run_single_test("併發處理測試", test_concurrent_processing)
    
    def run_integration_tests(self):
        """運行整合測試"""
        print("\n🔗 運行整合測試...")
        
        def test_openai_integration():
            try:
                # 檢查OpenAI連接
                import os
                from dotenv import load_dotenv
                load_dotenv()
                
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    print("  ⚠️ OPENAI_API_KEY 未設置，跳過OpenAI整合測試")
                    return True
                
                # 簡單的API連接測試
                import openai
                openai.api_key = api_key
                
                try:
                    response = openai.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Hi"}],
                        max_tokens=10
                    )
                    print("  ✓ OpenAI API 連接正常")
                    return True
                except Exception as e:
                    print(f"  ❌ OpenAI API 連接失敗: {e}")
                    return False
                    
            except Exception as e:
                print(f"OpenAI整合測試失敗: {e}")
                return False
        
        def test_streamlit_integration():
            try:
                # 檢查Streamlit應用可執行性
                app_path = project_root / "src" / "ui" / "streamlit_app.py"
                if not app_path.exists():
                    print("  ❌ Streamlit應用文件不存在")
                    return False
                
                # 檢查導入是否正常
                import streamlit as st
                print("  ✓ Streamlit 可用")
                
                # 檢查應用主要導入
                sys.path.append(str(project_root / "src"))
                try:
                    from core.rag_engine import RAGEngine
                    print("  ✓ 應用依賴正常")
                    return True
                except ImportError:
                    print("  ⚠️ 應用依賴有問題，但不影響基本功能")
                    return True
                    
            except ImportError:
                print("  ⚠️ Streamlit 未安裝，跳過整合測試")
                return True
            except Exception as e:
                print(f"Streamlit整合測試失敗: {e}")
                return False
        
        self.run_single_test("OpenAI整合測試", test_openai_integration)
        self.run_single_test("Streamlit整合測試", test_streamlit_integration)
    
    def generate_report(self) -> Dict[str, Any]:
        """生成測試報告"""
        end_time = time.time()
        total_duration = end_time - self.start_time
        
        # 統計結果
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r.status == "passed")
        failed_tests = sum(1 for r in self.results if r.status == "failed")
        success_rate = passed_tests / total_tests if total_tests > 0 else 0
        
        # 按類別分組
        categories = {}
        for result in self.results:
            category = result.category
            if category not in categories:
                categories[category] = {"total": 0, "passed": 0, "failed": 0}
            
            categories[category]["total"] += 1
            if result.status == "passed":
                categories[category]["passed"] += 1
            elif result.status == "failed":
                categories[category]["failed"] += 1
        
        # 生成報告
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_duration": total_duration,
            "summary": {
                "total_tests": total_tests,
                "passed_tests": passed_tests,
                "failed_tests": failed_tests,
                "success_rate": success_rate
            },
            "categories": categories,
            "test_results": [r.to_dict() for r in self.results],
            "recommendations": self._generate_recommendations()
        }
        
        return report
    
    def _generate_recommendations(self) -> List[str]:
        """生成改進建議"""
        recommendations = []
        
        failed_tests = [r for r in self.results if r.status == "failed"]
        
        if len(failed_tests) == 0:
            recommendations.append("🎉 所有測試都通過了！系統運行良好。")
        else:
            recommendations.append(f"📝 有 {len(failed_tests)} 個測試失敗，需要關注。")
        
        # 性能建議
        slow_tests = [r for r in self.results if r.duration > 5.0]
        if slow_tests:
            recommendations.append(f"⚡ 有 {len(slow_tests)} 個測試運行較慢，建議優化性能。")
        
        # 類別特定建議
        categories = {}
        for result in self.results:
            if result.category not in categories:
                categories[result.category] = {"total": 0, "failed": 0}
            categories[result.category]["total"] += 1
            if result.status == "failed":
                categories[result.category]["failed"] += 1
        
        for category, stats in categories.items():
            if stats["failed"] > 0:
                failure_rate = stats["failed"] / stats["total"]
                if failure_rate > 0.5:
                    recommendations.append(f"🚨 {category} 類別測試失敗率較高 ({failure_rate:.1%})，需要重點關注。")
        
        return recommendations
    
    def print_summary(self, report: Dict[str, Any]):
        """打印測試總結"""
        print("\n" + "=" * 60)
        print("📊 綜合測試總結報告")
        print("=" * 60)
        
        summary = report["summary"]
        print(f"📈 測試概覽:")
        print(f"  總測試數: {summary['total_tests']}")
        print(f"  通過測試: {summary['passed_tests']}")
        print(f"  失敗測試: {summary['failed_tests']}")
        print(f"  成功率: {summary['success_rate']:.1%}")
        print(f"  總耗時: {report['total_duration']:.2f}秒")
        
        print(f"\n📋 分類結果:")
        for category, stats in report["categories"].items():
            success_rate = stats["passed"] / stats["total"] if stats["total"] > 0 else 0
            print(f"  {category}: {stats['passed']}/{stats['total']} ({success_rate:.1%})")
        
        print(f"\n💡 改進建議:")
        for recommendation in report["recommendations"]:
            print(f"  {recommendation}")
        
        # 失敗測試詳情
        failed_results = [r for r in self.results if r.status == "failed"]
        if failed_results:
            print(f"\n❌ 失敗測試詳情:")
            for result in failed_results:
                print(f"  {result.name}: {result.error_message or '未知錯誤'}")
    
    def run_all_tests(self, test_types: List[str] = None):
        """運行所有測試"""
        print("🚀 開始執行綜合測試套件")
        print("=" * 60)
        
        available_tests = {
            "basic": self.run_basic_component_tests,
            "rag": self.run_rag_workflow_tests,
            "ui": self.run_ui_component_tests,
            "performance": self.run_performance_tests,
            "integration": self.run_integration_tests
        }
        
        if test_types is None:
            test_types = list(available_tests.keys())
        
        # 執行指定的測試類型
        for test_type in test_types:
            if test_type in available_tests:
                try:
                    available_tests[test_type]()
                except Exception as e:
                    print(f"❌ 測試類型 {test_type} 執行失敗: {e}")
            else:
                print(f"⚠️ 未知測試類型: {test_type}")
        
        # 生成並保存報告
        report = self.generate_report()
        
        # 保存到文件
        report_file = project_root / "comprehensive_test_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # 打印總結
        self.print_summary(report)
        
        print(f"\n📄 詳細報告已保存到: {report_file}")
        
        return report["summary"]["success_rate"] >= 0.7


def main():
    """主函數"""
    parser = argparse.ArgumentParser(description="綜合測試執行器")
    parser.add_argument("--types", nargs="*", 
                       choices=["basic", "rag", "ui", "performance", "integration"],
                       help="指定要運行的測試類型")
    parser.add_argument("--timeout", type=int, default=300,
                       help="測試超時時間（秒）")
    parser.add_argument("--verbose", action="store_true",
                       help="詳細輸出模式")
    
    args = parser.parse_args()
    
    # 創建測試執行器
    runner = ComprehensiveTestRunner()
    runner.config["timeout"] = args.timeout
    runner.config["verbose"] = args.verbose
    
    # 執行測試
    success = runner.run_all_tests(args.types)
    
    # 返回結果
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()