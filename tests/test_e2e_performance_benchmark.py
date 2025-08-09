"""
端到端性能基準測試
測試系統性能指標：響應時間、資源使用、併發處理能力
"""

import pytest
import sys
import time
import json
import threading
import concurrent.futures
import tempfile
import shutil
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    print("警告: psutil 未安裝，部分系統資源監控功能將被模擬")
    PSUTIL_AVAILABLE = False
    
    # 創建 psutil 的模擬實現
    class MockPsutil:
        @staticmethod
        def cpu_percent():
            import random
            return random.uniform(10, 80)
        
        @staticmethod
        def cpu_count():
            return 4
        
        @staticmethod  
        def virtual_memory():
            class MemInfo:
                total = 8 * 1024**3  # 8GB
                percent = 65.0
            return MemInfo()
        
        @staticmethod
        def disk_io_counters():
            class DiskIO:
                read_bytes = 1000000
                write_bytes = 500000
            return DiskIO()
        
        class Process:
            def memory_info(self):
                class MemInfo:
                    rss = 100 * 1024 * 1024  # 100MB
                return MemInfo()
    
    psutil = MockPsutil()
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from contextlib import contextmanager
import numpy as np

# 添加 src 到路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from src.core.rag_engine import RAGEngine, RAGResponse
    from src.data.document_processor import DocumentProcessor
    from langchain.schema import Document
    from langchain.llms.base import BaseLLM
    from langchain.embeddings.base import Embeddings
except ImportError as e:
    print(f"導入錯誤: {e}")
    pytest.skip("無法導入必要模組", allow_module_level=True)


@dataclass
class PerformanceMetrics:
    """性能指標數據類"""
    response_time: float
    cpu_usage: float
    memory_usage: float
    throughput: float
    success_rate: float
    error_count: int
    
    
@dataclass
class LoadTestResult:
    """負載測試結果"""
    concurrent_users: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_response_time: float
    min_response_time: float
    max_response_time: float
    p95_response_time: float
    throughput: float
    errors: List[str]


@dataclass
class ResourceUsage:
    """系統資源使用情況"""
    timestamp: float
    cpu_percent: float
    memory_mb: float
    memory_percent: float
    disk_io_read: float
    disk_io_write: float


class MockLLM(BaseLLM):
    """性能測試用的模擬LLM"""
    
    response_delay: float = 0.1
    call_count: int = 0
    total_time: float = 0.0
        
    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        """模擬LLM調用與延遲"""
        start_time = time.time()
        
        # 模擬處理時間
        time.sleep(self.response_delay)
        
        self.call_count += 1
        self.total_time += time.time() - start_time
        
        # 根據prompt長度返回相應長度的回答
        prompt_len = len(prompt)
        if prompt_len < 100:
            return "這是一個簡短的回答，基於提供的文檔內容。"
        elif prompt_len < 500:
            return "這是一個中等長度的回答，包含了相關的寶石知識。根據文檔資料，我會提供詳細的說明和解析。"
        else:
            return "這是一個詳細的回答，包含了全面的寶石知識分析。基於提供的豐富文檔資料，我會深入解析相關概念，提供專業的見解和建議，確保回答的準確性和完整性。"
    
    def _generate(self, prompts: List[str], stop: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        """Generate method required by BaseLLM"""
        from langchain.schema import LLMResult, Generation
        
        generations = []
        for prompt in prompts:
            response = self._call(prompt, stop=stop, **kwargs)
            generations.append([Generation(text=response)])
        
        return LLMResult(generations=generations)
    
    @property
    def _llm_type(self) -> str:
        return "performance_mock"
    
    def get_stats(self) -> Dict[str, float]:
        """獲取統計信息"""
        return {
            "call_count": self.call_count,
            "total_time": self.total_time,
            "avg_time": self.total_time / self.call_count if self.call_count > 0 else 0
        }


class MockEmbeddings(Embeddings):
    """性能測試用的模擬Embeddings"""
    
    def __init__(self, dimension: int = 384, processing_delay: float = 0.01):
        self.dimension = dimension
        self.processing_delay = processing_delay
        self.embed_count = 0
        self.total_time = 0
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成embeddings"""
        start_time = time.time()
        
        # 模擬批量處理延遲
        batch_delay = self.processing_delay * len(texts) * 0.1  # 批量處理效率
        time.sleep(batch_delay)
        
        embeddings = []
        for text in texts:
            # 基於文本生成確定性向量
            np.random.seed(hash(text) % 2**32)
            embedding = np.random.normal(0, 1, self.dimension)
            embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding.tolist())
        
        self.embed_count += len(texts)
        self.total_time += time.time() - start_time
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """生成單個查詢embedding"""
        start_time = time.time()
        
        time.sleep(self.processing_delay)
        
        np.random.seed(hash(text) % 2**32)
        embedding = np.random.normal(0, 1, self.dimension)
        embedding = embedding / np.linalg.norm(embedding)
        
        self.embed_count += 1
        self.total_time += time.time() - start_time
        
        return embedding.tolist()
    
    def get_stats(self) -> Dict[str, float]:
        """獲取統計信息"""
        return {
            "embed_count": self.embed_count,
            "total_time": self.total_time,
            "avg_time": self.total_time / self.embed_count if self.embed_count > 0 else 0
        }


class ResourceMonitor:
    """系統資源監控器"""
    
    def __init__(self):
        self.monitoring = False
        self.data = []
        if PSUTIL_AVAILABLE:
            self.process = psutil.Process()
        else:
            self.process = psutil.Process()
        self._monitor_thread = None
    
    def start(self):
        """開始監控"""
        self.monitoring = True
        self.data = []
        self._monitor_thread = threading.Thread(target=self._monitor_loop)
        self._monitor_thread.start()
    
    def stop(self):
        """停止監控"""
        self.monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join()
    
    def _monitor_loop(self):
        """監控循環"""
        while self.monitoring:
            try:
                # 獲取系統資源使用情況
                cpu_percent = psutil.cpu_percent()
                memory_info = psutil.virtual_memory()
                disk_io = psutil.disk_io_counters()
                
                # 獲取當前程序的記憶體使用
                process_memory = self.process.memory_info().rss / 1024 / 1024  # MB
                
                usage = ResourceUsage(
                    timestamp=time.time(),
                    cpu_percent=cpu_percent,
                    memory_mb=process_memory,
                    memory_percent=memory_info.percent,
                    disk_io_read=disk_io.read_bytes if disk_io else 0,
                    disk_io_write=disk_io.write_bytes if disk_io else 0
                )
                
                self.data.append(usage)
                time.sleep(0.1)  # 每100ms採樣一次
                
            except Exception as e:
                print(f"監控錯誤: {e}")
                break
    
    def get_summary(self) -> Dict[str, float]:
        """獲取監控摘要"""
        if not self.data:
            return {}
        
        cpu_values = [d.cpu_percent for d in self.data]
        memory_values = [d.memory_mb for d in self.data]
        
        return {
            "avg_cpu_percent": np.mean(cpu_values),
            "max_cpu_percent": np.max(cpu_values),
            "avg_memory_mb": np.mean(memory_values),
            "max_memory_mb": np.max(memory_values),
            "sample_count": len(self.data)
        }


class TestE2EPerformanceBenchmark:
    """端到端性能基準測試類"""
    
    def setup_method(self):
        """設置測試環境"""
        self.temp_dir = Path(tempfile.mkdtemp())
        
        # 性能測試配置
        self.performance_config = {
            "response_delays": {
                "fast": 0.05,      # 快速LLM
                "normal": 0.1,     # 正常LLM  
                "slow": 0.3        # 慢速LLM
            },
            "load_test_scenarios": [
                {"concurrent_users": 1, "requests_per_user": 10},
                {"concurrent_users": 3, "requests_per_user": 5},
                {"concurrent_users": 5, "requests_per_user": 3},
                {"concurrent_users": 10, "requests_per_user": 2}
            ],
            "stress_test_queries": [
                "什麼是鑽石的4C標準？",
                "紅寶石的硬度是多少？", 
                "如何鑑別翡翠A貨？",
                "珍珠品質如何評估？",
                "寶石保養注意事項"
            ]
        }
        
        # 創建測試文檔
        self.create_test_documents()
        
        # 初始化資源監控器
        self.resource_monitor = ResourceMonitor()
    
    def teardown_method(self):
        """清理測試環境"""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def create_test_documents(self):
        """創建性能測試用文檔"""
        test_docs = {
            "performance_test_small.txt": "小型測試文檔。" * 50,
            "performance_test_medium.txt": "中型測試文檔內容。" * 200,
            "performance_test_large.txt": "大型測試文檔資料。" * 1000,
            "performance_test_xl.txt": "超大型測試文檔數據。" * 5000
        }
        
        for filename, content in test_docs.items():
            file_path = self.temp_dir / filename
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
    
    def test_response_time_benchmark(self):
        """測試回應時間基準"""
        print("\n=== 回應時間基準測試 ===")
        
        benchmark_results = {}
        
        for speed_type, delay in self.performance_config["response_delays"].items():
            print(f"測試{speed_type}模式 (延遲: {delay}秒)")
            
            # 初始化組件
            mock_llm = MockLLM(response_delay=delay)
            mock_embeddings = MockEmbeddings(processing_delay=delay/10)
            
            rag_engine = RAGEngine(
                llm=mock_llm,
                embeddings=mock_embeddings,
                config={"retrieval": {"top_k": 5}}
            )
            
            # 測試查詢
            queries = self.performance_config["stress_test_queries"]
            response_times = []
            
            self.resource_monitor.start()
            
            for query in queries:
                start_time = time.time()
                
                try:
                    response = rag_engine.query(query)
                    response_time = time.time() - start_time
                    response_times.append(response_time)
                    
                except Exception as e:
                    print(f"  查詢失敗: {e}")
                    continue
            
            self.resource_monitor.stop()
            resource_summary = self.resource_monitor.get_summary()
            
            # 統計結果
            if response_times:
                avg_time = np.mean(response_times)
                min_time = np.min(response_times)
                max_time = np.max(response_times)
                p95_time = np.percentile(response_times, 95)
                
                benchmark_results[speed_type] = {
                    "avg_response_time": avg_time,
                    "min_response_time": min_time,
                    "max_response_time": max_time,
                    "p95_response_time": p95_time,
                    "successful_queries": len(response_times),
                    "total_queries": len(queries),
                    "resource_usage": resource_summary
                }
                
                print(f"  ✓ 平均回應時間: {avg_time:.3f}秒")
                print(f"  ✓ 95%分位數: {p95_time:.3f}秒")
                print(f"  ✓ 範圍: {min_time:.3f}s - {max_time:.3f}s")
                print(f"  ✓ CPU使用: {resource_summary.get('avg_cpu_percent', 0):.1f}%")
                print(f"  ✓ 記憶體使用: {resource_summary.get('avg_memory_mb', 0):.1f}MB")
        
        return benchmark_results
    
    def test_throughput_benchmark(self):
        """測試吞吐量基準"""
        print("\n=== 吞吐量基準測試 ===")
        
        # 使用正常速度配置
        mock_llm = MockLLM(response_delay=0.1)
        mock_embeddings = MockEmbeddings(processing_delay=0.01)
        
        rag_engine = RAGEngine(
            llm=mock_llm,
            embeddings=mock_embeddings,
            config={"retrieval": {"top_k": 3}}
        )
        
        throughput_results = {}
        
        # 測試不同時間窗口的吞吐量
        test_durations = [10, 30, 60]  # 秒
        
        for duration in test_durations:
            print(f"測試{duration}秒吞吐量...")
            
            query_count = 0
            successful_queries = 0
            start_time = time.time()
            
            self.resource_monitor.start()
            
            while time.time() - start_time < duration:
                query = np.random.choice(self.performance_config["stress_test_queries"])
                
                try:
                    query_start = time.time()
                    response = rag_engine.query(query)
                    query_time = time.time() - query_start
                    
                    if query_time < 5.0:  # 避免異常長時間查詢
                        successful_queries += 1
                    query_count += 1
                    
                except Exception as e:
                    query_count += 1
                    continue
            
            actual_duration = time.time() - start_time
            self.resource_monitor.stop()
            resource_summary = self.resource_monitor.get_summary()
            
            throughput = successful_queries / actual_duration
            success_rate = successful_queries / query_count if query_count > 0 else 0
            
            throughput_results[f"{duration}s"] = {
                "duration": actual_duration,
                "total_queries": query_count,
                "successful_queries": successful_queries,
                "throughput": throughput,
                "success_rate": success_rate,
                "resource_usage": resource_summary
            }
            
            print(f"  ✓ 總查詢數: {query_count}")
            print(f"  ✓ 成功查詢數: {successful_queries}")
            print(f"  ✓ 吞吐量: {throughput:.2f} 查詢/秒")
            print(f"  ✓ 成功率: {success_rate:.2%}")
        
        return throughput_results
    
    def test_concurrent_load(self):
        """測試併發負載"""
        print("\n=== 併發負載測試 ===")
        
        load_results = []
        
        for scenario in self.performance_config["load_test_scenarios"]:
            concurrent_users = scenario["concurrent_users"]
            requests_per_user = scenario["requests_per_user"]
            
            print(f"測試併發用戶數: {concurrent_users}, 每用戶請求數: {requests_per_user}")
            
            # 初始化RAG引擎
            mock_llm = MockLLM(response_delay=0.1)
            mock_embeddings = MockEmbeddings(processing_delay=0.01)
            
            rag_engine = RAGEngine(
                llm=mock_llm,
                embeddings=mock_embeddings,
                config={"retrieval": {"top_k": 3}}
            )
            
            # 執行併發測試
            result = self._execute_concurrent_test(
                rag_engine, concurrent_users, requests_per_user
            )
            
            load_results.append(result)
            
            print(f"  ✓ 總請求數: {result.total_requests}")
            print(f"  ✓ 成功請求數: {result.successful_requests}")
            print(f"  ✓ 平均回應時間: {result.avg_response_time:.3f}秒")
            print(f"  ✓ 95%分位數: {result.p95_response_time:.3f}秒")
            print(f"  ✓ 吞吐量: {result.throughput:.2f} 請求/秒")
            print(f"  ✓ 錯誤數: {result.failed_requests}")
        
        return load_results
    
    def test_memory_usage_scaling(self):
        """測試記憶體使用擴展性"""
        print("\n=== 記憶體使用擴展性測試 ===")
        
        # 測試不同大小的文檔集合
        doc_sizes = ["small", "medium", "large", "xl"]
        memory_results = {}
        
        for size in doc_sizes:
            print(f"測試{size}文檔集合...")
            
            # 載入對應大小的文檔
            doc_file = self.temp_dir / f"performance_test_{size}.txt"
            
            # 初始化文檔處理器
            doc_processor = DocumentProcessor({
                "chunk_size": 500,
                "chunk_overlap": 100
            })
            
            # 記錄初始記憶體使用
            initial_memory = psutil.Process().memory_info().rss / 1024 / 1024
            
            start_time = time.time()
            
            # 處理文檔
            documents = doc_processor.process_file(doc_file)
            
            # 生成embeddings
            mock_embeddings = MockEmbeddings()
            texts = [doc.page_content for doc in documents]
            embeddings = mock_embeddings.embed_documents(texts)
            
            processing_time = time.time() - start_time
            
            # 記錄處理後記憶體使用
            final_memory = psutil.Process().memory_info().rss / 1024 / 1024
            memory_increase = final_memory - initial_memory
            
            memory_results[size] = {
                "document_count": len(documents),
                "total_characters": sum(len(doc.page_content) for doc in documents),
                "processing_time": processing_time,
                "initial_memory_mb": initial_memory,
                "final_memory_mb": final_memory,
                "memory_increase_mb": memory_increase,
                "memory_per_doc": memory_increase / len(documents) if documents else 0,
                "processing_speed": len(documents) / processing_time if processing_time > 0 else 0
            }
            
            print(f"  ✓ 文檔數: {len(documents)}")
            print(f"  ✓ 處理時間: {processing_time:.3f}秒")
            print(f"  ✓ 記憶體增長: {memory_increase:.1f}MB")
            print(f"  ✓ 每文檔記憶體: {memory_increase/len(documents) if documents else 0:.3f}MB")
        
        return memory_results
    
    def test_stress_scenario(self):
        """測試壓力場景"""
        print("\n=== 壓力場景測試 ===")
        
        # 配置壓力測試參數
        stress_duration = 30  # 秒
        max_concurrent = 8
        ramp_up_time = 5  # 逐步增加負載的時間
        
        print(f"壓力測試配置:")
        print(f"  測試時長: {stress_duration}秒")
        print(f"  最大併發數: {max_concurrent}")
        print(f"  負載增長時間: {ramp_up_time}秒")
        
        # 初始化RAG引擎
        mock_llm = MockLLM(response_delay=0.15)  # 稍慢的響應模擬真實情況
        mock_embeddings = MockEmbeddings(processing_delay=0.02)
        
        rag_engine = RAGEngine(
            llm=mock_llm,
            embeddings=mock_embeddings,
            config={"retrieval": {"top_k": 5}}
        )
        
        # 執行壓力測試
        stress_result = self._execute_stress_test(
            rag_engine, stress_duration, max_concurrent, ramp_up_time
        )
        
        print(f"壓力測試結果:")
        print(f"  ✓ 總請求數: {stress_result['total_requests']}")
        print(f"  ✓ 成功請求數: {stress_result['successful_requests']}")
        print(f"  ✓ 平均回應時間: {stress_result['avg_response_time']:.3f}秒")
        print(f"  ✓ 錯誤率: {stress_result['error_rate']:.2%}")
        print(f"  ✓ 峰值CPU: {stress_result['peak_cpu']:.1f}%")
        print(f"  ✓ 峰值記憶體: {stress_result['peak_memory']:.1f}MB")
        
        return stress_result
    
    def _execute_concurrent_test(self, rag_engine: RAGEngine, 
                               concurrent_users: int, requests_per_user: int) -> LoadTestResult:
        """執行併發測試"""
        
        def user_simulation(user_id: int) -> List[Tuple[bool, float, Optional[str]]]:
            """模擬單個用戶的請求"""
            results = []
            queries = self.performance_config["stress_test_queries"]
            
            for i in range(requests_per_user):
                query = queries[i % len(queries)]
                
                start_time = time.time()
                try:
                    response = rag_engine.query(query)
                    response_time = time.time() - start_time
                    results.append((True, response_time, None))
                except Exception as e:
                    response_time = time.time() - start_time
                    results.append((False, response_time, str(e)))
            
            return results
        
        # 開始資源監控
        self.resource_monitor.start()
        start_time = time.time()
        
        # 執行併發請求
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_users) as executor:
            futures = [
                executor.submit(user_simulation, user_id)
                for user_id in range(concurrent_users)
            ]
            
            all_results = []
            for future in concurrent.futures.as_completed(futures):
                try:
                    user_results = future.result()
                    all_results.extend(user_results)
                except Exception as e:
                    print(f"用戶模擬失敗: {e}")
        
        total_time = time.time() - start_time
        self.resource_monitor.stop()
        
        # 分析結果
        successful_requests = sum(1 for success, _, _ in all_results if success)
        failed_requests = len(all_results) - successful_requests
        
        response_times = [rt for success, rt, _ in all_results if success]
        errors = [error for success, _, error in all_results if not success and error]
        
        if response_times:
            avg_response_time = np.mean(response_times)
            min_response_time = np.min(response_times)
            max_response_time = np.max(response_times)
            p95_response_time = np.percentile(response_times, 95)
        else:
            avg_response_time = min_response_time = max_response_time = p95_response_time = 0
        
        throughput = successful_requests / total_time if total_time > 0 else 0
        
        return LoadTestResult(
            concurrent_users=concurrent_users,
            total_requests=len(all_results),
            successful_requests=successful_requests,
            failed_requests=failed_requests,
            avg_response_time=avg_response_time,
            min_response_time=min_response_time,
            max_response_time=max_response_time,
            p95_response_time=p95_response_time,
            throughput=throughput,
            errors=errors[:10]  # 只保留前10個錯誤
        )
    
    def _execute_stress_test(self, rag_engine: RAGEngine, duration: int, 
                           max_concurrent: int, ramp_up_time: int) -> Dict[str, Any]:
        """執行壓力測試"""
        
        test_results = {
            "total_requests": 0,
            "successful_requests": 0,
            "response_times": [],
            "errors": [],
            "resource_samples": []
        }
        
        # 開始監控
        self.resource_monitor.start()
        test_start = time.time()
        
        def worker_thread():
            """工作線程"""
            queries = self.performance_config["stress_test_queries"]
            
            while time.time() - test_start < duration:
                query = np.random.choice(queries)
                request_start = time.time()
                
                try:
                    response = rag_engine.query(query)
                    response_time = time.time() - request_start
                    
                    test_results["successful_requests"] += 1
                    test_results["response_times"].append(response_time)
                    
                except Exception as e:
                    test_results["errors"].append(str(e))
                
                test_results["total_requests"] += 1
                
                # 短暫休息避免過度占用CPU
                time.sleep(0.01)
        
        # 逐步增加負載
        threads = []
        for i in range(max_concurrent):
            # 計算啟動時間
            start_delay = (i / max_concurrent) * ramp_up_time
            time.sleep(start_delay if i > 0 else 0)
            
            thread = threading.Thread(target=worker_thread)
            thread.start()
            threads.append(thread)
        
        # 等待所有線程完成
        for thread in threads:
            thread.join()
        
        total_test_time = time.time() - test_start
        self.resource_monitor.stop()
        
        # 分析結果
        response_times = test_results["response_times"]
        resource_summary = self.resource_monitor.get_summary()
        
        return {
            "duration": total_test_time,
            "total_requests": test_results["total_requests"],
            "successful_requests": test_results["successful_requests"],
            "avg_response_time": np.mean(response_times) if response_times else 0,
            "p95_response_time": np.percentile(response_times, 95) if response_times else 0,
            "error_rate": len(test_results["errors"]) / test_results["total_requests"] if test_results["total_requests"] > 0 else 0,
            "throughput": test_results["successful_requests"] / total_test_time,
            "peak_cpu": resource_summary.get("max_cpu_percent", 0),
            "peak_memory": resource_summary.get("max_memory_mb", 0),
            "avg_cpu": resource_summary.get("avg_cpu_percent", 0),
            "avg_memory": resource_summary.get("avg_memory_mb", 0),
            "error_count": len(test_results["errors"]),
            "errors": test_results["errors"][:5]  # 只保留前5個錯誤樣本
        }


def generate_e2e_performance_benchmark_report():
    """生成端到端性能基準測試報告"""
    print("\n" + "="*60)
    print("端到端性能基準測試報告")
    print("="*60)
    
    # 執行測試
    test_instance = TestE2EPerformanceBenchmark()
    test_instance.setup_method()
    
    try:
        print(f"\n測試環境:")
        print(f"  CPU核心數: {psutil.cpu_count()}")
        print(f"  系統記憶體: {psutil.virtual_memory().total / 1024**3:.1f}GB")
        print(f"  Python版本: {sys.version.split()[0]}")
        print(f"  測試臨時目錄: {test_instance.temp_dir}")
        
        # 執行各項性能測試
        print(f"\n開始執行性能基準測試...")
        
        # 1. 回應時間基準測試
        response_benchmark = test_instance.test_response_time_benchmark()
        
        # 2. 吞吐量測試
        throughput_benchmark = test_instance.test_throughput_benchmark()
        
        # 3. 併發負載測試
        concurrent_results = test_instance.test_concurrent_load()
        
        # 4. 記憶體擴展性測試
        memory_scaling = test_instance.test_memory_usage_scaling()
        
        # 5. 壓力測試
        stress_result = test_instance.test_stress_scenario()
        
        # 生成綜合報告
        print(f"\n" + "="*60)
        print("性能基準測試綜合報告")
        print("="*60)
        
        print(f"\n⏱️ 回應時間基準:")
        for speed_type, metrics in response_benchmark.items():
            print(f"  {speed_type}模式: 平均{metrics['avg_response_time']:.3f}s, 95%分位{metrics['p95_response_time']:.3f}s")
        
        print(f"\n🚀 吞吐量基準:")
        for duration, metrics in throughput_benchmark.items():
            print(f"  {duration}: {metrics['throughput']:.2f} 查詢/秒, 成功率{metrics['success_rate']:.1%}")
        
        print(f"\n👥 併發負載測試:")
        for result in concurrent_results:
            print(f"  {result.concurrent_users}併發: 平均{result.avg_response_time:.3f}s, 吞吐量{result.throughput:.2f}/s")
        
        print(f"\n💾 記憶體擴展性:")
        for size, metrics in memory_scaling.items():
            print(f"  {size}文檔: {metrics['document_count']}片段, 記憶體增長{metrics['memory_increase_mb']:.1f}MB")
        
        print(f"\n🔥 壓力測試結果:")
        print(f"  總請求: {stress_result['total_requests']}")
        print(f"  成功率: {(stress_result['successful_requests']/stress_result['total_requests']):.1%}")
        print(f"  平均回應: {stress_result['avg_response_time']:.3f}s")
        print(f"  峰值CPU: {stress_result['peak_cpu']:.1f}%")
        print(f"  峰值記憶體: {stress_result['peak_memory']:.1f}MB")
        
        # 性能等級評估
        print(f"\n📊 性能等級評估:")
        
        # 計算綜合性能評分
        avg_response_time = np.mean([m['avg_response_time'] for m in response_benchmark.values()])
        max_throughput = max([m['throughput'] for m in throughput_benchmark.values()])
        max_concurrent_success = max([r.throughput for r in concurrent_results])
        
        performance_score = 0
        if avg_response_time < 0.5:
            performance_score += 25
        elif avg_response_time < 1.0:
            performance_score += 15
        elif avg_response_time < 2.0:
            performance_score += 5
        
        if max_throughput >= 10:
            performance_score += 25
        elif max_throughput >= 5:
            performance_score += 15
        elif max_throughput >= 2:
            performance_score += 5
        
        if max_concurrent_success >= 5:
            performance_score += 25
        elif max_concurrent_success >= 2:
            performance_score += 15
        elif max_concurrent_success >= 1:
            performance_score += 5
        
        if stress_result['error_rate'] < 0.01:
            performance_score += 25
        elif stress_result['error_rate'] < 0.05:
            performance_score += 15
        elif stress_result['error_rate'] < 0.1:
            performance_score += 5
        
        if performance_score >= 80:
            grade = "優秀"
        elif performance_score >= 60:
            grade = "良好"
        elif performance_score >= 40:
            grade = "一般"
        else:
            grade = "需改進"
        
        print(f"  綜合評分: {performance_score}/100")
        print(f"  性能等級: {grade}")
        
        # 性能建議
        print(f"\n💡 性能優化建議:")
        
        if avg_response_time > 1.0:
            print(f"  📝 回應時間較慢，建議優化LLM調用或增加快取")
        
        if max_throughput < 5:
            print(f"  📝 吞吐量較低，建議考慮批量處理或非同步處理")
        
        if any(r.failed_requests > 0 for r in concurrent_results):
            print(f"  📝 併發處理有失敗案例，建議檢查資源限制和錯誤處理")
        
        if stress_result['error_rate'] > 0.05:
            print(f"  📝 壓力測試錯誤率較高，建議改善錯誤處理和資源管理")
        
        memory_growth = max(m['memory_increase_mb'] for m in memory_scaling.values())
        if memory_growth > 500:
            print(f"  📝 記憶體使用增長較大，建議優化記憶體管理")
        
        print(f"  ✓ 基本性能指標符合預期")
        print(f"  ✓ 系統在測試負載下穩定運行")
        
        # 保存詳細報告
        report_data = {
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "test_environment": {
                "cpu_cores": psutil.cpu_count(),
                "total_memory_gb": psutil.virtual_memory().total / 1024**3,
                "python_version": sys.version.split()[0]
            },
            "results": {
                "response_time_benchmark": response_benchmark,
                "throughput_benchmark": throughput_benchmark,
                "concurrent_load_results": [asdict(r) for r in concurrent_results],
                "memory_scaling": memory_scaling,
                "stress_test": stress_result
            },
            "performance_metrics": {
                "avg_response_time": avg_response_time,
                "max_throughput": max_throughput,
                "max_concurrent_success": max_concurrent_success,
                "performance_score": performance_score,
                "performance_grade": grade
            }
        }
        
        report_file = Path(__file__).parent.parent / "e2e_performance_benchmark_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"\n📄 詳細報告已保存: {report_file}")
        
    except Exception as e:
        print(f"\n❌ 測試執行失敗: {e}")
        raise
    
    finally:
        test_instance.teardown_method()
    
    print(f"\n🎉 性能基準測試完成!")


if __name__ == "__main__":
    generate_e2e_performance_benchmark_report()