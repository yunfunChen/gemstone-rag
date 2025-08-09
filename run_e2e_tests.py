#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端測試執行腳本
運行完整的端到端測試套件並生成詳細報告
"""

import os
import sys
import argparse
import time
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

# 設定輸出編碼
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())

# 確保可以導入 tests 模組
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def run_test_module(module_name: str, test_function: str) -> Dict[str, Any]:
    """運行測試模組"""
    print(f"\n{'='*60}")
    print(f"執行 {module_name} 測試")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # 動態導入測試模組
        if module_name == "data_processing":
            from tests.test_e2e_data_processing import generate_e2e_data_processing_report
            generate_e2e_data_processing_report()
            
        elif module_name == "rag_functionality":
            from tests.test_e2e_rag_functionality import generate_e2e_rag_functionality_report
            generate_e2e_rag_functionality_report()
            
        elif module_name == "performance_benchmark":
            from tests.test_e2e_performance_benchmark import generate_e2e_performance_benchmark_report
            generate_e2e_performance_benchmark_report()
            
        elif module_name == "comprehensive":
            from tests.test_e2e_comprehensive import generate_e2e_comprehensive_report
            generate_e2e_comprehensive_report()
            
        else:
            raise ValueError(f"未知的測試模組: {module_name}")
        
        duration = time.time() - start_time
        
        return {
            "status": "success",
            "duration": duration,
            "module": module_name
        }
        
    except Exception as e:
        duration = time.time() - start_time
        
        return {
            "status": "failed",
            "duration": duration,
            "module": module_name,
            "error": str(e)
        }


def check_prerequisites() -> Dict[str, Any]:
    """檢查測試前置條件"""
    print(f"檢查測試前置條件...")
    
    checks = {
        "python_version": sys.version_info >= (3, 9),
        "test_data_dir": (project_root / "data" / "raw").exists(),
        "src_directory": (project_root / "src").exists(),
        "tests_directory": (project_root / "tests").exists(),
        "config_directory": (project_root / "config").exists()
    }
    
    # 檢查必要的Python包
    required_packages = [
        "numpy", "pytest", "psutil", "pathlib", "json", "time", "threading", "concurrent.futures"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    checks["required_packages"] = len(missing_packages) == 0
    
    # 檢查測試數據
    test_data_files = [
        "diamond_4c_guide.txt",
        "certification_guide.md", 
        "jade_guide.html",
        "gemstone_faq.json"
    ]
    
    existing_data_files = 0
    data_dir = project_root / "data" / "raw"
    
    if data_dir.exists():
        for filename in test_data_files:
            if (data_dir / filename).exists():
                existing_data_files += 1
    
    checks["test_data_completeness"] = existing_data_files / len(test_data_files)
    
    # 輸出檢查結果
    print(f"前置條件檢查結果:")
    for check_name, result in checks.items():
        if isinstance(result, bool):
            status = "✓" if result else "✗"
            print(f"  {check_name}: {status}")
        elif isinstance(result, (int, float)):
            print(f"  {check_name}: {result:.2%}" if result <= 1 else f"  {check_name}: {result}")
    
    if missing_packages:
        print(f"\n缺少的Python包: {', '.join(missing_packages)}")
    
    all_passed = all(checks[k] for k in checks if isinstance(checks[k], bool))
    data_sufficient = checks["test_data_completeness"] >= 0.5
    
    return {
        "all_checks_passed": all_passed and data_sufficient,
        "details": checks,
        "missing_packages": missing_packages
    }


def generate_summary_report(test_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """生成測試摘要報告"""
    
    total_tests = len(test_results)
    successful_tests = sum(1 for r in test_results if r["status"] == "success")
    failed_tests = total_tests - successful_tests
    total_duration = sum(r["duration"] for r in test_results)
    
    summary = {
        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
        "total_tests": total_tests,
        "successful_tests": successful_tests,
        "failed_tests": failed_tests,
        "success_rate": successful_tests / total_tests if total_tests > 0 else 0,
        "total_duration": total_duration,
        "test_results": test_results
    }
    
    return summary


def save_summary_report(summary: Dict[str, Any]) -> None:
    """保存摘要報告"""
    report_file = project_root / "e2e_test_summary.json"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n📊 測試摘要報告已保存: {report_file}")


def main():
    """主函數"""
    parser = argparse.ArgumentParser(description="端到端測試執行腳本")
    parser.add_argument(
        "--modules",
        nargs="+",
        default=["data_processing", "rag_functionality", "performance_benchmark", "comprehensive"],
        choices=["data_processing", "rag_functionality", "performance_benchmark", "comprehensive"],
        help="選擇要執行的測試模組"
    )
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="跳過前置條件檢查"
    )
    parser.add_argument(
        "--quick",
        action="store_true", 
        help="快速測試模式（跳過性能基準測試）"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="報告輸出目錄"
    )
    
    args = parser.parse_args()
    
    print(f"🚀 寶石RAG系統端到端測試執行腳本")
    print(f"=" * 60)
    print(f"執行時間: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"項目路徑: {project_root}")
    print(f"Python版本: {sys.version.split()[0]}")
    
    # 快速模式配置
    if args.quick:
        if "performance_benchmark" in args.modules:
            args.modules.remove("performance_benchmark")
        print(f"⚡ 快速測試模式已啟用")
    
    print(f"計劃執行的測試模組: {', '.join(args.modules)}")
    
    # 前置條件檢查
    if not args.skip_checks:
        prerequisites = check_prerequisites()
        
        if not prerequisites["all_checks_passed"]:
            print(f"\n❌ 前置條件檢查未通過，部分測試可能失敗")
            
            if prerequisites["missing_packages"]:
                print(f"請安裝缺少的Python包:")
                print(f"pip install {' '.join(prerequisites['missing_packages'])}")
            
            response = input("\n是否繼續執行測試? (y/N): ")
            if response.lower() != 'y':
                print("測試已取消")
                return
        else:
            print(f"✅ 前置條件檢查通過")
    
    # 執行測試
    print(f"\n🧪 開始執行端到端測試...")
    overall_start_time = time.time()
    
    test_results = []
    
    for module in args.modules:
        result = run_test_module(module, f"generate_e2e_{module}_report")
        test_results.append(result)
        
        if result["status"] == "success":
            print(f"✅ {module} 測試完成 ({result['duration']:.1f}秒)")
        else:
            print(f"❌ {module} 測試失敗: {result['error']}")
    
    overall_duration = time.time() - overall_start_time
    
    # 生成摘要報告
    print(f"\n" + "=" * 60)
    print("測試執行摘要")
    print("=" * 60)
    
    summary = generate_summary_report(test_results)
    
    print(f"\n📊 總體結果:")
    print(f"  執行時間: {overall_duration:.1f}秒")
    print(f"  測試模組數: {summary['total_tests']}")
    print(f"  成功數: {summary['successful_tests']}")
    print(f"  失敗數: {summary['failed_tests']}")
    print(f"  成功率: {summary['success_rate']:.1%}")
    
    print(f"\n📋 詳細結果:")
    for result in test_results:
        status_icon = "✅" if result["status"] == "success" else "❌"
        print(f"  {status_icon} {result['module']}: {result['duration']:.1f}秒")
        if result["status"] == "failed":
            print(f"    錯誤: {result['error']}")
    
    # 保存摘要報告
    save_summary_report(summary)
    
    # 測試結果分析
    print(f"\n" + "=" * 60)
    print("測試結果分析")
    print("=" * 60)
    
    if summary["success_rate"] == 1.0:
        print(f"🎉 所有測試都成功完成！系統狀態良好。")
        next_steps = [
            "可以考慮部署到測試環境",
            "建立定期自動化測試",
            "添加更多測試案例"
        ]
    elif summary["success_rate"] >= 0.8:
        print(f"👍 大部分測試成功，系統基本功能正常。")
        next_steps = [
            "修復失敗的測試",
            "分析錯誤原因",
            "優化失敗的功能模組"
        ]
    elif summary["success_rate"] >= 0.5:
        print(f"⚠️ 部分測試失敗，需要重點關注。")
        next_steps = [
            "優先修復失敗的測試",
            "檢查系統配置",
            "可能需要重新設計部分功能"
        ]
    else:
        print(f"❌ 大量測試失敗，系統存在嚴重問題。")
        next_steps = [
            "立即停止部署計劃",
            "全面檢查系統架構",
            "逐步修復基礎功能"
        ]
    
    print(f"\n📋 建議的下一步行動:")
    for i, step in enumerate(next_steps, 1):
        print(f"  {i}. {step}")
    
    # 生成的報告文件列表
    print(f"\n📄 生成的報告文件:")
    report_files = [
        "e2e_test_summary.json",
        "e2e_data_processing_report.json",
        "e2e_rag_functionality_report.json", 
        "e2e_performance_benchmark_report.json",
        "e2e_comprehensive_test_report.json"
    ]
    
    for filename in report_files:
        filepath = project_root / filename
        if filepath.exists():
            print(f"  ✓ {filename} ({filepath.stat().st_size} bytes)")
        else:
            print(f"  ✗ {filename} (未生成)")
    
    print(f"\n🎊 端到端測試執行完成!")
    
    # 返回適當的退出代碼
    exit_code = 0 if summary["success_rate"] >= 0.8 else 1
    sys.exit(exit_code)


if __name__ == "__main__":
    main()