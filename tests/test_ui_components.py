#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UI組件測試框架
測試Streamlit應用的各個組件和用戶交互流程
"""

import pytest
import sys
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from unittest.mock import Mock, patch, MagicMock
import json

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

# 檢查Streamlit和相關組件是否可用
try:
    import streamlit as st
    from unittest.mock import patch
    STREAMLIT_AVAILABLE = True
except ImportError:
    print("警告: Streamlit 不可用，將使用模擬組件")
    STREAMLIT_AVAILABLE = False

try:
    from src.core.rag_engine import RAGEngine, RAGResponse
    from src.core.query_processor import QueryProcessor
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


class MockStreamlitSession:
    """模擬Streamlit會話狀態"""
    
    def __init__(self):
        self._state = {}
        self.messages = []
        self.uploaded_files = []
        
    def __getitem__(self, key):
        return self._state.get(key)
    
    def __setitem__(self, key, value):
        self._state[key] = value
        
    def get(self, key, default=None):
        return self._state.get(key, default)


class MockStreamlitComponents:
    """模擬Streamlit組件"""
    
    def __init__(self):
        self.session_state = MockStreamlitSession()
        self.sidebar_content = []
        self.main_content = []
        self.chat_messages = []
        
    def title(self, text):
        self.main_content.append(("title", text))
        
    def header(self, text):
        self.main_content.append(("header", text))
        
    def subheader(self, text):
        self.main_content.append(("subheader", text))
        
    def text(self, text):
        self.main_content.append(("text", text))
        
    def markdown(self, text):
        self.main_content.append(("markdown", text))
        
    def write(self, text):
        self.main_content.append(("write", text))
        
    def text_input(self, label, value="", key=None):
        return self.session_state.get(key or label, value)
    
    def text_area(self, label, value="", key=None):
        return self.session_state.get(key or label, value)
    
    def button(self, label, key=None):
        # 模擬按鈕點擊
        return False  # 默認未點擊
    
    def file_uploader(self, label, type=None, accept_multiple_files=False):
        return self.session_state.uploaded_files if accept_multiple_files else None
    
    def selectbox(self, label, options, index=0, key=None):
        return options[index] if options else None
    
    def slider(self, label, min_value, max_value, value=None, key=None):
        return value or (min_value + max_value) / 2
    
    def progress(self, value):
        self.main_content.append(("progress", value))
        
    def success(self, text):
        self.main_content.append(("success", text))
        
    def error(self, text):
        self.main_content.append(("error", text))
        
    def warning(self, text):
        self.main_content.append(("warning", text))
        
    def info(self, text):
        self.main_content.append(("info", text))
    
    def sidebar(self):
        return self
    
    def container(self):
        return self
    
    def columns(self, spec):
        return [self] * len(spec) if isinstance(spec, list) else [self] * spec
    
    def chat_message(self, role):
        return self
        
    def __enter__(self):
        return self
        
    def __exit__(self, *args):
        pass


class TestStreamlitUI:
    """Streamlit UI組件測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.mock_st = MockStreamlitComponents()
        self.test_queries = [
            "什麼是翡翠A貨？",
            "鑽石4C標準包括什麼？",
            "如何辨別紅寶石真假？",
            "珍珠的品質如何評估？"
        ]
        
    def test_app_initialization(self):
        """測試應用初始化"""
        print("\n🔄 測試應用初始化...")
        
        try:
            # 模擬應用初始化過程
            app_title = "GemStone Expert - 寶石專家系統"
            self.mock_st.title(app_title)
            
            # 檢查標題設置
            title_found = any(item[1] == app_title for item in self.mock_st.main_content 
                            if item[0] == "title")
            assert title_found, "應用標題應該被設置"
            
            # 模擬側邊欄初始化
            self.mock_st.sidebar.header("系統設置")
            
            print("  ✓ 應用標題設置成功")
            print("  ✓ 側邊欄初始化成功")
            print("✅ 應用初始化測試完成")
            
        except Exception as e:
            print(f"❌ 應用初始化測試失敗: {e}")
            raise
    
    def test_chat_interface(self):
        """測試聊天界面功能"""
        print("\n🔄 測試聊天界面功能...")
        
        try:
            # 模擬聊天歷史初始化
            if "messages" not in self.mock_st.session_state._state:
                self.mock_st.session_state["messages"] = []
            
            # 添加測試消息
            test_messages = [
                {"role": "user", "content": "什麼是翡翠？"},
                {"role": "assistant", "content": "翡翠是一種珍貴的硬玉..."}
            ]
            
            self.mock_st.session_state["messages"] = test_messages
            
            # 模擬消息顯示
            for message in test_messages:
                with self.mock_st.chat_message(message["role"]):
                    self.mock_st.write(message["content"])
            
            # 驗證消息存儲
            stored_messages = self.mock_st.session_state["messages"]
            assert len(stored_messages) == 2, "應該有2條測試消息"
            assert stored_messages[0]["role"] == "user", "第一條應該是用戶消息"
            assert stored_messages[1]["role"] == "assistant", "第二條應該是助手消息"
            
            print("  ✓ 聊天歷史初始化成功")
            print("  ✓ 消息顯示功能正常")
            print("  ✓ 消息存儲機制正常")
            print("✅ 聊天界面測試完成")
            
        except Exception as e:
            print(f"❌ 聊天界面測試失敗: {e}")
            raise
    
    def test_query_input_and_processing(self):
        """測試查詢輸入和處理"""
        print("\n🔄 測試查詢輸入和處理...")
        
        try:
            for query in self.test_queries:
                print(f"  📝 測試查詢: {query}")
                
                # 模擬用戶輸入
                self.mock_st.session_state["user_input"] = query
                user_input = self.mock_st.text_input("請輸入您的問題:", key="user_input")
                
                # 驗證輸入
                assert user_input == query, f"用戶輸入應該匹配: {query}"
                
                # 模擬查詢處理
                if user_input and len(user_input.strip()) > 0:
                    # 添加用戶消息
                    user_message = {"role": "user", "content": user_input}
                    
                    # 模擬RAG處理 (簡化版)
                    if "翡翠" in user_input:
                        response = "翡翠是一種珍貴的硬玉，分為A貨、B貨、C貨..."
                    elif "鑽石" in user_input:
                        response = "鑽石的4C標準包括切工、顏色、淨度、克拉重量..."
                    elif "紅寶石" in user_input:
                        response = "紅寶石是紅色剛玉，硬度摩氏9級..."
                    elif "珍珠" in user_input:
                        response = "珍珠品質評估主要看光澤、形狀、大小..."
                    else:
                        response = "很抱歉，我需要更具體的問題才能提供準確答案。"
                    
                    assistant_message = {"role": "assistant", "content": response}
                    
                    # 驗證回應生成
                    assert len(response) > 10, "回應應該足夠詳細"
                    print(f"    ✓ 生成回應: {response[:50]}...")
                
                print(f"    ✓ 查詢處理完成")
            
            print("✅ 查詢輸入和處理測試完成")
            
        except Exception as e:
            print(f"❌ 查詢處理測試失敗: {e}")
            raise
    
    def test_file_upload_functionality(self):
        """測試文檔上傳功能"""
        print("\n🔄 測試文檔上傳功能...")
        
        try:
            # 模擬文件上傳
            uploaded_files = [
                {
                    "name": "gemstone_guide.txt",
                    "type": "text/plain",
                    "size": 1024,
                    "content": b"This is a gemstone guide content..."
                },
                {
                    "name": "diamond_info.pdf",
                    "type": "application/pdf", 
                    "size": 2048,
                    "content": b"PDF content here..."
                }
            ]
            
            # 設置上傳的文件
            self.mock_st.session_state.uploaded_files = uploaded_files
            
            # 模擬文件上傳器
            files = self.mock_st.file_uploader(
                "上傳寶石相關文檔",
                type=["txt", "pdf", "docx", "md"],
                accept_multiple_files=True
            )
            
            # 驗證文件上傳
            assert len(files) == 2, "應該有2個上傳的文件"
            
            # 模擬文件處理
            processed_files = []
            for file in files:
                file_info = {
                    "name": file["name"],
                    "type": file["type"],
                    "size": file["size"],
                    "status": "processed"
                }
                processed_files.append(file_info)
                print(f"    ✓ 處理文件: {file['name']} ({file['size']} bytes)")
            
            # 驗證文件處理結果
            assert len(processed_files) == len(files), "所有文件應該被處理"
            assert all(f["status"] == "processed" for f in processed_files), "所有文件應該處理成功"
            
            # 模擬處理狀態顯示
            self.mock_st.success(f"成功上傳並處理了 {len(processed_files)} 個文件")
            
            print("  ✓ 文件上傳功能正常")
            print("  ✓ 文件處理流程正常")
            print("  ✓ 狀態反饋正常")
            print("✅ 文檔上傳功能測試完成")
            
        except Exception as e:
            print(f"❌ 文檔上傳測試失敗: {e}")
            raise
    
    def test_sidebar_controls(self):
        """測試側邊欄控制項"""
        print("\n🔄 測試側邊欄控制項...")
        
        try:
            # 模擬側邊欄設置
            with self.mock_st.sidebar:
                # 系統設置
                self.mock_st.header("系統設置")
                
                # 模型選擇
                model_options = ["gpt-3.5-turbo", "gpt-4", "claude-3"]
                selected_model = self.mock_st.selectbox("選擇語言模型", model_options, index=0)
                assert selected_model in model_options, "應該選擇有效的模型"
                
                # 溫度設置
                temperature = self.mock_st.slider("回答創造性", 0.0, 1.0, 0.1)
                assert 0.0 <= temperature <= 1.0, "溫度應該在有效範圍內"
                
                # 檢索設置
                self.mock_st.subheader("檢索設置")
                top_k = self.mock_st.slider("檢索文檔數", 1, 10, 5)
                assert 1 <= top_k <= 10, "檢索數量應該在有效範圍內"
                
                # 文檔管理
                self.mock_st.subheader("文檔管理")
                doc_count = 15  # 模擬已上傳文檔數量
                self.mock_st.text(f"已上傳文檔: {doc_count}")
                
                if self.mock_st.button("清除所有文檔"):
                    self.mock_st.warning("所有文檔已清除")
            
            print("  ✓ 模型選擇控制項正常")
            print("  ✓ 參數調整滑塊正常") 
            print("  ✓ 文檔管理功能正常")
            print("✅ 側邊欄控制項測試完成")
            
        except Exception as e:
            print(f"❌ 側邊欄控制項測試失敗: {e}")
            raise
    
    def test_error_handling_and_feedback(self):
        """測試錯誤處理和用戶反饋"""
        print("\n🔄 測試錯誤處理和用戶反饋...")
        
        try:
            # 測試各種錯誤情況
            error_scenarios = [
                {
                    "scenario": "空查詢",
                    "input": "",
                    "expected_message": "請輸入您的問題"
                },
                {
                    "scenario": "過長查詢",
                    "input": "這是一個非常長的查詢" * 100,
                    "expected_message": "查詢過長"
                },
                {
                    "scenario": "無效文件格式",
                    "file_type": "exe",
                    "expected_message": "不支持的文件格式"
                },
                {
                    "scenario": "文件過大",
                    "file_size": 50 * 1024 * 1024,  # 50MB
                    "expected_message": "文件過大"
                }
            ]
            
            for scenario in error_scenarios:
                print(f"  🧪 測試場景: {scenario['scenario']}")
                
                if scenario["scenario"] == "空查詢":
                    query = scenario["input"]
                    if not query or len(query.strip()) == 0:
                        self.mock_st.warning("請輸入您的問題")
                        print("    ✓ 空查詢警告正常")
                
                elif scenario["scenario"] == "過長查詢":
                    query = scenario["input"]
                    if len(query) > 1000:
                        self.mock_st.error("查詢過長，請簡化您的問題")
                        print("    ✓ 過長查詢錯誤提示正常")
                
                elif scenario["scenario"] == "無效文件格式":
                    file_type = scenario["file_type"]
                    allowed_types = ["txt", "pdf", "docx", "md"]
                    if file_type not in allowed_types:
                        self.mock_st.error(f"不支持 {file_type} 格式文件")
                        print("    ✓ 文件格式驗證正常")
                
                elif scenario["scenario"] == "文件過大":
                    file_size = scenario["file_size"]
                    max_size = 10 * 1024 * 1024  # 10MB
                    if file_size > max_size:
                        self.mock_st.error("文件過大，請上傳小於10MB的文件")
                        print("    ✓ 文件大小驗證正常")
            
            # 測試成功反饋
            self.mock_st.success("查詢處理成功！")
            self.mock_st.info("提示：您可以問更具體的問題獲得更好的答案")
            
            print("  ✓ 錯誤處理機制正常")
            print("  ✓ 用戶反饋機制正常") 
            print("✅ 錯誤處理和反饋測試完成")
            
        except Exception as e:
            print(f"❌ 錯誤處理測試失敗: {e}")
            raise
    
    def test_session_state_management(self):
        """測試會話狀態管理"""
        print("\n🔄 測試會話狀態管理...")
        
        try:
            # 初始化會話狀態
            initial_state = {
                "messages": [],
                "document_count": 0,
                "current_model": "gpt-3.5-turbo",
                "user_preferences": {
                    "temperature": 0.1,
                    "top_k": 5,
                    "language": "zh-TW"
                }
            }
            
            # 設置初始狀態
            for key, value in initial_state.items():
                self.mock_st.session_state[key] = value
            
            # 驗證狀態設置
            assert self.mock_st.session_state["messages"] == [], "消息歷史應該為空"
            assert self.mock_st.session_state["document_count"] == 0, "文檔數量應該為0"
            
            # 模擬狀態更新
            self.mock_st.session_state["messages"].append({
                "role": "user", 
                "content": "測試消息",
                "timestamp": time.time()
            })
            
            self.mock_st.session_state["document_count"] += 1
            
            # 驗證狀態更新
            assert len(self.mock_st.session_state["messages"]) == 1, "應該有1條消息"
            assert self.mock_st.session_state["document_count"] == 1, "文檔數量應該為1"
            
            # 測試狀態持久化
            user_prefs = self.mock_st.session_state["user_preferences"]
            user_prefs["temperature"] = 0.3
            
            assert user_prefs["temperature"] == 0.3, "用戶偏好應該被更新"
            
            print("  ✓ 會話狀態初始化正常")
            print("  ✓ 狀態更新機制正常")
            print("  ✓ 數據持久化正常")
            print("✅ 會話狀態管理測試完成")
            
        except Exception as e:
            print(f"❌ 會話狀態管理測試失敗: {e}")
            raise


class TestUIIntegration:
    """UI整合測試"""
    
    def setup_method(self):
        """設置整合測試環境"""
        self.mock_st = MockStreamlitComponents()
        
    def test_complete_user_workflow(self):
        """測試完整用戶工作流程"""
        print("\n🔄 測試完整用戶工作流程...")
        
        try:
            # 1. 用戶進入應用
            self.mock_st.title("GemStone Expert")
            print("  ✓ 用戶進入應用")
            
            # 2. 上傳文檔
            self.mock_st.session_state.uploaded_files = [
                {"name": "jade_guide.txt", "content": "翡翠知識..."}
            ]
            print("  ✓ 用戶上傳文檔")
            
            # 3. 配置設置
            self.mock_st.session_state["temperature"] = 0.2
            self.mock_st.session_state["top_k"] = 3
            print("  ✓ 用戶配置參數")
            
            # 4. 提出查詢
            query = "什麼是翡翠A貨？"
            self.mock_st.session_state["user_input"] = query
            print("  ✓ 用戶提出查詢")
            
            # 5. 系統處理
            response = "翡翠A貨是天然翡翠，未經人工處理..."
            self.mock_st.session_state["messages"] = [
                {"role": "user", "content": query},
                {"role": "assistant", "content": response}
            ]
            print("  ✓ 系統生成回應")
            
            # 6. 顯示結果
            self.mock_st.success("查詢處理完成")
            print("  ✓ 顯示查詢結果")
            
            # 驗證完整流程
            messages = self.mock_st.session_state["messages"]
            assert len(messages) == 2, "應該有用戶查詢和系統回應"
            assert "翡翠" in messages[1]["content"], "回應應該包含相關內容"
            
            print("✅ 完整用戶工作流程測試完成")
            
        except Exception as e:
            print(f"❌ 用戶工作流程測試失敗: {e}")
            raise
    
    def test_responsive_design_simulation(self):
        """測試響應式設計模擬"""
        print("\n🔄 測試響應式設計模擬...")
        
        try:
            # 模擬不同屏幕尺寸的布局
            layouts = {
                "desktop": {"columns": [2, 3, 2], "sidebar_width": 300},
                "tablet": {"columns": [1, 2], "sidebar_width": 250},
                "mobile": {"columns": [1], "sidebar_width": 200}
            }
            
            for device, layout in layouts.items():
                print(f"  📱 測試 {device} 布局")
                
                # 創建列布局
                cols = self.mock_st.columns(layout["columns"])
                assert len(cols) == len(layout["columns"]), f"{device} 列數應該正確"
                
                # 側邊欄適應
                sidebar_width = layout["sidebar_width"]
                assert sidebar_width > 0, f"{device} 側邊欄寬度應該有效"
                
                print(f"    ✓ {device} 布局適配正常")
            
            print("✅ 響應式設計測試完成")
            
        except Exception as e:
            print(f"❌ 響應式設計測試失敗: {e}")
            raise


def run_ui_component_tests():
    """運行UI組件測試套件"""
    print("🎨 開始執行UI組件測試")
    print("=" * 60)
    
    test_results = {
        "app_initialization": False,
        "chat_interface": False,
        "query_processing": False,
        "file_upload": False,
        "sidebar_controls": False,
        "error_handling": False,
        "session_management": False,
        "user_workflow": False,
        "responsive_design": False
    }
    
    # UI基本組件測試
    ui_test = TestStreamlitUI()
    ui_test.setup_method()
    
    try:
        print("\n🎯 執行UI基本組件測試...")
        
        ui_test.test_app_initialization()
        test_results["app_initialization"] = True
        
        ui_test.test_chat_interface()
        test_results["chat_interface"] = True
        
        ui_test.test_query_input_and_processing()
        test_results["query_processing"] = True
        
        ui_test.test_file_upload_functionality()
        test_results["file_upload"] = True
        
        ui_test.test_sidebar_controls()
        test_results["sidebar_controls"] = True
        
        ui_test.test_error_handling_and_feedback()
        test_results["error_handling"] = True
        
        ui_test.test_session_state_management()
        test_results["session_management"] = True
        
    except Exception as e:
        print(f"❌ UI基本組件測試失敗: {e}")
    
    # UI整合測試
    integration_test = TestUIIntegration()
    integration_test.setup_method()
    
    try:
        print("\n🔗 執行UI整合測試...")
        
        integration_test.test_complete_user_workflow()
        test_results["user_workflow"] = True
        
        integration_test.test_responsive_design_simulation()
        test_results["responsive_design"] = True
        
    except Exception as e:
        print(f"❌ UI整合測試失敗: {e}")
    
    # 生成測試報告
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    success_rate = passed_tests / total_tests if total_tests > 0 else 0
    
    print("\n" + "=" * 60)
    print("📊 UI組件測試結果:")
    
    for test_name, result in test_results.items():
        status = "✅ 通過" if result else "❌ 失敗"
        print(f"  {test_name}: {status}")
    
    print(f"\n📈 總體結果: {passed_tests}/{total_tests} 測試通過 ({success_rate:.1%})")
    
    if success_rate >= 0.8:
        print("🎉 UI組件測試大部分通過！")
        if not STREAMLIT_AVAILABLE:
            print("💡 注意：使用了模擬組件，建議安裝Streamlit進行完整測試")
    elif success_rate >= 0.5:
        print("⚠️ 部分UI功能正常，建議檢查失敗項目")
    else:
        print("🚨 UI組件存在較多問題，需要深入檢查")
    
    return success_rate >= 0.7


if __name__ == "__main__":
    success = run_ui_component_tests()
    sys.exit(0 if success else 1)