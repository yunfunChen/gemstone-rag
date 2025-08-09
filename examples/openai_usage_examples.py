#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenAI API 使用範例
展示各種 AI 功能的實際使用方法
"""

import os
import sys
from dotenv import load_dotenv

# 設定輸出編碼
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())

# 添加源碼路徑
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'src'))


def example_basic_questions():
    """範例1: 基本寶石問題"""
    from core.rag_engine import RAGEngine
    
    print("🔮 範例1: 基本寶石諮詢")
    print("=" * 40)
    
    rag = RAGEngine()
    
    questions = [
        "什麼是翡翠？",
        "鑽石有哪些等級？", 
        "紅寶石和藍寶石的區別是什麼？",
        "如何辨別真假珍珠？",
        "翡翠的價值如何評估？"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n❓ 問題 {i}: {question}")
        try:
            response = rag.query(question)
            print(f"🤖 回答: {response.answer}")
            print("-" * 30)
        except Exception as e:
            print(f"❌ 錯誤: {str(e)}")


def example_detailed_analysis():
    """範例2: 詳細寶石分析"""
    from core.rag_engine import RAGEngine
    
    print("\n📊 範例2: 詳細寶石分析")
    print("=" * 40)
    
    rag = RAGEngine()
    
    analysis_queries = [
        "分析一顆2克拉、VS1淨度、H色、3EX切工的鑽石價值",
        "比較緬甸翡翠和危地馬拉翡翠的特徵差異",
        "解釋紅寶石的產地對其價值的影響",
        "評估一顆10mm圓形海水珍珠的品質要素"
    ]
    
    for query in analysis_queries:
        print(f"\n🔍 分析: {query}")
        try:
            response = rag.query(query)
            print(f"📝 詳細回答: {response.answer}")
            print("-" * 30)
        except Exception as e:
            print(f"❌ 錯誤: {str(e)}")


def example_purchase_advice():
    """範例3: 購買建議"""
    from core.rag_engine import RAGEngine
    
    print("\n💎 範例3: 購買諮詢建議")
    print("=" * 40)
    
    rag = RAGEngine()
    
    purchase_scenarios = [
        "我想買一枚訂婚戒指，預算10萬台幣，請給建議",
        "收藏投資用途，應該選擇什麼寶石？",
        "送給媽媽的生日禮物，她喜歡綠色寶石",
        "第一次購買翡翠手鐲，需要注意什麼？"
    ]
    
    for scenario in purchase_scenarios:
        print(f"\n🛒 情境: {scenario}")
        try:
            response = rag.query(scenario)
            print(f"💡 建議: {response.answer}")
            print("-" * 30)
        except Exception as e:
            print(f"❌ 錯誤: {str(e)}")


def example_technical_questions():
    """範例4: 技術性問題"""
    from core.rag_engine import RAGEngine
    
    print("\n🔬 範例4: 技術性問題")
    print("=" * 40)
    
    rag = RAGEngine()
    
    technical_queries = [
        "翡翠的莫氏硬度是多少？為什麼？",
        "鑽石的折射率如何影響其火彩？",
        "紅寶石中的鉻元素含量如何影響顏色？",
        "珍珠層的形成過程是什麼？"
    ]
    
    for query in technical_queries:
        print(f"\n🧪 技術問題: {query}")
        try:
            response = rag.query(query)
            print(f"🔬 技術回答: {response.answer}")
            print("-" * 30)
        except Exception as e:
            print(f"❌ 錯誤: {str(e)}")


def example_direct_openai_usage():
    """範例5: 直接使用 OpenAI API"""
    import openai
    
    print("\n🤖 範例5: 直接 OpenAI API 使用")
    print("=" * 40)
    
    # 設定 API 金鑰
    openai.api_key = os.getenv('OPENAI_API_KEY')
    
    # 範例對話
    conversations = [
        {
            "role": "寶石鑑定師",
            "query": "這顆翡翠看起來如何？顏色是淺綠色，有一些白色紋路",
            "system_prompt": "你是一位專業的寶石鑑定師，具有豐富的翡翠鑑定經驗。"
        },
        {
            "role": "珠寶設計師", 
            "query": "我想設計一款結合鑽石和藍寶石的項鍊，有什麼建議？",
            "system_prompt": "你是一位創意珠寶設計師，擅長結合不同寶石創造獨特設計。"
        }
    ]
    
    for conv in conversations:
        print(f"\n👤 角色: {conv['role']}")
        print(f"❓ 詢問: {conv['query']}")
        
        try:
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": conv['system_prompt']},
                    {"role": "user", "content": conv['query']}
                ],
                max_tokens=300,
                temperature=0.7
            )
            
            answer = response.choices[0].message.content
            print(f"🤖 回應: {answer}")
            print("-" * 30)
            
        except Exception as e:
            print(f"❌ API 錯誤: {str(e)}")


def example_embedding_similarity():
    """範例6: 文本相似性分析"""
    import openai
    import numpy as np
    
    print("\n📊 範例6: 文本相似性分析")
    print("=" * 40)
    
    openai.api_key = os.getenv('OPENAI_API_KEY')
    
    # 寶石相關文本
    texts = [
        "翡翠是一種珍貴的綠色寶石",
        "鑽石是世界上最堅硬的天然物質",
        "紅寶石呈現美麗的紅色光澤",
        "翡翠具有獨特的綠色色調",
        "藍寶石是一種藍色的剛玉"
    ]
    
    print("🔤 分析文本相似性:")
    
    try:
        # 生成嵌入向量
        embeddings = []
        for text in texts:
            response = openai.embeddings.create(
                model="text-embedding-ada-002",
                input=text
            )
            embeddings.append(response.data[0].embedding)
        
        # 計算相似性
        embeddings_array = np.array(embeddings)
        
        print(f"\n📈 相似性分析結果:")
        for i, text1 in enumerate(texts):
            for j, text2 in enumerate(texts[i+1:], i+1):
                # 計算餘弦相似度
                similarity = np.dot(embeddings_array[i], embeddings_array[j]) / (
                    np.linalg.norm(embeddings_array[i]) * np.linalg.norm(embeddings_array[j])
                )
                print(f"  📊 '{text1[:15]}...' vs '{text2[:15]}...': {similarity:.3f}")
                
    except Exception as e:
        print(f"❌ 嵌入分析錯誤: {str(e)}")


def run_all_examples():
    """執行所有範例"""
    print("🎯 OpenAI API 使用範例集")
    print("=" * 50)
    
    # 載入環境變數
    load_dotenv()
    
    # 檢查 API 金鑰
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ 請先設定 OPENAI_API_KEY 環境變數")
        return
    
    print("✅ API 金鑰已設定，開始執行範例...")
    
    try:
        # 執行各種範例
        example_basic_questions()
        example_detailed_analysis()
        example_purchase_advice()
        example_technical_questions()
        example_direct_openai_usage()
        example_embedding_similarity()
        
        print("\n🎉 所有範例執行完成！")
        print("\n💡 你可以:")
        print("1. 修改問題內容測試不同場景")
        print("2. 調整 temperature 參數改變回答風格")
        print("3. 使用不同的 system_prompt 改變 AI 角色")
        print("4. 分析嵌入向量進行文本相似性比較")
        
    except Exception as e:
        print(f"❌ 範例執行錯誤: {str(e)}")


if __name__ == "__main__":
    run_all_examples()