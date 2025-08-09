import os
import requests
from datetime import datetime

# 從環境變數讀取 API Key
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("❌ 沒有找到 OPENAI_API_KEY 環境變數，請先設定：")
    print('   PowerShell：$env:OPENAI_API_KEY="sk-xxxx"')
    exit()

headers = {"Authorization": f"Bearer {api_key}"}

# 取得目前的帳單週期
url_sub = "https://api.openai.com/v1/dashboard/billing/subscription"
res_sub = requests.get(url_sub, headers=headers)
if res_sub.status_code != 200:
    print("❌ 無法取得帳單資訊，請檢查 API Key 是否正確")
    print(res_sub.text)
    exit()

data_sub = res_sub.json()
print("=== OpenAI API 額度查詢 ===")
print(f"帳號類型: {'免費試用' if data_sub.get('plan', {}).get('title', '').lower().startswith('free') else '付費帳號'}")
print(f"總額度: ${data_sub.get('hard_limit_usd', 0):.2f} USD")

# 取得使用金額
today = datetime.now()
start_date = today.replace(day=1).strftime("%Y-%m-%d")
end_date = today.strftime("%Y-%m-%d")

url_usage = f"https://api.openai.com/v1/dashboard/billing/usage?start_date={start_date}&end_date={end_date}"
res_usage = requests.get(url_usage, headers=headers)
if res_usage.status_code != 200:
    print("❌ 無法取得用量資訊")
    print(res_usage.text)
    exit()

usage = res_usage.json().get("total_usage", 0) / 100  # 金額是以美分計算
print(f"本月已使用: ${usage:.2f} USD")
print(f"剩餘額度: ${data_sub.get('hard_limit_usd', 0) - usage:.2f} USD")
