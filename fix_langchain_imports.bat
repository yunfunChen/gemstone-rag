@echo off
echo ✅ 開始修正 langchain 棄用匯入...

powershell -Command ^
"(Get-ChildItem -Recurse -Include *.py) | ForEach-Object { ^
  (Get-Content $_.FullName -Raw) ^
  -replace 'from langchain.vectorstores', 'from langchain_community.vectorstores' ^
  -replace 'from langchain.chat_models', 'from langchain_community.chat_models' ^
  -replace 'from langchain.document_loaders', 'from langchain_community.document_loaders' ^
  | Set-Content $_.FullName ^
}"

echo ✅ 修正完成！建議重新執行 pytest 測試。
pause
