@echo off
echo ✅ 正在修正 langchain 棄用匯入...

powershell -Command "(Get-ChildItem -Recurse -Include *.py) | ForEach-Object {
  (Get-Content $_.FullName) -replace 'from langchain.vectorstores', 'from langchain_community.vectorstores' |
  ForEach-Object { $_ -replace 'from langchain.chat_models', 'from langchain_community.chat_models' } |
  Set-Content $_.FullName
}"

echo ✅ 匯入修正完畢
pause
