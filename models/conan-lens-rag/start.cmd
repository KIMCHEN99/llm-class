@echo off
rem Conan Lens RAG 웹 챗봇 실행 (Windows). Ollama가 켜져 있어야 한다.
cd /d "%~dp0"
ollama list | findstr /c:"qwen3:1.7b" >nul || ollama pull qwen3:1.7b
ollama list | findstr /c:"embeddinggemma" >nul || ollama pull embeddinggemma
start "" http://127.0.0.1:8765
python app\server.py
