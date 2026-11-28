@echo off
title MediAgent-KG Web Platform
echo Dang khoi dong may chu MediAgent-KG Web...
start http://localhost:8080/index.html
python web_app/server.py
pause
