@echo off
title Rocket League bot training
cd /d "%~dp0"
echo Press q to save and quit. Next time it carries on from the last save.
"%USERPROFILE%\rl_training\venv\Scripts\python.exe" train.py %*
pause
