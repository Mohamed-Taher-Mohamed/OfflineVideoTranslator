@echo off
rem Double-click this file when something does not work. It creates ONE zip file with a full diagnosis
rem (machine, libraries, ffmpeg, models, network tests, logs). Send that zip. Nothing is uploaded by the program.
chcp 65001 >nul
start "" "%~dp0OfflineVideoTranslator.exe" --report
