"""Select a visible-light camera using names in DirectShow enumeration order."""
import json
import re
import subprocess
from pathlib import Path

def front_index(names):
    def priority(name):
        if re.search(r'\bir\b|infrared|depth|红外|深度|virtual|obs',name,re.I):
            return -1
        if re.search(r'front|user.facing|facetime|前置|前摄',name,re.I):
            return 2
        return int(bool(re.search(r'integrated|built.in|internal|内置',name,re.I)))
    candidates=[(priority(name),-i) for i,name in enumerate(names) if priority(name)>=0]
    if not candidates:
        raise RuntimeError('未发现可用的彩色摄像头。请检查设备连接及 Windows 设置中的摄像头访问权限。')
    return -max(candidates)[1]

def select_camera():
    command = """$ErrorActionPreference='Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -Path (Join-Path (Get-Location) 'CameraNames.cs')
ConvertTo-Json -InputObject @([CameraNames]::List()) -Compress"""
    result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',command],
                          cwd=Path(__file__).resolve().parent,capture_output=True,
                          encoding='utf-8',errors='replace',timeout=15,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError('Windows 摄像头列表读取失败，请检查系统设备和 PowerShell 权限。')
    names=json.loads(result.stdout.strip().lstrip('\ufeff'))
    idx=front_index(names)
    return idx,names[idx]
