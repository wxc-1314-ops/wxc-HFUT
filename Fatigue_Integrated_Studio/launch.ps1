$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$python="..\rppg_env\rppg_env\python.exe"
if(Test-Path -LiteralPath local_settings.json){
  $cfg=Get-Content -LiteralPath local_settings.json -Raw -Encoding UTF8 | ConvertFrom-Json
  if($cfg.python){$python=$cfg.python}
}
if($env:POS_D2_PYTHON){$python=$env:POS_D2_PYTHON}
if(!(Test-Path -LiteralPath $python)){throw "Set python in local_settings.json to rppg_env/python.exe"}
& $python -B -X utf8 studio.py @args
exit $LASTEXITCODE
