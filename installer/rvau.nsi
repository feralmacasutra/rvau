; RVAU one-click Windows installer (NSIS 3, Unicode).
; Built by installer/build_installer.sh (makensis runs fine on Linux).
;
; Per-user install, no admin needed (only the optional VB-Cable driver asks).
; The installer is small; it downloads at install time:
;   * Python 3.12 (via the bundled uv, into <app>\python)
;   * PyTorch CUDA + all packages into <app>\.venv          (~3-4 GB)
;   * FFmpeg shared build into <app>\ffmpeg                  (~80 MB)
;   * optional: voice engines + models into <app>\third_party (several GB)
;   * optional: VB-Cable driver pack from vb-audio.com (admin prompt, reboot)

Unicode true
SetCompressor /SOLID lzma
RequestExecutionLevel user
ManifestDPIAware true

!ifndef VERSION
  !define VERSION "0.5.0"
!endif
!ifndef SRC
  !define SRC "build\app"
!endif
!define APP "RVAU"
!define APPLONG "RVAU Voice Studio"
!define UNKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\RVAU"

Name "${APPLONG}"
OutFile "build\RVAU-Setup.exe"
; Short path on purpose: Windows' 260-character path limit bites deep
; site-packages folders inside the engines' own environments.
InstallDir "$LOCALAPPDATA\RVAU"
InstallDirRegKey HKCU "${UNKEY}" "InstallLocation"
ShowInstDetails show
ShowUninstDetails show
BrandingText "${APPLONG} ${VERSION}"

VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${APPLONG}"
VIAddVersionKey "FileDescription" "${APPLONG} installer"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "RVAU contributors"

!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "Sections.nsh"
!include "FileFunc.nsh"

!define MUI_ICON "rvau.ico"
!define MUI_UNICON "rvau.ico"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "Install ${APPLONG}"
!define MUI_WELCOMEPAGE_TEXT "This sets up everything RVAU needs: Python, GPU PyTorch, FFmpeg and the app.$\r$\n$\r$\nIt downloads several gigabytes, so keep the PC online. The full install with voice engines can take 30-90 minutes; the window shows progress the whole time.$\r$\n$\r$\nOnly use voices you own or have permission to use."
!define MUI_COMPONENTSPAGE_SMALLDESC
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Start RVAU now"
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchApp

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Var Failed

; ------------------------------------------------------------------ helpers
!macro SetEnv NAME VALUE
  System::Call 'Kernel32::SetEnvironmentVariable(t "${NAME}", t "${VALUE}") i'
!macroend

!macro Run LABEL CMD
  DetailPrint ""
  DetailPrint "=== ${LABEL} ==="
  nsExec::ExecToLog '${CMD}'
  Pop $0
!macroend

Function LaunchApp
  SetOutPath "$INSTDIR"
  Exec '"$INSTDIR\.venv\Scripts\pythonw.exe" "$INSTDIR\main.py"'
FunctionEnd

Function .onInit
  StrCpy $Failed "0"
FunctionEnd

; ------------------------------------------------------------------ sections
Section "!RVAU app, Python and GPU libraries (required)" SecCore
  SectionIn RO
  ; An open RVAU (or its engine) locks files in .venv: close it first.
  DetailPrint "Closing RVAU if it is running..."
  nsExec::Exec `powershell -NoProfile -Command "Get-Process | Where-Object { $$_.Path -like '$INSTDIR\*' } | Stop-Process -Force"`
  Sleep 1500
  SetOutPath "$INSTDIR"
  File /r "${SRC}\*.*"
  SetOutPath "$INSTDIR\tools"
  File "build\uv.exe"
  SetOutPath "$INSTDIR"

  !insertmacro SetEnv "UV_PYTHON_INSTALL_DIR" "$INSTDIR\python"
  !insertmacro SetEnv "UV_CACHE_DIR" "$INSTDIR\cache\uv"
  !insertmacro SetEnv "PIP_PROGRESS_BAR" "off"
  !insertmacro SetEnv "PIP_DISABLE_PIP_VERSION_CHECK" "1"
  !insertmacro SetEnv "PYTHONUTF8" "1"
  !insertmacro SetEnv "PYTHONUNBUFFERED" "1"

  !insertmacro Run "Step 1/3: Python 3.12" '"$INSTDIR\tools\uv.exe" python install 3.12'
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "Could not download Python 3.12 (code $0). Check the internet connection and run the installer again." /SD IDOK
    Abort
  ${EndIf}

  ; Reuse an existing environment (an update): recreating it would redownload ~4 GB.
  ${If} ${FileExists} "$INSTDIR\.venv\Scripts\python.exe"
    DetailPrint ""
    DetailPrint "=== Step 2/3: app environment ==="
    DetailPrint "Existing environment found; updating it in place."
    StrCpy $0 0
  ${Else}
    !insertmacro Run "Step 2/3: app environment" '"$INSTDIR\tools\uv.exe" venv --python 3.12 --python-preference only-managed --seed --allow-existing "$INSTDIR\.venv"'
  ${EndIf}
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "Could not create the Python environment (code $0)." /SD IDOK
    Abort
  ${EndIf}

  !insertmacro Run "Step 3/3: PyTorch (GPU), packages and FFmpeg - the longest step, about 3-4 GB" '"$INSTDIR\.venv\Scripts\python.exe" -u "$INSTDIR\setup_env.py" --installer'
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "Installing the Python packages failed (code $0). Scroll up in this window to see the error, then run the installer again; finished downloads are reused." /SD IDOK
    Abort
  ${EndIf}

  ; Shortcuts (working dir = $INSTDIR from SetOutPath)
  CreateDirectory "$SMPROGRAMS\${APP}"
  CreateShortcut "$SMPROGRAMS\${APP}\${APP}.lnk" "$INSTDIR\.venv\Scripts\pythonw.exe" '"$INSTDIR\main.py"' "$INSTDIR\installer\rvau.ico" 0
  CreateShortcut "$SMPROGRAMS\${APP}\Uninstall ${APP}.lnk" "$INSTDIR\uninstall.exe"
  CreateShortcut "$DESKTOP\${APP}.lnk" "$INSTDIR\.venv\Scripts\pythonw.exe" '"$INSTDIR\main.py"' "$INSTDIR\installer\rvau.ico" 0

  WriteUninstaller "$INSTDIR\uninstall.exe"
  WriteRegStr HKCU "${UNKEY}" "DisplayName" "${APPLONG}"
  WriteRegStr HKCU "${UNKEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNKEY}" "Publisher" "RVAU"
  WriteRegStr HKCU "${UNKEY}" "DisplayIcon" "$INSTDIR\installer\rvau.ico"
  WriteRegStr HKCU "${UNKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNKEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegDWORD HKCU "${UNKEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNKEY}" "NoRepair" 1
SectionEnd

Section "Voice engines and models (several GB)" SecEngines
  SetOutPath "$INSTDIR"
  !insertmacro Run "Voice engines: Applio RVC, Seed-VC, GPT-SoVITS (20-60 min)" '"$INSTDIR\.venv\Scripts\python.exe" -u -m rvau.engine.engines install all'
  ${If} $0 != 0
    StrCpy $Failed "1"
    DetailPrint "Voice engine install did not finish (code $0)."
    DetailPrint "RVAU is installed; retry later with System > Install voice engines."
  ${EndIf}
SectionEnd

Section "VB-Cable virtual microphone (asks for admin, needs restart)" SecCable
  SetOutPath "$INSTDIR"
  !insertmacro Run "VB-Cable driver (approve the Windows prompt)" '"$INSTDIR\.venv\Scripts\python.exe" -u -m rvau.system.vbcable'
  ${If} $0 == 0
    SetRebootFlag true
  ${Else}
    DetailPrint "VB-Cable was not installed automatically. A download page was opened; RVAU also has System > Install VB-Cable."
  ${EndIf}
SectionEnd

Section "-finish"
  ${If} $Failed == "1"
    MessageBox MB_ICONEXCLAMATION "RVAU is installed, but the voice engines did not finish downloading. Open RVAU, go to System and click 'Install voice engines' to retry." /SD IDOK
  ${EndIf}
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} "The app, Python 3.12, PyTorch with CUDA (NVIDIA) and FFmpeg. About 4 GB of downloads."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecEngines} "Applio RVC, Seed-VC and GPT-SoVITS plus their pretrained models. Needed to build voices and speak. Can also be done later from the System page."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCable} "Free VB-Audio driver that lets Discord and games hear your converted voice. Windows asks for admin approval; restart afterwards."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

; ------------------------------------------------------------------ uninstall
Section "Uninstall"
  ; Stop a running copy so files are not locked.
  nsExec::Exec `powershell -NoProfile -Command "Get-Process | Where-Object { $$_.Path -like '$INSTDIR\*' } | Stop-Process -Force"`
  Delete "$DESKTOP\${APP}.lnk"
  RMDir /r "$SMPROGRAMS\${APP}"
  DeleteRegKey HKCU "${UNKEY}"

  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Also delete your voices, soundboard and settings (the data folder)?$\r$\n$\r$\nChoose No to keep them for a later reinstall." /SD IDNO IDYES delete_data
  Goto keep_data
delete_data:
  RMDir /r "$INSTDIR\data"
keep_data:
  RMDir /r "$INSTDIR\.venv"
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\cache"
  RMDir /r "$INSTDIR\ffmpeg"
  RMDir /r "$INSTDIR\third_party"
  RMDir /r "$INSTDIR\models"
  RMDir /r "$INSTDIR\logs"
  RMDir /r "$INSTDIR\downloads"
  RMDir /r "$INSTDIR\rvau"
  RMDir /r "$INSTDIR\scripts"
  RMDir /r "$INSTDIR\tools"
  RMDir /r "$INSTDIR\installer"
  Delete "$INSTDIR\*.py"
  Delete "$INSTDIR\*.txt"
  Delete "$INSTDIR\*.toml"
  Delete "$INSTDIR\*.md"
  Delete "$INSTDIR\*.cmd"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
