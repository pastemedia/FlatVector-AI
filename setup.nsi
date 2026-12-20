Unicode True
Name "FlatVector AI Books"
OutFile "Install.exe"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\FlatVectorBooks"
Page instfiles
!macro IncludeOfflineFile filename folder
    CreateDirectory "$INSTDIR\${folder}"
    ClearErrors
    CopyFiles /SILENT /FILESONLY "$EXEDIR\${filename}" "$INSTDIR\${folder}"
    IfErrors failed
!macroend
Section
  IfFileExists "$EXEDIR\runtime\turbo\pix2pix-turbo.bin" +3
  MessageBox MB_ICONSTOP "Extract the complete FlatVector ZIP before installing."
  Abort
  SetOutPath "$INSTDIR"
  !include "install-files.nsh"
  CreateShortCut "$SMPROGRAMS\FlatVector Books.lnk" "$INSTDIR\FlatVector.exe"
  CreateShortCut "$DESKTOP\FlatVector Books.lnk" "$INSTDIR\FlatVector.exe"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  Goto done
failed:
  MessageBox MB_ICONSTOP "Installation failed. Check disk space and extract the complete ZIP."
  Abort
done:
SectionEnd
Section "Uninstall"
  Delete "$SMPROGRAMS\FlatVector Books.lnk"
  Delete "$DESKTOP\FlatVector Books.lnk"
  !include "remove-files.nsh"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
