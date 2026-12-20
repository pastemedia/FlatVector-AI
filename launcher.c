#define UNICODE
#include <windows.h>
#include <wchar.h>
int WINAPI wWinMain(HINSTANCE inst,HINSTANCE prev,LPWSTR cmd,int show){
    wchar_t path[32768],line[]=L"pythonw.exe boot.py";
    if(!GetModuleFileNameW(NULL,path,32768))return 1;
    *wcsrchr(path,L'\\')=0;
    if(!SetCurrentDirectoryW(path)||!SetCurrentDirectoryW(L"runtime"))goto error;
    STARTUPINFOW si={sizeof(si)};
    PROCESS_INFORMATION pi={0};
    if(!CreateProcessW(L".\\pythonw.exe",line,NULL,NULL,FALSE,0,NULL,NULL,&si,&pi))goto error;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
error:
    MessageBoxW(NULL,L"Extract the entire ZIP before opening FlatVector.",L"FlatVector",MB_ICONERROR);
    return 1;
}
