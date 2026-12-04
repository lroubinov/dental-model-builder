#ifndef AppVersion
  #error AppVersion must match the wheel version
#endif
[Setup]
AppId=OpenDentalTools.DentalModelBuilder
AppName=Dental Model Builder
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\DentalModelBuilder
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
OutputDir=..\dist
OutputBaseFilename=DentalModelBuilder-Setup
SetupIconFile=..\dental_model_builder\dental-model.ico
UninstallDisplayIcon={app}\dental-model.ico

[Files]
Source: "..\dental_model_builder\dental-model.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\dental_model_builder-{#AppVersion}-py3-none-any.whl"; Flags: dontcopy

[Icons]
Name: "{userprograms}\Dental Model Builder"; Filename: "{app}\runtime-{#AppVersion}\Scripts\dental-model.exe"; IconFilename: "{app}\dental-model.ico"; AppUserModelID: OpenDentalTools.DentalModelBuilder

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime-{#AppVersion}"

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
  Runtime, Wheel: String;
begin
  Runtime := ExpandConstant('{app}\runtime-{#AppVersion}');
  Wheel := 'dental_model_builder-{#AppVersion}-py3-none-any.whl';
  if not Exec('py.exe', '-3.13 -m venv "' + Runtime + '"', '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
  begin
    Result := 'Install 64-bit Python 3.13 with the Windows Python launcher, then run Setup again.';
    Exit;
  end;
  ExtractTemporaryFile(Wheel);
  if not Exec(Runtime + '\Scripts\python.exe', '-m pip install --upgrade "' + ExpandConstant('{tmp}\') + Wheel + '"', '', SW_SHOW, ewWaitUntilTerminated, Code) or (Code <> 0) then
    Result := 'Dependency installation failed. Check your Internet connection and run Setup again.';
end;
