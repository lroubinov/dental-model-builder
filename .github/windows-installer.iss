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
Source: "..\dist\python-bootstrap.exe"; Flags: dontcopy

[Icons]
Name: "{userprograms}\Dental Model Builder"; Filename: "{app}\runtime-{#AppVersion}\Scripts\dental-model.exe"; IconFilename: "{app}\dental-model.ico"; AppUserModelID: OpenDentalTools.DentalModelBuilder

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime-{#AppVersion}"

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
  Runtime, Wheel, PythonHome: String;
begin
  Runtime := ExpandConstant('{app}\runtime-{#AppVersion}');
  Wheel := 'dental_model_builder-{#AppVersion}-py3-none-any.whl';
  if not Exec('py.exe', '-3.13 -m venv "' + Runtime + '"', '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
  begin
    PythonHome := ExpandConstant('{localappdata}\Programs\Python\Python313');
    if not FileExists(PythonHome + '\python.exe') then
    begin
      ExtractTemporaryFile('python-bootstrap.exe');
      if not Exec(ExpandConstant('{tmp}\python-bootstrap.exe'),
        '/quiet InstallAllUsers=0 Include_launcher=0 Include_test=0 PrependPath=0 TargetDir="' + PythonHome + '"',
        '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
      begin
        Result := 'Setup could not install the bundled Python runtime.';
        Exit;
      end;
    end;
    if not Exec(PythonHome + '\python.exe', '-m venv "' + Runtime + '"', '', SW_HIDE,
      ewWaitUntilTerminated, Code) or (Code <> 0) then
    begin
      Result := 'Setup could not create the application runtime.';
      Exit;
    end;
  end;
  ExtractTemporaryFile(Wheel);
  if not Exec(Runtime + '\Scripts\python.exe', '-m pip install --upgrade "' + ExpandConstant('{tmp}\') + Wheel +
    '" "vtk==9.6.2" "pyvista==0.48.4" "PySide6==6.11.2"', '', SW_SHOW, ewWaitUntilTerminated, Code) or (Code <> 0) then
    Result := 'Dependency installation failed. Check your Internet connection and run Setup again.';
end;
