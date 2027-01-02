; Easy2Sound Studio installer

#define MyAppName "Easy2Sound"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "QianSiqi"
#define MyAppURL "https://www.easy2sound.xyz/"
#define MyAppExeName "e2s_studio.exe"
#define MyAppAssocName MyAppName + " Project File"
#define MyAppAssocExt ".e2s"
#define MyAppAssocKey StringChange(MyAppAssocName, " ", "") + MyAppAssocExt
#define DoubleAmp(Value) StringChange(Value, "&", "&&")
#define ReleaseDir SourcePath + "release"

[Setup]
AppId={{5328FB9D-D184-4617-A947-469A308B8B65}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
UninstallDisplayIcon={app}\{#MyAppExeName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesAssociations=yes
DisableProgramGroupPage=yes
OutputDir=output_setup
OutputBaseFilename=Easy2Sound Setup
SolidCompression=yes
WizardStyle=modern dynamic

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
Name: "chinesetraditional"; MessagesFile: "compiler:Languages\ChineseTraditional.isl"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#ReleaseDir}\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\start_e2s_studio.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\e2s.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\midi2e2s.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\read_e2s.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\ust2e2s.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\wavtool.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\onnxruntime.dll"; DestDir: "{app}"; Flags: ignoreversion

; Install all available phonemers and their supporting data files.
Source: "{#ReleaseDir}\Phonemers\*"; DestDir: "{app}\Phonemers"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#ReleaseDir}\Plugins\*"; DestDir: "{app}\Plugins"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#ReleaseDir}\Resamplers\*"; DestDir: "{app}\Resamplers"; Flags: ignoreversion recursesubdirs createallsubdirs

[Registry]
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocExt}\OpenWithProgids"; ValueType: string; ValueName: "{#MyAppAssocKey}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocKey}"; ValueType: string; ValueName: ""; ValueData: "{#MyAppAssocName}"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocKey}\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocKey}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#DoubleAmp(MyAppName)}}"; Flags: nowait postinstall skipifsilent
