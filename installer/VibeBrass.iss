; VibeBrass installer (Inno Setup 6): VST3 and CLAP plug-ins, standalone application, and the exported instruments. Windows x64.
;
; From the root of the repository, after building the plug-in and exporting the instruments (docs/PLUGIN.md, section Installer):
;   ISCC.exe installer\VibeBrass.iss
; Result: build\installer\VibeBrass-Setup-<version>-Windows-x64.exe
;
; The user chooses at the start: everyone (administrator), or the current user only.
;   everyone     : {autopf} = C:\Program Files, {autocf} = C:\Program Files\Common Files
;   current user : {autopf} = %LOCALAPPDATA%\Programs, {autocf} = %LOCALAPPDATA%\Programs\Common
; The plug-ins go to {autocf}\VST3 and {autocf}\CLAP, where hosts look for them.
; The instruments go to Documents\VibeBrass\Instruments: the public documents for everyone, else those of the user.

#define AppName "VibeBrass"
#define AppPublisher "VibeOrgan"
#define AppURL "https://github.com/pemaceelectro-cmd/vibebrass"
#ifndef BuildDir
  #define BuildDir "..\build\plugin\out"
#endif
#ifndef InstrumentsDir
  #define InstrumentsDir "..\instruments"
#endif
; For the tests: /DPluginRoot=<folder> and /DInstrumentsRoot=<folder> put the plug-ins and the instruments elsewhere.
#ifndef PluginRoot
  #define PluginRoot "{autocf}"
#endif
; In the documents: seen in the file dialogs, and anyone can add their own exports there. They stay when VibeBrass is removed.
#ifndef InstrumentsRoot
  #define InstrumentsRoot "{autodocs}\VibeBrass\Instruments"
#endif
; That of cpp/iplug2/config.h, which the application carries.
#define AppVersion GetStringFileInfo(AddBackslash(SourcePath) + BuildDir + "\VibeBrass.exe", "ProductVersion")
#if AppVersion == ""
  #error VibeBrass.exe is missing or has no version: build the plug-in first
#endif

[Setup]
; Never to be changed: a new version replaces the old one thanks to it.
AppId={{A41C86E9-3B7D-4F52-8E0A-6D95C2F1B738}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\LICENSE
OutputDir=..\build\installer
OutputBaseFilename={#AppName}-Setup-{#AppVersion}-Windows-x64
SetupIconFile=..\cpp\iplug2\resources\VibeBrass.ico
UninstallDisplayIcon={app}\VibeBrass.ico
UninstallDisplayName={#AppName} {#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ShowLanguageDialog=auto
CloseApplications=yes
VersionInfoVersion={#AppVersion}
VersionInfoCompany={#AppPublisher}
VersionInfoProductName={#AppName}

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
french.TypeFull=Installation complète
english.TypeFull=Full installation
french.TypeCustom=Installation personnalisée
english.TypeCustom=Custom installation
french.CompInstruments=Instruments (.vbinst)
english.CompInstruments=Instruments (.vbinst)
french.CompStandalone=Application autonome
english.CompStandalone=Standalone application
french.CompVst3=Plug-in VST3
english.CompVst3=VST3 plug-in
french.CompClap=Plug-in CLAP
english.CompClap=CLAP plug-in

[Types]
Name: "full"; Description: "{cm:TypeFull}"
Name: "custom"; Description: "{cm:TypeCustom}"; Flags: iscustom

[Components]
; Nothing plays without the instruments: they are always installed.
Name: "instruments"; Description: "{cm:CompInstruments}"; Types: full custom; Flags: fixed
Name: "standalone"; Description: "{cm:CompStandalone}"; Types: full custom
Name: "vst3"; Description: "{cm:CompVst3}"; Types: full custom
Name: "clap"; Description: "{cm:CompClap}"; Types: full custom

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Components: standalone; Flags: unchecked

[Dirs]
; Read only: Explorer then shows the icon that desktop.ini names.
Name: "{#PluginRoot}\VST3\VibeBrass.vst3"; Attribs: readonly; Components: vst3

[Files]
Source: "{#InstrumentsDir}\*.vbinst"; DestDir: "{#InstrumentsRoot}"; Components: instruments; Flags: ignoreversion
Source: "{#BuildDir}\VibeBrass.exe"; DestDir: "{app}"; Components: standalone; Flags: ignoreversion
Source: "{#BuildDir}\VibeBrass.vst3\Contents\*"; DestDir: "{#PluginRoot}\VST3\VibeBrass.vst3\Contents"; Components: vst3; Flags: ignoreversion overwritereadonly recursesubdirs createallsubdirs
Source: "{#BuildDir}\VibeBrass.vst3\PlugIn.ico"; DestDir: "{#PluginRoot}\VST3\VibeBrass.vst3"; Components: vst3; Flags: ignoreversion overwritereadonly uninsremovereadonly
Source: "{#BuildDir}\VibeBrass.vst3\desktop.ini"; DestDir: "{#PluginRoot}\VST3\VibeBrass.vst3"; Attribs: hidden system; Components: vst3; Flags: ignoreversion overwritereadonly uninsremovereadonly
Source: "{#BuildDir}\VibeBrass.clap"; DestDir: "{#PluginRoot}\CLAP"; Components: clap; Flags: ignoreversion
Source: "..\cpp\iplug2\resources\VibeBrass.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "licenses\*.txt"; DestDir: "{app}\licenses"; Flags: ignoreversion

[Registry]
; Where the plug-ins and the application look for the instruments (Installed in cpp/iplug2/VibeBrass.cpp).
Root: HKA; Subkey: "Software\{#AppName}"; ValueType: string; ValueName: "InstrumentsDir"; ValueData: "{#InstrumentsRoot}"; Flags: uninsdeletevalue uninsdeletekeyifempty

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\VibeBrass.exe"; Components: standalone
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\VibeBrass.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VibeBrass.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Components: standalone; Flags: nowait postinstall skipifsilent unchecked
