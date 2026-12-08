#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

[Setup]
AppId={{7E4B8A12-9C3D-4F6E-B2A1-8D5C3E9F4A21}
AppName=Ringtone Haptic Generator for Android
AppVersion={#MyAppVersion}
AppPublisher=Ringtone Haptic Generator
DefaultDirName={autopf}\RingtoneHapticGenerator
DefaultGroupName=Ringtone Haptic Generator
OutputDir=..\release_out
OutputBaseFilename=RingtoneHapticGenerator-{#MyAppVersion}-x64-Setup
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\RingtoneHapticGenerator.exe
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
RedirectionGuard=no

[Files]
Source: "..\dist\RingtoneHapticGenerator\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Ringtone Haptic Generator"; Filename: "{app}\RingtoneHapticGenerator.exe"
Name: "{group}\Reconfigure AI Engine (GPU Setup)"; Filename: "{app}\RingtoneHapticGenerator.exe"; Parameters: "--setup"
Name: "{autodesktop}\Ringtone Haptic Generator"; Filename: "{app}\RingtoneHapticGenerator.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[Run]
Filename: "{app}\RingtoneHapticGenerator.exe"; Description: "Launch Ringtone Haptic Generator"; Flags: nowait postinstall skipifsilent