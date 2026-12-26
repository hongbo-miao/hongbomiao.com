using UnrealBuildTool;

public class UnrealRendererEditorTarget : TargetRules
{
    public UnrealRendererEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.V8;
        IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_9;
        ExtraModuleNames.Add("UnrealRenderer");
    }
}
