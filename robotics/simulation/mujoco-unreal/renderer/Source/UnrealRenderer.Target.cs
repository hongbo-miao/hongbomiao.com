using UnrealBuildTool;

public class UnrealRendererTarget : TargetRules // NOSONAR: Unreal only finds targets that have no namespace
{
    public UnrealRendererTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.V8;
        IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_9;
        ExtraModuleNames.Add("UnrealRenderer");
    }
}
