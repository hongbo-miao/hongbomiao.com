using UnrealBuildTool;

namespace UnrealBuildTool.Rules;

public class UnrealRenderer : ModuleRules
{
    public UnrealRenderer(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "ProceduralMeshComponent" });
        PrivateDependencyModuleNames.AddRange(new string[] { "Json", "Networking", "Sockets" });
    }
}
