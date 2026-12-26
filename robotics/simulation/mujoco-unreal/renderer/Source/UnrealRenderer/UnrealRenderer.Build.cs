using System.IO;
using UnrealBuildTool;

namespace UnrealBuildTool.Rules;

public class UnrealRenderer : ModuleRules
{
    public UnrealRenderer(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "ProceduralMeshComponent" });
        PrivateDependencyModuleNames.AddRange(new string[] { "Networking", "Sockets" });

        // Cap'n Proto reports malformed messages as exceptions
        bEnableExceptions = true;
        string CapnProto = Path.GetFullPath(Path.Combine(ModuleDirectory, "../../../target/capnproto"));
        PublicSystemIncludePaths.Add(Path.Combine(CapnProto, "include"));
        PublicAdditionalLibraries.Add(Path.Combine(CapnProto, "lib/libcapnp.a"));
        PublicAdditionalLibraries.Add(Path.Combine(CapnProto, "lib/libkj.a"));
    }
}
