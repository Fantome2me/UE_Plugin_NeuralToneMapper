// Copyright (c) 2026. All Rights Reserved.

using UnrealBuildTool;

public class NeuralToneMapper : ModuleRules
{
	public NeuralToneMapper(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		// The Renderer module keeps one header a plugin cannot see from its public include
		// path: PostProcess/PostProcessInputs.h, which is how the engine hands a
		// view extension the pre-post-process scene textures. Only that struct is used
		// (the illumination map reads GBufferC and scene colour through it), and the header
		// itself is two lines, so the coupling is as narrow as it can be made without
		// forking the engine. Everything else comes in through public Renderer headers.
		PrivateIncludePaths.Add(EngineDirectory + "/Source/Runtime/Renderer/Internal");

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",
			"DeveloperSettings",
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"Projects",
			"RHI",
			"RenderCore",
			"Renderer",
			// Slate is needed to resolve the game viewport's native window handle so
			// HDRGetMetaDataForWindow can query real display capabilities.
			"Slate",
			"SlateCore",
			// NNE exposes UE::NNE::INNERuntime / INNERuntimeRDG / UNNEModelData from the
			// engine's own Runtime module. The concrete backends (NNERuntimeRDG,
			// NNERuntimeORT) are enabled as plugins and resolved at runtime, so this
			// module has no hard build dependency on them.
			"NNE",
		});
	}
}
