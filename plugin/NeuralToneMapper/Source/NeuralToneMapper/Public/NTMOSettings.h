// Copyright (c) 2026. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Engine/DeveloperSettings.h"
#include "NTMOTypes.h"
#include "NTMOSettings.generated.h"

/** How the neural curve predictor is selected. */
UENUM()
enum class ENTMOCurveSource : uint8
{
	/** Built-in GPU analytic policy. Always available, no assets required. */
	Analytic UMETA(DisplayName = "Analytic (built-in)"),

	/** NNE neural model. Falls back to Analytic when no model / runtime is available. */
	Neural UMETA(DisplayName = "Neural (NNE)"),
};

/**
 * Project settings for the Neural Tone Mapper plugin.
 *
 * "Enable AI Tone Mapping" is the same flag that the editor's Build menu toggles, so
 * designers can drive it from either place.
 */
UCLASS(config = NeuralToneMapper, defaultconfig, meta = (DisplayName = "Neural Tone Mapper"))
class NEURALTONEMAPPER_API UNTMOSettings : public UDeveloperSettings
{
	GENERATED_BODY()

public:
	UNTMOSettings();

	/**
	 * Master switch. When enabled the plugin replaces Unreal's built-in tone mapper
	 * (the engine's tonemapping pass and combined LUT are skipped entirely).
	 */
	UPROPERTY(config, EditAnywhere, Category = "General", meta = (DisplayName = "AI 鍔ㄦ€佽壊璋冩槧灏?(Enable AI Tone Mapping)"))
	bool bEnabled = false;

	/** How the per-frame curve is produced. */
	UPROPERTY(config, EditAnywhere, Category = "General", meta = (DisplayName = "Curve Source"))
	ENTMOCurveSource CurveSource = ENTMOCurveSource::Neural;

	/**
	 * Trained UNNEModelData asset for the neural curve predictor.
	 * Only used when Curve Source is Neural. When unset the plugin logs once and
	 * falls back to the analytic policy, so the feature stays functional.
	 */
	// ---- Display overrides -------------------------------------------------
	// EDID is authoritative when it is available, but plenty of setups cannot report
	// it: projectors, virtual displays, capture cards, some laptops, and any machine
	// driving an HDR panel over a converter. These overrides exist for those cases,
	// and they are also what lets you verify the PQ / HDR adaptation path on an SDR
	// desktop monitor.
	UPROPERTY(config, EditAnywhere, Category = "Display", meta = (DisplayName = "Override Display Metadata"))
	bool bOverrideDisplayMetadata = false;

	/** Panel peak luminance in nits (e.g. 1000 for a typical HDR LCD, 400 for SDR-ish). */
	UPROPERTY(config, EditAnywhere, Category = "Display", meta = (DisplayName = "Override Peak Nits", ClampMin = "10.0", ClampMax = "10000.0", EditCondition = "bOverrideDisplayMetadata"))
	float OverridePeakNits = 1000.0f;

	/** Full-frame (ABL limited) peak. Lower than the panel peak on OLED / aggressive ABL panels. */
	UPROPERTY(config, EditAnywhere, Category = "Display", meta = (DisplayName = "Override Full Frame Nits", ClampMin = "10.0", ClampMax = "10000.0", EditCondition = "bOverrideDisplayMetadata"))
	float OverrideFullFrameNits = 600.0f;

	/** Paper white: what SDR code value 1.0 should map to under HDR output. */
	UPROPERTY(config, EditAnywhere, Category = "Display", meta = (DisplayName = "Override Paper White Nits", ClampMin = "10.0", ClampMax = "2000.0", EditCondition = "bOverrideDisplayMetadata"))
	float OverridePaperWhiteNits = 203.0f;

	/** 0=sRGB, 1=Rec709, 2=Explicit gamma, 3=ST2084 (PQ), 4=scRGB. */
	UPROPERTY(config, EditAnywhere, Category = "Display", meta = (DisplayName = "Override Output Device (0=sRGB 1=709 2=Gamma 3=PQ 4=scRGB)", ClampMin = "0", ClampMax = "4", EditCondition = "bOverrideDisplayMetadata"))
	int32 OverrideOutputDevice = 3;

	/** 1 when the display path really is HDR, so the ABL term becomes active. */
	UPROPERTY(config, EditAnywhere, Category = "Display", meta = (DisplayName = "Override HDR Enabled", ClampMin = "0", ClampMax = "1", EditCondition = "bOverrideDisplayMetadata"))
	int32 OverrideHDREnabled = 1;
	/**
	 * Temporal smoothing of the predicted curve, in seconds (half-life).
	 *
	 * The network predicts each frame independently from image statistics, so a hard
	 * content change -- a camera cut, a light switching on, a bright object entering
	 * frame -- makes the curve jump, which reads on screen as the whole image flashing
	 * for a frame or two. An exponential moving average over the 8 knots removes it.
	 * 0 disables smoothing (useful to see the raw per-frame prediction).
	 *
	 * Typical values: 0.10 (responsive, slight residual flash) to 0.30 (very stable,
	 * noticeable lag on fast cuts). 0.15 is a good default for gameplay.
	 */
	/**
	 * Run the network once every N frames and reuse the last curve in between.
	 *
	 * Measured cost of the neural path is ~1.0 ms per frame at 1.55 Mpix, and it is
	 * dominated by the ONNX runtime's per-operator dispatches (15 ops, unfused, fp32
	 * intermediates), not by the arithmetic. The tone curve is a slow-moving, global
	 * statistic: adapting it at 30 Hz instead of 120 Hz is not observable, especially
	 * with the temporal smoothing above already blending successive curves.
	 *
	 * Interval 4 cuts the cost to ~0.25 ms; 1 means "every frame" (use this when
	 * profiling or when the content changes violently frame to frame).
	 */
	UPROPERTY(config, EditAnywhere, Category = "Neural", meta = (DisplayName = "Inference Interval (frames)", ClampMin = "1", ClampMax = "8"))
	int32 InferenceInterval = 4;
	/**
	 * How much of the learned DETAIL bands to apply, on top of the learned local
	 * exposure.
	 *
	 * 0   = pure local exposure: dark regions up, bright regions down. This is what
	 *       reads as local tone mapping, and 1.0.3 defaults to a quarter.
	 * 1   = also apply the Durand-style detail-restoration bands at full strength.
	 *       Measured side effect: those bands carry a positive DC (a concave tone curve
	 *       maps the blurred base systematically higher than the detailed signal), so
	 *       full strength lifts the whole frame by ~0.16 display luma and washes it out.
	 */
	/**
	 * Multiplier on the learned local-exposure term.
	 *
	 * The teacher asks for 0.35 stops of lift/compression per stop a region sits away
	 * from the frame mean, which over a normal scene accumulates to roughly a stop. That
	 * reads as too much on a standard SDR frame, so the shipped default halves it. 0
	 * disables local exposure entirely (detail bands only); 1 is the teacher's strength.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Local", meta = (DisplayName = "Local Exposure Scale", ClampMin = "0.0", ClampMax = "2.0"))
	float LocalExposureScale = 0.5f;
	UPROPERTY(config, EditAnywhere, Category = "Local", meta = (DisplayName = "Local Detail Mix", ClampMin = "0.0", ClampMax = "1.0"))
	float LocalDetailMix = 0.25f;
	UPROPERTY(config, EditAnywhere, Category = "Neural", meta = (DisplayName = "Curve Smoothing Half-Life (s)", ClampMin = "0.0", ClampMax = "2.0"))
	float CurveSmoothingHalfLife = 0.15f;
	UPROPERTY(config, EditAnywhere, Category = "Neural", meta = (DisplayName = "Curve Model Asset (UNNEModelData)", AllowedClasses = "/Script/NNE.NNEModelData"))
	FSoftObjectPath CurveModelAsset;

	/**
	 * Absolute path to the trained .onnx on disk. PREFERRED over the asset above.
	 *
	 * The model is built at runtime with UNNEModelData::Init("onnx", bytes), which is
	 * public API in 5.8, so there is no import step and no .uasset to keep in sync with
	 * the file export_onnx.py produces. Empty falls back to Curve Model Asset.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Neural", meta = (DisplayName = "Curve Model File (.onnx)"))
	FString CurveModelFile;

	/**
	 * NNE runtime used for inference. NNERuntimeRDGHlsl is the zero-sync path and
	 * should be preferred; NNERuntimeORTDml needs one frame of pipelining.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Neural", meta = (DisplayName = "NNE Runtime"))
	FString NNERuntimeName = TEXT("NNERuntimeORTDml");

	/**
	 * Master intensity. 0 produces a near-neutral (ACES-like) look which is useful for
	 * A/B regression; 1 is the full effect.
	 */
	UPROPERTY(config, EditAnywhere, Category = "General", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Intensity"))
	float Intensity = 1.0f;

	/** Extra brightness preference, in stops. Applied on top of post process exposure. */
	UPROPERTY(config, EditAnywhere, Category = "General", meta = (ClampMin = "-3.0", ClampMax = "3.0", DisplayName = "Brightness Bias (stops)"))
	float UserBrightnessBias = 0.0f;

	/**
	 * How strongly the mapper respects the panel's full-frame (ABL) luminance limit.
	 * 0 disables ABL awareness, 1 compresses the shoulder aggressively for ABL-limited
	 * panels.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Display Adaptation", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "ABL Awareness"))
	float ABLAwareness = 1.0f;

	/**
	 * When the panel reports MaxFullFrameLuminance == MaxLuminance (typical for displays
	 * that do not populate EDID properly) assume this fraction instead.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Display Adaptation", meta = (ClampMin = "0.1", ClampMax = "1.0", DisplayName = "Assume FullFrame Fraction"))
	float AssumeFullFrameFraction = 0.6f;

	/** Highlight desaturation strength in [0,1]. Pushes very bright values toward white. */
	UPROPERTY(config, EditAnywhere, Category = "Look", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Highlight Desaturation"))
	float HighlightDesaturation = 0.15f;

	/** Saturation multiplier applied after the tone curve. */
	UPROPERTY(config, EditAnywhere, Category = "Look", meta = (ClampMin = "0.5", ClampMax = "2.0", DisplayName = "Saturation"))
	float Saturation = 1.0f;

	/** Black lift in linear units, for LCD panels with a poor black level. */
	UPROPERTY(config, EditAnywhere, Category = "Look", meta = (ClampMin = "0.0", ClampMax = "0.02", DisplayName = "Black Lift"))
	float BlackLift = 0.0f;

	/**
	 * Reproduce Unreal's own colour grading inside the LUT bake.
	 *
	 * Replacing the tonemapper makes Unreal skip AddCombineLUTPass, and that pass is
	 * where ExpandGamut (default 1.0), the shadow/midtone/highlight grading triples and
	 * the "expand bright saturated colours into a wider gamut" step all live. Without
	 * them the plugin's output is measurably flatter than Unreal's: on a night-sky
	 * scene it measured -21.5% mean HSV saturation and -48% chroma on the most
	 * saturated 0.6% of pixels, which reads on screen as a grey, washed-out image.
	 *
	 * Turning this ON restores exactly what the project asked for. Every parameter is
	 * read from the view's post process settings, and every one of them defaults to its
	 * identity value, so this changes nothing at all for a project that does not grade
	 * -- it can only put back grading that exists.
	 *
	 * Turn it OFF only to deliberately bypass the project's grading.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Look", meta = (DisplayName = "Match Unreal Colour Grading"))
	bool bMatchUnrealColorGrading = false;

	/** Keep Unreal's pre-tonemap ExpandGamut step without enabling post-process grading. */
	UPROPERTY(config, EditAnywhere, Category = "Look", meta = (DisplayName = "Match Unreal Gamut Expansion"))
	bool bMatchUnrealGamutExpansion = true;

	/**
	 * Match Unreal's HUE behaviour as well as its grading.
	 *
	 * Unreal's FilmToneMap compresses R, G and B independently, which is what makes
	 * ACES-derived curves shift hue on bright saturated colours (the "notorious six"),
	 * and what makes an Unreal sky read blue-violet. The plugin's default operator maps
	 * max(RGB) and scales the rest by one ratio, so it preserves hue by construction.
	 *
	 * Those are two different pictures, not two ways to compute one. With this ON the
	 * learned curve is applied per channel in AP1, wrapped in Unreal's blue correction
	 * exactly as CombineLUTs does, so the hue drift matches Unreal's. With it OFF the
	 * image keeps its hue exactly and looks cleaner but not Unreal-like.
	 *
	 * Reported as "the colours are still off" against a reference image: this is the
	 * switch that changes it.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Look", meta = (DisplayName = "Match Unreal Hue Behaviour"))
	bool bMatchUnrealHueBehavior = false;

	// -----------------------------------------------------------------------
	// Curve reshape (1.0.7)
	//
	// The network's curve is internally consistent but sits low with a flat shoulder.
	// Measured on the night-sky project (8 knots, panel peak 100 nit):
	//
	//     input        predicted    Unreal ACES
	//     18% grey     0.152        0.267        (-0.81 stops)
	//     100 nit      0.584        0.804
	//     peak         90 nit       100 nit      (10% of the panel unused)
	//     shoulder     0.03 slope    -
	//
	// Two monotone remaps in output space, applied at bake time in the LUT:
	//   MidGreyAnchorStops  lifts a bell centred on the curve's own 18% grey
	//   PeakFill            stretches the shoulder toward the real panel peak
	//
	// Defaults were chosen, not guessed: sweeping mid-lift x width x peak-fill and
	// picking the combination that puts 18% grey and 100 nit onto ACES while still
	// using 97.5% of the panel peak. Measured result of the defaults below:
	//
	//     input        reshaped    ACES
	//     18% grey     0.240       0.267
	//     100 nit      0.802       0.804
	//     400 nit      0.961       0.973
	//     peak         97.5 nit    -
	// -----------------------------------------------------------------------

	/** Mid-grey lift in stops. 0 disables the lift (pre-1.0.7 behaviour). */
	UPROPERTY(config, EditAnywhere, Category = "Look|Curve", meta = (ClampMin = "0.0", ClampMax = "2.0", DisplayName = "Mid-Grey Anchor (stops)"))
	float MidGreyAnchorStops = 0.0f;

	/** Width of the mid-grey lift in stops. Narrower keeps the effect off the shadows. */
	UPROPERTY(config, EditAnywhere, Category = "Look|Curve", meta = (ClampMin = "0.25", ClampMax = "6.0", DisplayName = "Mid-Grey Anchor Width"))
	float MidGreyAnchorWidth = 1.6f;

	/** How much of the remaining gap to the panel peak the shoulder closes (0..1). */
	UPROPERTY(config, EditAnywhere, Category = "Look|Curve", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Peak Fill"))
	float PeakFill = 0.0f;

	/**
	 * Chroma compensation: give colour back exactly where luminance was compressed.
	 *
	 * Losing lightness costs colourfulness (Hunt effect); recovering some chroma where
	 * the display still has room is what keeps a compressed image looking deep instead
	 * of washed out. Unlike a saturation slider this does nothing at the peak, so it
	 * cannot inflate highlights that are already clipped.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Look|Curve", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Chroma Compensation"))
	float ChromaCompensation = 0.0f;

	/**
	 * Multiplier on the learned local shadow lift.
	 *
	 * The lift was already signed correctly (regions below the local mean are raised)
	 * but measured only ~0.1 stops at the default s_low, which is invisible. 3x makes a
	 * region 2 stops below the mean open by ~0.6 stops without touching global exposure.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Local Operator", meta = (ClampMin = "1.0", ClampMax = "8.0", DisplayName = "Shadow Boost"))
	float ShadowBoost = 3.0f;

	/** Resolution of the baked tone mapping LUT. 33 matches the paper/industry default. */
	UPROPERTY(config, EditAnywhere, Category = "Quality", meta = (ClampMin = "16", ClampMax = "64", DisplayName = "LUT Size"))
	int32 LUTSize = 33;

	// -----------------------------------------------------------------------
	// Local operator (guide gain + half-resolution Laplacian pyramid)
	//
	// This replaces what Unreal normally does inside PostProcessTonemap.usf with its
	// bilateral Local Exposure. It is deliberately NOT stacked on top of Unreal's
	// local exposure: two cascaded local operators overshoot and turn shadows grey.
	// Note that Unreal's GLOBAL automatic exposure is untouched and still applies
	// before this pass; the plugin only owns the tone curve and the local operator.
	// -----------------------------------------------------------------------

	/** Enable the local operator. Off means a pure global LUT (previous behaviour). */
	UPROPERTY(config, EditAnywhere, Category = "Local Operator", meta = (DisplayName = "Enable Local Operator"))
	bool bLocalOperator = true;

	/**
	 * Low-frequency local exposure strength. 0 disables the local-contrast term;
	 * 0.3-0.6 is a sensible range, above 1 the image starts to look flat and HDR-ish
	 * in the wrong way (every region normalised to the same brightness).
	 */
	UPROPERTY(config, EditAnywhere, Category = "Local Operator", meta = (ClampMin = "0.0", ClampMax = "2.0", DisplayName = "Local Exposure Strength"))
	float LocalExposureStrength = 0.60f;

	/**
	 * Mid-frequency detail (the L0 Laplacian band). This is the term that competes with
	 * a sharpening filter; keep it modest or it looks crunchy.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Local Operator", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Detail Strength (mid)"))
	float DetailStrengthMid = 0.25f;

	/** Low-frequency detail (the L1 Laplacian band). */
	UPROPERTY(config, EditAnywhere, Category = "Local Operator", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Detail Strength (low)"))
	float DetailStrengthLow = 0.10f;

	/** Symmetric clamp on the gain, in log2 stops. 1.5 keeps the operator well conditioned. */
	UPROPERTY(config, EditAnywhere, Category = "Local Operator", meta = (ClampMin = "0.1", ClampMax = "4.0", DisplayName = "Gain Clamp (stops)"))
	float LocalGainClampStops = 1.5f;

	// -----------------------------------------------------------------------
	// Unreal tonal match (NTM 1.1.10)
	//
	// The neural decode is a learned per-pixel map, so on a scene it was not trained for
	// it can sit above Unreal's own film curve by a lot: on a dark interior the plugin
	// measures +0.5 stops over Unreal averaged across the frame, and the deficit is
	// concentrated in the shadows because Unreal's toe compresses the low end and the
	// decode's `lift` term does not.
	//
	// This group measures that departure on an 1/8-resolution grid (a low-frequency-only
	// quantity) and pulls ONLY the low-frequency part back into the window below. Every
	// pixel's own departure from its neighbourhood -- the restored toe, the detail, the
	// local contrast -- is left untouched, which is why this can remove a global
	// brightening without also removing the shadow lift. A per-pixel clamp cannot: it
	// scales both at once.
	// -----------------------------------------------------------------------

	/**
	 * Enable the low-frequency tonal match. Off restores the raw 1.1.7 decode, so it is
	 * also the A/B switch for the whole feature.
	 *
	 * 1.1.59 defaults this OFF. It corrects level per channel, and a per-channel gain
	 * derived from the ratio between two different hues is a hue rotation: measured on
	 * Main_Level it restores the level from +1.07 stops to +0.39 while costing 23.4% of
	 * the frame's saturation. The luminance match below does the same level correction
	 * with a scalar, which cannot touch chromaticity; this stays as the A/B switch.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (DisplayName = "Match Unreal Tonal Level"))
	bool bMatchUnrealTonalLevel = false;

	/**
	 * Bottom edge of the window, in stops relative to Unreal's response. Negative values
	 * let the plugin sit that much DARKER than Unreal before the correction pulls it back
	 * up, so a small under-exposure is tolerated rather than forced.
	 *
	 * 1.1.12 default is 0: the plugin is no longer pushed below Unreal at all. The negative
	 * window that shipped in 1.1.10/1.1.11 (Lo -0.30 / Hi -0.20) was calibrated on one
	 * level and, on every other level, moved whole frames down by a quarter of a stop --
	 * measured on Lvl_ThirdPerson as -0.255 stops per 1/8 cell with the shadows themselves
	 * rendering correctly. A per-project offset standing in for a curve error is not a
	 * setting; the curve error is fixed where it lives (Match Reference Contrast).
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "-1.5", ClampMax = "0.0", DisplayName = "Window Bottom (stops)"))
	float MatchWindowLoStops = 0.0f;

	/**
	 * Top edge of the window, in stops. 0 forces the low-frequency response to land
	 * exactly on Unreal's; a small positive value keeps some of the plugin's own
	 * brightness character. This is the knob that trades "matches Unreal" against
	 * "keeps the model's look".
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "-0.25", ClampMax = "1.0", DisplayName = "Window Top (stops)"))
	float MatchWindowHiStops = 0.0f;

	/** 0 leaves the decode untouched, 1 applies the full trim. Fractional to fade it in. */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Match Strength"))
	float MatchStrength = 1.0f;

	/**
	 * Stops added to the window at the BRIGHT end of the range.
	 *
	 * Meaningless while the window is neutral (Lo == Hi): it was there to stop the negative
	 * window from dimming highlights together with the shadows. Kept so a project that
	 * deliberately restores an asymmetric window still has the knob.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "-0.50", ClampMax = "0.60", DisplayName = "Highlight Window Bias (stops)"))
	float MatchHighlightBiasStops = 0.0f;

	/**
	 * Reference luminance at which the highlight bias is zero, and where it is fully
	 * applied. These two knots decide what counts as "bright" for the window switch.
	 *
	 * Getting these wrong is what made the haze survive 1.1.10 and the first 1.1.11 pass:
	 * with the switch starting at 0.004 almost the entire 0.01..0.03 band -- half the frame
	 * on a dark interior -- was treated as highlight, kept the near-zero window, and stayed
	 * veiled. Starting it at 0.02 puts that band on the shadow side of the switch, which is
	 * where it belongs: measured, the mid-dark band's deviation from Unreal went from
	 * +0.44 stops to +0.14.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.0", ClampMax = "0.30", DisplayName = "Bias Ramp Start (reference luma)"))
	float MatchBiasStartLuma = 0.02f;

	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.01", ClampMax = "1.0", DisplayName = "Bias Ramp End (reference luma)"))
	float MatchBiasEndLuma = 0.25f;

	/**
	 * Which response the decoder is measured against.
	 *
	 * On  - Unreal's own film curve (film slope / toe / shoulder / clips resolved from the
	 *       post process volume), baked through this project's grading. That is what the
	 *       pass is for: put the plugin's low-frequency level where Unreal's is.
	 * Off - the plugin's own LUT path. Cheap (no second bake) and it still removes the
	 *       decode's own excess, but it converges on the plugin's curve rather than on
	 *       Unreal's, so it always leaves a per-project residual behind.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (DisplayName = "Match Against Unreal Film Curve"))
	bool bMatchAgainstUnrealCurve = true;

	// -----------------------------------------------------------------------
	// How far the reference is from the engine's response (1.1.12)
	//
	// The reference LUT is Unreal's film curve, ported and baked through this project's
	// grading. Measured on a 1/8 grid against Unreal's own output it is FLATTER than the
	// engine: about +0.67 stops high at 0.005 reference luminance and -0.19 low at 0.3,
	// because the port omits the RRT's luminance-neutral chroma prelude (glow, red
	// modifier) and because Unreal's toe is steeper than a straight solve reproduces.
	//
	// 1.1.10/1.1.11 compensated by pushing the whole plugin below the reference with a
	// negative window. That is a constant offset, so it darkened every level that did not
	// need it. This is the correction moved to where the error is: the reference's own
	// response, as a function of level, before anything is compared against it.
	// -----------------------------------------------------------------------

	/**
	 * Scale on the reference's own contrast correction: 0.11 stop of darkening per stop
	 * below the 18% pivot (saturating at 6 stops) and 0.19 stop of lift above it.
	 *
	 * MEASURED, not chosen. Rendered directly (r.NTMO.DebugReference 1) and compared against
	 * Unreal on a pinned camera, the ported film curve lands, with 1.35 in place:
	 *
	 *   Underground/Main_Level  +0.25 stops mean, +0.39 at 0.01..0.03 output, +0.79 at 0.002..0.01
	 *   ThirdPerson/Lvl_Third   -0.02 stops mean, i.e. already right
	 *
	 * No single value is right for both: the two levels resolve different film parameters
	 * (toe 0.575 and white clip 0.04 against toe 0.5), and the port's error grows with them.
	 * 1.9 splits the residual -- neither level is more than about a quarter stop away, instead
	 * of one being exact and the other a quarter stop bright or dark.
	 *
	 * The real fix is to stop guessing here and make the reference exact by evaluating the
	 * engine's own FilmToneMap and grading instead of a port, at which point this becomes 1.0.
	 * Until then this is the honest knob, and it is a curve rather than the constant offset
	 * the window used to carry.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.0", ClampMax = "4.0", DisplayName = "Match Reference Contrast"))
	float MatchReferenceContrast = 1.9f;

	/**
	 * Reference-luminance ramp for the "is this cell dark" half of the shadow gate.
	 *
	 * Below DarkLo a cell is fully dark and above DarkHi it is not dark at all. Paired in
	 * the shader with the illumination map, which supplies the other half ("is any light
	 * arriving"), so only cells that are both dark and unlit are protected from the trim.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.0", ClampMax = "0.20", DisplayName = "Guard Dark Below (reference luma)"))
	float MatchGuardDarkLo = 0.0015f;

	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.001", ClampMax = "0.30", DisplayName = "Guard Dark Above (reference luma)"))
	float MatchGuardDarkHi = 0.02f;

	// -----------------------------------------------------------------------
	// Illumination map (1.1.12)
	//
	// Deciding where the decoder's shadow response is welcome needs to know whether a
	// pixel is dark because nothing is lighting it or because its material is dark. That
	// is radiance over albedo, and the plugin reads both from the scene textures before
	// post processing (GBufferC for albedo, scene colour for the lit result).
	// -----------------------------------------------------------------------

	/** Use the illumination map to gate the tonal match. Off falls back to luminance only. */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (DisplayName = "Use Scene Illumination Map"))
	bool bUseSceneLightMap = true;

	/** Reflectance floor used when dividing by albedo, so a black material cannot divide by ~0. */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.0001", ClampMax = "0.5", DisplayName = "Albedo Floor"))
	float LightAlbedoFloor = 0.02f;

	/**
	 * Illumination (exposure-normalised radiance over albedo) below which a cell counts as
	 * receiving no light, and above which it counts as lit.
	 *
	 * The scale is the one the tone curve sees: 0.18 is "a white surface would read as
	 * middle grey", so 0.01 is roughly a surface reflecting 1/18th of that. Because it is
	 * normalised by the same exposure the tonemapper applies, these do not need retuning
	 * per project -- r.NTMO.DebugLightMap 1 renders the resulting gate so it can be
	 * checked against a real frame.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Unlit Below"))
	float LightUnlitLo = 0.010f;

	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.001", ClampMax = "4.0", DisplayName = "Lit Above"))
	float LightUnlitHi = 0.060f;

	// -----------------------------------------------------------------------
	// Luminance match (NTM 1.1.59)
	//
	// The 1.1.10..1.1.58 chain corrected the decode's level PER CHANNEL on a 1/8 grid.
	// Measured on Main_Level that is not a level correction at all: with it off the decode
	// is +1.07 stops bright but its frame saturation is within 0.4% of Unreal's, and with
	// it on the level lands at +0.39 while the saturation falls 23.4%. A per-channel gain
	// whose value is the ratio between two different hues is a hue rotation; the trim was
	// buying level with colour, which is exactly what a tonal relationship is not.
	//
	// This group does the same job with a scalar. One reference-LUT sample at this pixel's
	// own colour gives the luminance the project's own curve would produce for it; the
	// ratio to the decode's luminance is the gain. Being scalar, it cannot move any
	// pixel's chromaticity -- only its level -- so a shadow keeps the hue the decoder gave
	// it.
	// -----------------------------------------------------------------------

	/** Enable the per-pixel luminance match. This is the level correction now. */
	UPROPERTY(config, EditAnywhere, Category = "Luminance Match", meta = (DisplayName = "Match Unreal Luminance"))
	bool bMatchUnrealLuminance = true;

	/**
	 * How much of the measured gain to apply. 1 lands the decoded luminance on the
	 * project's own curve; 0 leaves the decode alone (the A/B switch).
	 */
	UPROPERTY(config, EditAnywhere, Category = "Luminance Match", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Strength"))
	float LuminanceMatchStrength = 1.0f;

	/**
	 * Reference luminance below which the match fades out, and the value at which it is
	 * fully applied. This is the only gate: at true black the project's own curve returns
	 * zero, so a gain computed there would crush the decoder's toe and bring back dead
	 * black. 0.0002 is sRGB 0.016 display -- darker than any surface the decoder's floor
	 * was added for, so the floor survives and everything above it is matched.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Luminance Match", meta = (ClampMin = "0.0", ClampMax = "0.01", DisplayName = "Fade Out Below"))
	float LuminanceMatchDarkLo = 0.0002f;

	UPROPERTY(config, EditAnywhere, Category = "Luminance Match", meta = (ClampMin = "0.0001", ClampMax = "0.05", DisplayName = "Fully Above"))
	float LuminanceMatchDarkHi = 0.002f;

	/** Bound on the correction in either direction, in stops. A guard rail, not a knob. */
	UPROPERTY(config, EditAnywhere, Category = "Luminance Match", meta = (ClampMin = "0.25", ClampMax = "4.0", DisplayName = "Max Stops"))
	float LuminanceMatchMaxStops = 3.0f;

	/**
	 * How much of the reference's CHROMATICITY the luminance match transfers (1.1.61).
	 *
	 * The luminance match is a scalar gain, so by construction it cannot move hue -- and hue
	 * was the whole of the remaining difference on Main_Level: measured per luminance band,
	 * the plugin's chromaticity was r +0.10 / b -0.10 away from Unreal's in every band while
	 * the level matched to 0.02 stops, and the reference (the engine's own curve evaluated on
	 * the very same input colour) landed within +-0.014 of Unreal's. So the rotation is the
	 * decoder's, and the reference is a measured target rather than an invention.
	 *
	 * The transfer is luminance-preserving by construction -- the reference's chromaticity is
	 * rescaled to the DECODED luminance -- so this knob moves colour and nothing else, and
	 * the level the luminance match landed cannot drift with it.
	 *
	 * 1 (default) takes the project's colour relations; 0 leaves the decode's own, which is
	 * measurable with r.NTMO.LumMatchChroma 0 for A/B.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Luminance Match", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Colour Match"))
	float LuminanceMatchChroma = 1.0f;

	/**
	 * Chroma compensation for the DECODE path (1.1.12).
	 *
	 * The LUT path has had Chroma Compensation since 1.0.7; the decode path that actually
	 * renders here never had one, so nothing was giving colour back where the decode's own
	 * shoulder compressed luminance. That reads as haze: an image whose chroma is left
	 * below what its lightness implies looks washed out even when its lightness matches.
	 *
	 * Applied after the low-frequency trim, so it cannot be measured and cancelled by it,
	 * and scaled by the display headroom, so it vanishes at the peak.
	 *
	 * 1.1.52: this was 0.20 by default, and measured against Unreal on the shrine it was
	 * over-saturating: median chroma (max/min) was 1.448 against Unreal's 1.323, i.e. +8.9%.
	 * The dose response measured in one process on that map was 0.0 -> 1.363 (+1.5%),
	 * 0.2 -> 1.448 (+8.9%), 0.4 -> 1.542 (+16.5%). At 0.0 the colour matches Unreal to within
	 * 1.5% instead of 9%, at a cost of 0.04 stops in level, so the default moved to 0.
	 * The knob stays for projects whose decode really does come back desaturated.
	 */
	UPROPERTY(config, EditAnywhere, Category = "Unreal Match", meta = (ClampMin = "0.0", ClampMax = "1.0", DisplayName = "Decode Chroma Compensation"))
	float DecodeChromaCompensation = 0.0f;

	/** Enable the on-screen debug view (curve plot in the corner). */
	UPROPERTY(config, EditAnywhere, Category = "Debug", meta = (DisplayName = "Show Debug Overlay"))
	bool bShowDebugOverlay = false;

	//~ Begin UDeveloperSettings
	virtual FName GetCategoryName() const override { return TEXT("Plugins"); }
	//~ End UDeveloperSettings

	/** Helper used by the editor menu: flip the flag and persist it. */
	static void SetEnabled(bool bInEnabled);

	/** Helper: current flag, safe to call from any thread. */
	static bool IsEnabled();
};
