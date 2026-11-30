// Copyright (c) 2026. All Rights Reserved.

#include "NTMORenderer.h"
#include "Async/Async.h"

// The exported renderer symbol below uses RDG and scene-view types, so establish
// their declarations before redeclaring it.

// Declared in Runtime/Renderer/Private/SceneTextureParameters.h, which a plugin cannot
// include. The symbol is exported (RENDERER_API) so an exact re-declaration links. This
// is the same buffer Unreal's tonemapper reads for GlobalExposure. A signature change in
// a future engine version fails at link time rather than silently mis-exposing.
extern RENDERER_API FRDGBufferRef GetEyeAdaptationBuffer(FRDGBuilder& GraphBuilder, const FSceneView& View);

#include "NTMOSettings.h"
#include "NTMOCurvePolicyNeural.h"

#include "GlobalShader.h"
#include "HAL/IConsoleManager.h"
#include "PixelShaderUtils.h"
#include "PostProcess/PostProcessMaterialInputs.h"
#include "RHIGPUReadback.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "SceneView.h"
#include "ScreenPass.h"
#include "ShaderParameterStruct.h"
#include "NTMOLLF.inl"



// ---------------------------------------------------------------------------
// CVars
// ---------------------------------------------------------------------------
// Dumps the 8 knots the network produced (one GPU readback, then stops). This is the
// only way to verify what the AI actually emits: the CPU curve struct still holds the
// analytic fallback, so logging it would report the wrong numbers.
// Gamut compression strength in percent (0 = off). Kept as a cvar because it is a
// grading decision that varies per project, not something to hardcode.
// Runtime overrides for cost attribution and tuning. -1 = follow project settings.
static TAutoConsoleVariable<int32> CVarNTMOInterval(
	TEXT("r.NTMO.Interval"),
	-1,
	TEXT("Run the curve network every N frames (-1 = follow settings). Cost scales 1/N."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarNTMOLocalOverride(
	TEXT("r.NTMO.Local"),
	-1,
	TEXT("Local operator: -1 = follow settings, 0 = off, 1 = on."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarNTMONeuralOverride(
	TEXT("r.NTMO.Neural"),
	-1,
	TEXT("Neural curve: -1 = follow settings, 0 = analytic fallback, 1 = neural."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarNTMOGamutCompressPercent(
	TEXT("r.NTMO.GamutCompress"),
	0,
	TEXT("Gamut compression strength in percent (0..100). 0 = off."),
	ECVF_RenderThreadSafe);
// Runtime A/B switch for the Unreal grading port. -1 follows the project setting, so
// shipping behaviour is unchanged; 0/1 exist so the difference can be measured inside
// one editor session (comparing two separate launches is useless here: auto exposure
// and the animated sky move the baseline by more than the effect being measured).
static TAutoConsoleVariable<int32> CVarNTMOGrading(
	TEXT("r.NTMO.Grading"),
	-1,
	TEXT("Reproduce Unreal's colour grading (excluding independent ExpandGamut) in the LUT bake.\n")
	TEXT("-1: follow the project setting (default), 0: force off, 1: force on"),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarNTMOGamutExpand(
	TEXT("r.NTMO.GamutExpand"),
	-1,
	TEXT("Unreal ExpandGamut: -1 follows bMatchUnrealGamutExpansion, 0 = off, 1 = on."),
	ECVF_RenderThreadSafe);
// Same idea as r.NTMO.Grading: -1 follows the setting so shipping behaviour is fixed.
static TAutoConsoleVariable<int32> CVarNTMOHue(
	TEXT("r.NTMO.Hue"),
	-1,
	TEXT("0: hue-preserving MaxRGB curve (pre-1.0.6 look), 1: Unreal's per-channel curve + blue correction, -1: follow the project setting"),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarNTMOLogLiveness(
	TEXT("r.NTMO.LogLiveness"),
	0,
	TEXT("If 1, log AddPasses call counts so you can prove the tonemapper runs every frame."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarNTMODumpKnots(
	TEXT("r.NTMO.DumpKnots"),
	0,
	TEXT("If 1, read back and log the neural curve knots once, then revert to 0."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarNTMOLUTSize(
	TEXT("r.NTMO.LUTSize"),
	0,
	TEXT("Override the baked LUT size. 0 follows project settings (default 33).\n"),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarNTMOBloomScale(
	TEXT("r.NTMO.BloomScale"),
	1.0f,
	TEXT("Scale applied to the combined bloom before adding it to scene colour.\n")
	TEXT("Unreal multiplies bloom by 1/(SceneColorTint * LocalExposure) which is\n")
	TEXT("approximately 1 for most projects.\n"),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<float> CVarNTMOGamma(
	TEXT("r.NTMO.Gamma"),
	2.2f,
	TEXT("Inverse gamma used for SDR output encoding.\n"),
	ECVF_RenderThreadSafe);

// The engine's post-curve power: pow(curve output, 2.2/DisplayGamma) before the transfer
// function (PostProcessCombineLUTs.usf:305). On a 2.2 display the exponent is 1.0, so this
// looked like a no-op from the source; a known-input step pattern with the exposure pinned
// measured the screen as 0.85 (see CHANGELOG 1.1.24). -1 keeps the engine's formula.
static TAutoConsoleVariable<float> CVarNTMOCurvePower(
	TEXT("r.NTMO.CurvePower"),
	0.90f,
	TEXT("Exponent applied to the tone curve's output, before the display transfer.\n")
	TEXT("0.85 was calibrated on the known step pattern and reproduces Unreal's display value\n")
	TEXT("there to 0.00 stops. 1.1.54 moved it to 0.90 after sweeping it on BOTH real maps:\n")
	TEXT("the shrine's dark band goes +0.40 -> -0.02 stops and its RMS 0.445 -> 0.439, while\n")
	TEXT("Main_Level's whole frame goes +0.558 -> +0.363 and its RMS 0.954 -> 0.688. Every\n")
	TEXT("headline metric on both maps improves except the shrine's whole frame, which moves\n")
	TEXT("0.04 stops darker. The pattern is the only place 0.85 was exact, and 0.90 costs it\n")
	TEXT("up to 1.0 stops at 2^-8 (measured, not estimated -- an earlier note said 0.1).\n")
	TEXT("That cost is accepted because the acceptance criteria are the real maps, and both\n")
	TEXT("were worse than 1.0 stops there at 0.85.\n")
	TEXT("-1 uses the engine's own formula (2.2/DisplayGamma)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOCurvePowerFadeLo(
	TEXT("r.NTMO.CurvePowerFadeLo"),
	0.02f,
	TEXT("Display luminance below which the curve power is applied in full."),
	ECVF_RenderThreadSafe);
// -1 = shipped guard, 0 = trim never acts, 1 = trim acts everywhere.
static TAutoConsoleVariable<float> CVarNTMOTrimGuard(
	TEXT("r.NTMO.TrimGuard"),
	-1.0f,
	TEXT("Override the low-frequency trim's guard: -1 shipped, 0 the trim never acts,\n")
	TEXT("1 the trim acts everywhere. The guard exists to protect the decoder's own toe in\n")
	TEXT("unlit shadows, which was measured while the reference itself was still wrong."),
	ECVF_RenderThreadSafe);
// Instrument check for the low-frequency trim: force the ratio pass's stored value, so
// "does the trim actually consume this texture" stops being an assumption.
static TAutoConsoleVariable<int32> CVarNTMODebugRatio(
	TEXT("r.NTMO.DebugRatio"),
	0,
	TEXT("Force the ratio pass's stored value: 0 normal, 1 forces +3 stops, -1 forces -3.\n")
	TEXT("If the picture does not move, the trim is not reading that texture."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOWhiteTemp(
	TEXT("r.NTMO.WhiteTemp"),
	-1.0f,
	TEXT("Override the white balance temperature the LUT bake uses. -1 follows the volume.\n")
	TEXT("6500 removes the white balance entirely, which isolates its port from everything\n")
	TEXT("else: it is the identity on a neutral map and active on a graded one."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOWhiteTint(
	TEXT("r.NTMO.WhiteTint"),
	-1000.0f,
	TEXT("Override the white balance tint. -1000 follows the volume."),
	ECVF_RenderThreadSafe);
// Unreal's local exposure: the engine turns it on whenever a project changes either contrast
// scale from 1, which this project does in DefaultEngine.ini.
static TAutoConsoleVariable<int32> CVarNTMOLocalExposure(
	TEXT("r.NTMO.LocalExposure"),
	0,
	TEXT("Reproduce Unreal's local exposure (the bilateral-grid stage it applies before the\n")
	TEXT("tone curve). Default 0.\n")
	TEXT("\n")
	TEXT("1.1.67 tried to default this to 1 and had to back it out. The case for it was the\n")
	TEXT("shrine: -0.434 level / 0.723 RMS without it, -0.095 / 0.536 with it. But that one good\n")
	TEXT("capture is not reproducible. With this stage OFF the shrine's plugin-on captures land\n")
	TEXT("at 0.0948 / 0.0975 / 0.0948 / 0.0948 mean linear Y -- tight. With it ON they land at\n")
	TEXT("0.1205 / 0.0853 / 0.0902, a 0.5-stop scatter. The stage is a gain of\n")
	TEXT("2^(-0.2*(Base-pivot)), so it amplifies whatever exposure state the process happens to\n")
	TEXT("be in; turning it on makes the output less reproducible, not more correct.\n")
	TEXT("\n")
	TEXT("On Main_Level the cost was measured properly (same-state against a plugin-off capture):\n")
	TEXT("level +0.002 -> -0.050, dark +0.067 -> +0.084, RMS 0.251 -> 0.280. That part is real\n")
	TEXT("and small. It is the shrine side that cannot be trusted yet.\n")
	TEXT("1 enables it for A/B."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOLocalExposureStrength(
	TEXT("r.NTMO.LocalExposureStrength"),
	1.0f,
	TEXT("Signed strength on the local exposure's contrast scale. 1 = the engine's own\n")
	TEXT("semantics. Negative flips which way the stage pushes without changing how hard it\n")
	TEXT("pushes, which distinguishes a sign error from a magnitude error.\n")
	TEXT("Measured on the shrine: the engine's stage is worth +0.4..+0.5 stops there, while the\n")
	TEXT("plugin's approximation moves the same map the other way (0.0948..0.1004 -> 0.0853..0.0898)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarNTMOLocalExposureSelfCentred(
	TEXT("r.NTMO.LocalExposureSelfCentred"),
	1,
	TEXT("1: the local exposure pivots on the base layer's own frame mean, so its mean gain is\n")
	TEXT("1.0 by construction and it can only redistribute level (default).\n")
	TEXT("0: pivot on the fixed middle grey, which gives a dark scene a uniform lift on top of\n")
	TEXT("the redistribution -- measured at +0.53 stops on Main_Level and -0.34 on the shrine,\n")
	TEXT("i.e. the difference between the two maps' verdicts on this stage."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOLocalExposureRangeSigma(
	TEXT("r.NTMO.LocalExposureRangeSigma"),
	0.6f,
	TEXT("Range sigma in stops for the local exposure BASE layer. Neighbours contribute in\n")
	TEXT("proportion to exp(-(dLogLum/sigma)^2), which is what makes the base bilateral instead\n")
	TEXT("of a blur -- the engine's grid has log luminance as its third axis, so a bright object\n")
	TEXT("must not drag the base up inside the dark region next to it. 0 restores the plain box\n")
	TEXT("blur of 1.1.70 and earlier."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarNTMOLocalExposureRadius(
	TEXT("r.NTMO.LocalExposureRadius"),
	4,
	TEXT("Base-layer blur radius in 1/8-resolution cells (4 == 32 full-resolution pixels)."),
	ECVF_RenderThreadSafe);
// Local exposure pivots on a middle grey; this offsets it, which is the one free constant in
// the approximation (the bilateral-grid base and a box-blur base differ by a constant on
// any given content, and that constant is what the measured delta exposes).
// 1.1.70: this knob is INERT under the shipping default. It only moves
// NTMOLocalExposureMiddleGrey, and that is only read when
// r.NTMO.LocalExposureSelfCentred is 0; the default is 1, which pivots on the base layer's own
// frame mean instead. Three offsets (0 / +1 / +2) gave identical numbers on both maps before that
// was noticed. Kept because the fixed-pivot path still uses it, but it does nothing unless
// SelfCentred is 0 explicitly.
static TAutoConsoleVariable<float> CVarNTMOLocalExposureMGOffset(
	TEXT("r.NTMO.LocalExposureMGOffset"),
	0.0f,
	TEXT("Stops added to the local exposure middle grey."),
	ECVF_RenderThreadSafe);
// Scales the scene colour tint the pass applies. Diagnostic: it measures whether the whole
// remaining difference is a constant factor on the scene, which would put it in the value the
// engine feeds the tonemapper rather than in the tonemapper's arithmetic.
static TAutoConsoleVariable<float> CVarNTMOSceneTintScale(
	TEXT("r.NTMO.SceneTintScale"),
	1.0f,
	TEXT("Multiplies NTMOSceneColorTint. Diagnostic only."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarNTMORefCurvePower(
	TEXT("r.NTMO.RefCurvePower"),
	0,
	TEXT("Apply the plugin's post-curve power to the REFERENCE LUT as well.\n")
	TEXT("0 (default, 1.1.59): no -- the reference is the engine's own FilmToneMap() and the\n")
	TEXT("engine's power step is exactly 1.0 on a 2.2 display, so the plugin's toe calibration\n")
	TEXT("does not belong there. Applying it made the reference up to +0.76 stops too bright.\n")
	TEXT("1: the pre-1.1.59 behaviour, for A/B only."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarNTMOLumMatch(
	TEXT("r.NTMO.LumMatch"),
	-1,
	TEXT("Per-pixel LUMINANCE match onto the project's own curve (1.1.59). This is the level\n")
	TEXT("correction; it is a scalar gain, so it cannot change any pixel's chromaticity.\n")
	TEXT("-1: follow settings (default), 0: off, 1: on"),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOLumMatchStrength(
	TEXT("r.NTMO.LumMatchStrength"),
	-1.0f,
	TEXT("How much of the measured luminance gain to apply. -1 follows settings (default 1)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOLumMatchMaxStops(
	TEXT("r.NTMO.LumMatchMaxStops"),
	-1.0f,
	TEXT("Clamp on the luminance match in either direction, in stops. -1 follows settings (3)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOLumMatchChroma(
	TEXT("r.NTMO.LumMatchChroma"),
	-1.0f,
	TEXT("How much of the reference's CHROMATICITY the luminance match transfers (1.1.61).\n")
	TEXT("The level match is a scalar, so it cannot move hue; this stage moves hue and nothing\n")
	TEXT("else (RefTinted carries the reference's chromaticity at the decoded luminance, so the\n")
	TEXT("pixel's luminance is unchanged by construction).\n")
	TEXT("-1 follows settings (default 1), 0 leaves the decoder's colour alone, 1 takes it all."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarNTMOTrimChroma(
	TEXT("r.NTMO.TrimChroma"),
	1,
	TEXT("0: the per-cell trim moves luminance only, leaving the decoder's chroma alone.\n")
	TEXT("1: per channel, which pulls chromaticity onto the neutral reference -- the pre-1.1.58\n")
	TEXT("behaviour, measured at -23% saturation on Main_Level."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOOutputOffset(
	TEXT("r.NTMO.OutputOffset"),
	0.0f,
	TEXT("Constant subtracted from the finished display value. Diagnostic: the residual\n")
	TEXT("against Unreal looks additive, and this is what proves or disproves it."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOInputOffset(
	TEXT("r.NTMO.InputOffset"),
	0.0f,
	TEXT("Constant subtracted from the scene-linear colour before the curve (diagnostic).\n")
	TEXT("An additive term in the input lifts the darks and leaves the brights alone, which\n")
	TEXT("is the shape of the residual; an output-side offset does not."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOExposureScale(
	TEXT("r.NTMO.ExposureScale"),
	1.0f,
	TEXT("Multiplies the exposure this pass applies. Diagnostic: it measures how much of a\n")
	TEXT("map's error is a plain level error before anything is changed to fix it."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOVignette(
	TEXT("r.NTMO.Vignette"),
	-1.0f,
	TEXT("Vignette intensity. -1 follows the post process volume, 0 disables it.\n")
	TEXT("The plugin used to assume the mask was 1; measured on Main_Level that left the\n")
	TEXT("plugin 1.1 stops brighter than Unreal at the corners of the frame."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOCurvePowerFadeHi(
	TEXT("r.NTMO.CurvePowerFadeHi"),
	0.25f,
	TEXT("Display luminance above which the curve power is gone (the measured curve is\n")
	TEXT("already level with Unreal's there, so lifting it would only over-brighten)."),
	ECVF_RenderThreadSafe);

// ---------------------------------------------------------------------------
// 1.1.10 low-frequency tonal reference (see NTMORatio.usf)
//
// On a dark interior the learned decode sits well above Unreal's film curve: measured
// against the baked LUT the deviation is roughly +0.5 stops averaged over the frame and
// more than +2 stops in the shadows, because Unreal's toe compresses the low end and the
// decode's `lift` term does not. These four cvars expose the window that pulls the
// decoder's LOW-frequency response back onto Unreal's while leaving every pixel's own
// departure from its neighbourhood (the toe, the detail) alone.
//
// -1 on the strength / 0 on the enable means "follow the project settings", so shipping
// behaviour is fixed and the overrides exist only so one editor session can A/B them.
// ---------------------------------------------------------------------------
static TAutoConsoleVariable<int32> CVarNTMOMatchLevel(
	TEXT("r.NTMO.MatchLevel"),
	-1,
	TEXT("Match the decoder's low-frequency level to the project's own tone response.\n")
	TEXT("-1: follow settings (default), 0: off, 1: on"),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOMatchLo(
	TEXT("r.NTMO.MatchLo"),
	-1000.0f,
	TEXT("Lower edge of the allowed low-frequency window, in stops (default from settings)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOMatchHi(
	TEXT("r.NTMO.MatchHi"),
	-1000.0f,
	TEXT("Upper edge of the allowed low-frequency window, in stops (default from settings)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOMatchRefContrast(
	TEXT("r.NTMO.MatchRefContrast"),
	-1.0f,
	TEXT("Scale on the measured contrast correction applied to the reference response.\n")
	TEXT("-1: follow the project settings (default), 0: the raw film-curve port, >0: multiply it.\n")
	TEXT("Only reaches the shader when r.NTMO.ExactReference is 0: an exact reference has no\n")
	TEXT("shape error left to correct."),
	ECVF_RenderThreadSafe);

// 1.1.13: bake the reference LUT with the engine's own FilmToneMap() instead of a hand-written
// port of it. See the include comment in NTMOLutBake.usf.
//
// DEFAULT 0, and that is a measurement, not caution. Same build, same pinned camera, plugin on
// versus Unreal's own tonemapper, overall level (stops) then RMS of per-pixel luminance error:
//
//                        overall       RMS
//   Main_Level   old     +0.018      0.0151
//                exact   -0.087      0.0234
//   Lvl_Third    old     -0.511      0.0700
//                exact   -0.004      0.0304
//
// The exact reference is a far better model of Unreal's frame on the shrine -- it removes the
// half-stop darkening that was reported there -- and a slightly worse one on Main_Level, where
// the 1.1.12 port plus its calibrated contrast correction happened to reproduce Unreal's
// shadows and highlights more closely.
//
// The reason is that the residual error is not in the curve at all. It is in the plugin's
// INPUT to the curve, and it differs per map: with the exact curve, Main_Level reads +0.45 st
// bright in the two darkest bands and -0.31 st dark in the top two, while the shrine reads
// -0.92 st dark in its darkest bands. A contrast error of one sign and a chroma-linked error of
// the other -- which is why no single MatchReferenceContrast value was ever right for both, and
// why the correction was reducing to a per-project fudge.
//
// So: 1 is available, measured, and the honest reference model; 0 stays the shipping default
// until the input-side difference is found, because switching would trade a known shrine defect
// for a new Main_Level one (shadows lifted, micro-contrast down 23%: detail std 0.0175 -> 0.0134).
static TAutoConsoleVariable<int32> CVarNTMOExactReference(
	TEXT("r.NTMO.ExactReference"),
	1,
	TEXT("1: bake the reference LUT with the engine's FilmToneMap() from TonemapCommon.ush.\n")
	TEXT("0 (default): the 1.1.12 hand-written port plus its calibrated contrast correction.\n")
	TEXT("1 is the better model on Lvl_ThirdPerson (-0.51 -> -0.00 st level error) and the worse\n")
	TEXT("one on Main_Level (+0.02 -> -0.09 st, shadows lifted); see the comment at its definition."),
	ECVF_RenderThreadSafe);

// The reference's calibrated contrast correction only applies where it was measured: on neutral
// shadows. See the comment at NTMO_CorrectReferenceLevel in NTMOLutBake.usf for the pixels.
static TAutoConsoleVariable<float> CVarNTMOCorrChroma0(
	TEXT("r.NTMO.CorrChroma0"),
	1.30f,
	TEXT("Reference chroma (max/min channel) below which the contrast correction is applied in full.\n")
	TEXT("Chosen from the two test maps: 65% of Main_Level's dark pixels keep the correction\n")
	TEXT("in full, while the shrine's dark median is 5.0 and gets none of it."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOCorrChroma1(
	TEXT("r.NTMO.CorrChroma1"),
	1.90f,
	TEXT("Reference chroma above which the contrast correction is not applied at all.\n")
	TEXT("Smooth between CorrChroma0 and this value."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOMatchBiasStart(
	TEXT("r.NTMO.MatchBiasStart"),
	-1.0f,
	TEXT("Reference luminance where the highlight bias starts to fade in (default 0.02)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOMatchBiasEnd(
	TEXT("r.NTMO.MatchBiasEnd"),
	-1.0f,
	TEXT("Reference luminance where the highlight bias is fully applied (default 0.25)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOMatchBias(
	TEXT("r.NTMO.MatchBias"),
	-1000.0f,
	TEXT("Stops added to the match window at the bright end (default from settings)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOMatchStrength(
	TEXT("r.NTMO.MatchStrength"),
	-1.0f,
	TEXT("0 leaves the decode untouched, 1 applies the full low-frequency trim (default from settings)."),
	ECVF_RenderThreadSafe);

// Diagnostic: render one of the two baked LUTs directly, bypassing the decode. 0 = normal,
// 1 = the Unreal-reference LUT, 2 = the plugin's own LUT. The reference LUT is only a
// measuring stick for the low-frequency pass, so the only way to find out whether it is an
// honest model of Unreal is to render it and compare against Unreal's own output.
static TAutoConsoleVariable<int32> CVarNTMODebugReference(
	TEXT("r.NTMO.DebugReference"),
	0,
	TEXT("0: normal. 1: render the Unreal-reference LUT directly. 2: render the plugin LUT directly.\n")
	TEXT("1 and 2 both bypass the learned decode, so they are exact A/B probes for the bake."),
	ECVF_RenderThreadSafe);

// Which baked response the low-frequency match measures the decode against.
static TAutoConsoleVariable<int32> CVarNTMOMatchRef(
	TEXT("r.NTMO.MatchRef"),
	-1,
	TEXT("Reference for the low-frequency match.\n")
	TEXT("-1: follow settings (default), 0: the plugin's own LUT path, 1: Unreal's film-curve LUT"),
	ECVF_RenderThreadSafe);

// ---------------------------------------------------------------------------
// 1.1.12 illumination map (see NTMOLightMap.usf)
//
// The gate that decides where the decoder's shadow response is preserved used to be a
// threshold on the reference's own luminance, which cannot tell a shadow from a dark
// material. These cvars control the replacement: radiance over albedo, read from the
// scene textures before post processing.
// ---------------------------------------------------------------------------
static TAutoConsoleVariable<int32> CVarNTMOLightMap(
	TEXT("r.NTMO.LightMap"),
	-1,
	TEXT("Use the albedo-normalised illumination map to gate the tonal match.\n")
	TEXT("-1: follow settings (default), 0: off (luminance-only fallback), 1: on"),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOLightUnlitLo(
	TEXT("r.NTMO.LightUnlitLo"),
	-1.0f,
	TEXT("Illumination below which a cell reads as 'no light arrives' (default from settings)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOLightUnlitHi(
	TEXT("r.NTMO.LightUnlitHi"),
	-1.0f,
	TEXT("Illumination above which a cell reads as fully lit (default from settings)."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarNTMODebugLightMap(
	TEXT("r.NTMO.DebugLightMap"),
	0,
	TEXT("0: normal. 1: output the 'unlit' gate. 2: output log2(illumination) remapped.\n")
	TEXT("Captured through the normal screenshot path, which is how the thresholds get calibrated."),
	ECVF_RenderThreadSafe);

// Chain diagnostic (1.1.22): replace the image with one stage of the chain, remapped over a
// fixed log2 window. Band statistics could only ever say "the shadows are dark"; this says
// WHERE they went dark, which is the difference between a tuning round and a fix.
static TAutoConsoleVariable<int32> CVarNTMODebugView(
	TEXT("r.NTMO.DebugView"),
	0,
	TEXT("Replace the image with one stage of the tone chain (0 = normal image).\n")
	TEXT("1 scene luminance, 2 LUT output, 3 decode output, 4 reference output,\n")
	TEXT("5 log2(LUT/reference), 6 log2(decode/reference), 7 gates r=pull g=guard b=lit,\n")
	TEXT("8 the pull's signed stop request, 9 the exposure this pass applies,\n")
	TEXT("10 View.OneOverPreExposure, 11 the raw scene sample, 12 the eye adaptation\n")
	TEXT("value the exposure is built from. Luminance channels: 0.5 == 0.0078 display-linear."),
	ECVF_RenderThreadSafe);

// Chroma compensation on the decode path only. The LUT path has had its own
// (ChromaCompensation) since 1.0.7; the decode path never had one, which is why it reads
// hazier than the LUT at the same measured lightness.
static TAutoConsoleVariable<float> CVarNTMODecodeChroma(
	TEXT("r.NTMO.DecodeChroma"),
	-1.0f,
	TEXT("Chroma compensation for the decode path (default from settings)."),
	ECVF_RenderThreadSafe);

// ---------------------------------------------------------------------------
// 1.1.13 near-black pull (see the block in NTMOTonemap.usf)
//
// The one residual a 1/8-resolution measurement cannot reach: a near-black pixel inside a
// cell that also holds lit pixels keeps the decoder's lift. Measured on the Underground
// interior at full trim strength: +1.24 stops over Unreal in the band Unreal renders below
// 0.01, which is 18.6% of that frame and reads as a grey veil. The window below is the
// reference's own output luminance, so it does not depend on any project's exposure.
// ---------------------------------------------------------------------------
static TAutoConsoleVariable<float> CVarNTMOPull(
	TEXT("r.NTMO.Pull"),
	1.0f,
	TEXT("Strength of the per-pixel pull onto the reference in the near-black band.\n")
	TEXT("0 disables it, 1 applies it where the window says the pixel is dark but not black."),
	ECVF_RenderThreadSafe);
// 1.1.20 diagnostic: replace the SDR output transfer with pow(x, exponent). 0 = off.
// Unreal's SDR path writes pow(FilmColorNoGamma, InverseGamma.y) with InverseGamma.y =
// 2.2/DisplayGamma (1.0 on a normal target), while this plugin uses strict sRGB; the two
// differ by ~2.3x in code value near black. 1.0 = identity, 0.4545 = plain 2.2 curve.
static TAutoConsoleVariable<float> CVarNTMOEncodeExponent(
	TEXT("r.NTMO.EncodeExponent"),
	0.0f,
	TEXT("Diagnostic: output transfer = pow(x, this). 0 keeps the normal encode."),
	ECVF_RenderThreadSafe);
// 1.1.18: the pull was one-sided. It could only make a pixel darker, so where the decoder is
// DARKER than the reference -- the reported dead black -- it did nothing at all.
static TAutoConsoleVariable<float> CVarNTMOPullLift(
	TEXT("r.NTMO.PullLift"),
	1.0f,
	TEXT("Largest LIFT the per-pixel pull may apply, in stops. 0 restores the one-sided 1.1.13\n"
	     "behaviour, where the pull can only darken."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOPullMaxStops(
	TEXT("r.NTMO.PullMaxStops"),
	0.75f,
	TEXT("Largest DARKENING the per-pixel pull may apply, in stops (default 0.75).\n")
	TEXT("Raise it together with PullOutLo/PullOutHi when the pull is used as a whole-range\n")
	TEXT("luminance match instead of a near-black-only one."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOPullLo(
	TEXT("r.NTMO.PullLo"),
	0.0008f,
	TEXT("Reference luminance below which the pull is off: true black, where the decoder's own\n")
	TEXT("toe is the plugin's contribution and Unreal clips to nothing."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOPullHi(
	TEXT("r.NTMO.PullHi"),
	0.005f,
	TEXT("Reference luminance at which the pull reaches full strength."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOPullOutLo(
	TEXT("r.NTMO.PullOutLo"),
	0.035f,
	TEXT("Reference luminance at which the pull starts fading out again, because the measured\n")
	TEXT("low-frequency trim is reliable there and the model's colour should be kept."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<float> CVarNTMOPullOutHi(
	TEXT("r.NTMO.PullOutHi"),
	0.10f,
	TEXT("Reference luminance at which the pull is fully off."),
	ECVF_RenderThreadSafe);

extern int32 NTMO_GetRequestedEnable();

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

// Working space <-> AP1, and the "in between P3 and AP1" expansion matrix.
//
// Lifted from ACESCommon.ush / PostProcessCombineLUTs.usf rather than re-derived:
// FromAP1 is XYZ_2_sRGB * D60_2_D65_CAT * AP1_2_XYZ exactly as Unreal builds it, and
// ToAP1 is its numerical inverse so a round trip is lossless (verified: max error
// 7.6e-17, and white maps to white). ExpandMat is Wide_2_AP1 * AP1_2_sRGB, i.e. the
// "bizarre matrix but this expands sRGB to between P3 and AP1" from the engine source.
// TMatrix has no 16-float constructor, so each one is built from an identity and
// filled in by member. Only the upper-left 3x3 matters; the shader casts it down.
static FMatrix44f MakeNTMOMatrix(
	float M00, float M01, float M02,
	float M10, float M11, float M12,
	float M20, float M21, float M22)
{
	FMatrix44f Result(FMatrix44f::Identity);
	Result.M[0][0] = M00; Result.M[0][1] = M01; Result.M[0][2] = M02;
	Result.M[1][0] = M10; Result.M[1][1] = M11; Result.M[1][2] = M12;
	Result.M[2][0] = M20; Result.M[2][1] = M21; Result.M[2][2] = M22;
	return Result;
}

static const FMatrix44f GNTMOToAP1 = MakeNTMOMatrix(
	0.6130974024f, 0.3395231461f, 0.0473794515f,
	0.0701937225f, 0.9163538791f, 0.0134523985f,
	0.0206155929f, 0.1095697730f, 0.8698146342f);

static const FMatrix44f GNTMOFromAP1 = MakeNTMOMatrix(
	1.7050509926f, -0.6217921205f, -0.0832588722f,
	-0.1302564175f, 1.1408047365f, -0.0105483190f,
	-0.0240033568f, -0.1289689761f, 1.1529723328f);

static const FMatrix44f GNTMOExpandMat = MakeNTMOMatrix(
	1.3704123718f, -0.3292921877f, -0.0636831194f,
	-0.0834334917f, 1.0970927480f, -0.0108613795f,
	-0.0257933209f, -0.0986257988f, 1.2036949526f);
// Blue correction, expressed in AP1: mul(AP0_2_AP1, mul(BlueCorrect, AP1_2_AP0)).
// Unreal wraps its film curve in this pair (CombineLUTs ComputeFilmColorNoGamma), so a
// tone mapper that skips it renders blues in a slightly different hue. Verified small
// per colour (-0.5 deg to -3.5 deg at the default strength of 0.6) but systematic, and
// it costs two 3x3 multiplies inside a bake that already runs.
static const FMatrix44f GNTMOBlueCorrectAP1 = MakeNTMOMatrix(
	0.9386393778f, 0.0000000001f, 0.0613606221f,
	0.0000000000f, 0.8307941330f, 0.1692058671f,
	-0.0000000000f, 0.0000000000f, 1.0000000001f);

static const FMatrix44f GNTMOBlueCorrectInvAP1 = MakeNTMOMatrix(
	1.0653748755f, 0.0000014467f, -0.0653710053f,
	-0.0000003456f, 1.2036635245f, -0.2036677199f,
	0.0000000198f, 0.0000000212f, 0.9999996001f);

class FNTMOLutBakeCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOLutBakeCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOLutBakeCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER(FVector4f, CurveKnots01)
		SHADER_PARAMETER(FVector4f, CurveKnots23)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, NTMOKnotsBuffer)
		SHADER_PARAMETER(float, NTMOExposure)
		SHADER_PARAMETER(int32, NTMOCurveFromBuffer)
		SHADER_PARAMETER(float, NTMOSaturation)
		SHADER_PARAMETER(float, NTMOGamutCompress)
		SHADER_PARAMETER(float, NTMOHighlightDesat)
		SHADER_PARAMETER(float, NTMOBlackLift)
		SHADER_PARAMETER(float, NTMOMinNits)
		SHADER_PARAMETER(float, NTMOMaxNits)
		SHADER_PARAMETER(float, NTMOHDRMidGreyNits)
		SHADER_PARAMETER(float, NTMOMaxFullFrameNits)
		SHADER_PARAMETER(float, NTMOPaperWhiteNits)
		// Unreal's colour grading, ported. Unreal bakes all of this into the
		// combine-LUT pass, which is skipped when the tonemapper is replaced, so the
		// bake has to reproduce it or the image comes out flatter than Unreal's.
		SHADER_PARAMETER(float, NTMOExpandGamut)
		SHADER_PARAMETER(FMatrix44f, NTMOToAP1)
		SHADER_PARAMETER(FMatrix44f, NTMOFromAP1)
		SHADER_PARAMETER(FMatrix44f, NTMOExpandMat)
		SHADER_PARAMETER(float, NTMOMidGreyStops)
		SHADER_PARAMETER(float, NTMOMidGreyWidth)
		SHADER_PARAMETER(float, NTMOPeakFill)
		SHADER_PARAMETER(float, NTMOChromaComp)
		SHADER_PARAMETER(float, NTMOUnrealHueBehavior)
		SHADER_PARAMETER(float, NTMOBlueCorrection)
		SHADER_PARAMETER(FMatrix44f, NTMOBlueCorrectAP1)
		SHADER_PARAMETER(FMatrix44f, NTMOBlueCorrectInvAP1)
		SHADER_PARAMETER(FVector4f, NTMOColorSaturation)
		SHADER_PARAMETER(FVector4f, NTMOColorContrast)
		SHADER_PARAMETER(FVector4f, NTMOColorGamma)
		SHADER_PARAMETER(FVector4f, NTMOColorGain)
		SHADER_PARAMETER(FVector4f, NTMOColorOffset)
		SHADER_PARAMETER(FVector4f, NTMOColorSaturationShadows)
		SHADER_PARAMETER(FVector4f, NTMOColorContrastShadows)
		SHADER_PARAMETER(FVector4f, NTMOColorGammaShadows)
		SHADER_PARAMETER(FVector4f, NTMOColorGainShadows)
		SHADER_PARAMETER(FVector4f, NTMOColorOffsetShadows)
		SHADER_PARAMETER(FVector4f, NTMOColorSaturationMidtones)
		SHADER_PARAMETER(FVector4f, NTMOColorContrastMidtones)
		SHADER_PARAMETER(FVector4f, NTMOColorGammaMidtones)
		SHADER_PARAMETER(FVector4f, NTMOColorGainMidtones)
		SHADER_PARAMETER(FVector4f, NTMOColorOffsetMidtones)
		SHADER_PARAMETER(FVector4f, NTMOColorSaturationHighlights)
		SHADER_PARAMETER(FVector4f, NTMOColorContrastHighlights)
		SHADER_PARAMETER(FVector4f, NTMOColorGammaHighlights)
		SHADER_PARAMETER(FVector4f, NTMOColorGainHighlights)
		SHADER_PARAMETER(FVector4f, NTMOColorOffsetHighlights)
		SHADER_PARAMETER(float, NTMOColorCorrectionShadowsMax)
		SHADER_PARAMETER(float, NTMOColorCorrectionHighlightsMin)
		SHADER_PARAMETER(float, NTMOColorCorrectionHighlightsMax)
		// 1.1.10: bake Unreal's own response instead of the plugin's, for the
		// low-frequency tonal reference. See NTMO_UnrealFilmToneMap in NTMOLutBake.usf.
		SHADER_PARAMETER(int32, NTMOReferenceLut)
		SHADER_PARAMETER(float, NTMOMatchRefContrast)
		SHADER_PARAMETER(float, NTMOFilmSlope)
		SHADER_PARAMETER(float, NTMOFilmToe)
		SHADER_PARAMETER(float, NTMOFilmShoulder)
		SHADER_PARAMETER(float, NTMOFilmBlackClip)
		SHADER_PARAMETER(float, NTMOFilmWhiteClip)
		// 1.1.13 exact reference: NTMOExactReference selects the engine's FilmToneMap()
		// over the port, and the five fields below are the engine function's OWN loose
		// uniforms (TonemapCommon.ush), not copies of them under a different name.
		SHADER_PARAMETER(int32, NTMOExactReference)
		SHADER_PARAMETER(float, NTMOToneCurveAmount)
		SHADER_PARAMETER(float, NTMOCorrectionChroma0)
		SHADER_PARAMETER(float, NTMOCorrectionChroma1)
		SHADER_PARAMETER(float, FilmSlope)
		SHADER_PARAMETER(float, FilmToe)
		SHADER_PARAMETER(float, FilmShoulder)
		SHADER_PARAMETER(float, FilmBlackClip)
		SHADER_PARAMETER(float, FilmWhiteClip)
		// 1.1.8 step 1 - PLUMBING ONLY. Declared on both sides and deliberately never
		// assigned: every value keeps its zero-initialised default and no shader code reads
		// them yet. The point is to prove the parameter block binds without moving the 1.1.7
		// image by a single code value, before any behaviour is hung off it.
		SHADER_PARAMETER(float, NTMOWhiteBalanceEnabled)
		SHADER_PARAMETER(float, NTMOWhiteTemp)
		SHADER_PARAMETER(float, NTMOWhiteTint)
		SHADER_PARAMETER(float, NTMOTemperatureWhiteBalance)
		SHADER_PARAMETER(float, NTMOFilmCurveMatch)
		SHADER_PARAMETER(FVector4f, NTMOFilmPP)
		SHADER_PARAMETER(float, NTMOFilmPPWhiteClip)
		SHADER_PARAMETER(FVector4f, NTMOFilmDefault)
		SHADER_PARAMETER(float, NTMOFilmDefaultWhiteClip)
		SHADER_PARAMETER(float, NTMOFilmCurveMaxStops)
		SHADER_PARAMETER(int32, NTMOLutSize)
		SHADER_PARAMETER(float, NTMOCurvePower)
		SHADER_PARAMETER(float, NTMOCurvePowerFadeLo)
		SHADER_PARAMETER(float, NTMOCurvePowerFadeHi)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<float4>, RWOutputLUT)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOLutBakeCS, "/NTMO/Private/NTMOLutBake.usf", "MainCS", SF_Compute);

class FNTMOTonemapPS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOTonemapPS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOTonemapPS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, NTMOEyeAdaptationBuffer)
		SHADER_PARAMETER(FVector3f, NTMOSceneColorTint)
		SHADER_PARAMETER(int32, NTMOApplyExposure)
		SHADER_PARAMETER(float, NTMOExposureScale)
		SHADER_PARAMETER(float, NTMOOutputOffset)
		SHADER_PARAMETER(float, NTMOInputOffset)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLocalExposureBase)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLocalExposureBaseSampler)
		SHADER_PARAMETER(int32, NTMOLocalExposureEnabled)
		SHADER_PARAMETER(int32, NTMOLocalExposureSelfCentred)
		SHADER_PARAMETER(float, NTMOLocalExposureMGCompensation)
		SHADER_PARAMETER(float, NTMOLocalExposureStrength)
		SHADER_PARAMETER(float, NTMOLocalExposureHighlightThreshold)
		SHADER_PARAMETER(float, NTMOLocalExposureHighlightThresholdStrength)
		SHADER_PARAMETER(float, NTMOLocalExposureShadowThreshold)
		SHADER_PARAMETER(float, NTMOLocalExposureShadowThresholdStrength)
		SHADER_PARAMETER(float, NTMOLocalExposureDetailStrength)
		SHADER_PARAMETER(float, NTMOLocalExposureHighlightScale)
		SHADER_PARAMETER(float, NTMOLocalExposureShadowScale)
		SHADER_PARAMETER(float, NTMOLocalExposureMiddleGrey)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, NTMOSceneColor)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOSceneColorSampler)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, NTMOBloom)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOBloomSampler)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D, NTMOLut)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLutSampler)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, NTMOLocalCorrection)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLocalCorrectionSampler)
		SHADER_PARAMETER(int32, NTMOLocalEnabled)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, LLFImage)
		SHADER_PARAMETER(FVector4f, LLFRect)
		SHADER_PARAMETER(float, LLFMix)
		SHADER_PARAMETER(float, NTMOLutSize)
		SHADER_PARAMETER(float, NTMOLutScale)
		SHADER_PARAMETER(float, NTMOLutOffset)
		SHADER_PARAMETER(float, NTMOBloomScale)
		SHADER_PARAMETER(int32, NTMOOutputDevice)
		SHADER_PARAMETER(float, NTMOGamma)
		SHADER_PARAMETER(float, NTMOOutputPeakLinear)
		SHADER_PARAMETER(int32, NTMODebugRatio)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, NTMORatioLow)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMORatioLowSampler)
		SHADER_PARAMETER(int32, NTMORatioLowEnabled)
		SHADER_PARAMETER(float, NTMORatioLo)
		SHADER_PARAMETER(float, NTMORatioHi)
		SHADER_PARAMETER(float, NTMORatioStrength)
		SHADER_PARAMETER(float, NTMOMatchHighlightBias)
		SHADER_PARAMETER(float, NTMOMatchBiasStart)
		SHADER_PARAMETER(float, NTMOMatchBiasEnd)
		// 1.1.12 illumination map: where the decoder's shadow response is preserved.
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, NTMOLightMap)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLightMapSampler)
		SHADER_PARAMETER(int32, NTMOLightMapEnabled)
		SHADER_PARAMETER(float, NTMOMatchGuardDarkLo)
		SHADER_PARAMETER(float, NTMOMatchGuardDarkHi)
		SHADER_PARAMETER(float, NTMOTrimGuard)
		SHADER_PARAMETER(int32, NTMOTrimChroma)
	SHADER_PARAMETER(int32, NTMOLumMatchEnabled)
	SHADER_PARAMETER(float, NTMOLumMatchStrength)
	SHADER_PARAMETER(float, NTMOLumMatchDarkLo)
	SHADER_PARAMETER(float, NTMOLumMatchDarkHi)
	SHADER_PARAMETER(float, NTMOLumMatchMaxStops)
	SHADER_PARAMETER(float, NTMOLumMatchChroma)
		SHADER_PARAMETER(int32, NTMODebugLightMap)
		SHADER_PARAMETER(int32, NTMODebugView)
		SHADER_PARAMETER(float, NTMOChromaAmount)
		SHADER_PARAMETER(float, NTMOVignetteIntensity)
		SHADER_PARAMETER(float, NTMOVignetteAspect)
		SHADER_PARAMETER(float, NTMOEncodeExponent)
		// 1.1.13 near-black residual: the reference sampled per pixel.
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D, NTMOLutReference)
		SHADER_PARAMETER(int32, NTMOLutReferenceEnabled)
		SHADER_PARAMETER(float, NTMOPullLo)
		SHADER_PARAMETER(float, NTMOPullHi)
		SHADER_PARAMETER(float, NTMOPullOutLo)
		SHADER_PARAMETER(float, NTMOPullOutHi)
		SHADER_PARAMETER(float, NTMOPullStrength)
		SHADER_PARAMETER(float, NTMOPullLiftMaxStops)
	SHADER_PARAMETER(float, NTMOPullMaxStops)
		RENDER_TARGET_BINDING_SLOTS()
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		// Compile for every platform. The previous IsFeatureLevelSupported(SM5) guard
		// compiled the shader yet left the RHI without its bytecode at PSO creation
		// ("Pixel: <unknown>"), which UE reports as a fatal shader compilation failure.
		return true;
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOTonemapPS, "/NTMO/Private/NTMOTonemap.usf", "MainPS", SF_Pixel);

// ---------------------------------------------------------------------------
// 1.1.10: low-frequency tonal reference (see NTMORatio.usf for the derivation)
//
// One dispatch at 1/64 of the frame. It evaluates the decode and the Unreal-reference
// LUT at the locally averaged colour of each 8x8 cell, so the ratio it stores is the
// decoder's LOW-frequency response, not a per-pixel one. The tonemapper consumes it as a
// smooth gain, which is the only way to remove "the whole image is brightened" without
// also removing "the shadows were opened" -- a per-pixel clamp cannot tell them apart,
// which is exactly why the two 1.1.9 attempts failed.
// ---------------------------------------------------------------------------
class FNTMORatioLowCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMORatioLowCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMORatioLowCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		// The view buffer is bound only for View.OneOverPreExposure, which is the same
		// value the tonemap pass reads; passing it by hand would risk a silent divergence
		// the moment either pass changed its exposure contract.
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, NTMOSceneColor)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOSceneColorSampler)
		SHADER_PARAMETER(FVector4f, NTMOSceneRect)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, NTMOBloom)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOBloomSampler)
		SHADER_PARAMETER(FVector4f, NTMOBloomRect)
		SHADER_PARAMETER(float, NTMOBloomScale)
		SHADER_PARAMETER(FVector3f, NTMOSceneColorTint)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D, NTMOLut)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLutSampler)
		SHADER_PARAMETER(float, NTMOLutScale)
		SHADER_PARAMETER(float, NTMOLutOffset)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, LLFImage)
		SHADER_PARAMETER_SAMPLER(SamplerState, LLFImageSampler)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, NTMOEyeAdaptationBuffer)
		SHADER_PARAMETER(int32, NTMOApplyExposure)
		SHADER_PARAMETER(float, NTMOExposureScale)
		SHADER_PARAMETER(float, NTMOOutputPeakLinear)
		SHADER_PARAMETER(int32, NTMODebugRatio)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWNTMORatioLow)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float>, RWNTMOLogLum)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return true;
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMORatioLowCS, "/NTMO/Private/NTMORatio.usf", "MainCS_RatioLow", SF_Compute);

// Local exposure base layer: a wide box blur of the per-cell log luminance the ratio pass
// stores, approximating the engine's bilateral grid. See NTMOLogBase.usf.
class FNTMOLogBaseCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOLogBaseCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOLogBaseCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLogLum)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLogLumSampler)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float>, RWNTMOLogBase)
		SHADER_PARAMETER(int32, NTMOLogBaseRadius)
	SHADER_PARAMETER(float, NTMOLogBaseRangeSigma)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return true;
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOLogBaseCS, "/NTMO/Private/NTMOLogBase.usf", "MainCS_LogBase", SF_Compute);

// ---------------------------------------------------------------------------
// 1.1.12: illumination map (see NTMOLightMap.usf for why luminance alone cannot
// separate a shadow from a dark material)
//
// One dispatch at 1/64 of the frame, 8 point taps, run from the view extension's
// PrePostProcessPass hook. It is the only pass in the plugin that reads GBufferC, and it
// reads it through the scene texture uniform buffer the post processing inputs already
// carry -- so there is no extra copy and no extra render target of the plugin's own.
// ---------------------------------------------------------------------------
class FNTMOLightMapCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOLightMapCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOLightMapCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		// View.OneOverPreExposure, and nothing else.
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_UNIFORM_BUFFER(FSceneTextureUniformParameters, SceneTexturesStruct)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, NTMOEyeAdaptationBuffer)
		SHADER_PARAMETER(int32, NTMOApplyExposure)
		SHADER_PARAMETER(float, NTMOExposureScale)
		SHADER_PARAMETER(FVector4f, NTMOSceneRect)
		SHADER_PARAMETER(float, NTMOAlbedoFloor)
		SHADER_PARAMETER(float, NTMOUnlitLo)
		SHADER_PARAMETER(float, NTMOUnlitHi)
		SHADER_PARAMETER(int32, NTMOHasGBuffer)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWNTMOLightMap)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return true;
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOLightMapCS, "/NTMO/Private/NTMOLightMap.usf", "MainCS_LightMap", SF_Compute);

// ---------------------------------------------------------------------------
// Local operator shaders (guide gain + half-resolution Laplacian pyramid)
//
// Bandwidth is the whole argument here. At 4K a single full-resolution RGBA16F
// read+write pass costs ~0.38 ms, so the pyramid's finest level runs at half
// resolution and the result is a small gain map consumed by the tonemap pass that
// already existed -- the local stage therefore adds NO full-resolution pass.
// ---------------------------------------------------------------------------
class FNTMOLumFromSceneCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOLumFromSceneCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOLumFromSceneCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, NTMOSceneColorLocal)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOSceneColorLocalSampler)
		SHADER_PARAMETER(FVector2f, NTMOSceneColorTexelSize)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float>, RWNTMOG0)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOLumFromSceneCS, "/NTMO/Private/NTMOLocal.usf", "MainCS_LumFromScene", SF_Compute);

class FNTMODownsampleCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMODownsampleCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMODownsampleCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLevelIn)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLevelInSampler)
		SHADER_PARAMETER(FVector2f, NTMOLevelInTexelSize)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float>, RWNTMOLevelOut)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMODownsampleCS, "/NTMO/Private/NTMOLocal.usf", "MainCS_Downsample", SF_Compute);

// Learned local Laplacian correction (NTM 1.0.2).
//
// Outputs a half-res log2 display correction that the tonemap shader multiplies by
// exp2(). Its per-tile band strengths are the 48 values the network predicts, so the
// local operator is now content-adaptive instead of using three fixed constants.
class FNTMOCorrectionCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOCorrectionCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOCorrectionCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLum0)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLum0Sampler)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLum1)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLum1Sampler)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLum2)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLum2Sampler)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLum3)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLum3Sampler)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, NTMONeuralOut)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint32>, NTMOStatsBuf)
		SHADER_PARAMETER(float, NTMOStrengthScale)
		SHADER_PARAMETER(float, NTMODetailMix)
		SHADER_PARAMETER(float, NTMOExposureScale)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOLocalExposureBase)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOLocalExposureBaseSampler)
		SHADER_PARAMETER(int32, NTMOLocalExposureEnabled)
		SHADER_PARAMETER(float, NTMOLocalExposureHighlightScale)
		SHADER_PARAMETER(float, NTMOLocalExposureShadowScale)
		SHADER_PARAMETER(float, NTMOLocalExposureMiddleGrey)
		SHADER_PARAMETER(float, NTMOShadowBoost)
		SHADER_PARAMETER(float, NTMOClampStops)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWNTMOCorrection)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOCorrectionCS, "/NTMO/Private/NTMOLocal.usf", "MainCS_Correction", SF_Compute);

// Curve temporal smoothing. Blends this frame's predicted knots toward the previous
// frame's, so a hard content change does not flash the whole image.
class FNTMOBlendKnotsCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOBlendKnotsCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOBlendKnotsCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, NTMOPrevKnots)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, NTMONewKnots)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float>, RWNTMOSmoothedKnots)
		SHADER_PARAMETER(float, NTMOBlendAlpha)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOBlendKnotsCS, "/NTMO/Private/NTMOLocal.usf", "MainCS_BlendKnots", SF_Compute);

// ---------------------------------------------------------------------------
// Neural input assembly (see NTMOFeatures.usf)
//
// The trained network consumes a 1x48x72x128 tensor: PQ scene colour plus 45
// per-frame context values (display scalars, 4x4 tile means, 16-bin histogram).
// Two dispatches build it on the GPU so nothing ever round-trips to the CPU.
// ---------------------------------------------------------------------------
class FNTMOSceneStatsCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOSceneStatsCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOSceneStatsCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOStatsLum)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOStatsLumSampler)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint32>, RWNTMOStats)
		SHADER_PARAMETER(uint32, NTMOStatsWidth)
		SHADER_PARAMETER(uint32, NTMOStatsHeight)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOSceneStatsCS, "/NTMO/Private/NTMOFeatures.usf", "MainCS_SceneStats", SF_Compute);

class FNTMOAssembleCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNTMOAssembleCS);
	SHADER_USE_PARAMETER_STRUCT(FNTMOAssembleCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D, NTMOSceneColorFeat)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOSceneColorFeatSampler)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint32>, NTMOStats)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, NTMOCtxScalars)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float>, RWNTMOInputTensor)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, NTMOGuideTex)
		SHADER_PARAMETER_SAMPLER(SamplerState, NTMOGuideTexSampler)
		SHADER_PARAMETER(FVector2f, NTMOGuideTexelSize)
		SHADER_PARAMETER(uint32, NTMOFeatW)
		SHADER_PARAMETER(uint32, NTMOFeatH)
		SHADER_PARAMETER(uint32, NTMOFeatPlane)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::SM5);
	}
};

IMPLEMENT_GLOBAL_SHADER(FNTMOAssembleCS, "/NTMO/Private/NTMOFeatures.usf", "MainCS_Assemble", SF_Compute);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
namespace
{
	/** Map EDisplayOutputFormat onto the ids used by NTMOCommon.ush. */
	int32 OutputDeviceToShaderValue(int32 RawOutputDevice)
	{
		switch (RawOutputDevice)
		{
		// Must mirror EDisplayOutputFormat exactly, so the encode in the LUT bake is the
		// same transfer function Unreal's tonemapper would have used.
		case 0:	 return 0;	// SDR_sRGB               -> NTMO_OUTPUT_SRGB
		case 1:	 return 1;	// SDR_Rec709             -> NTMO_OUTPUT_REC709
		case 2:	 return 2;	// SDR_ExplicitGamma      -> NTMO_OUTPUT_EXPLICIT_GAMMA
		case 3:	// HDR_ACES1000nitST2084
		case 4:	// HDR_ACES2000nitST2084
			return 3;	// NTMO_OUTPUT_PQ
		case 5:	// HDR_ACES1000nitScRGB
		case 6:	// HDR_ACES2000nitScRGB
			return 4;	// NTMO_OUTPUT_SCRGB
		default:
			return 0;
		}
	}

	FIntVector LutSize3D(int32 LutSize)
	{
		return FIntVector(LutSize, LutSize, LutSize);
	}
}

// ---------------------------------------------------------------------------
// FNTMORenderer
// ---------------------------------------------------------------------------
FNTMORenderer::FNTMORenderer()
{
	// NEVER touch UObjects here. This constructor runs from the scene view extension's
	// constructor, which runs from the module's StartupModule -- i.e. before the
	// UDeveloperSettings CDO is guaranteed to exist. Calling GetDefault<UNTMOSettings>()
	// from that phase crashed the editor with an access violation inside CoreUObject
	// (observed on 2026-11-13, callstack FNTMORenderer::FNTMORenderer -> StartupModule).
	//
	// SyncSettingsFromDefaults() is called from SetupViewFamily/SetupView on the game
	// thread before the first render, which is the safe phase. Until that happens
	// bCachedEnabled is false, so Unreal's own tonemapper stays in charge -- a safe
	// default rather than a half-initialised one.
	AnalyticPolicy = MakeUnique<FNTMOCurvePolicyAnalytic>();
	NeuralPolicy = MakeUnique<FNTMOCurvePolicyNeural>();
	bCachedEnabled = false;
	bLoggedFallback = false;
	LastSettingsSyncTime = 0.0;
}

FNTMORenderer::~FNTMORenderer() = default;

INTMOCurveProvider* FNTMORenderer::SelectProvider(const FNTMOContext& Context) const
{
	// Neural first when it can actually run; otherwise the analytic policy.
	if (NeuralPolicy.IsValid() && NeuralPolicy->IsReady())
	{
		return NeuralPolicy.Get();
	}

	return AnalyticPolicy.Get();
}

void FNTMORenderer::SyncSettingsFromDefaults(bool bForce)
{
	const double Now = FPlatformTime::Seconds();
	if (!bForce && (Now - LastSettingsSyncTime) < 0.25)
	{
		return;
	}
	LastSettingsSyncTime = Now;

	const UNTMOSettings* Settings = GetDefault<UNTMOSettings>();
	if (Settings == nullptr)
	{
		// Class default object not created yet (early loading phase). Stay inert so
		// Unreal's own tonemapper keeps rendering until settings are readable.
		bCachedEnabled = false;
		return;
	}

	if (AnalyticPolicy.IsValid())
	{
		AnalyticPolicy->ABLAwareness = Settings->ABLAwareness;
		AnalyticPolicy->Saturation = Settings->Saturation;
		AnalyticPolicy->GamutCompress = 0.0f;
		AnalyticPolicy->HighlightDesat = Settings->HighlightDesaturation;
		AnalyticPolicy->BlackLift = Settings->BlackLift;
	}

	if (NeuralPolicy.IsValid())
	{
		NeuralPolicy->SetRuntimeName(Settings->NNERuntimeName);
		NeuralPolicy->SetModelPath(Settings->CurveModelAsset);
		NeuralPolicy->SetModelFilePath(Settings->CurveModelFile);

		// We are on the game thread here, so this is the right place to load the .onnx
		// and build the NNE model. Doing it lazily from the render path would be too
		// late: SelectProvider() asks IsReady(), which stays false until this runs.
		if (Settings->CurveSource == ENTMOCurveSource::Neural)
		{
			NeuralPolicy->EnsureProbed();
		}
	}

	ContextProvider.UpdateUserOverrides(Settings->Intensity, Settings->UserBrightnessBias);
	ContextProvider.RefreshFromGameThread(bForce);

	const int32 Requested = NTMO_GetRequestedEnable();
	bCachedEnabled = (Requested == -1) ? Settings->bEnabled : (Requested != 0);
}

FString FNTMORenderer::GetStatusString() const
{
	const FNTMOContext Ctx = ContextProvider.GetContext();
	return FString::Printf(
		TEXT("NTMO[%s] %s | peak %.0f nit | fullframe %.0f nit | black %.4f nit | paper white %.0f nit | HDR %d | outdev %d | intensity %.2f"),
		bCachedEnabled ? TEXT("ON") : TEXT("OFF"),
		AnalyticPolicy.IsValid() ? *AnalyticPolicy->GetStatusString() : TEXT("none"),
		Ctx.MaxLuminanceNits,
		Ctx.MaxFullFrameLuminanceNits,
		Ctx.MinLuminanceNits,
		Ctx.PaperWhiteNits,
		Ctx.bHDREnabled,
		Ctx.OutputDevice,
		Ctx.Intensity);
}

struct FNTMOViewLightMaps { TMap<const FSceneView*, FRDGTextureRef> ByView; };
RDG_REGISTER_BLACKBOARD_STRUCT(FNTMOViewLightMaps);

static FRDGTextureRef FindLightMap(FRDGBuilder& GraphBuilder, const FSceneView& View)
{
	const auto* Maps = GraphBuilder.Blackboard.Get<FNTMOViewLightMaps>();
	return Maps ? Maps->ByView.FindRef(&View) : nullptr;
}

void FNTMORenderer::AddSceneLightMap(
	FRDGBuilder& GraphBuilder,
	const FSceneView& View,
	TRDGUniformBufferRef<FSceneTextureUniformParameters> SceneTextures)
{
	check(IsInRenderingThread());

	// One-shot diagnostics: the first few calls report exactly which precondition decided,
	// because "no illumination map" looks identical on screen whether the hook never ran,
	// the view was too small, or the scene textures were missing.
	{
		static int32 DiagnosticCount = 0;
		if (DiagnosticCount < 3)
		{
			++DiagnosticCount;
			UE_LOG(LogTemp, Log,
				TEXT("[NTMO] LightMap call %d: active=%d sceneTextures=%d view=%dx%d"),
				DiagnosticCount, bCachedEnabled ? 1 : 0, SceneTextures != nullptr ? 1 : 0,
				View.UnconstrainedViewRect.Width(), View.UnconstrainedViewRect.Height());
		}
	}

	if (!bCachedEnabled || SceneTextures == nullptr)
	{
		return;
	}

	const UNTMOSettings* Settings = GetDefault<UNTMOSettings>();
	if (Settings == nullptr)
	{
		return;
	}

	const int32 LightMapOverride = CVarNTMOLightMap.GetValueOnRenderThread();
	const bool bLightMap = (LightMapOverride < 0)
		? Settings->bUseSceneLightMap
		: (LightMapOverride != 0);
	if (!bLightMap)
	{
		return;
	}

	// FSceneView in 5.8 no longer exposes a bare ViewRect: UnconstrainedViewRect is the
	// raw view size in pixels, which is the rect the scene textures are addressed in.
	const FIntRect ViewRect = View.UnconstrainedViewRect;
	const FIntPoint ViewSize = ViewRect.Size();
	if (ViewSize.X < 16 || ViewSize.Y < 16)
	{
		return;
	}

	const FIntPoint LightMapExtent(
		FMath::Max(1, ViewSize.X / 8),
		FMath::Max(1, ViewSize.Y / 8));

	FRDGTextureRef LightMapTexture = GraphBuilder.CreateTexture(
		FRDGTextureDesc::Create2D(LightMapExtent, PF_FloatRGBA, FClearValueBinding::None,
			TexCreate_ShaderResource | TexCreate_UAV),
		TEXT("NTMO.LightMap"));

	FRDGBufferRef EyeAdaptationBuffer = GetEyeAdaptationBuffer(GraphBuilder, View);
	if (EyeAdaptationBuffer == nullptr)
	{
		// No adaptation yet (first frame, or a view that does not adapt). Exposure 1 keeps
		// the map usable; the thresholds are exposure-normalised, so a wrong exposure only
		// shifts where the ramp sits, it does not corrupt the ratio itself.
		const float Identity[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
		EyeAdaptationBuffer = CreateStructuredBuffer(
			GraphBuilder, TEXT("NTMO.EyeAdaptation.Identity"), sizeof(Identity), 1,
			Identity, sizeof(Identity), ERDGInitialDataFlags::None);
	}

	float UnlitLo = Settings->LightUnlitLo;
	float UnlitHi = Settings->LightUnlitHi;
	{
		const float LoOverride = CVarNTMOLightUnlitLo.GetValueOnRenderThread();
		const float HiOverride = CVarNTMOLightUnlitHi.GetValueOnRenderThread();
		if (LoOverride >= 0.0f) { UnlitLo = LoOverride; }
		if (HiOverride >= 0.0f) { UnlitHi = HiOverride; }
	}
	if (UnlitLo > UnlitHi)
	{
		const float Swap = UnlitLo;
		UnlitLo = UnlitHi;
		UnlitHi = Swap;
	}

	FNTMOLightMapCS::FParameters* PassParameters = GraphBuilder.AllocParameters<FNTMOLightMapCS::FParameters>();
	PassParameters->View = View.ViewUniformBuffer;
	PassParameters->SceneTexturesStruct = SceneTextures;
	PassParameters->NTMOEyeAdaptationBuffer = GraphBuilder.CreateSRV(EyeAdaptationBuffer);
	PassParameters->NTMOApplyExposure = 1;
	PassParameters->NTMOSceneRect = FVector4f(
		(float)ViewRect.Min.X, (float)ViewRect.Min.Y,
		(float)ViewSize.X, (float)ViewSize.Y);
	PassParameters->NTMOAlbedoFloor = FMath::Clamp(Settings->LightAlbedoFloor, 1.0e-4f, 0.5f);
	PassParameters->NTMOUnlitLo = FMath::Max(UnlitLo, 0.0f);
	PassParameters->NTMOUnlitHi = FMath::Max(UnlitHi, PassParameters->NTMOUnlitLo + 1.0e-4f);
	// The mobile renderer has no GBufferC, and a null texture in the uniform buffer would
	// be sampled as the engine's 1x1 fallback. The flag makes the map neutral there so the
	// tonemapper falls back to its luminance-only gate instead of trusting garbage.
	PassParameters->NTMOHasGBuffer =
		(View.GetFeatureLevel() >= ERHIFeatureLevel::SM5) ? 1 : 0;
	PassParameters->RWNTMOLightMap = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(LightMapTexture));

	TShaderMapRef<FNTMOLightMapCS> LightMapShader(GetGlobalShaderMap(View.GetFeatureLevel()));
	FComputeShaderUtils::AddPass(
		GraphBuilder,
		RDG_EVENT_NAME("NTMO::LightMap(%dx%d)", LightMapExtent.X, LightMapExtent.Y),
		LightMapShader,
		PassParameters,
		FComputeShaderUtils::GetGroupCount(LightMapExtent, 8));

	GraphBuilder.Blackboard.GetOrCreate<FNTMOViewLightMaps>().ByView.Add(&View, LightMapTexture);

	if (!bLoggedLightMapOnce)
	{
		bLoggedLightMapOnce = true;
		UE_LOG(LogTemp, Log,
			TEXT("[NTMO] Illumination map %dx%d from GBufferC/SceneColor (view %dx%d, unlit ramp %.4f..%.4f)"),
			LightMapExtent.X, LightMapExtent.Y, ViewSize.X, ViewSize.Y,
			PassParameters->NTMOUnlitLo, PassParameters->NTMOUnlitHi);
	}
}

FScreenPassTexture FNTMORenderer::AddPasses(
	FRDGBuilder& GraphBuilder,
	const FSceneView& View,
	const FPostProcessMaterialInputs& Inputs,
	FScreenPassRenderTarget& Output)
{
	check(IsInRenderingThread());

	// Liveness counter, silent unless r.NTMO.LogLiveness is on.
	//
	// "Curve in use" is one-shot, so without a counter there is no way to tell "the
	// pass runs every frame" from "the pass ran once at startup and never again" --
	// exactly the ambiguity that once made an A/B read as identical images.
	if (CVarNTMOLogLiveness.GetValueOnRenderThread() != 0)
	{
		static int32 NTMOCallCounter = 0;
		++NTMOCallCounter;
		if (NTMOCallCounter == 1 || (NTMOCallCounter % 300) == 0)
		{
			UE_LOG(LogTemp, Log, TEXT("[NTMO] AddPasses call #%d"), NTMOCallCounter);
		}
	}

	const FScreenPassTexture SceneColor =
		FScreenPassTexture::CopyFromSlice(GraphBuilder, Inputs.GetInput(EPostProcessMaterialInput::SceneColor));
	if (!SceneColor.IsValid())
	{
		return Output;
	}
	// What the plugin actually receives. Every multiplicative term in the chain has been
	// verified against a known-input pattern, and the remaining difference on Main_Level is a
	// constant 1.217x on the value fed to the curve -- so the next thing to look at is the
	// resource itself, not the arithmetic applied to it.
	{
		static int32 SceneDescCounter = 0;
		++SceneDescCounter;
		if (SceneDescCounter == 60)
		{
			const FRDGTextureDesc& D = SceneColor.Texture->Desc;
			UE_LOG(LogTemp, Warning,
				TEXT("[NTMO] SCENE extent=%dx%d format=%d slices=%d | ViewportRect=(%d,%d %dx%d) | Unscaled=(%d,%d %dx%d) | ScreenPercentage=%.3f"),
				D.Extent.X, D.Extent.Y, (int32)D.Format, D.ArraySize,
				SceneColor.ViewRect.Min.X, SceneColor.ViewRect.Min.Y,
				SceneColor.ViewRect.Width(), SceneColor.ViewRect.Height(),
				View.UnscaledViewRect.Min.X, View.UnscaledViewRect.Min.Y,
				View.UnscaledViewRect.Width(), View.UnscaledViewRect.Height(),
				View.UnscaledViewRect.Width() > 0
					? (float)SceneColor.ViewRect.Width() / (float)View.UnscaledViewRect.Width() : 0.0f);
		}
	}

	// Bloom is optional; anything can be missing if a view disables bloom.
	FScreenPassTexture Bloom = FScreenPassTexture::CopyFromSlice(
		GraphBuilder, Inputs.GetInput(EPostProcessMaterialInput::CombinedBloom));

	// ---- Context + curve -------------------------------------------------
	const FNTMOContext Ctx = ContextProvider.GetContext();

	INTMOCurveProvider* Provider = SelectProvider(Ctx);

	FNTMOCurveParams Curve;
	if (Provider == nullptr || !Provider->ComputeCurve(Ctx, Curve))
	{
		// Neural declined: fall back to analytic rather than surrendering the effect.
		if (Provider != nullptr && Provider->GetKind() == ENTMOCurveProviderKind::Neural
			&& AnalyticPolicy.IsValid() && AnalyticPolicy->ComputeCurve(Ctx, Curve))
		{
			// fall through with the analytic curve
		}
		else
		{
			if (!bLoggedFallback)
			{
				bLoggedFallback = true;
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] No curve provider available, falling back to Unreal's tonemapper."));
			}
			return Output;
		}
	}

	// ---- Look parameters -------------------------------------------------
	// These are the artist-facing controls (saturation, highlight desaturation, black
	// lift, gamut compression). They must be applied HERE, not left to whichever
	// provider filled FNTMOCurveParams.
	//
	// The neural provider returns false from ComputeCurve() by design (its knots live in
	// a GPU buffer), so `Curve` used to keep the ANALYTIC fallback's look values. The
	// consequence was that Saturation and Highlight Desaturation in the project settings
	// did nothing at all when the AI was active -- measured: changing them moved the sky
	// saturation by 0.0000. Applying them after provider selection makes the controls
	// work on both paths.
	if (const UNTMOSettings* LookSettings = GetDefault<UNTMOSettings>())
	{
		const float LookIntensity = FMath::Clamp(Ctx.Intensity, 0.0f, 1.0f);
		const int32 OutputDevForLook = OutputDeviceToShaderValue(Ctx.OutputDevice);
		const bool bHdrOutput = (OutputDevForLook == 3 || OutputDevForLook == 4);

		Curve.Saturation = FMath::Lerp(1.0f, FMath::Max(LookSettings->Saturation, 0.0f), LookIntensity);

		// Highlight desaturation is a display-referred look: on an HDR panel the extra
		// range is real, so the same amount would wash out legitimate colour.
		const float DesatScale = bHdrOutput ? 0.6f : 1.0f;
		Curve.HighlightDesat = FMath::Clamp(LookSettings->HighlightDesaturation, 0.0f, 1.0f)
			* LookIntensity * DesatScale;

		Curve.BlackLift = FMath::Max(LookSettings->BlackLift, 0.0f) * LookIntensity;
		Curve.GamutCompress = FMath::Clamp(
			CVarNTMOGamutCompressPercent.GetValueOnRenderThread() > 0
				? (float)CVarNTMOGamutCompressPercent.GetValueOnRenderThread() / 100.0f
				: 0.0f, 0.0f, 1.0f);
	}


	// ---- LUT --------------------------------------------------------------
	// Dump of the curve actually in use. Without this there is no way to tell
	// "the plugin is doing nothing" from "the plugin's curve happens to agree with
	// Unreal's" -- they look identical on screen but are very different claims.
	//
	// 1.1.22: this used to fire once, on the first pass. The test harness applies its cvars
	// about twenty seconds after the editor starts, so both halves of every A/B pair printed
	// the same defaults and the resulting comparison was meaningless. It now repeats, so the
	// table in the log belongs to the state the capture was taken in.
	{
		static int32 CurveDumpCounter = 0;
		++CurveDumpCounter;
		if (CurveDumpCounter == 1 || (CurveDumpCounter % 300) == 0)
		{
			const bool bNeuralCurve = (Provider != nullptr)
				&& (Provider->GetKind() == ENTMOCurveProviderKind::Neural);
			UE_LOG(LogTemp, Log,
				TEXT("[NTMO] Curve in use #%d (%s) | panel peak %.0f nit, fullframe %.0f nit, ABL ratio %.2f, HDR %d, outdev %d | knots(log2 out vs in):"),
				CurveDumpCounter,
				bNeuralCurve ? TEXT("neural") : TEXT("analytic"),
				Ctx.MaxLuminanceNits, Ctx.MaxFullFrameLuminanceNits,
				Ctx.ABLRatio, Ctx.bHDREnabled ? 1 : 0, Ctx.OutputDevice);
			UE_LOG(LogTemp, Log, TEXT("[NTMO]   sat=%.3f gamut=%.3f desat=%.3f lift=%.4f"),
				Curve.Saturation, Curve.GamutCompress, Curve.HighlightDesat, Curve.BlackLift);
			for (int32 i = 0; i < 8; ++i)
			{
				const float Xin = FNTMOCurveParams::KnotX0
					+ (FNTMOCurveParams::KnotX1 - FNTMOCurveParams::KnotX0) * (float)i / 7.0f;
				UE_LOG(LogTemp, Log, TEXT("[NTMO]   in %7.3f -> out %7.3f  (delta %+7.3f stops)"),
					Xin, Curve.Knots[i], Curve.Knots[i] - Xin);
			}
		}
	}

	// ---- Unreal's exposure -------------------------------------------------
	// PostProcessTonemap.usf applies the exposure chain inside the pass we replace, so it
	// has to happen somewhere or the image is off by the whole exposure factor. It is
	// folded into the LUT bake rather than the pixel shader, because binding the view
	// uniform buffer / eye adaptation buffer into the tonemap pixel shader made its
	// graphics PSO fail to create, which UE treats as fatal.
	//
	// GetLastEyeAdaptationExposure() is the CPU-side eye adaptation result UE exposes on
	// the view. It lags one frame, which is invisible for tone mapping (exposure is
	// temporally smoothed upstream), and it keeps automatic exposure fully in charge:
	// every exposure setting, bias and compensation still funnels through it.
	// Exposure is applied in the tonemap pixel shader, exactly as Unreal does it:
	//   Exposure = View.OneOverPreExposure * EyeAdaptationBuffer[0].x
	// The eye adaptation buffer is Unreal's own, so automatic exposure, manual
	// exposure and every exposure bias keep working untouched.
	FRDGBufferRef EyeAdaptationBuffer = GetEyeAdaptationBuffer(GraphBuilder, View);
	if (EyeAdaptationBuffer == nullptr)
	{
		const FVector4f DefaultEyeAdaptation(1.0f, 0.0f, 0.0f, 1.0f);
		EyeAdaptationBuffer = CreateStructuredBuffer(
			GraphBuilder, TEXT("NTMO.DefaultEyeAdaptation"),
			sizeof(DefaultEyeAdaptation), 1, &DefaultEyeAdaptation,
			sizeof(DefaultEyeAdaptation), ERDGInitialDataFlags::None);
	}
	// The engine's tonemap falls back to GetEyeAdaptationFixedExposure(View) when the eye
	// adaptation buffer is missing; this pass falls back to 1.0. If that fallback is what is
	// in play on a map, the whole picture is off by exactly the fixed exposure -- and it would
	// only show on maps whose exposure is not already 1. Log both so the fallback is never
	// assumed again.
	{
		static int32 ExposureLogCounter = 0;
		const bool bHadBuffer = GetEyeAdaptationBuffer(GraphBuilder, View) != nullptr;
		if (++ExposureLogCounter == 45 || (ExposureLogCounter % 600) == 0)
		{
			// 1.1.59 note: FSceneView has no OneOverPreExposure -- it only exists as a view
			// uniform-buffer member (SceneRendering.cpp:1958), so the product the pixel shader
			// uses cannot be logged from here. It is read back from the GPU instead when the
			// question matters: r.NTMO.DebugView 10 renders View.OneOverPreExposure.
			UE_LOG(LogTemp, Warning,
				TEXT("[NTMO] EXPOSUREIN bufferValid=%d LastExp=%.5f | an invalid buffer makes this pass multiply by 1.0"),
				bHadBuffer ? 1 : 0, (float)View.GetLastEyeAdaptationExposure());
		}
	}

	// NTMOExposure stays at 1: exposure belongs to the pixel shader now.
	const float ExposureValue = 1.0f;

	int32 LutSize = CVarNTMOLUTSize.GetValueOnRenderThread();
	if (LutSize <= 0)
	{
		LutSize = FMath::Clamp(GetDefault<UNTMOSettings>()->LUTSize, 16, 64);
	}

	const FRDGTextureDesc LutDesc = FRDGTextureDesc::Create3D(
		LutSize3D(LutSize),
		PF_FloatRGBA,
		FClearValueBinding::Black,
		TexCreate_ShaderResource | TexCreate_UAV);

	FRDGTextureRef LutTexture = GraphBuilder.CreateTexture(LutDesc, TEXT("NTMO.LUT"));

	// The bake is DEFERRED. The 8 knots may be produced by the neural network, whose
	// inference needs the luminance pyramid first, so the required order is:
	//   pyramid -> stats -> assemble tensor -> NNE EnqueueRDG -> LUT bake -> tonemap
	// Baking before the network ran would bake the analytic fallback curve instead.
	//
	// The curve is ALWAYS read from a buffer, never from loose uniforms, so there is
	// exactly one code path in the shader: on the analytic path the CPU knots are
	// uploaded into that buffer instead.
	FRDGBufferRef KnotsBuffer = nullptr;

	// Resolved once per view and captured into the bake lambda, so the STATE log reports the
	// value the shader actually received instead of the raw cvar (-1 there means "follow the
	// project settings", which is not something a log line should leave the reader to work out).
	float ResolvedRefContrast = -1.0f;
	int32 ResolvedExactRef = -1;

	auto BakeLut = [&](FRDGBufferRef InKnots, FRDGTextureRef OutLut, int32 bReference)
	{
		FNTMOLutBakeCS::FParameters* PassParameters = GraphBuilder.AllocParameters<FNTMOLutBakeCS::FParameters>();
		PassParameters->CurveKnots01 = FVector4f(
			Curve.Knots[0], Curve.Knots[1], Curve.Knots[2], Curve.Knots[3]);
		PassParameters->CurveKnots23 = FVector4f(
			Curve.Knots[4], Curve.Knots[5], Curve.Knots[6], Curve.Knots[7]);
		PassParameters->NTMOKnotsBuffer = GraphBuilder.CreateSRV(InKnots);
		PassParameters->NTMOCurveFromBuffer = 1;
		PassParameters->NTMOExposure = ExposureValue;
		PassParameters->NTMOSaturation = Curve.Saturation;
		PassParameters->NTMOGamutCompress = Curve.GamutCompress;
		PassParameters->NTMOHighlightDesat = Curve.HighlightDesat;
		PassParameters->NTMOBlackLift = Curve.BlackLift;
		PassParameters->NTMOMinNits = Ctx.MinLuminanceNits;
		PassParameters->NTMOMaxNits = Ctx.MaxLuminanceNits;
		PassParameters->NTMOHDRMidGreyNits = 0.0f;
		if (Ctx.bHDREnabled != 0)
		{
			const IConsoleVariable* MidGreyCVar = IConsoleManager::Get().FindConsoleVariable(
				TEXT("r.HDR.Display.MidLuminance"));
			PassParameters->NTMOHDRMidGreyNits = MidGreyCVar != nullptr
				? FMath::Clamp(MidGreyCVar->GetFloat(), 0.1f, (float)Ctx.MaxLuminanceNits)
				: 15.0f;
		}
		PassParameters->NTMOMaxFullFrameNits = Ctx.MaxFullFrameLuminanceNits;
		PassParameters->NTMOPaperWhiteNits = Ctx.PaperWhiteNits;

		// ---- Curve reshape (1.0.7) ----
		// The predicted curve sits ~0.8 stops below ACES at mid-grey and leaves 10% of
		// the panel peak unused. These reshape it in output space; see NTMOColorGrading.ush.
		{
			const UNTMOSettings* Look = GetDefault<UNTMOSettings>();
			PassParameters->NTMOMidGreyStops = FMath::Clamp(Look->MidGreyAnchorStops, 0.0f, 2.0f);
			PassParameters->NTMOMidGreyWidth = FMath::Clamp(Look->MidGreyAnchorWidth, 0.25f, 6.0f);
			PassParameters->NTMOPeakFill = FMath::Clamp(Look->PeakFill, 0.0f, 1.0f);
			PassParameters->NTMOChromaComp = FMath::Clamp(Look->ChromaCompensation, 0.0f, 1.0f);
		}

		// ---- Unreal colour grading ----
		// The values come straight from the view's post process settings, so whatever the
		// project grades -- post process volumes included -- is reproduced here instead of
		// being silently dropped with AddCombineLUTPass.
		{
			const FPostProcessSettings& PP = View.FinalPostProcessSettings;
			const int32 GradingCVar = CVarNTMOGrading.GetValueOnRenderThread();
			const bool bGrading = (GradingCVar < 0)
				? GetDefault<UNTMOSettings>()->bMatchUnrealColorGrading
				: (GradingCVar != 0);
			const int32 GamutCVar = CVarNTMOGamutExpand.GetValueOnRenderThread();
			const bool bExpandGamut = (GamutCVar < 0)
				? GetDefault<UNTMOSettings>()->bMatchUnrealGamutExpansion
				: (GamutCVar != 0);
			// The reference LUT records what UNREAL would render, so it always takes the
			// project's real ExpandGamut and grading even when the plugin's own path has
			// them switched off -- that is the whole point of measuring against it.
			PassParameters->NTMOExpandGamut = (bExpandGamut || bReference != 0) ? PP.ExpandGamut : 0.0f;
			PassParameters->NTMOReferenceLut = bReference;
			// 1.1.13: choose the reference's own implementation. Only the reference LUT
			// reads this, but it is set unconditionally so the state log can report it.
			const int32 ExactRef = CVarNTMOExactReference.GetValueOnRenderThread() != 0 ? 1 : 0;
			PassParameters->NTMOExactReference = ExactRef;
			{
				// The window no longer carries the project-to-project correction (1.1.12), so
				// whatever contrast the reference is missing has to be in the reference.
				//
				// 1.1.13 removes the need for it entirely: the reference is the engine's own
				// FilmToneMap() now, so its error against Unreal is zero by construction and a
				// contrast correction could only ADD an error. The setting and the cvar stay
				// so the 1.1.12 reference can still be reproduced for an A/B, but they only
				// reach the shader on the port path.
				const float RefContrastOverride = CVarNTMOMatchRefContrast.GetValueOnRenderThread();
				float RefContrast = (RefContrastOverride >= 0.0f)
					? RefContrastOverride
					: FMath::Clamp(GetDefault<UNTMOSettings>()->MatchReferenceContrast, 0.0f, 4.0f);
				if (ExactRef != 0 && RefContrastOverride < 0.0f)
				{
					RefContrast = 0.0f;
				}
				PassParameters->NTMOMatchRefContrast = RefContrast;
				ResolvedRefContrast = RefContrast;
				ResolvedExactRef = ExactRef;
			}
			{
				// The correction is applied only to neutral shadows. Both thresholds are cvars
				// so this can be calibrated against a project's actual shadow chroma; the
				// defaults come from the two test maps (medians 1.34 and 5.0).
				const float Chroma0 = FMath::Max(CVarNTMOCorrChroma0.GetValueOnRenderThread(), 1.0f);
				const float Chroma1 = FMath::Max(CVarNTMOCorrChroma1.GetValueOnRenderThread(), Chroma0 + 0.01f);
				PassParameters->NTMOCorrectionChroma0 = Chroma0;
				PassParameters->NTMOCorrectionChroma1 = Chroma1;
			}

			auto ToV4f = [](const FVector4& V)
			{
				return FVector4f((float)V.X, (float)V.Y, (float)V.Z, (float)V.W);
			};

			if (bGrading || bReference != 0)
			{
				PassParameters->NTMOToAP1 = GNTMOToAP1;
				PassParameters->NTMOFromAP1 = GNTMOFromAP1;
				PassParameters->NTMOExpandMat = GNTMOExpandMat;
				const int32 HueCVar = CVarNTMOHue.GetValueOnRenderThread();
				const bool bUnrealHue = (HueCVar < 0)
					? GetDefault<UNTMOSettings>()->bMatchUnrealHueBehavior
					: (HueCVar != 0);
				PassParameters->NTMOUnrealHueBehavior = bUnrealHue ? 1.0f : 0.0f;
				PassParameters->NTMOBlueCorrection = PP.BlueCorrection;
				PassParameters->NTMOBlueCorrectAP1 = GNTMOBlueCorrectAP1;
				PassParameters->NTMOBlueCorrectInvAP1 = GNTMOBlueCorrectInvAP1;

				PassParameters->NTMOColorSaturation = ToV4f(PP.ColorSaturation);
				PassParameters->NTMOColorContrast = ToV4f(PP.ColorContrast);
				PassParameters->NTMOColorGamma = ToV4f(PP.ColorGamma);
				PassParameters->NTMOColorGain = ToV4f(PP.ColorGain);
				PassParameters->NTMOColorOffset = ToV4f(PP.ColorOffset);

				PassParameters->NTMOColorSaturationShadows = ToV4f(PP.ColorSaturationShadows);
				PassParameters->NTMOColorContrastShadows = ToV4f(PP.ColorContrastShadows);
				PassParameters->NTMOColorGammaShadows = ToV4f(PP.ColorGammaShadows);
				PassParameters->NTMOColorGainShadows = ToV4f(PP.ColorGainShadows);
				PassParameters->NTMOColorOffsetShadows = ToV4f(PP.ColorOffsetShadows);

				PassParameters->NTMOColorSaturationMidtones = ToV4f(PP.ColorSaturationMidtones);
				PassParameters->NTMOColorContrastMidtones = ToV4f(PP.ColorContrastMidtones);
				PassParameters->NTMOColorGammaMidtones = ToV4f(PP.ColorGammaMidtones);
				PassParameters->NTMOColorGainMidtones = ToV4f(PP.ColorGainMidtones);
				PassParameters->NTMOColorOffsetMidtones = ToV4f(PP.ColorOffsetMidtones);

				PassParameters->NTMOColorSaturationHighlights = ToV4f(PP.ColorSaturationHighlights);
				PassParameters->NTMOColorContrastHighlights = ToV4f(PP.ColorContrastHighlights);
				PassParameters->NTMOColorGammaHighlights = ToV4f(PP.ColorGammaHighlights);
				PassParameters->NTMOColorGainHighlights = ToV4f(PP.ColorGainHighlights);
				PassParameters->NTMOColorOffsetHighlights = ToV4f(PP.ColorOffsetHighlights);

				PassParameters->NTMOColorCorrectionShadowsMax = PP.ColorCorrectionShadowsMax;
				PassParameters->NTMOColorCorrectionHighlightsMin = PP.ColorCorrectionHighlightsMin;
				PassParameters->NTMOColorCorrectionHighlightsMax = PP.ColorCorrectionHighlightsMax;
			}
			else
			{
				// Identity: no gamut expansion, no grading. Used to A/B against the look
				// the plugin produced before 1.0.5.
				PassParameters->NTMOToAP1 = GNTMOToAP1;
				PassParameters->NTMOFromAP1 = GNTMOFromAP1;
				PassParameters->NTMOExpandMat = GNTMOExpandMat;
				const int32 HueCVar = CVarNTMOHue.GetValueOnRenderThread();
				const bool bUnrealHue = (HueCVar < 0)
					? GetDefault<UNTMOSettings>()->bMatchUnrealHueBehavior
					: (HueCVar != 0);
				PassParameters->NTMOUnrealHueBehavior = bUnrealHue ? 1.0f : 0.0f;
				PassParameters->NTMOBlueCorrection = PP.BlueCorrection;
				PassParameters->NTMOBlueCorrectAP1 = GNTMOBlueCorrectAP1;
				PassParameters->NTMOBlueCorrectInvAP1 = GNTMOBlueCorrectInvAP1;

				const FVector4f One(1.0f, 1.0f, 1.0f, 1.0f);
				const FVector4f Zero(0.0f, 0.0f, 0.0f, 0.0f);
				PassParameters->NTMOColorSaturation = One;
				PassParameters->NTMOColorContrast = One;
				PassParameters->NTMOColorGamma = One;
				PassParameters->NTMOColorGain = One;
				PassParameters->NTMOColorOffset = Zero;
				PassParameters->NTMOColorSaturationShadows = One;
				PassParameters->NTMOColorContrastShadows = One;
				PassParameters->NTMOColorGammaShadows = One;
				PassParameters->NTMOColorGainShadows = One;
				PassParameters->NTMOColorOffsetShadows = Zero;
				PassParameters->NTMOColorSaturationMidtones = One;
				PassParameters->NTMOColorContrastMidtones = One;
				PassParameters->NTMOColorGammaMidtones = One;
				PassParameters->NTMOColorGainMidtones = One;
				PassParameters->NTMOColorOffsetMidtones = Zero;
				PassParameters->NTMOColorSaturationHighlights = One;
				PassParameters->NTMOColorContrastHighlights = One;
				PassParameters->NTMOColorGammaHighlights = One;
				PassParameters->NTMOColorGainHighlights = One;
				PassParameters->NTMOColorOffsetHighlights = Zero;
				PassParameters->NTMOColorCorrectionShadowsMax = 0.09f;
				PassParameters->NTMOColorCorrectionHighlightsMin = 0.5f;
				PassParameters->NTMOColorCorrectionHighlightsMax = 1.0f;
			}

			// ---- White balance (1.1.9) ------------------------------------
			// Read the value the post process volume actually resolves to. At the engine
			// default (6500 K / tint 0) the shader matrix is the identity, so this changes
			// nothing for a neutral project and needs no switch.
			PassParameters->NTMOWhiteTemp = FMath::Clamp(PP.WhiteTemp, 1000.0f, 20000.0f);
			PassParameters->NTMOWhiteTint = FMath::Clamp(PP.WhiteTint, -1.0f, 1.0f);
			// Overrides for isolating the white balance: it is the one stage that is the
			// identity on the shrine (6500 K, no volume override) and active on Main_Level
			// (5500 K), so any error in this port shows up as a map-dependent level error --
			// exactly the shape being chased. -1 follows the volume.
			{
				const float TempOverride = CVarNTMOWhiteTemp.GetValueOnRenderThread();
				if (TempOverride > 0.0f)
				{
					PassParameters->NTMOWhiteTemp = FMath::Clamp(TempOverride, 1000.0f, 20000.0f);
				}
				const float TintOverride = CVarNTMOWhiteTint.GetValueOnRenderThread();
				if (TintOverride != -1000.0f)
				{
					PassParameters->NTMOWhiteTint = FMath::Clamp(TintOverride, -1.0f, 1.0f);
				}
			}

			// Unreal's film curve, exactly as the volume resolves it. 0.90 / 0.575 on this
			// project against the engine's 0.88 / 0.55 -- a difference large enough that the
			// raw decode lands 0.5 stops above Unreal across the frame.
			PassParameters->NTMOFilmSlope = FMath::Max(PP.FilmSlope, 0.01f);
			PassParameters->NTMOFilmToe = FMath::Clamp(PP.FilmToe, 0.0f, 1.0f);
			PassParameters->NTMOFilmShoulder = FMath::Clamp(PP.FilmShoulder, 0.0f, 1.0f);
			PassParameters->NTMOFilmBlackClip = FMath::Clamp(PP.FilmBlackClip, 0.0f, 1.0f);
			PassParameters->NTMOFilmWhiteClip = FMath::Clamp(PP.FilmWhiteClip, 0.0f, 1.0f);

			// The engine function's own uniforms, bound by name. Deliberately NOT clamped
			// the way the copies above are: FilmToneMap() has an `if (FilmToe > 0.8)`
			// branch and a `(1 - FilmToe)` divisor, so passing a clamped value would be a
			// different function from the one Unreal runs. Unreal passes the resolved
			// post process value straight through, and so does this.
			PassParameters->FilmSlope = PP.FilmSlope;
			PassParameters->FilmToe = PP.FilmToe;
			PassParameters->FilmShoulder = PP.FilmShoulder;
			PassParameters->FilmBlackClip = PP.FilmBlackClip;
			PassParameters->FilmWhiteClip = PP.FilmWhiteClip;
			PassParameters->NTMOToneCurveAmount = FMath::Clamp(PP.ToneCurveAmount, 0.0f, 1.0f);
		}

		PassParameters->NTMOLutSize = LutSize;
		// The engine's post-curve power step (PostProcessCombineLUTs.usf:305). -1 follows the
		// engine's own formula, which is 1.0 on a 2.2 display and therefore used to look like
		// "no step at all"; a known-input step pattern measured the screen behaving as 0.85.
		{
			const float Override = CVarNTMOCurvePower.GetValueOnRenderThread();
			float Power = (Override > 0.0f) ? Override : 1.0f;
			if (Override <= 0.0f && View.Family && View.Family->RenderTarget)
			{
				const float DisplayGamma = View.Family->RenderTarget->GetDisplayGamma();
				Power = (DisplayGamma > 0.0f) ? (2.2f / DisplayGamma) : 1.0f;
			}
			PassParameters->NTMOCurvePower = FMath::Max(Power, 0.05f);
			PassParameters->NTMOCurvePowerFadeLo = FMath::Max(CVarNTMOCurvePowerFadeLo.GetValueOnRenderThread(), 0.0f);
			PassParameters->NTMOCurvePowerFadeHi = FMath::Max(CVarNTMOCurvePowerFadeHi.GetValueOnRenderThread(),
				PassParameters->NTMOCurvePowerFadeLo + 1.0e-4f);
			// ---- NOT ON THE REFERENCE (1.1.59) -------------------------------
			// The reference LUT is baked with `NTMOExactReference` on, i.e. with the engine's
			// own FilmToneMap(). The engine does apply a post-curve power step, but it is
			// pow(x, 2.2 / DisplayGamma), which is EXACTLY 1.0 on a 2.2 display -- the 0.90
			// (this project) is pure plugin calibration for the toe. Applying it to the
			// reference as well made the reference up to +0.76 stops brighter than the engine
			// in the toe, and the luminance match, whose job is to land the decode on the
			// reference, then inherited that error verbatim: measured as +0.70..+0.80 stops
			// from reference luminance 2^-8 to 2^-5, tapering to 0 at 2^-2 -- the fade window
			// of NTMO_ApplyCurvePower, to the band.
			if (bReference != 0 && CVarNTMORefCurvePower.GetValueOnRenderThread() == 0)
			{
				PassParameters->NTMOCurvePower = 1.0f;
			}
		}
		PassParameters->RWOutputLUT = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(OutLut));

		const int32 GroupCount = FMath::DivideAndRoundUp(LutSize, 4);
		const FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(View.GetFeatureLevel());
		TShaderMapRef<FNTMOLutBakeCS> ComputeShaderRef(ShaderMap);
		const TShaderRef<FNTMOLutBakeCS> ComputeShader = ComputeShaderRef;

		FComputeShaderUtils::AddPass(
			GraphBuilder,
			RDG_EVENT_NAME("NTMO::LutBake(%d)", LutSize),
			ComputeShader,
			PassParameters,
			FIntVector(GroupCount, GroupCount, GroupCount));
	};

	// ---- Local operator: guide gain + half-resolution Laplacian pyramid ---
	// Four single-channel R16F levels at 1/2, 1/4, 1/8, 1/16 plus one half-res gain
	// map. Total traffic is ~2.7 Mpix * 2B * 2 (read+write) ~= 11 MB at 4K, i.e.
	// roughly 0.05-0.06 ms, and no full-resolution pass is added: the gain is consumed
	// by the tonemap pass that already runs.
	const UNTMOSettings* LocalSettings = GetDefault<UNTMOSettings>();
	const int32 LocalOverride = CVarNTMOLocalOverride.GetValueOnRenderThread();
	const bool UseLLF = CVarNTMOLLF.GetValueOnRenderThread()!=0 && LocalSettings->CurveSource==ENTMOCurveSource::Neural && CVarNTMONeuralOverride.GetValueOnRenderThread()!=0 && LocalOverride!=0 && Ctx.Intensity>0;
	FRDGTextureRef LLFResult=UseLLF?AddNTMOLLF(GraphBuilder,View,SceneColor,Bloom,EyeAdaptationBuffer,CVarNTMOBloomScale.GetValueOnRenderThread()):SceneColor.Texture;
	if(UseLLF){static bool Logged=false;if(!Logged){Logged=true;UE_LOG(LogTemp,Log,TEXT("[NTMO] 1.1.5 LLF spatial attention, three trained LUTs and RGB pyramid reconstruction active"));}}
	const bool bLocalOperator = (LocalOverride >= 0)
		? (LocalOverride != 0)
		: LocalSettings->bLocalOperator;

	// Neural inference needs the same luminance pyramid the local operator builds, so
	// either consumer is enough to pay for it. The model must have been accepted by
	// NNE (EnsureProbed on the game thread) before we can enqueue it.
	const int32 NeuralOverride = CVarNTMONeuralOverride.GetValueOnRenderThread();
	const bool bUseNeural = (NeuralOverride != 0)
		&& NeuralPolicy.IsValid()
		&& NeuralPolicy->IsReady()
		&& NeuralPolicy->GetModelInstance().IsValid();

	FRDGTextureRef LocalGainTexture = SceneColor.Texture;
	FRDGTextureRef LocalGuideTexture = SceneColor.Texture;
	FIntPoint LocalGainExtent(1, 1);

	if (bLocalOperator || bUseNeural)
	{
		const FIntRect SrcRect = SceneColor.ViewRect;
		const FIntPoint SrcSize(FMath::Max(1, SrcRect.Width()), FMath::Max(1, SrcRect.Height()));

		FIntPoint Sizes[4];
		Sizes[0] = FIntPoint(FMath::Max(1, SrcSize.X / 2), FMath::Max(1, SrcSize.Y / 2));
		for (int32 i = 1; i < 4; ++i)
		{
			Sizes[i] = FIntPoint(FMath::Max(1, Sizes[i - 1].X / 2), FMath::Max(1, Sizes[i - 1].Y / 2));
		}

		const ETextureCreateFlags LumFlags = TexCreate_ShaderResource | TexCreate_UAV;
		FRDGTextureRef Lum[4] = { nullptr, nullptr, nullptr, nullptr };
		for (int32 i = 0; i < 4; ++i)
		{
			Lum[i] = GraphBuilder.CreateTexture(
				FRDGTextureDesc::Create2D(Sizes[i], PF_R16F, FClearValueBinding::None, LumFlags),
				TEXT("NTMO.Local.Lum"));
		}

		// The correction map is produced AFTER the network ran (it needs the 48 learned
		// strengths), so the texture is only allocated here and filled further down.
		// RG16F: R = pre-curve scene gain, G = post-curve display offset (both in stops).
		FRDGTextureRef CorrectionTex = GraphBuilder.CreateTexture(
			FRDGTextureDesc::Create2D(Sizes[0], PF_G16R16F, FClearValueBinding::None, LumFlags),
			TEXT("NTMO.Local.Correction"));

		const FGlobalShaderMap* LocalShaderMap = GetGlobalShaderMap(View.GetFeatureLevel());
		const auto ClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();

		// Frame statistics live outside the neural branch because the local correction
		// pass needs the mean log2 luminance for its exposure band, and that pass must
		// also work when the network is disabled.
		//
		// The BUFFER is created here; its producing PASS is emitted further down, after
		// the luminance pyramid. That separation is not cosmetic. RDG tracks resource
		// versions in AddPass order, so a pass reading Lum[2] must be registered after
		// the pass writing Lum[2]. Registering the read first binds it to the pre-write
		// version of a texture created with no initial content, and RDG validation fails:
		//   Pass NTMO::SceneStats has a read dependency on NTMO.Local.Lum,
		//   but it was never written to.
		// That was the NTM 1.0.3 bug: the stats pass was hoisted for the right reason
		// (the correction pass needs the frame mean) but landed ABOVE the pyramid
		// instead of below it.
		const int32 NumStats = 34;	// see NTMO_STAT_* in NTMOFeatures.usf
		TArray<uint32> ZeroStats;
		ZeroStats.SetNumZeroed(NumStats);
		FRDGBufferRef StatsBuffer = CreateStructuredBuffer(
			GraphBuilder, TEXT("NTMO.Feat.Stats"), sizeof(uint32), NumStats,
			ZeroStats.GetData(), ZeroStats.Num() * sizeof(uint32), ERDGInitialDataFlags::None);

		// G0: full-res scene colour -> half-res log2 luminance
		{
			FNTMOLumFromSceneCS::FParameters* P = GraphBuilder.AllocParameters<FNTMOLumFromSceneCS::FParameters>();
			P->NTMOSceneColorLocal = SceneColor.Texture;
			P->NTMOSceneColorLocalSampler = ClampSampler;
			P->NTMOSceneColorTexelSize = FVector2f(1.0f / (float)SrcSize.X, 1.0f / (float)SrcSize.Y);
			P->RWNTMOG0 = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(Lum[0]));

			TShaderMapRef<FNTMOLumFromSceneCS> Ref(LocalShaderMap);
			const TShaderRef<FNTMOLumFromSceneCS> Sh = Ref;
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NTMO::LocalLum"),
				Sh, P, FComputeShaderUtils::GetGroupCount(Sizes[0], 8));
		}

		// G1..G3
		for (int32 i = 1; i < 4; ++i)
		{
			FNTMODownsampleCS::FParameters* P = GraphBuilder.AllocParameters<FNTMODownsampleCS::FParameters>();
			P->NTMOLevelIn = Lum[i - 1];
			P->NTMOLevelInSampler = ClampSampler;
			P->NTMOLevelInTexelSize = FVector2f(1.0f / (float)Sizes[i - 1].X, 1.0f / (float)Sizes[i - 1].Y);
			P->RWNTMOLevelOut = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(Lum[i]));

			TShaderMapRef<FNTMODownsampleCS> Ref(LocalShaderMap);
			const TShaderRef<FNTMODownsampleCS> Sh = Ref;
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NTMO::LocalDown%d", i),
				Sh, P, FComputeShaderUtils::GetGroupCount(Sizes[i], 8));
		}

		// Frame statistics. Emitted HERE, after G0..G3 have producers, because this pass
		// reads Lum[2]. See the note at the StatsBuffer declaration for why the order
		// matters to RDG.
		{
			FNTMOSceneStatsCS::FParameters* P = GraphBuilder.AllocParameters<FNTMOSceneStatsCS::FParameters>();
			P->NTMOStatsLum = Lum[2];
			P->NTMOStatsLumSampler = ClampSampler;
			P->RWNTMOStats = GraphBuilder.CreateUAV(StatsBuffer);
			P->NTMOStatsWidth = (uint32)Sizes[2].X;
			P->NTMOStatsHeight = (uint32)Sizes[2].Y;

			TShaderMapRef<FNTMOSceneStatsCS> StatsRef(LocalShaderMap);
			const TShaderRef<FNTMOSceneStatsCS> StatsShader = StatsRef;
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NTMO::SceneStats"),
				StatsShader, P, FComputeShaderUtils::GetGroupCount(Sizes[2], 8));
		}

		// The correction pass is emitted after the network ran; see below.

		// ---- Neural inference -------------------------------------------
		// Builds the 1x48x72x128 input tensor on the GPU (channels 3..47 are constants
		// across the image, exactly as assemble_tensor_torch broadcasts them during
		// training), then lets NNE emit the 8 knots straight into a buffer. Nothing is
		// read back to the CPU: the LUT bake below consumes the buffer directly.
		// Decide whether to run the network this frame. The curve is a global, slowly
		// varying statistic, so running it every N frames and reusing the last result is
		// invisible -- and it is where nearly all of the plugin's cost lives.
		bool bRunInferenceThisFrame = false;
		if (bUseNeural)
		{
			const double NowForInterval = FPlatformTime::Seconds();
			const bool bHistogramOk = KnotsHistory.IsValid() && (NowForInterval - KnotsHistoryTime) < 1.0;
			const int32 IntervalOverride = CVarNTMOInterval.GetValueOnRenderThread();
			const int32 Interval = FMath::Clamp(
				IntervalOverride > 0
					? IntervalOverride
					: (LocalSettings ? LocalSettings->InferenceInterval : 1),
				1, 8);
			static int32 InferenceTick = 0;
			bRunInferenceThisFrame = !bHistogramOk || ((InferenceTick++ % Interval) == 0);
		}

		if (bUseNeural && !bRunInferenceThisFrame)
		{
			// Reuse the previous smoothed curve. No passes at all this frame.
			KnotsBuffer = GraphBuilder.RegisterExternalBuffer(KnotsHistory);
		}
		else if (bUseNeural)
		{
			const int32 Plane = NTMOInput::Height * NTMOInput::Width;
			const int32 InputElements = NTMOInput::Channels * Plane;
			const int32 NumCtxScalars = 13;

			// StatsBuffer and its pass are created above, in the pyramid scope, because
			// the local correction pass also needs them.

			// Display/scene scalars. These come from the same context the analytic
			// policy uses, normalised exactly like ntmo_pack.pack_sample().
			float CtxScalars[NumCtxScalars] = {};
			CtxScalars[0] = 0.0f;	// log2_mean  -- filled by the network's own stats? no: see note
			CtxScalars[1] = 0.0f;
			CtxScalars[2] = FMath::Min((float)Ctx.MaxLuminanceNits / 4000.0f, 1.0f);
			CtxScalars[3] = FMath::Min((float)Ctx.MaxFullFrameLuminanceNits / 4000.0f, 1.0f);
			CtxScalars[4] = FMath::Clamp(FMath::LogX(10.0f, FMath::Max((float)Ctx.MinLuminanceNits, 1e-4f)) / 4.0f, -1.0f, 0.0f);
			CtxScalars[5] = FMath::Min((float)Ctx.PaperWhiteNits / 300.0f, 1.5f);
			CtxScalars[6] = Ctx.bHDREnabled ? 1.0f : 0.0f;
			{
				const int32 OutDev = OutputDeviceToShaderValue(Ctx.OutputDevice);
				CtxScalars[7] = (Ctx.OutputDevice <= 2) ? 1.0f : 0.0f;
				CtxScalars[8] = (OutDev == 3) ? 1.0f : 0.0f;
				CtxScalars[9] = (OutDev == 4) ? 1.0f : 0.0f;
			}
			CtxScalars[10] = (float)Ctx.OutputGamut / 2.0f;
			CtxScalars[11] = Ctx.UserBrightnessBias / 3.0f;
			CtxScalars[12] = Ctx.Intensity;

			FRDGBufferRef CtxBuffer = CreateStructuredBuffer(
				GraphBuilder, TEXT("NTMO.Feat.Ctx"), sizeof(float), NumCtxScalars,
				CtxScalars, sizeof(CtxScalars), ERDGInitialDataFlags::None);

			FRDGBufferRef InputTensor = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(float), InputElements),
				TEXT("NTMO.Feat.Input"));

			{
				FNTMOAssembleCS::FParameters* P = GraphBuilder.AllocParameters<FNTMOAssembleCS::FParameters>();
				P->NTMOSceneColorFeat = SceneColor.Texture;
				P->NTMOSceneColorFeatSampler = ClampSampler;
				P->NTMOStats = GraphBuilder.CreateSRV(StatsBuffer);
				P->NTMOCtxScalars = GraphBuilder.CreateSRV(CtxBuffer);
				P->RWNTMOInputTensor = GraphBuilder.CreateUAV(InputTensor);
				// 1/2-res log2 luminance drives the edge channel.
				P->NTMOGuideTex = Lum[0];
				P->NTMOGuideTexSampler = ClampSampler;
				P->NTMOGuideTexelSize = FVector2f(
					1.0f / (float)FMath::Max(1, Sizes[0].X),
					1.0f / (float)FMath::Max(1, Sizes[0].Y));
				P->NTMOFeatW = (uint32)NTMOInput::Width;
				P->NTMOFeatH = (uint32)NTMOInput::Height;
				P->NTMOFeatPlane = (uint32)Plane;

				TShaderMapRef<FNTMOAssembleCS> Ref(LocalShaderMap);
				const TShaderRef<FNTMOAssembleCS> Sh = Ref;
				FComputeShaderUtils::AddPass(
					GraphBuilder,
					RDG_EVENT_NAME("NTMO::AssembleInput(%dx%dx%d)",
						NTMOInput::Channels, NTMOInput::Height, NTMOInput::Width),
					Sh, P,
					FIntVector(FMath::DivideAndRoundUp(NTMOInput::Width, 8),
						FMath::DivideAndRoundUp(NTMOInput::Height, 8), 1));
			}

			// Network output: 8 curve knots + 48 local Laplacian strengths.
			FRDGBufferRef NeuralKnots = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(float), NTMOInput::Outputs),
				TEXT("NTMO.Neural.Out"));

			{
				TArray<UE::NNE::FTensorBindingRDG> InBindings;
				InBindings.Emplace(UE::NNE::FTensorBindingRDG{ InputTensor });

				TArray<UE::NNE::FTensorBindingRDG> OutBindings;
				OutBindings.Emplace(UE::NNE::FTensorBindingRDG{ NeuralKnots });

				const UE::NNE::IModelInstanceRDG::EEnqueueRDGStatus EnqueueStatus =
					NeuralPolicy->GetModelInstance()->EnqueueRDG(GraphBuilder, InBindings, OutBindings);

				if (EnqueueStatus == UE::NNE::EResultStatus::Ok)
				{
					KnotsBuffer = NeuralKnots;

					// ---- Temporal smoothing ---------------------------------------
					// The network predicts each frame independently, so a hard content
					// change (cut, light switching on, bright object entering frame) makes
					// the curve jump and the whole image flashes for a frame or two. An
					// EMA over the 8 knots removes that. Blending two increasing knot
					// sequences stays increasing, so monotonicity is preserved exactly.
					if (LocalSettings != nullptr && LocalSettings->CurveSmoothingHalfLife > 0.0f)
					{
						const double NowSeconds = FPlatformTime::Seconds();
						const bool bHistoryValid = KnotsHistory.IsValid()
							&& (NowSeconds - KnotsHistoryTime) < 1.0;	// stale after a pause

						if (!KnotsHistory.IsValid())
						{
							KnotsHistory = AllocatePooledBuffer(
								FRDGBufferDesc::CreateStructuredDesc(sizeof(float), NTMOInput::Outputs),
								TEXT("NTMO.KnotsHistory"));
						}

						FRDGBufferRef PrevKnots = GraphBuilder.RegisterExternalBuffer(KnotsHistory);
						FRDGBufferRef SmoothKnots = GraphBuilder.CreateBuffer(
							FRDGBufferDesc::CreateStructuredDesc(sizeof(float), NTMOInput::Outputs),
							TEXT("NTMO.Neural.SmoothedKnots"));

						// alpha = 1 - exp(-dt / tau), tau = halfLife / ln2. Frame-rate
						// independent, and clamped so a hitch cannot snap the curve.
						float BlendAlpha = 1.0f;
						if (bHistoryValid)
						{
							const float DtSec = FMath::Clamp(
								(float)(NowSeconds - KnotsHistoryTime), 1.0f / 240.0f, 0.25f);
							const float TauSec = FMath::Max(LocalSettings->CurveSmoothingHalfLife, 1.0e-3f) / 0.6931472f;
							BlendAlpha = FMath::Clamp(1.0f - FMath::Exp(-DtSec / TauSec), 0.02f, 1.0f);
						}

						{
							FNTMOBlendKnotsCS::FParameters* P = GraphBuilder.AllocParameters<FNTMOBlendKnotsCS::FParameters>();
							P->NTMOPrevKnots = GraphBuilder.CreateSRV(PrevKnots);
							P->NTMONewKnots = GraphBuilder.CreateSRV(NeuralKnots);
							P->RWNTMOSmoothedKnots = GraphBuilder.CreateUAV(SmoothKnots);
							P->NTMOBlendAlpha = BlendAlpha;

							TShaderMapRef<FNTMOBlendKnotsCS> BlendRef(LocalShaderMap);
							const TShaderRef<FNTMOBlendKnotsCS> BlendShader = BlendRef;
							FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NTMO::BlendKnots"),
								BlendShader, P, FIntVector(1, 1, 1));
						}

						// Feed the smoothed curve forward as next frame's history.
						AddCopyBufferPass(GraphBuilder, PrevKnots, SmoothKnots);
						GraphBuilder.QueueBufferExtraction(PrevKnots, &KnotsHistory);
						KnotsHistoryTime = NowSeconds;

						KnotsBuffer = SmoothKnots;
					}

					// One-shot verification readback (r.NTMO.DumpKnots 1).
					static bool bKnotsDumped = false;
					if (!bKnotsDumped && CVarNTMODumpKnots.GetValueOnRenderThread() != 0)
					{
						if (KnotsReadback.IsValid() && KnotsReadback->IsReady())
						{
							const float* Data = static_cast<const float*>(KnotsReadback->Lock(NTMOInput::Outputs * sizeof(float)));
							UE_LOG(LogTemp, Warning,
								TEXT("[NTMO] Neural knots (log2 out) from GPU: ")
								TEXT("%.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f"),
								Data[0], Data[1], Data[2], Data[3], Data[4], Data[5], Data[6], Data[7]);
							// Local band strengths for the four corner tiles, so a
							// mis-signed exposure term is visible in the log instead of
							// having to be inferred from screenshots.
							if (NTMOInput::Outputs > NTMOInput::Knots + 4)
							{
								UE_LOG(LogTemp, Warning,
									TEXT("[NTMO] Local bands (s_base s_mid s_high s_low), tile0/5/10/15: ")
									TEXT("[%.3f %.3f %.3f %.3f] [%.3f %.3f %.3f %.3f] ")
									TEXT("[%.3f %.3f %.3f %.3f] [%.3f %.3f %.3f %.3f]"),
									Data[8+0], Data[8+1], Data[8+2], Data[8+3],
									Data[8+20], Data[8+21], Data[8+22], Data[8+23],
									Data[8+40], Data[8+41], Data[8+42], Data[8+43],
									Data[8+60], Data[8+61], Data[8+62], Data[8+63]);
							}
							UE_CLOG(!(Data[7] > Data[6] && Data[6] > Data[5] && Data[5] > Data[4]
								&& Data[4] > Data[3] && Data[3] > Data[2] && Data[2] > Data[1]
								&& Data[1] > Data[0]), LogTemp, Error,
								TEXT("[NTMO] Neural knots are NOT monotonically increasing - the LUT "
									"would invert contrast. This indicates garbage network output."));
							// Effective-curve report (1.0.7). The knots above are what the NETWORK
							// predicted; what reaches the display is those knots after
							// NTMO_ReshapeCurve. Logging only the raw knots made "the picture is too
							// dark" impossible to tell apart from "the network predicted a dark
							// curve" without reading the shader, so print the same reference points
							// the regression is stated against, before and after the reshape.
							{
								const UNTMOSettings* Look = GetDefault<UNTMOSettings>();
								const float LogPeak = FMath::Log2(FMath::Max((float)Ctx.MaxLuminanceNits * 0.01f, 1.0e-4f));
								const float LogFloor = FMath::Log2(FMath::Max((float)Ctx.MinLuminanceNits * 0.01f, 1.0e-6f));

								auto EvalCurve = [](float X, const float* V)
								{
									const float T = FMath::Clamp((X + 10.0f) / 2.0f, 0.0f, 7.0f);
									const int32 I = FMath::Min((int32)T, 6);
									return FMath::Lerp(V[I], V[I + 1], T - (float)I);
								};

								float Raw[8], Shaped[8];
								for (int32 k = 0; k < 8; ++k) { Raw[k] = Data[k]; Shaped[k] = Data[k]; }

								const float MidOut = EvalCurve(FMath::Log2(0.18f), Raw);
								const float Width = FMath::Max(Look->MidGreyAnchorWidth, 0.25f);
								for (int32 k = 0; k < 8; ++k)
								{
									float O = Shaped[k];
									const float W = FMath::Exp(-(O - MidOut) * (O - MidOut) / (Width * Width));
									O += Look->MidGreyAnchorStops * W;
									const float S = FMath::Clamp((O - MidOut) / FMath::Max(LogPeak - MidOut, 1.0e-3f), 0.0f, 1.0f);
									O += (LogPeak - O) * Look->PeakFill * S;
									Shaped[k] = FMath::Clamp(O, LogFloor, LogPeak);
								}
								for (int32 k = 1; k < 8; ++k) { Shaped[k] = FMath::Max(Shaped[k], Shaped[k - 1]); }

								const float XMid = FMath::Log2(0.18f);
								UE_LOG(LogTemp, Warning,
									TEXT("[NTMO] Effective curve | 18%% grey %.3f -> %.3f (UE 0.180) | 100 nit %.3f -> %.3f (UE 0.723) | peak %.1f -> %.1f nit (panel %.0f)"),
									FMath::Pow(2.0f, EvalCurve(XMid, Raw)), FMath::Pow(2.0f, EvalCurve(XMid, Shaped)),
									FMath::Pow(2.0f, EvalCurve(0.0f, Raw)), FMath::Pow(2.0f, EvalCurve(0.0f, Shaped)),
									FMath::Pow(2.0f, Raw[7]) * 100.0f, FMath::Pow(2.0f, Shaped[7]) * 100.0f,
									(float)Ctx.MaxLuminanceNits);
							}
							KnotsReadback->Unlock();
							KnotsReadback.Reset();
							AsyncTask(ENamedThreads::GameThread, [] { CVarNTMODumpKnots->Set(0, ECVF_SetByCode); });
						}
						else if (!KnotsReadback.IsValid())
						{
							KnotsReadback = MakeUnique<FRHIGPUBufferReadback>(TEXT("NTMO.KnotsReadback"));
							AddEnqueueCopyPass(GraphBuilder, KnotsReadback.Get(), NeuralKnots, NTMOInput::Outputs * sizeof(float));
						}
					}

					static bool bLoggedNeuralOnce = false;
					if (!bLoggedNeuralOnce)
					{
						bLoggedNeuralOnce = true;
						UE_LOG(LogTemp, Log,
							TEXT("[NTMO] Neural inference enqueued (input %dx%dx%d float, output %d values: 8 knots + 64 local). ")
							TEXT("The LUT is now baked from the network output."),
							NTMOInput::Channels, NTMOInput::Height, NTMOInput::Width, NTMOInput::Outputs);
					}
				}
				else
				{
					static bool bLoggedEnqueueFail = false;
					if (!bLoggedEnqueueFail)
					{
						bLoggedEnqueueFail = true;
						UE_LOG(LogTemp, Error,
							TEXT("[NTMO] EnqueueRDG failed with status %d; keeping the analytic curve."),
							(int32)EnqueueStatus);
					}
				}
			}
		}

		// ---- Fallback strength set ----------------------------------------
		// With the neural path off (CurveSource=Analytic, or r.NTMO.Neural 0) there is
		// no network output, but the local operator still needs a 48-float parameter
		// set. These are the v1.0.1 hand-tuned constants expressed in the new
		// de-normalised units, so the analytic fallback keeps the same look it had.
		if (KnotsBuffer == nullptr)
		{
			float Defaults[NTMOInput::Outputs] = {};
			for (int32 i = 0; i < NTMOInput::Knots; ++i)
			{
				Defaults[i] = Curve.Knots[i];
			}
			// Analytic fallback strengths (label space, [-1,1] == +-1.5 stops):
			// base compression, coarse detail, fine detail, and local exposure. The
			// exposure value reproduces v1.0.1's shadow-opening character.
			const float BandDefaults[NTMOInput::LocalBands] = {
				0.90f / 1.5f, 0.25f / 1.5f, 0.10f / 1.5f, -0.35f / 1.5f };
			for (int32 Tile = 0; Tile < NTMOInput::LocalTiles * NTMOInput::LocalTiles; ++Tile)
			{
				for (int32 Band = 0; Band < NTMOInput::LocalBands; ++Band)
				{
					Defaults[NTMOInput::Knots + Tile * NTMOInput::LocalBands + Band] = BandDefaults[Band];
				}
			}
			KnotsBuffer = CreateStructuredBuffer(
				GraphBuilder, TEXT("NTMO.NeuralOut.Default"), sizeof(float), NTMOInput::Outputs,
				Defaults, sizeof(Defaults), ERDGInitialDataFlags::None);
		}

		// ---- Learned local Laplacian correction ---------------------------
		// Runs AFTER inference because it needs the 48 predicted strengths, and BEFORE
		// the LUT bake because it evaluates the curve itself.
		if (bLocalOperator)
		{
			FNTMOCorrectionCS::FParameters* P = GraphBuilder.AllocParameters<FNTMOCorrectionCS::FParameters>();
			P->NTMOLum0 = Lum[0];
			P->NTMOLum0Sampler = ClampSampler;
			P->NTMOLum1 = Lum[1];
			P->NTMOLum1Sampler = ClampSampler;
			P->NTMOLum2 = Lum[2];
			P->NTMOLum2Sampler = ClampSampler;
			P->NTMOLum3 = Lum[3];
			P->NTMOLum3Sampler = ClampSampler;
			P->NTMONeuralOut = GraphBuilder.CreateSRV(KnotsBuffer);
			P->NTMOStatsBuf = GraphBuilder.CreateSRV(StatsBuffer);
			P->NTMOStrengthScale = 1.5f;	// matches S_MAX in ntmo_local.py
			P->NTMODetailMix = FMath::Clamp(LocalSettings->LocalDetailMix, 0.0f, 1.0f);
			P->NTMOExposureScale = FMath::Clamp(LocalSettings->LocalExposureScale, 0.0f, 2.0f);
	P->NTMOShadowBoost = FMath::Clamp(LocalSettings->ShadowBoost, 1.0f, 8.0f);
			P->NTMOClampStops = FMath::Max(0.25f, LocalSettings->LocalGainClampStops);
			P->RWNTMOCorrection = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(CorrectionTex));

			TShaderMapRef<FNTMOCorrectionCS> Ref(LocalShaderMap);
			const TShaderRef<FNTMOCorrectionCS> Sh = Ref;
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NTMO::LocalCorrection"),
				Sh, P, FComputeShaderUtils::GetGroupCount(Sizes[0], 8));

			LocalGainTexture = CorrectionTex;
			LocalGuideTexture = Lum[0];
			LocalGainExtent = Sizes[0];
		}
	}

	// ---- Curve source, then the bake --------------------------------------
	// If the network produced a knots buffer above we use it; otherwise the CPU curve
	// is uploaded into the same buffer. Either way the shader has ONE code path: it
	// always reads the buffer.
	if (KnotsBuffer == nullptr)
	{
		// Local operator and neural path both off: upload the curve plus neutral
		// strengths so the shaders still have a legal 56-float buffer to read.
		float Defaults[NTMOInput::Outputs] = {};
		for (int32 i = 0; i < NTMOInput::Knots; ++i)
		{
			Defaults[i] = Curve.Knots[i];
		}
		KnotsBuffer = CreateStructuredBuffer(
			GraphBuilder, TEXT("NTMO.NeuralOut.Fallback"), sizeof(float), NTMOInput::Outputs,
			Defaults, sizeof(Defaults), ERDGInitialDataFlags::None);
	}

	BakeLut(KnotsBuffer, LutTexture, 0);

	// ---- Low-frequency tonal reference (1.1.10) --------------------------
	// Runs last because it needs three things produced above: this project's grading
	// parameters, the LLF reconstruction the decode consumes, and a second LUT baked with
	// Unreal's own film curve instead of the plugin's learned one -- that second LUT is
	// the reference. Only the decode path can deviate from Unreal, so there is nothing to
	// measure when the LLF blend is off.
	const UNTMOSettings* MatchSettings = GetDefault<UNTMOSettings>();
	const int32 MatchOverride = CVarNTMOMatchLevel.GetValueOnRenderThread();
	bool bMatchLevel = (MatchOverride < 0)
		? MatchSettings->bMatchUnrealTonalLevel
		: (MatchOverride != 0);
	bMatchLevel = bMatchLevel && UseLLF;

	float MatchLo = MatchSettings->MatchWindowLoStops;
	float MatchHi = MatchSettings->MatchWindowHiStops;
	float MatchStrength = MatchSettings->MatchStrength;
	float MatchHighlightBias = MatchSettings->MatchHighlightBiasStops;
	// Where the bias starts. Reference luminance, not display luminance; 0.02/0.25 keeps the
	// haze-carrying 0.01..0.03 band on the shadow side of the switch.
	float MatchBiasStart = MatchSettings->MatchBiasStartLuma;
	float MatchBiasEnd = MatchSettings->MatchBiasEndLuma;
	{
		const float LoOverride = CVarNTMOMatchLo.GetValueOnRenderThread();
		const float HiOverride = CVarNTMOMatchHi.GetValueOnRenderThread();
		const float StrengthOverride = CVarNTMOMatchStrength.GetValueOnRenderThread();
		if (LoOverride != -1000.0f) { MatchLo = LoOverride; }
		if (HiOverride != -1000.0f) { MatchHi = HiOverride; }
		if (StrengthOverride >= 0.0f) { MatchStrength = StrengthOverride; }
		const float BiasOverride = CVarNTMOMatchBias.GetValueOnRenderThread();
		if (BiasOverride != -1000.0f) { MatchHighlightBias = BiasOverride; }
		const float BiasStartOverride = CVarNTMOMatchBiasStart.GetValueOnRenderThread();
		const float BiasEndOverride = CVarNTMOMatchBiasEnd.GetValueOnRenderThread();
		if (BiasStartOverride >= 0.0f) { MatchBiasStart = BiasStartOverride; }
		if (BiasEndOverride >= 0.0f) { MatchBiasEnd = BiasEndOverride; }
	}
	// A degenerate window (Lo > Hi) would make clamp() undefined; enforce the ordering.
	if (MatchLo > MatchHi)
	{
		const float Swap = MatchLo;
		MatchLo = MatchHi;
		MatchHi = Swap;
	}

	FRDGTextureRef RatioLowTexture = SceneColor.Texture;
	FRDGTextureRef LocalExposureBaseTexture = nullptr;
	FIntPoint RatioLowExtent(1, 1);
	// Diagnostic probe: `r.NTMO.DebugReference 1` renders the reference LUT even when the
	// match itself is off, so the reference can be validated against Unreal on its own.
	const int32 DebugReference = CVarNTMODebugReference.GetValueOnRenderThread();
	const int32 Device = OutputDeviceToShaderValue(Ctx.OutputDevice);
	bMatchLevel = bMatchLevel && MatchStrength > 0.f && DebugReference == 0 && Device != 3 && Device != 4;
	const int32 RefOverride = CVarNTMOMatchRef.GetValueOnRenderThread();
	const bool bRefUnreal = (RefOverride < 0)
		? MatchSettings->bMatchAgainstUnrealCurve
		: (RefOverride != 0);
	// ---- Luminance match (1.1.59) ----------------------------------------
	// Resolved BEFORE the bake below, because it needs the same reference LUT the trim used
	// and the bake is what decides whether that LUT exists. It is the level correction now:
	// a scalar gain onto the reference's luminance, so it moves level and never colour.
	const int32 LumMatchOverride = CVarNTMOLumMatch.GetValueOnRenderThread();
	bool bLumMatch = (LumMatchOverride < 0)
		? MatchSettings->bMatchUnrealLuminance
		: (LumMatchOverride != 0);
	float LumMatchStrength = FMath::Clamp(MatchSettings->LuminanceMatchStrength, 0.0f, 1.0f);
	{
		const float StrengthOverride = CVarNTMOLumMatchStrength.GetValueOnRenderThread();
		if (StrengthOverride >= 0.0f) { LumMatchStrength = FMath::Clamp(StrengthOverride, 0.0f, 1.0f); }
	}
	float LumMatchMaxStops = FMath::Clamp(MatchSettings->LuminanceMatchMaxStops, 0.25f, 4.0f);
	{
		const float StopsOverride = CVarNTMOLumMatchMaxStops.GetValueOnRenderThread();
		if (StopsOverride > 0.0f) { LumMatchMaxStops = FMath::Clamp(StopsOverride, 0.25f, 4.0f); }
	}
	bLumMatch = bLumMatch && UseLLF && LumMatchStrength > 0.0f && DebugReference == 0;

	// 1.1.61: colour half of the same match. Kept separate from the strength because the two
	// were measured separately -- the level was already on target while the hue was 0.10 off
	// in chromaticity, so tying them together would make one of the two knobs unusable.
	float LumMatchChroma = FMath::Clamp(MatchSettings->LuminanceMatchChroma, 0.0f, 1.0f);
	{
		const float LumMatchChromaOverride = CVarNTMOLumMatchChroma.GetValueOnRenderThread();
		if (LumMatchChromaOverride >= 0.0f)
		{
			LumMatchChroma = FMath::Clamp(LumMatchChromaOverride, 0.0f, 1.0f);
		}
	}

	FRDGTextureRef ReferenceLutTexture = LutTexture;
	if (((bMatchLevel || bLumMatch) && bRefUnreal) || DebugReference == 1)
	{
		// Unreal's response, baked once per frame from the same grading parameters and the
		// curve the post process volume actually resolves to. 33^3 texels of pure maths --
		// the same cost as the plugin LUT that was just baked above.
		ReferenceLutTexture = GraphBuilder.CreateTexture(LutDesc, TEXT("NTMO.ReferenceLUT"));
		BakeLut(KnotsBuffer, ReferenceLutTexture, 1);
	}

	// The ratio pass has TWO independent consumers: the per-cell trim (bMatchLevel) and the
	// local-exposure base layer. Gating the whole pass on the trim meant that switching the
	// trim off -- which 1.1.59 does by default, because the luminance match replaced it --
	// silently disabled local exposure as well: measured as a level change of 0.002 stops
	// between r.NTMO.LocalExposure 0 and 1 on Main_Level, i.e. the switch did nothing.
	const bool bLocalExposure = CVarNTMOLocalExposure.GetValueOnRenderThread() != 0;
	if (bMatchLevel || bLocalExposure)
	{
		const FIntPoint SrcSize = SceneColor.ViewRect.Size();
		RatioLowExtent = FIntPoint(FMath::Max(1, SrcSize.X / 8), FMath::Max(1, SrcSize.Y / 8));

		FRDGTextureRef RatioTex = GraphBuilder.CreateTexture(
			FRDGTextureDesc::Create2D(RatioLowExtent, PF_FloatRGBA, FClearValueBinding::None,
				TexCreate_ShaderResource | TexCreate_UAV),
			TEXT("NTMO.RatioLow"));

		// Local exposure base layer. The ratio pass writes the per-cell log luminance it
		// already had to compute; the blur below turns that into the low-frequency field the
		// local exposure formula compresses.
		FRDGTextureRef LogLumTex = GraphBuilder.CreateTexture(
			FRDGTextureDesc::Create2D(RatioLowExtent, PF_R32_FLOAT, FClearValueBinding::None,
				TexCreate_ShaderResource | TexCreate_UAV),
			TEXT("NTMO.LocalLogLum"));
		FRDGTextureRef LogBaseTex = GraphBuilder.CreateTexture(
			FRDGTextureDesc::Create2D(RatioLowExtent, PF_R32_FLOAT, FClearValueBinding::None,
				TexCreate_ShaderResource | TexCreate_UAV),
			TEXT("NTMO.LocalLogBase"));

		// (minX, minY, sizeX, sizeY) in texture UV, exactly like AddNTMOLLF does it.
		auto RectOf = [](const FScreenPassTexture& T)
		{
			const FIntPoint E = T.Texture->Desc.Extent;
			return FVector4f(
				float(T.ViewRect.Min.X) / float(E.X),
				float(T.ViewRect.Min.Y) / float(E.Y),
				float(T.ViewRect.Width()) / float(E.X),
				float(T.ViewRect.Height()) / float(E.Y));
		};

		FNTMORatioLowCS::FParameters* RatioParams = GraphBuilder.AllocParameters<FNTMORatioLowCS::FParameters>();
		RatioParams->View = View.ViewUniformBuffer;
		RatioParams->NTMOSceneColor = SceneColor.Texture;
		RatioParams->NTMOSceneColorSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		RatioParams->NTMOSceneRect = RectOf(SceneColor);
		RatioParams->NTMOBloom = Bloom.IsValid() ? Bloom.Texture : SceneColor.Texture;
		RatioParams->NTMOBloomSampler = RatioParams->NTMOSceneColorSampler;
		RatioParams->NTMOBloomRect = Bloom.IsValid() ? RectOf(Bloom) : RatioParams->NTMOSceneRect;
		RatioParams->NTMOBloomScale = Bloom.IsValid() ? CVarNTMOBloomScale.GetValueOnRenderThread() : 0.0f;
		{
			const FLinearColor& Tint = View.FinalPostProcessSettings.SceneColorTint;
			RatioParams->NTMOSceneColorTint = FVector3f(Tint.R, Tint.G, Tint.B);
		}
		RatioParams->NTMOLut = bRefUnreal ? ReferenceLutTexture : LutTexture;
		RatioParams->NTMOLutSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		RatioParams->NTMOLutScale = (float)(LutSize - 1) / (float)LutSize;
		RatioParams->NTMOLutOffset = 0.5f / (float)LutSize;
		RatioParams->LLFImage = LLFResult;
		RatioParams->LLFImageSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		RatioParams->NTMOEyeAdaptationBuffer = GraphBuilder.CreateSRV(EyeAdaptationBuffer);
		RatioParams->NTMOApplyExposure = 1;
		RatioParams->NTMODebugRatio = CVarNTMODebugRatio.GetValueOnRenderThread();
		RatioParams->NTMOOutputPeakLinear = Ctx.bHDREnabled
			? FMath::Clamp(Ctx.MaxLuminanceNits / 100.0f, 0.01f, 100.0f)
			: 1.0f;
		RatioParams->RWNTMORatioLow = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(RatioTex));
		RatioParams->RWNTMOLogLum = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(LogLumTex));

		TShaderMapRef<FNTMORatioLowCS> RatioShader(GetGlobalShaderMap(View.GetFeatureLevel()));
		FComputeShaderUtils::AddPass(
			GraphBuilder,
			RDG_EVENT_NAME("NTMO::RatioLow(%dx%d)", RatioLowExtent.X, RatioLowExtent.Y),
			RatioShader,
			RatioParams,
			FComputeShaderUtils::GetGroupCount(RatioLowExtent, 8));

		RatioLowTexture = RatioTex;

		if (bLocalExposure)
		{
			FNTMOLogBaseCS::FParameters* BlurParams = GraphBuilder.AllocParameters<FNTMOLogBaseCS::FParameters>();
			BlurParams->NTMOLogLum = LogLumTex;
			BlurParams->NTMOLogLumSampler = TStaticSamplerState<SF_Point, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
			BlurParams->RWNTMOLogBase = GraphBuilder.CreateUAV(FRDGTextureUAVDesc(LogBaseTex));
			BlurParams->NTMOLogBaseRadius = FMath::Clamp(
				CVarNTMOLocalExposureRadius.GetValueOnRenderThread(), 0, 16);
			BlurParams->NTMOLogBaseRangeSigma = CVarNTMOLocalExposureRangeSigma.GetValueOnRenderThread();
			TShaderMapRef<FNTMOLogBaseCS> LogBaseShader(GetGlobalShaderMap(View.GetFeatureLevel()));
			FComputeShaderUtils::AddPass(
				GraphBuilder,
				RDG_EVENT_NAME("NTMO::LogBase(%dx%d)", RatioLowExtent.X, RatioLowExtent.Y),
				LogBaseShader, BlurParams,
				FComputeShaderUtils::GetGroupCount(RatioLowExtent, 8));
		}
		LocalExposureBaseTexture = bLocalExposure ? LogBaseTex : nullptr;
	}

	// ---- Final tonemap pass ----------------------------------------------

	{
		FNTMOTonemapPS::FParameters* PassParameters = GraphBuilder.AllocParameters<FNTMOTonemapPS::FParameters>();
		PassParameters->View = View.ViewUniformBuffer;
		PassParameters->NTMOEyeAdaptationBuffer = GraphBuilder.CreateSRV(EyeAdaptationBuffer);
		{
			const FLinearColor& Tint = View.FinalPostProcessSettings.SceneColorTint;
			const float TintScale = FMath::Clamp(CVarNTMOSceneTintScale.GetValueOnRenderThread(), 0.01f, 100.0f);
		PassParameters->NTMOSceneColorTint = FVector3f(Tint.R, Tint.G, Tint.B) * TintScale;
		}
		PassParameters->NTMOApplyExposure = 1;
		PassParameters->NTMOExposureScale = FMath::Clamp(CVarNTMOExposureScale.GetValueOnRenderThread(), 0.01f, 100.0f);
		PassParameters->NTMOOutputOffset = FMath::Clamp(CVarNTMOOutputOffset.GetValueOnRenderThread(), 0.0f, 0.5f);
		PassParameters->NTMOInputOffset = FMath::Clamp(CVarNTMOInputOffset.GetValueOnRenderThread(), 0.0f, 0.01f);
		// Unreal's local exposure. The engine's enable test is "any contrast scale differs
		// from 1", which this project satisfies in DefaultEngine.ini, so leaving this out is
		// a real level error on every map in it -- measured at +0.41 stops on Main_Level.
		{
			const bool bLE = (CVarNTMOLocalExposure.GetValueOnRenderThread() != 0)
				&& LocalExposureBaseTexture != nullptr;
			PassParameters->NTMOLocalExposureEnabled = bLE ? 1 : 0;
			PassParameters->NTMOLocalExposureSelfCentred =
				FMath::Clamp(CVarNTMOLocalExposureSelfCentred.GetValueOnRenderThread(), 0, 2);
			// PostProcessLocalExposure.cpp:199 -the engine folds this into its pivot. The
			// division by the exposure-compensation terms at :204 is left out; it is 1 unless
			// an exposure-compensation curve is in use, which this project does not set.
			PassParameters->NTMOLocalExposureStrength = FMath::Clamp(
				CVarNTMOLocalExposureStrength.GetValueOnRenderThread(), -3.0f, 3.0f);
			PassParameters->NTMOLocalExposureMGCompensation = FMath::Pow(2.0f, FMath::Clamp(
				View.FinalPostProcessSettings.LocalExposureMiddleGreyBias, -8.0f, 8.0f));
			{
				// 1.1.74: the four threshold terms, read from the same settings struct the engine
				// reads them from (PostProcessLocalExposure.cpp:246-249). They were missing from
				// the plugin's copy of CalculateLogLocalExposure, and they are what makes the
				// stage scene-adaptive instead of a fixed redistribution.
				const FPostProcessSettings& LESettings = View.FinalPostProcessSettings;
				PassParameters->NTMOLocalExposureHighlightThreshold =
					FMath::Max(LESettings.LocalExposureHighlightThreshold, 0.0f);
				PassParameters->NTMOLocalExposureHighlightThresholdStrength =
					FMath::Clamp(LESettings.LocalExposureHighlightThresholdStrength, 0.0f, 0.999f);
				PassParameters->NTMOLocalExposureShadowThreshold =
					FMath::Max(LESettings.LocalExposureShadowThreshold, 0.0f);
				PassParameters->NTMOLocalExposureShadowThresholdStrength =
					FMath::Clamp(LESettings.LocalExposureShadowThresholdStrength, 0.0f, 0.999f);
				PassParameters->NTMOLocalExposureDetailStrength =
					FMath::Max(LESettings.LocalExposureDetailStrength, 0.0f);
			}
			PassParameters->NTMOLocalExposureBase = bLE
				? LocalExposureBaseTexture : SceneColor.Texture;
			PassParameters->NTMOLocalExposureBaseSampler =
				TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
			PassParameters->NTMOLocalExposureHighlightScale =
				FMath::Clamp(View.FinalPostProcessSettings.LocalExposureHighlightContrastScale, 0.0f, 2.0f);
			PassParameters->NTMOLocalExposureShadowScale =
				FMath::Clamp(View.FinalPostProcessSettings.LocalExposureShadowContrastScale, 0.0f, 2.0f);
			PassParameters->NTMOLocalExposureMiddleGrey =
				FMath::Log2(0.18f * FMath::Pow(2.0f, View.FinalPostProcessSettings.AutoExposureBias))
				+ CVarNTMOLocalExposureMGOffset.GetValueOnRenderThread();
		}
		PassParameters->NTMOSceneColor = SceneColor.Texture;
		PassParameters->NTMOSceneColorSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		PassParameters->NTMOBloom = Bloom.IsValid() ? Bloom.Texture : SceneColor.Texture;
		PassParameters->NTMOBloomSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		PassParameters->NTMOLut = LutTexture;
		PassParameters->NTMOLutSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		// Bilinear on purpose now: the correction is a smooth log2 field produced from a
		// 4x4 learned parameter map, so there is no high-contrast ratio to protect and
		// bilinear upsampling is exactly right. This replaces the 8-tap bilateral
		// upsample the previous version needed for its gain map.
		PassParameters->NTMOLocalCorrection = LocalGainTexture;
		PassParameters->NTMOLocalCorrectionSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		PassParameters->NTMOLocalEnabled = bLocalOperator && !UseLLF ? 1 : 0;
		PassParameters->LLFImage=LLFResult;
		const FIntRect R=Output.ViewRect;
		PassParameters->LLFRect=FVector4f(R.Min.X,R.Min.Y,1.f/R.Width(),1.f/R.Height());
		PassParameters->LLFMix=UseLLF?FMath::Clamp(Ctx.Intensity,0.f,1.f):0.f;
		PassParameters->NTMOLutSize = (float)LutSize;
		PassParameters->NTMOLutScale = (float)(LutSize - 1) / (float)LutSize;
		PassParameters->NTMOLutOffset = 0.5f / (float)LutSize;
		PassParameters->NTMOBloomScale = Bloom.IsValid() ? CVarNTMOBloomScale.GetValueOnRenderThread() : 0.0f;
		PassParameters->NTMOOutputDevice = OutputDeviceToShaderValue(Ctx.OutputDevice);
		PassParameters->NTMOGamma = 1.0f / FMath::Max(CVarNTMOGamma.GetValueOnRenderThread(), 1.0f);
		PassParameters->NTMOOutputPeakLinear = Ctx.bHDREnabled
			? FMath::Clamp(Ctx.MaxLuminanceNits / 100.0f, 0.01f, 100.0f)
			: 1.0f;
		// Only meaningful on the SDR decode path; the HDR branch has no such deviation
		// (it applies the network's own stop offset before the encode instead).
		const int32 ShaderOutputDevice = OutputDeviceToShaderValue(Ctx.OutputDevice);
		const bool bRatioApplied = bMatchLevel
			&& (ShaderOutputDevice != 3) && (ShaderOutputDevice != 4);
		PassParameters->NTMORatioLow = RatioLowTexture;
		PassParameters->NTMORatioLowSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		PassParameters->NTMORatioLowEnabled = (bRatioApplied && MatchStrength > 0.0f) ? 1 : 0;
		PassParameters->NTMORatioLo = MatchLo;
		PassParameters->NTMORatioHi = MatchHi;
		PassParameters->NTMORatioStrength = FMath::Clamp(MatchStrength, 0.0f, 1.0f);
		PassParameters->NTMOMatchHighlightBias = MatchHighlightBias;
		PassParameters->NTMOMatchBiasStart = MatchBiasStart;
		PassParameters->NTMOMatchBiasEnd = MatchBiasEnd;

		// ---- Illumination map (1.1.12) -------------------------------------
		// Built by AddSceneLightMap() earlier this frame from GBufferC and the lit scene
		// colour. When it is missing (forward shading, mobile, a view that arrived after
		// the pre-post-process hook) the shader falls back to the luminance-only ramp, so
		// this is an improvement path and never a hard dependency.
		const FRDGTextureRef LightMapTexture = FindLightMap(GraphBuilder, View);
		PassParameters->NTMOLightMap = LightMapTexture != nullptr ? LightMapTexture : SceneColor.Texture;
		PassParameters->NTMOLightMapSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		PassParameters->NTMOLightMapEnabled = LightMapTexture != nullptr ? 1 : 0;
		PassParameters->NTMOMatchGuardDarkLo = FMath::Max(MatchSettings->MatchGuardDarkLo, 0.0f);
		PassParameters->NTMOMatchGuardDarkHi = FMath::Max(MatchSettings->MatchGuardDarkHi,
			PassParameters->NTMOMatchGuardDarkLo + 1.0e-5f);
		// The guard was added when the reference itself was 0.8 stops dark in the shadows, to
		// stop the trim from chasing it. Now that the reference is measured to match Unreal,
		// this decides whether the guard still earns its place: 1 = trim acts everywhere,
		// 0 = trim never acts, -1 = the shipped behaviour.
		PassParameters->NTMOTrimGuard = FMath::Clamp(CVarNTMOTrimGuard.GetValueOnRenderThread(),
			-1.0f, 1.0f);
		PassParameters->NTMOTrimChroma = (CVarNTMOTrimChroma.GetValueOnRenderThread() != 0) ? 1 : 0;
		// The decode path can only be measured against a reference that came from Unreal's
		// own film curve; with the plugin's LUT as the reference the correction would pull
		// the decode onto a curve it already half agrees with.
		PassParameters->NTMOLumMatchEnabled =
			(bLumMatch && ReferenceLutTexture != LutTexture) ? 1 : 0;
		PassParameters->NTMOLumMatchStrength = LumMatchStrength;
		PassParameters->NTMOLumMatchDarkLo = FMath::Max(MatchSettings->LuminanceMatchDarkLo, 0.0f);
		PassParameters->NTMOLumMatchDarkHi = FMath::Max(MatchSettings->LuminanceMatchDarkHi,
			PassParameters->NTMOLumMatchDarkLo + 1.0e-6f);
		PassParameters->NTMOLumMatchMaxStops = LumMatchMaxStops;
		PassParameters->NTMOLumMatchChroma = LumMatchChroma;
		PassParameters->NTMODebugLightMap = LightMapTexture != nullptr
			? CVarNTMODebugLightMap.GetValueOnRenderThread() : 0;
		PassParameters->NTMODebugView = CVarNTMODebugView.GetValueOnRenderThread();
		// Unreal's vignette, which the plugin assumed away until 1.1.27.
		{
			const float VigOverride = CVarNTMOVignette.GetValueOnRenderThread();
			PassParameters->NTMOVignetteIntensity = (VigOverride >= 0.0f)
				? VigOverride : FMath::Max(View.FinalPostProcessSettings.VignetteIntensity, 0.0f);
			const FIntRect VR = View.UnscaledViewRect;
			PassParameters->NTMOVignetteAspect = (VR.Width() > 0)
				? (float)VR.Height() / (float)VR.Width() : 1.0f;
		}
		{
			const float ChromaOverride = CVarNTMODecodeChroma.GetValueOnRenderThread();
			PassParameters->NTMOChromaAmount = FMath::Clamp(
				(ChromaOverride >= 0.0f) ? ChromaOverride : MatchSettings->DecodeChromaCompensation,
				0.0f, 1.0f);
		}
		PassParameters->NTMOEncodeExponent = FMath::Max(CVarNTMOEncodeExponent.GetValueOnRenderThread(), 0.0f);

		// ---- Near-black residual pull (1.1.13) -----------------------------
		// The reference LUT is only a reference when it was actually baked from Unreal's film
		// curve; falling back to the plugin's own LUT would pull the decode onto a curve it
		// already disagrees with, so the pull is disabled in that case.
		{
			const bool bReferenceBaked = ReferenceLutTexture != LutTexture;
			PassParameters->NTMOLutReference = bReferenceBaked ? ReferenceLutTexture : LutTexture;
			PassParameters->NTMOLutReferenceEnabled =
				(bRatioApplied && bReferenceBaked && DebugReference == 0) ? 1 : 0;
			const float PullLo = FMath::Max(CVarNTMOPullLo.GetValueOnRenderThread(), 0.0f);
			const float PullHi = FMath::Max(CVarNTMOPullHi.GetValueOnRenderThread(), PullLo + 1.0e-5f);
			const float PullOutLo = FMath::Max(CVarNTMOPullOutLo.GetValueOnRenderThread(), PullHi);
			const float PullOutHi = FMath::Max(CVarNTMOPullOutHi.GetValueOnRenderThread(), PullOutLo + 1.0e-5f);
			PassParameters->NTMOPullLo = PullLo;
			PassParameters->NTMOPullHi = PullHi;
			PassParameters->NTMOPullOutLo = PullOutLo;
			PassParameters->NTMOPullOutHi = PullOutHi;
			PassParameters->NTMOPullStrength = FMath::Clamp(CVarNTMOPull.GetValueOnRenderThread(), 0.0f, 1.0f);
			PassParameters->NTMOPullLiftMaxStops = FMath::Clamp(
				CVarNTMOPullLift.GetValueOnRenderThread(), 0.0f, 3.0f);
			PassParameters->NTMOPullMaxStops = FMath::Clamp(
				CVarNTMOPullMaxStops.GetValueOnRenderThread(), 0.0f, 3.0f);
		{
			static bool bLoggedState = false;
			if (!bLoggedState)
			{
				bLoggedState = true;
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] STATE outdev=%d match=%d ratio=%d refEnabled=%d exact=%d refContrast=%.2f pull=%.2f strength=%.2f window=[%.2f,%.2f] lumMatch=%d/%.2f/%.2f"),
					ShaderOutputDevice, bMatchLevel ? 1 : 0, bRatioApplied ? 1 : 0,
					(int32)PassParameters->NTMOLutReferenceEnabled,
					ResolvedExactRef,
					ResolvedRefContrast,
					PassParameters->NTMOPullStrength,
					PassParameters->NTMORatioStrength,
					PassParameters->NTMORatioLo, PassParameters->NTMORatioHi,
					(int32)PassParameters->NTMOLumMatchEnabled,
					PassParameters->NTMOLumMatchStrength,
					PassParameters->NTMOLumMatchMaxStops);
			}
		}
		}

		// Diagnostic override, see r.NTMO.DebugReference. Both values bypass the decode, so
		// the capture is the LUT itself and the comparison against Unreal is exact.
		if (DebugReference != 0)
		{
			PassParameters->NTMOLut = (DebugReference == 1) ? ReferenceLutTexture : LutTexture;
			PassParameters->LLFMix = 0.0f;
			PassParameters->NTMORatioLowEnabled = 0;
		}

		PassParameters->RenderTargets[0] = FRenderTargetBinding(Output.Texture, Output.LoadAction);

		const FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(View.GetFeatureLevel());
		TShaderMapRef<FNTMOTonemapPS> PixelShaderRef(ShaderMap);
		const TShaderRef<FNTMOTonemapPS> PixelShader = PixelShaderRef;

		{
			static bool bLoggedPS = false;
			if (!bLoggedPS)
			{
				bLoggedPS = true;
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] Tonemap PS diagnostic: refValid=%d rhiShader=%d shaderMap=%d featureLevel=%d"),
					PixelShader.IsValid() ? 1 : 0,
					(PixelShader.IsValid() && PixelShader.GetPixelShader() != nullptr) ? 1 : 0,
					ShaderMap != nullptr ? 1 : 0,
					(int32)View.GetFeatureLevel());
			}
		}

		// AddDrawScreenPass, not FPixelShaderUtils::AddFullscreenPass.
		//
		// With AddFullscreenPass every draw died at D3D12 PSO creation
		// ("Failed to create graphics PSO ... Pixel: <unknown>", which UE escalates to
		// the misleading "Shader compilation failures are Fatal"), even though the
		// diagnostic proved the RHI pixel shader existed and the shader map was valid.
		// AddDrawScreenPass is what Unreal's own post process passes use; it sets up the
		// screen pass viewports, vertex shader and pipeline state through the same path
		// the engine's tonemapper takes.
		//
		// 1.1.21: one-shot dump of the BRANCH FLAGS, because the image changed by 8.6x in
		// the shadows (r.NTMO.Neural 1 vs 0, Lvl_ThirdPerson) while the logged global knot
		// table was IDENTICAL in both runs. Whatever decides those shadows is therefore not
		// the global curve -- it is one of the switches below, and guessing which one has
		// already cost several rounds.
		{
			static int32 PathsCounter = 0;
			++PathsCounter;
			if (PathsCounter == 1 || (PathsCounter % 300) == 0)
			{
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] PATHS #%d llf=%d local=%d llfMix=%.2f localEnabled=%d lutRef=%d lightMap=%d ratioLow=%d neural=%d | pull win [%.5f,%.5f]>>[%.5f,%.5f] s=%.2f lift=%.2f | trim win [%.3f,%.3f] s=%.2f"),
					PathsCounter,
					UseLLF ? 1 : 0, bLocalOperator ? 1 : 0, PassParameters->LLFMix,
					PassParameters->NTMOLocalEnabled, PassParameters->NTMOLutReferenceEnabled,
					PassParameters->NTMOLightMapEnabled, PassParameters->NTMORatioLowEnabled,
					CVarNTMONeuralOverride.GetValueOnRenderThread(),
					PassParameters->NTMOPullLo, PassParameters->NTMOPullHi,
					PassParameters->NTMOPullOutLo, PassParameters->NTMOPullOutHi,
					PassParameters->NTMOPullStrength, PassParameters->NTMOPullLiftMaxStops,
					PassParameters->NTMORatioLo, PassParameters->NTMORatioHi,
					PassParameters->NTMORatioStrength);
				// The curve's inputs, in numbers. Every one of these has been guessed at
				// from a screenshot at least once: the exposure pair because "the plugin is
				// darker" is indistinguishable from "the plugin's exposure is smaller", and
				// the film parameters because the reference LUT is only a reference if it
				// is the same curve Unreal ran.
				const FPostProcessSettings& DbgPP = View.FinalPostProcessSettings;
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] CURVE #%d eyeAdapt=%.5f (shader multiplies it by View.OneOverPreExposure) | film slope=%.4f toe=%.4f shoulder=%.4f black=%.4f white=%.4f curveAmount=%.3f"),
					PathsCounter,
					View.GetLastEyeAdaptationExposure(),
					DbgPP.FilmSlope, DbgPP.FilmToe, DbgPP.FilmShoulder,
					DbgPP.FilmBlackClip, DbgPP.FilmWhiteClip, DbgPP.ToneCurveAmount);
				// Filmic vs Standard ACES decides which curve Unreal bakes into its LUT.
				// The plugin's reference is always FilmToneMap, so if this says ACES the
				// reference is not merely mis-tuned -- it is a different function.
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] CURVE #%d tonemappingMethod=%d (0 filmic, 1 standard ACES) | blueCorrection=%.3f expandGamut=%.3f saturation=%.3f"),
					PathsCounter, (int32)DbgPP.TonemappingMethod,
					DbgPP.BlueCorrection, DbgPP.ExpandGamut, DbgPP.ColorSaturation.X);
				// The exposure *settings*, resolved: without these there is no way to tell
				// "the plugin's exposure is wrong" from "the test's exposure was not pinned".
				// Manual exposure is a constant of the settings alone, so once the method is
				// 3 and min == max it is computable and reproducible across processes.
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] EXPOSURE #%d method=%d (0 hist,1 basic,2 manual) min=%.5f max=%.5f bias=%.3f"),
					PathsCounter, (int32)DbgPP.AutoExposureMethod,
					DbgPP.AutoExposureMinBrightness, DbgPP.AutoExposureMaxBrightness,
					DbgPP.AutoExposureBias);
				// Local exposure is the one input to Unreal's tonemapper the plugin cannot
				// reproduce: it multiplies the scene by a per-pixel factor derived from a
				// bilateral grid, and it is enabled per view, not per project -- so it can be
				// on for one map and off for another with no asset difference at all.
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] LOCALEXPOSURE #%d override=%d method=%d highlight=%.2f shadow=%.2f detail=%.2f | sceneColorTint=(%.3f,%.3f,%.3f)"),
					PathsCounter, DbgPP.bOverride_LocalExposureMethod ? 1 : 0,
					(int32)DbgPP.LocalExposureMethod,
					DbgPP.LocalExposureHighlightContrastScale,
					DbgPP.LocalExposureShadowContrastScale,
					DbgPP.LocalExposureDetailStrength,
					DbgPP.SceneColorTint.R, DbgPP.SceneColorTint.G, DbgPP.SceneColorTint.B);
				// The one transfer the engine applies to the tone curve's own output:
				//   PostProcessCombineLUTs.usf:305   FilmColor = pow(FilmColorNoGamma, InverseGamma.y)
				//   PostProcessTonemap.cpp:281       InverseGamma.y = 2.2 / RenderTarget->GetDisplayGamma()
				// If this is 1.0 the plugin's "curve then sRGB" is right; if it is not, the
				// engine raises the curve to a power before encoding, and the plugin has been
				// missing that step since the beginning. Measured behaviour says the engine's
				// output equals the plugin's reference raised to about 0.86.
				const float DisplayGamma = (View.Family && View.Family->RenderTarget)
					? View.Family->RenderTarget->GetDisplayGamma() : -1.0f;
				UE_LOG(LogTemp, Warning,
					TEXT("[NTMO] TRANSFER #%d displayGamma=%.4f -> engine's InverseGamma.y = %.4f (1.0 means no power step)"),
					PathsCounter, DisplayGamma,
					DisplayGamma > 0.0f ? 2.2f / DisplayGamma : -1.0f);
			}
		}
		AddDrawScreenPass(
			GraphBuilder,
			RDG_EVENT_NAME("NTMO::Tonemap"),
			View,
			FScreenPassTextureViewport(Output),
			FScreenPassTextureViewport(SceneColor),
			PixelShader,
			PassParameters);
	}

	return FScreenPassTexture(Output);
}





















