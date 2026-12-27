//! What each Graphics option of the app writes (the `DM_UE_*` options of the game's profile).

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Type {
    Int,
    Float,
}

impl Type {
    /// The variable's 32 bits for a value.
    pub fn word(self, v: f32) -> u32 {
        match self {
            Type::Int => v as i32 as u32,
            Type::Float => v.to_bits(),
        }
    }

    pub fn show(self, word: u32) -> String {
        match self {
            Type::Int => (word as i32).to_string(),
            Type::Float => f32::from_bits(word).to_string(),
        }
    }
}

use Type::{Float, Int};

pub const CVARS: [(&str, Type); 21] = [
    ("r.Shadow.MaxResolution", Int),
    ("r.Shadow.MaxCSMResolution", Int),
    ("r.Shadow.CSM.MaxCascades", Int),
    ("r.Shadow.DistanceScale", Float),
    ("r.Streaming.MipBias", Float),
    ("r.MipMapLODBias", Float),
    ("r.MaxAnisotropy", Int),
    ("r.SSR.Quality", Int),
    ("r.DepthOfFieldQuality", Int),
    ("r.MotionBlurQuality", Int),
    ("r.AmbientOcclusionLevels", Int),
    ("r.SSS.Quality", Int),
    ("r.LightFunctionQuality", Int),
    ("r.EyeAdaptationQuality", Int),
    ("r.ViewDistanceScale", Float),
    ("r.StaticMeshLODDistanceScale", Float),
    ("r.DynamicRes.OperationMode", Int),
    ("r.DynamicRes.MinScreenPercentage", Float),
    ("r.DynamicRes.MaxScreenPercentage", Float),
    ("r.TemporalAA.Upsampling", Int),
    ("r.Upscale.Quality", Int),
];

const SHADOW_RES: usize = 0;
const CSM_RES: usize = 1;
const CASCADES: usize = 2;
const MIP_BIAS: usize = 4;
const LOD_BIAS: usize = 5;
const ANISOTROPY: usize = 6;
const SSR: usize = 7;
const DOF: usize = 8;
const MOTION_BLUR: usize = 9;
const AO: usize = 10;
const SSS: usize = 11;
const EYE: usize = 13;
const VIEW_DISTANCE: usize = 14;
const LOD_DISTANCE: usize = 15;
const DYNRES_MIN: usize = 17;
const DYNRES_MAX: usize = 18;
const TAA_UPSAMPLING: usize = 19;

/// The option and the variables it holds. A later option wins over an earlier one.
pub const PRESETS: [(&str, &[(usize, f32)]); 15] = [
    ("DM_UE_SHADOW_MED", &[(SHADOW_RES, 1024.0), (CSM_RES, 1024.0)]),
    ("DM_UE_SHADOW_LOW", &[(SHADOW_RES, 512.0), (CSM_RES, 512.0), (CASCADES, 2.0)]),
    ("DM_UE_TEX_LOW", &[(MIP_BIAS, 1.0), (ANISOTROPY, 4.0)]),
    ("DM_UE_TEX_LOWEST", &[(MIP_BIAS, 2.0), (ANISOTROPY, 1.0), (LOD_BIAS, 1.0)]),
    ("DM_UE_FX_REDUCED", &[(SSR, 0.0), (DOF, 0.0), (MOTION_BLUR, 0.0)]),
    ("DM_UE_FX_MINIMAL", &[(SSR, 0.0), (DOF, 0.0), (MOTION_BLUR, 0.0), (AO, 0.0), (SSS, 0.0), (EYE, 0.0)]),
    ("DM_UE_DIST_SHORT", &[(VIEW_DISTANCE, 0.8), (LOD_DISTANCE, 1.5)]),
    ("DM_UE_DIST_SHORTEST", &[(VIEW_DISTANCE, 0.5), (LOD_DISTANCE, 3.0)]),
    // GSR 2 and FSR 3.1 run in the place of the engine's TAA pass that upscales (the graphics layer reads
    // these two as well). They make an image of one size bigger and start over when it changes, so the
    // game's dynamic resolution (down to 65 % on a slow GPU) is held at 100 unless a size below is chosen.
    ("DM_UE_GSR2", &[(TAA_UPSAMPLING, 1.0), (DYNRES_MIN, 100.0), (DYNRES_MAX, 100.0)]),
    ("DM_UE_FSR3", &[(TAA_UPSAMPLING, 1.0), (DYNRES_MIN, 100.0), (DYNRES_MAX, 100.0)]),
    // the scene's size: Unreal's dynamic resolution, which the game runs always, held at one percentage.
    // (r.ScreenPercentage has no effect in this game.)
    ("DM_UE_RES_HIGH", &[(DYNRES_MIN, 85.0), (DYNRES_MAX, 85.0)]),
    ("DM_UE_RES_MED", &[(DYNRES_MIN, 75.0), (DYNRES_MAX, 75.0)]),
    ("DM_UE_RES_LOW", &[(DYNRES_MIN, 67.0), (DYNRES_MAX, 67.0)]),
    ("DM_UE_RES_LOWEST", &[(DYNRES_MIN, 50.0), (DYNRES_MAX, 50.0)]),
    // the engine's temporal upsampling, so its TAA pass upscales
    ("DM_UE_TAA_UP", &[(TAA_UPSAMPLING, 1.0)]),
];

/// The value wanted per variable, and a bit per option that is on.
pub fn wanted(on: impl Fn(&str) -> bool) -> ([Option<f32>; CVARS.len()], u32) {
    let mut want = [None; CVARS.len()];
    let mut bits = 0;
    for (k, (option, sets)) in PRESETS.iter().enumerate() {
        if on(option) {
            bits |= 1 << k;
            for &(i, v) in *sets {
                want[i] = Some(v);
            }
        }
    }
    (want, bits)
}

/// What the host remembers of one variable.
#[derive(Clone, Copy, Default)]
pub struct Saved {
    /// What the game had when the host first wrote it.
    pub original: Option<u32>,
    pub applied: bool,
}

impl Saved {
    /// The word to hold copy `c` at: the option's, or with it off the original; None when there is nothing
    /// to hold.
    pub fn word_for(&mut self, target: Option<u32>, c: usize, current: u32) -> Option<u32> {
        match target {
            Some(t) => {
                // taken again each time the option comes on: the game may have changed it since
                if self.original.is_none() || (!self.applied && c == 0) {
                    self.original = Some(current);
                }
                Some(t)
            }
            None => self.original,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_option_of_the_profile_has_a_preset() {
        let options = [
            "SHADOW_MED", "SHADOW_LOW", "TEX_LOW", "TEX_LOWEST", "FX_REDUCED", "FX_MINIMAL", "DIST_SHORT", "DIST_SHORTEST",
            "RES_HIGH", "RES_MED", "RES_LOW", "RES_LOWEST", "TAA_UP", "GSR2",
        ];
        for o in options {
            let (want, bits) = wanted(|n| n == format!("DM_UE_{o}"));
            assert_eq!(bits.count_ones(), 1, "{o}");
            assert!(want.iter().any(Option::is_some));
        }
        assert_eq!(wanted(|_| false), ([None; 21], 0));
    }

    /// Issue 16: at 100 % the game went down to 65 % by itself, which GSR 2 and FSR 3.1 do not follow.
    #[test]
    fn the_host_s_upscalers_hold_the_scene_s_size() {
        for up in ["DM_UE_GSR2", "DM_UE_FSR3"] {
            let (want, _) = wanted(|n| n == up);
            assert_eq!((want[DYNRES_MIN], want[DYNRES_MAX], want[TAA_UPSAMPLING]), (Some(100.0), Some(100.0), Some(1.0)));
            // a chosen size wins
            let (want, _) = wanted(|n| n == up || n == "DM_UE_RES_LOW");
            assert_eq!((want[DYNRES_MIN], want[DYNRES_MAX]), (Some(67.0), Some(67.0)));
        }
        // the engine's own upscaling follows the size: left to the game
        assert_eq!(wanted(|n| n == "DM_UE_TAA_UP").0[DYNRES_MIN], None);
    }

    #[test]
    fn indices_name_what_they_say() {
        assert_eq!(CVARS[CASCADES].0, "r.Shadow.CSM.MaxCascades");
        assert_eq!(CVARS[EYE].0, "r.EyeAdaptationQuality");
        assert_eq!(CVARS[DYNRES_MAX].0, "r.DynamicRes.MaxScreenPercentage");
        assert_eq!(CVARS[TAA_UPSAMPLING].0, "r.TemporalAA.Upsampling");
    }

    #[test]
    fn originals_come_back() {
        let mut s = Saved::default();
        assert_eq!(s.word_for(None, 0, 7), None);
        assert_eq!(s.word_for(Some(1), 0, 2048), Some(1));
        assert_eq!(s.word_for(Some(1), 1, 2048), Some(1));
        s.applied = true;
        // the game wrote its own again: written over, the original kept
        assert_eq!(s.word_for(Some(1), 0, 4096), Some(1));
        assert_eq!(s.word_for(None, 0, 1), Some(2048));
        s.applied = false;
        assert_eq!(s.word_for(Some(1), 0, 4096), Some(1));
        assert_eq!(s.original, Some(4096));
    }
}
