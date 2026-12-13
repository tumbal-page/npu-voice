#[cfg(feature = "android")]
mod android;
pub mod model;
pub mod vad;

const REFERENCE_STAGES: &[&str] = &[
    "Separate vocals",
    "Detect voice",
    "Draft with STT",
    "Align reference lyrics",
    "Validate lyrics",
    "Write subtitle",
];

const AUTOMATIC_STAGES: &[&str] = &[
    "Separate vocals",
    "Detect voice",
    "Transcribe with STT",
    "Align transcript",
    "Write subtitle",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelinePlan {
    pub uses_reference_lyrics: bool,
    pub stages: &'static [&'static str],
}

pub fn plan(uses_reference_lyrics: bool) -> PipelinePlan {
    let stages = if uses_reference_lyrics {
        REFERENCE_STAGES
    } else {
        AUTOMATIC_STAGES
    };

    PipelinePlan {
        uses_reference_lyrics,
        stages,
    }
}

pub fn summary() -> String {
    format!(
        "Rust core ready\n\nWith reference lyrics:\n{}\n\nWithout reference lyrics:\n{}",
        REFERENCE_STAGES.join(" → "),
        AUTOMATIC_STAGES.join(" → ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_lyrics_are_aligned_and_validated() {
        let plan = plan(true);

        assert!(plan.uses_reference_lyrics);
        assert!(plan.stages.contains(&"Align reference lyrics"));
        assert!(plan.stages.contains(&"Validate lyrics"));
        assert!(plan.stages.contains(&"Draft with STT"));
    }

    #[test]
    fn missing_reference_lyrics_use_full_transcription() {
        let plan = plan(false);

        assert!(!plan.uses_reference_lyrics);
        assert!(plan.stages.contains(&"Transcribe with STT"));
        assert!(plan.stages.contains(&"Align transcript"));
        assert!(!plan.stages.contains(&"Validate lyrics"));
    }
}
