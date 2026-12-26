use std::time::Duration;

/// What to ask about a picture. The picture comes right after the instructions.
#[cfg_attr(not(target_os = "macos"), expect(dead_code))]
pub struct Question<'a> {
    pub after_picture: &'a str,
    /// The model continues from here
    pub answer_start: &'a str,
    pub max_answer_tokens: usize,
    /// Returns what has to follow the unfinished answer, so that the model does not have to write it
    pub certain_text: Option<fn(&str) -> &'static str>,
}

pub struct Answer {
    /// What follows the start of the answer
    pub text: String,
    pub look: Duration,
    pub read: Duration,
    pub write: Duration,
}
