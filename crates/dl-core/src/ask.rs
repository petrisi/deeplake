//! `ask` tool: questions to the owner, answered in the UI.

use dl_provider::ToolDef;
use futures::future::BoxFuture;
use serde_json::{Value, json};

pub const MAX_QUESTIONS: usize = 4;
pub const MAX_OPTIONS: usize = 6;
pub const MAX_HEADER: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Single,
    Multi,
    Confirm,
    Text,
    Number,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub label: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub id: String,
    pub header: String,
    pub question: String,
    pub kind: Kind,
    /// Single/multi: the agent's options ("Other" is added by the UI). Confirm: Yes, No.
    pub options: Vec<Choice>,
    /// Labels the agent recommends (single: one; multi: several; confirm: Yes or No).
    pub recommended: Vec<String>,
    pub why: String,
    /// Text/number: prefilled value.
    pub default: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub unit: String,
}

impl Question {
    pub fn is_recommended(&self, label: &str) -> bool {
        self.recommended.iter().any(|r| r == label)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    /// Option labels picked (single/multi/confirm).
    Chosen(Vec<String>),
    /// "Other" with the owner's text (single/multi).
    Other(String),
    Text(String),
    Number(f64),
    Skipped,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub value: Reply,
    pub note: String,
}

/// Questions waiting for the owner (shown by the UI).
pub struct QuestionRequest {
    pub agent: String,
    pub questions: Vec<Question>,
    /// One answer per question, in order.
    pub respond: tokio::sync::oneshot::Sender<Vec<Answer>>,
}

pub fn definition() -> ToolDef {
    ToolDef {
        name: "ask".into(),
        description: "Ask the owner 1-4 questions in one form and wait for the answers. Use it when a decision is the \
             owner's and the answer changes what you do: requirements with different outcomes, scope, trade-offs, \
             how something will be used, anything costly or irreversible. Ask early and batch related questions. \
             Do not ask what you can find out yourself or what has a sensible default (decide, and state the \
             assumption). Give `recommended` when you have a recommendation, with a one-line `why`. The owner can \
             always answer \"Other\" with free text, add a note, or skip a question (then decide yourself)."
            .into(),
        parameters: json!({
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array", "minItems": 1, "maxItems": MAX_QUESTIONS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "description": "Short key echoed in the answer (default q1, q2, ...)."},
                            "header": {"type": "string", "description": "Label of at most 16 characters, e.g. \"Material\"."},
                            "question": {"type": "string", "description": "The full question, ending with '?'. Self-contained."},
                            "type": {"type": "string", "enum": ["single", "multi", "confirm", "text", "number"],
                                     "description": "single: pick one option; multi: pick any; confirm: yes/no; text: free answer; number: a value."},
                            "options": {"type": "array", "minItems": 2, "maxItems": MAX_OPTIONS,
                                        "description": "single/multi only: 2-6 distinct options. Do not add an 'Other' option; it is always added.",
                                        "items": {"type": "object", "properties": {
                                            "label": {"type": "string", "description": "1-5 words."},
                                            "description": {"type": "string", "description": "What choosing it means (trade-offs)."}},
                                            "required": ["label"]}},
                            "recommended": {"description": "Your recommendation: an option label (multi: a list of labels; confirm: \"yes\" or \"no\").",
                                            "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                            "why": {"type": "string", "description": "One line: why you recommend it."},
                            "default": {"description": "text/number: prefilled value.", "anyOf": [{"type": "string"}, {"type": "number"}]},
                            "min": {"type": "number"}, "max": {"type": "number"},
                            "unit": {"type": "string", "description": "number: unit shown next to the field, e.g. mm."}
                        },
                        "required": ["question", "type"]
                    }
                }
            },
            "required": ["questions"]
        }),
    }
}

fn s(v: &Value) -> String {
    match v {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        _ => String::new(),
    }
}

/// Parse and check the tool arguments.
pub fn parse(arguments: &str) -> Result<Vec<Question>, String> {
    let a: Value = serde_json::from_str(arguments).map_err(|e| format!("arguments are not JSON: {e}"))?;
    let qs = a["questions"].as_array().ok_or("`questions` must be a list of 1-4 questions")?;
    if qs.is_empty() || qs.len() > MAX_QUESTIONS {
        return Err(format!("ask 1-{MAX_QUESTIONS} questions per call (got {}); ask the rest after these answers", qs.len()));
    }
    let mut out: Vec<Question> = Vec::new();
    for (i, q) in qs.iter().enumerate() {
        let n = i + 1;
        let id = Some(s(&q["id"])).filter(|x| !x.is_empty()).unwrap_or_else(|| format!("q{n}"));
        if out.iter().any(|o| o.id == id) {
            return Err(format!("question {n}: id `{id}` is used twice"));
        }
        let question = s(&q["question"]);
        if question.is_empty() {
            return Err(format!("question {n}: `question` is empty"));
        }
        let mut header = s(&q["header"]);
        if header.chars().count() > MAX_HEADER {
            header = header.chars().take(MAX_HEADER - 1).collect::<String>() + "…";
        }
        let kind = match q["type"].as_str().unwrap_or("") {
            "single" => Kind::Single,
            "multi" => Kind::Multi,
            "confirm" => Kind::Confirm,
            "text" => Kind::Text,
            "number" => Kind::Number,
            t => return Err(format!("question {n}: `type` must be single, multi, confirm, text or number (got `{t}`)")),
        };
        let mut options: Vec<Choice> = Vec::new();
        if matches!(kind, Kind::Single | Kind::Multi) {
            let os = q["options"].as_array().ok_or(format!("question {n}: single/multi need 2-{MAX_OPTIONS} `options`"))?;
            for o in os {
                let (label, description) = if o.is_string() { (s(o), String::new()) } else { (s(&o["label"]), s(&o["description"])) };
                if label.is_empty() {
                    return Err(format!("question {n}: an option has no label"));
                }
                if label.eq_ignore_ascii_case("other") {
                    continue; // added by the UI
                }
                if options.iter().any(|c| c.label == label) {
                    return Err(format!("question {n}: option `{label}` is listed twice"));
                }
                options.push(Choice { label, description });
            }
            if options.len() < 2 || options.len() > MAX_OPTIONS {
                return Err(format!("question {n}: give 2-{MAX_OPTIONS} options (got {})", options.len()));
            }
        } else if kind == Kind::Confirm {
            options = vec![Choice { label: "Yes".into(), description: String::new() }, Choice { label: "No".into(), description: String::new() }];
        }
        let mut recommended: Vec<String> = match &q["recommended"] {
            Value::Array(xs) => xs.iter().map(s).filter(|x| !x.is_empty()).collect(),
            v => Some(s(v)).filter(|x| !x.is_empty()).into_iter().collect(),
        };
        if kind == Kind::Confirm {
            recommended = recommended.iter().map(|r| if r.eq_ignore_ascii_case("yes") || r == "true" { "Yes".into() } else { "No".into() }).collect();
        }
        if matches!(kind, Kind::Single | Kind::Confirm) && recommended.len() > 1 {
            return Err(format!("question {n}: recommend one option for {}", if kind == Kind::Single { "single" } else { "confirm" }));
        }
        if matches!(kind, Kind::Text | Kind::Number) {
            recommended.clear();
        }
        for r in &recommended {
            if !options.iter().any(|c| &c.label == r) {
                return Err(format!("question {n}: recommended `{r}` is not one of the option labels"));
            }
        }
        let (min, max) = (q["min"].as_f64(), q["max"].as_f64());
        if let (Some(lo), Some(hi)) = (min, max) {
            if lo > hi {
                return Err(format!("question {n}: min is above max"));
            }
        }
        let default = s(&q["default"]);
        if kind == Kind::Number && !default.is_empty() {
            let d: f64 = default.parse().map_err(|_| format!("question {n}: default `{default}` is not a number"))?;
            if min.is_some_and(|lo| d < lo) || max.is_some_and(|hi| d > hi) {
                return Err(format!("question {n}: default {d} is outside min/max"));
            }
        }
        out.push(Question { id, header, question, kind, options, recommended, why: s(&q["why"]), default, min, max, unit: s(&q["unit"]) });
    }
    Ok(out)
}

fn num(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 { format!("{}", x as i64) } else { format!("{x}") }
}

/// The tool result for the agent.
pub fn format(questions: &[Question], answers: &[Answer]) -> String {
    let mut lines = vec!["Owner's answers:".to_string()];
    for (q, a) in questions.iter().zip(answers) {
        let head = if q.header.is_empty() { q.id.clone() } else { format!("{} {}", q.id, q.header) };
        let quote = |x: &str| format!("\"{x}\"");
        let body = match &a.value {
            Reply::Chosen(c) if c.is_empty() => "none of the options".to_string(),
            Reply::Chosen(c) => {
                let mut t = c.iter().map(|x| quote(x)).collect::<Vec<_>>().join(", ");
                if !q.recommended.is_empty() {
                    let same = c.len() == q.recommended.len() && c.iter().all(|x| q.is_recommended(x));
                    t.push_str(if same { " (your recommendation)" } else { " (not your recommendation)" });
                }
                t
            }
            Reply::Other(t) => format!("Other: {}", quote(t)),
            Reply::Text(t) => quote(t),
            Reply::Number(x) => format!("{}{}", num(*x), if q.unit.is_empty() { String::new() } else { format!(" {}", q.unit) }),
            Reply::Skipped => "skipped: decide yourself and say what you chose".into(),
        };
        let note = if a.note.trim().is_empty() { String::new() } else { format!(" — note: {}", quote(a.note.trim())) };
        lines.push(format!("- {head}: {body}{note}"));
    }
    lines.join("\n")
}

/// Text for questions nobody answered (UI closed or deeplake quitting).
pub const UNANSWERED: &str = "The owner did not answer: the questions were closed (deeplake quit or the form was withdrawn). Ask again if still needed.";

/// The `ask` tool as a project-style tool (run like `team`/`message`).
pub struct AskPort {
    pub tx: tokio::sync::mpsc::UnboundedSender<QuestionRequest>,
    pub agent: String,
}

impl std::fmt::Debug for AskPort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AskPort")
    }
}

impl crate::pool::PoolPort for AskPort {
    fn definitions(&self) -> Vec<ToolDef> {
        vec![definition()]
    }

    fn call(&self, _tool: &str, arguments: &str) -> BoxFuture<'static, Result<String, String>> {
        let parsed = parse(arguments);
        let (tx, agent) = (self.tx.clone(), self.agent.clone());
        Box::pin(async move {
            let questions = parsed?;
            let (respond, rx) = tokio::sync::oneshot::channel();
            if tx.send(QuestionRequest { agent, questions: questions.clone(), respond }).is_err() {
                return Ok(UNANSWERED.into());
            }
            match rx.await {
                Ok(a) if a.len() == questions.len() => Ok(format(&questions, &a)),
                _ => Ok(UNANSWERED.into()),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_types() {
        let q = parse(r#"{"questions":[
            {"header":"Fixture","question":"Removable?","type":"single","options":[{"label":"Removable","description":"split"},"Permanent","Other"],"recommended":"Removable","why":"reuse"},
            {"question":"Materials?","type":"multi","options":["PLA","PETG","ASA"],"recommended":["PETG","ASA"]},
            {"question":"Go ahead?","type":"confirm","recommended":"yes"},
            {"id":"clr","question":"Clearance?","type":"number","unit":"mm","min":0,"max":1,"default":0.3}
        ]}"#)
        .unwrap();
        assert_eq!(q.len(), 4);
        assert_eq!((q[0].id.as_str(), q[0].options.len()), ("q1", 2), "Other is dropped");
        assert_eq!(q[2].recommended, vec!["Yes"]);
        assert_eq!((q[3].id.as_str(), q[3].default.as_str()), ("clr", "0.3"));
    }

    #[test]
    fn rejects_bad_input() {
        let five = format!(r#"{{"questions":[{}]}}"#, vec![r#"{"question":"x?","type":"text"}"#; 5].join(","));
        assert!(parse(&five).unwrap_err().contains("1-4"));
        assert!(parse(r#"{"questions":[{"question":"x?","type":"single","options":["a"]}]}"#).unwrap_err().contains("2-6"));
        assert!(parse(r#"{"questions":[{"question":"x?","type":"single","options":["a","b"],"recommended":"c"}]}"#).unwrap_err().contains("not one of"));
        assert!(parse(r#"{"questions":[{"question":"x?","type":"pick"}]}"#).is_err());
        assert!(parse(r#"{"questions":[{"question":"x?","type":"number","min":5,"max":1}]}"#).is_err());
        assert!(parse(r#"{"questions":[{"id":"a","question":"x?","type":"text"},{"id":"a","question":"y?","type":"text"}]}"#).is_err());
    }

    #[test]
    fn formats_answers() {
        let q = parse(r#"{"questions":[
            {"header":"Fixture","question":"Removable?","type":"single","options":["Removable","Permanent"],"recommended":"Removable"},
            {"question":"Materials?","type":"multi","options":["PLA","PETG"]},
            {"question":"Clearance?","type":"number","unit":"mm"},
            {"question":"Name?","type":"text"}
        ]}"#)
        .unwrap();
        let a = vec![
            Answer { value: Reply::Chosen(vec!["Removable".into()]), note: String::new() },
            Answer { value: Reply::Other("nylon".into()), note: "if cheap".into() },
            Answer { value: Reply::Number(0.3), note: String::new() },
            Answer { value: Reply::Skipped, note: String::new() },
        ];
        let t = format(&q, &a);
        assert!(t.contains("- q1 Fixture: \"Removable\" (your recommendation)"), "{t}");
        assert!(t.contains("- q2: Other: \"nylon\" — note: \"if cheap\""), "{t}");
        assert!(t.contains("- q3: 0.3 mm"), "{t}");
        assert!(t.contains("- q4: skipped"), "{t}");
    }
}
