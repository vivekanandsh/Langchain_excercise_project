"""Email Humanizer Agent v2 — a LangChain agent that turns an email idea plus its
attributes (recipient, tone, purpose, length, key points...) into a polished,
professional, human-sounding email, then saves it as .txt, .html and .eml files.

Pipeline (4 tools, called by the agent in order):
  1. draft_email           – structured first draft built from ALL the attributes
  2. humanize_email        – rewrites it to sound natural in the chosen tone
  3. polish_email          – NEW: proofreads, removes placeholders, returns clean JSON
  4. suggest_subject_lines – NEW: 3 alternative subject lines

Setup: pip install -r requirements.txt, copy .env.example to .env, add your key.
Run:   python email_humanizer_agent.py                 (interactive menu)
       python email_humanizer_agent.py --idea "Ask Sarah to review the Q3 report by Friday" \
           --recipient "Sarah" --sender "John Tan" --tone "Friendly professional"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from html import escape
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("email_humanizer")
# Hide the noisy "HTTP Request: POST ..." lines so the console stays readable.
for noisy in ("httpx", "openai", "httpcore"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

load_dotenv()

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OUTPUT_DIR = Path(os.getenv("EMAIL_OUTPUT_DIR", "outputs"))

_llm = None    # created lazily so the module can be imported (and tested) without a key
_agent = None


def get_llm():
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI
        _llm = ChatOpenAI(model=MODEL_NAME, temperature=0.7)
    return _llm


def set_llm(llm) -> None:
    """Swap the model (used by the offline test)."""
    global _llm, _agent
    _llm, _agent = llm, None


def check_api_key() -> None:
    key = os.getenv("OPENAI_API_KEY", "")
    if not key or key.startswith("sk-your"):
        logger.error("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)


# ----------------------------------------------------------------------
# Email attributes (what the user tells us about the idea)
# ----------------------------------------------------------------------

TONES = ["Friendly professional", "Formal", "Warm & appreciative", "Persuasive", "Apologetic", "Urgent but polite"]
EMAIL_TYPES = ["Request", "Follow-up", "Update / Report", "Invitation", "Thank-you",
               "Apology", "Introduction", "Complaint", "Announcement", "Other"]
LENGTHS = {"Short": "60-100 words", "Medium": "120-180 words", "Long": "200-280 words"}
RELATIONSHIPS = ["Colleague", "Manager / Senior", "Client / Customer", "Vendor / Partner",
                 "Recruiter / Hiring manager", "New contact", "Team (group email)"]


@dataclass
class EmailRequest:
    idea: str
    email_type: str = "Request"
    tone: str = "Friendly professional"
    length: str = "Medium"
    relationship: str = "Colleague"
    recipient_name: str = ""
    recipient_email: str = ""
    sender_name: str = ""
    sender_title: str = ""
    company: str = ""
    sender_email: str = ""
    key_points: list[str] = field(default_factory=list)
    call_to_action: str = ""
    deadline: str = ""

    def to_brief(self) -> str:
        """All attributes as one clear brief for the LLM."""
        rows = [
            ("Email idea", self.idea),
            ("Email type", self.email_type),
            ("Tone", self.tone),
            ("Target length", f"{self.length} ({LENGTHS.get(self.length, '120-180 words')})"),
            ("Recipient relationship", self.relationship),
            ("Recipient name", self.recipient_name or "UNKNOWN - use a neutral greeting such as 'Hello,'"),
            ("Sender name", self.sender_name or "UNKNOWN - end with the closing only, no name"),
            ("Sender title", self.sender_title),
            ("Sender company", self.company),
            ("Key points to include", "; ".join(self.key_points)),
            ("Call to action", self.call_to_action),
            ("Deadline / date", self.deadline),
        ]
        return "\n".join(f"- {k}: {v}" for k, v in rows if v)


# The brief for the current run. Tools read it from here so every attribute
# reaches the LLM even if the agent shortens the text it passes to a tool.
_current_brief: ContextVar[str] = ContextVar("current_brief", default="")
_current_tone: ContextVar[str] = ContextVar("current_tone", default="Friendly professional")


# ----------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------

DRAFT_PROMPT = PromptTemplate(
    input_variables=["brief"],
    template="""You are a senior business communication writer.
Write a complete, professional email from this brief:

{brief}

Requirements:
- A specific, clear subject line (max 9 words) on the first line as "Subject: ..."
- A greeting that uses the recipient's name if given
- An opening sentence that states the purpose straight away
- Body organised into short paragraphs (2-4 sentences each), one idea per paragraph
- Include EVERY key point, the call to action and the deadline if given
- A clear closing line that says what happens next
- A sign-off with the sender's name, title and company if given
- Respect the target length and the relationship with the recipient
- NEVER use placeholders in square brackets like [Name] or [Date]

Return ONLY the email, nothing else.""",
)

HUMANIZE_PROMPT = PromptTemplate(
    input_variables=["draft", "tone"],
    template="""You are an expert at making emails sound human and natural.
Rewrite this draft so it reads like a thoughtful professional wrote it. Tone: {tone}.

Rules:
- Use contractions where natural (I'm, we're, don't, can't)
- Vary sentence length; mix short and longer sentences
- Add a touch of warmth, but stay professional
- Remove corporate jargon and stiff phrases ("per my last email", "kindly do the needful", "I hope this email finds you well")
- Keep every fact, name, date, key point and the call to action
- Keep the subject line, greeting, paragraphs and sign-off structure
- NEVER add placeholders in square brackets

Email draft:
{draft}

Return ONLY the rewritten email, nothing else.""",
)

POLISH_PROMPT = PromptTemplate(
    input_variables=["email", "brief"],
    template="""You are a meticulous editor. Final-check this email before it is sent.

Original brief:
{brief}

Email:
{email}

Do all of this:
- Fix grammar, spelling, punctuation and awkward phrasing
- Make sure every key point, the call to action and the deadline from the brief are present
- Remove any placeholder in square brackets; use real names from the brief or neutral wording
- Keep paragraphs short and easy to scan (2-4 sentences)
- Keep the tone and the human, natural voice
Then return the email split into its parts. Put the sender's name, title and company
(only those that are known) in signature_lines, one per line.""",
)

SUBJECT_PROMPT = PromptTemplate(
    input_variables=["email"],
    template="""Suggest 3 alternative subject lines for this email.
Each must be specific, under 9 words, professional, and make the purpose obvious.
Make them different in style: one direct, one friendly, one action-oriented.

Email:
{email}""",
)


class PolishedEmail(BaseModel):
    subject: str = Field(description="Final subject line, without the 'Subject:' prefix")
    greeting: str = Field(description="Greeting line, e.g. 'Hi Sarah,'")
    body_paragraphs: list[str] = Field(description="Body paragraphs in order, one string each")
    closing: str = Field(description="Sign-off phrase, e.g. 'Best regards,'")
    signature_lines: list[str] = Field(default_factory=list, description="Sender name / title / company lines")
    edits_made: list[str] = Field(default_factory=list, description="Short list of what you corrected")


class SubjectOptions(BaseModel):
    options: list[str] = Field(description="Exactly 3 alternative subject lines")


# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------

@tool
def draft_email(brief: str) -> str:
    """Step 1: create a structured professional email draft from the email brief. Use this FIRST."""
    full_brief = _current_brief.get() or brief
    logger.info("Step 1/4  Drafting the email...")
    return get_llm().invoke(DRAFT_PROMPT.format(brief=full_brief)).content


@tool
def humanize_email(draft: str) -> str:
    """Step 2: rewrite the draft so it sounds warm, natural and human. Use AFTER draft_email."""
    logger.info("Step 2/4  Humanizing (tone: %s)...", _current_tone.get())
    return get_llm().invoke(HUMANIZE_PROMPT.format(draft=draft, tone=_current_tone.get())).content


@tool
def polish_email(email: str) -> str:
    """Step 3: proofread the humanized email, check it against the brief, and return it as clean JSON.
    Use AFTER humanize_email."""
    logger.info("Step 3/4  Proofreading and formatting...")
    structured = get_llm().with_structured_output(PolishedEmail)
    result = structured.invoke(POLISH_PROMPT.format(email=email, brief=_current_brief.get()))
    return result.model_dump_json()


@tool
def suggest_subject_lines(email: str) -> str:
    """Step 4: suggest 3 alternative subject lines for the final email. Use AFTER polish_email."""
    logger.info("Step 4/4  Suggesting alternative subject lines...")
    structured = get_llm().with_structured_output(SubjectOptions)
    return structured.invoke(SUBJECT_PROMPT.format(email=email)).model_dump_json()


TOOLS = [draft_email, humanize_email, polish_email, suggest_subject_lines]

# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------

SYSTEM_PROMPT = """You are an Email Humanizer assistant. You help users write polished,
professional emails that sound natural and human.

When the user gives you an email brief, call the tools in this exact order:
1. draft_email          - pass the brief exactly as given
2. humanize_email       - pass the full draft returned by step 1
3. polish_email         - pass the full email returned by step 2
4. suggest_subject_lines - pass the polished email body from step 3
Pass each tool's output to the next one in full, without changing it.
When all four are done, reply with just: DONE"""


def get_agent():
    global _agent
    if _agent is None:
        _agent = create_agent(model=get_llm(), tools=TOOLS, system_prompt=SYSTEM_PROMPT)
    return _agent


@dataclass
class EmailResult:
    email: PolishedEmail
    subject_options: list[str]
    request: EmailRequest

    @property
    def body_text(self) -> str:
        parts = [self.email.greeting, *self.email.body_paragraphs,
                 "\n".join([self.email.closing, *self.email.signature_lines])]
        return "\n\n".join(p.strip() for p in parts if p and p.strip())

    @property
    def word_count(self) -> int:
        return len(self.body_text.split())


def _last_tool_output(messages, name: str) -> str | None:
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.name == name and not str(msg.content).startswith("Error"):
            return msg.content
    return None


def run_email_humanizer(req: EmailRequest) -> EmailResult:
    """Run the agent on an email request and return the polished email."""
    brief = req.to_brief()
    brief_token = _current_brief.set(brief)
    tone_token = _current_tone.set(req.tone)
    try:
        result = get_agent().invoke({"messages": [HumanMessage(content=f"Email brief:\n{brief}")]})
        messages = result["messages"]

        polished_json = _last_tool_output(messages, "polish_email")
        subjects_json = _last_tool_output(messages, "suggest_subject_lines")

        # Safety net: if the agent skipped a step, run the missing steps directly.
        if polished_json is None:
            logger.warning("Agent skipped a step - finishing the pipeline directly.")
            humanized = _last_tool_output(messages, "humanize_email")
            if humanized is None:
                draft = _last_tool_output(messages, "draft_email") or draft_email.invoke({"brief": brief})
                humanized = humanize_email.invoke({"draft": draft})
            polished_json = polish_email.invoke({"email": humanized})

        email = PolishedEmail.model_validate_json(polished_json)

        if subjects_json is None:
            subjects_json = suggest_subject_lines.invoke({"email": "\n\n".join(email.body_paragraphs)})
        subjects = SubjectOptions.model_validate_json(subjects_json).options

        return EmailResult(email=email, subject_options=subjects[:3], request=req)
    finally:
        _current_brief.reset(brief_token)
        _current_tone.reset(tone_token)


# ----------------------------------------------------------------------
# Output: console view + .txt / .html / .eml files
# ----------------------------------------------------------------------

WIDTH = 72


def render_console(res: EmailResult) -> str:
    line = "═" * WIDTH
    thin = "─" * WIDTH
    r = res.request
    meta = f"Type: {r.email_type}  |  Tone: {r.tone}  |  Length: {r.length}  |  {res.word_count} words"
    out = [
        "", line, "  ✉  YOUR EMAIL".ljust(WIDTH), line,
        f"  {meta}",
        thin,
        f"Subject: {res.email.subject}",
        thin,
        res.body_text,
        thin,
        "  Alternative subject lines:",
        *[f"    {i}. {s}" for i, s in enumerate(res.subject_options, 1)],
    ]
    if res.email.edits_made:
        out += ["  Editor's fixes:", *[f"    • {e}" for e in res.email.edits_made[:5]]]
    out += [line, ""]
    return "\n".join(out)


def render_html(res: EmailResult) -> str:
    e, r = res.email, res.request
    paras = "".join(f"<p>{escape(p)}</p>" for p in e.body_paragraphs)
    sig = "<br>".join(escape(s) for s in e.signature_lines)
    alts = "".join(f"<li>{escape(s)}</li>" for s in res.subject_options)
    to_line = escape(r.recipient_name or "—") + (f" &lt;{escape(r.recipient_email)}&gt;" if r.recipient_email else "")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(e.subject)}</title>
<style>
  body {{ margin:0; background:#f3f4f6; font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color:#1f2937; }}
  .wrap {{ max-width:680px; margin:40px auto; padding:0 16px; }}
  .card {{ background:#fff; border-radius:12px; box-shadow:0 2px 12px rgba(0,0,0,.08); overflow:hidden; }}
  .head {{ padding:20px 28px; border-bottom:1px solid #e5e7eb; background:#fafafa; font-size:14px; color:#4b5563; }}
  .head b {{ color:#111827; display:inline-block; width:70px; }}
  .subject {{ font-size:20px; font-weight:600; color:#111827; margin:10px 0 0; }}
  .body {{ padding:24px 28px 28px; font-size:15.5px; line-height:1.65; }}
  .body p {{ margin:0 0 14px; }}
  .sig {{ margin-top:18px; }}
  .meta {{ margin:18px 4px; font-size:13px; color:#6b7280; }}
  .meta ul {{ margin:6px 0 0; padding-left:18px; }}
  .tag {{ display:inline-block; background:#eef2ff; color:#3730a3; border-radius:999px; padding:2px 10px; margin-right:6px; font-size:12px; }}
</style></head>
<body><div class="wrap">
  <div class="card">
    <div class="head">
      <div><b>To:</b>{to_line}</div>
      <div><b>From:</b>{escape(r.sender_name or "—")}</div>
      <div class="subject">{escape(e.subject)}</div>
    </div>
    <div class="body">
      <p>{escape(e.greeting)}</p>
      {paras}
      <div class="sig">{escape(e.closing)}<br>{sig}</div>
    </div>
  </div>
  <div class="meta">
    <span class="tag">{escape(r.email_type)}</span><span class="tag">{escape(r.tone)}</span><span class="tag">{res.word_count} words</span>
    <p>Alternative subject lines:</p><ul>{alts}</ul>
  </div>
</div></body></html>"""


def save_outputs(res: EmailResult, out_dir: Path = OUTPUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", res.email.subject.lower()).strip("_")[:40] or "email"
    base = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{slug}"
    n = 2
    while base.with_suffix(".txt").exists():  # never overwrite an earlier email
        base = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{slug}_{n}"
        n += 1

    txt = base.with_suffix(".txt")
    txt.write_text(f"Subject: {res.email.subject}\n\n{res.body_text}\n", encoding="utf-8")

    html = base.with_suffix(".html")
    html.write_text(render_html(res), encoding="utf-8")

    # .eml opens as a ready-to-send draft in Outlook, Apple Mail and Thunderbird.
    msg = EmailMessage()
    msg["Subject"] = res.email.subject
    if res.request.recipient_email:
        msg["To"] = res.request.recipient_email
    if res.request.sender_email:
        msg["From"] = res.request.sender_email
    msg["X-Unsent"] = "1"
    msg.set_content(res.body_text)
    msg.add_alternative(render_html(res), subtype="html")
    eml = base.with_suffix(".eml")
    eml.write_bytes(bytes(msg))

    return [txt, html, eml]


# ----------------------------------------------------------------------
# Sample ideas (2 ready-made examples)
# ----------------------------------------------------------------------

SAMPLE_IDEAS = {
    "Ask manager for a project deadline extension": EmailRequest(
        idea="Ask my manager for a one-week extension on the Customer Portal redesign because the "
             "payment API from the vendor arrived 5 days late",
        email_type="Request", tone="Friendly professional", length="Medium",
        relationship="Manager", recipient_name="Priya", sender_name="Vivekanand Hiremath",
        sender_title="Architect ", company="XYZ Solutions",
        key_points=["UI screens are 80% complete", "vendor payment API arrived 5 days late",
                    "new target date is Friday 18 December", "no impact on the January launch"],
        call_to_action="Approve the new date or suggest a time to discuss", deadline="by Monday",
    ),
    "Invite a client to a product demo": EmailRequest(
        idea="Invite a client to a 30-minute live demo of our new inventory analytics dashboard",
        email_type="Invitation", tone="Warm & appreciative", length="Medium",
        relationship="Client / Customer", recipient_name="Mr. Wong", sender_name="Vivek",
        sender_title="Account Manager", company="XYZ Analytics",
        key_points=["thank them for being a customer for 3 years", "real-time stock alerts",
                    "forecasts that cut overstock by up to 20%", "demo on Zoom, any time next week"],
        call_to_action="Reply with a preferred day and time", deadline="next week",
    ),
}


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def ask(prompt: str, default: str = "") -> str:
    hint = f" [{default}]" if default else ""
    value = input(f"  {prompt}{hint}: ").strip()
    return value or default


def choose(prompt: str, options: list[str], default_index: int = 0) -> str:
    print(f"\n  {prompt}")
    for i, opt in enumerate(options, 1):
        print(f"    {i}. {opt}")
    raw = ask("Choose a number", str(default_index + 1))
    return options[int(raw) - 1] if raw.isdigit() and 1 <= int(raw) <= len(options) else options[default_index]


def ask_idea() -> str:
    while True:
        idea = ask("What is the email about? (one or two sentences)")
        if len(idea.split()) >= 4:
            return idea
        print("  ⚠  Please add a bit more detail, e.g. 'Ask Sarah to review the Q3 sales report by Friday'.")


def guided_request() -> EmailRequest:
    print("\n  ── Step 1: The idea ──")
    idea = ask_idea()
    email_type = choose("Email type:", EMAIL_TYPES)
    tone = choose("Tone:", TONES)
    length = choose("Length:", [f"{k} ({v})" for k, v in LENGTHS.items()], 1).split(" ")[0]
    relationship = choose("Who is it for?", RELATIONSHIPS)

    print("\n  ── Step 2: People (press Enter to skip) ──")
    recipient_name = ask("Recipient name (e.g. Sarah, Mr. Tan)")
    recipient_email = ask("Recipient email")
    sender_name = ask("Your name")
    sender_title = ask("Your job title")
    company = ask("Your company")
    sender_email = ask("Your email")

    print("\n  ── Step 3: Details (press Enter to skip) ──")
    key_points = [p.strip() for p in ask("Key points, separated by ';'").split(";") if p.strip()]
    call_to_action = ask("What should the reader do? (call to action)")
    deadline = ask("Deadline or date")

    return EmailRequest(idea=idea, email_type=email_type, tone=tone, length=length,
                        relationship=relationship, recipient_name=recipient_name,
                        recipient_email=recipient_email, sender_name=sender_name,
                        sender_title=sender_title, company=company, sender_email=sender_email,
                        key_points=key_points, call_to_action=call_to_action, deadline=deadline)


def quick_request() -> EmailRequest:
    idea = ask_idea()
    return EmailRequest(idea=idea, recipient_name=ask("Recipient name (Enter to skip)"),
                        sender_name=ask("Your name (Enter to skip)"))


def generate_and_show(req: EmailRequest, save: bool = True) -> EmailResult | None:
    try:
        res = run_email_humanizer(req)
    except Exception as e:  # keep the CLI alive on API/network errors
        logger.error("Agent failed: %s", e)
        return None
    print(render_console(res))
    if save:
        files = save_outputs(res)
        print("  💾 Saved:")
        for f in files:
            print(f"     {f}")
        print("     (.eml opens as a ready-to-send draft in Outlook / Apple Mail)\n")
    return res


def interactive() -> None:
    samples = list(SAMPLE_IDEAS)
    menu = ["Guided email - choose type, tone, length, recipient and details",
            "Quick email - just the idea",
            *[f"Sample: {s}" for s in samples]]
    print("\n" + "═" * WIDTH)
    print("  ✉  EMAIL HUMANIZER AGENT v2  (LangChain + OpenAI)")
    print("═" * WIDTH)
    while True:
        print()
        for i, item in enumerate(menu, 1):
            print(f"  {i}. {item}")
        print("  q. Quit")
        pick = input("\n  Your choice: ").strip().lower()
        if pick in ("q", "quit", "exit"):
            print("  Goodbye!\n")
            break
        if pick == "1":
            req = guided_request()
        elif pick == "2":
            req = quick_request()
        elif pick.isdigit() and 3 <= int(pick) <= len(menu):
            req = SAMPLE_IDEAS[samples[int(pick) - 3]]
            print(f"\n  Using sample: {req.idea}")
        else:
            print("  Please choose a number from the menu.")
            continue
        generate_and_show(req)


def main() -> None:
    parser = argparse.ArgumentParser(description="Email Humanizer Agent v2")
    parser.add_argument("--idea", help="Email idea (skips the interactive menu)")
    parser.add_argument("--type", default="Request", choices=EMAIL_TYPES)
    parser.add_argument("--tone", default="Friendly professional", choices=TONES)
    parser.add_argument("--length", default="Medium", choices=list(LENGTHS))
    parser.add_argument("--relationship", default="Colleague", choices=RELATIONSHIPS)
    parser.add_argument("--recipient", default="")
    parser.add_argument("--sender", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--company", default="")
    parser.add_argument("--points", default="", help="Key points separated by ';'")
    parser.add_argument("--cta", default="", help="Call to action")
    parser.add_argument("--deadline", default="")
    parser.add_argument("--no-save", action="store_true", help="Don't write output files")
    args = parser.parse_args()

    check_api_key()

    if args.idea:
        req = EmailRequest(idea=args.idea, email_type=args.type, tone=args.tone, length=args.length,
                           relationship=args.relationship, recipient_name=args.recipient,
                           sender_name=args.sender, sender_title=args.title, company=args.company,
                           key_points=[p.strip() for p in args.points.split(";") if p.strip()],
                           call_to_action=args.cta, deadline=args.deadline)
        sys.exit(0 if generate_and_show(req, save=not args.no_save) else 1)

    try:
        interactive()
    except (KeyboardInterrupt, EOFError):
        print("\n  Goodbye!\n")


if __name__ == "__main__":
    main()
