"""
IEEE 2-Column Research Paper Generator using python-docx
Produces a .docx with proper 2-column layout, then converts to PDF.
"""

from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
import os

def set_cell_border(cell, **kwargs):
    """Set cell borders. Usage: set_cell_border(cell, top={"sz":6,"val":"single","color":"000000"})"""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}></w:tcBorders>')
    for edge, attrs in kwargs.items():
        el = parse_xml(
            f'<w:{edge} {nsdecls("w")} w:val="{attrs["val"]}" w:sz="{attrs["sz"]}" w:space="0" w:color="{attrs["color"]}"/>'
        )
        tcBorders.append(el)
    tcPr.append(tcBorders)

def add_table_ieee(doc, headers, rows, caption=None):
    """Add an IEEE-style table with top/bottom rules and header rule."""
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(caption)
        run.font.size = Pt(8)
        run.font.bold = True
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.space_before = Pt(6)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.font.size = Pt(8)
        run.font.bold = True
        run.font.name = "Times New Roman"
        set_cell_border(cell,
                        top={"sz": 12, "val": "single", "color": "000000"},
                        bottom={"sz": 6, "val": "single", "color": "000000"},
                        start={"sz": 0, "val": "none", "color": "FFFFFF"},
                        end={"sz": 0, "val": "none", "color": "FFFFFF"})

    # Data rows
    for r_idx, row_data in enumerate(rows):
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(val))
            run.font.size = Pt(8)
            run.font.name = "Times New Roman"
            borders = {
                "start": {"sz": 0, "val": "none", "color": "FFFFFF"},
                "end": {"sz": 0, "val": "none", "color": "FFFFFF"},
                "top": {"sz": 0, "val": "none", "color": "FFFFFF"},
            }
            if r_idx == len(rows) - 1:
                borders["bottom"] = {"sz": 12, "val": "single", "color": "000000"}
            else:
                borders["bottom"] = {"sz": 0, "val": "none", "color": "FFFFFF"}
            set_cell_border(cell, **borders)

    # Space after table
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)


def make_section_two_col(section):
    """Set a section to 2-column layout with IEEE margins."""
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Cm(1.9)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(1.75)
    section.right_margin = Cm(1.75)

    sectPr = section._sectPr
    cols = sectPr.find(qn('w:cols'))
    if cols is None:
        cols = parse_xml(f'<w:cols {nsdecls("w")} w:num="2" w:space="720"/>')
        sectPr.append(cols)
    else:
        cols.set(qn('w:num'), '2')
        cols.set(qn('w:space'), '720')


def make_section_one_col(section):
    """Set a section to 1-column layout for title block."""
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Cm(1.9)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(1.75)
    section.right_margin = Cm(1.75)

    sectPr = section._sectPr
    cols = sectPr.find(qn('w:cols'))
    if cols is None:
        cols = parse_xml(f'<w:cols {nsdecls("w")} w:num="1"/>')
        sectPr.append(cols)
    else:
        cols.set(qn('w:num'), '1')


def add_continuous_section_break(doc, num_cols=2):
    """Add a continuous section break and set column count."""
    p = doc.add_paragraph()
    pPr = p._element.get_or_add_pPr()
    sectPr = parse_xml(
        f'<w:sectPr {nsdecls("w")}>'
        f'  <w:type w:val="continuous"/>'
        f'  <w:cols w:num="{num_cols}" w:space="720"/>'
        f'</w:sectPr>'
    )
    pPr.append(sectPr)
    return p


def add_body_text(doc, text):
    """Add justified body text in Times New Roman 10pt."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.first_line_indent = Pt(14)
    run = p.add_run(text)
    run.font.size = Pt(9)
    run.font.name = "Times New Roman"
    return p


def add_body_text_no_indent(doc, text):
    """Add justified body text without first-line indent."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.space_before = Pt(1)
    run = p.add_run(text)
    run.font.size = Pt(9)
    run.font.name = "Times New Roman"
    return p


def add_section_heading(doc, text):
    """Add IEEE section heading (e.g. 'I. INTRODUCTION')."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.font.bold = True
    run.font.name = "Times New Roman"
    return p


def add_subsection_heading(doc, text):
    """Add IEEE subsection heading (e.g. 'A. Subsection Title')."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    run.font.size = Pt(9)
    run.font.italic = True
    run.font.name = "Times New Roman"
    return p


def add_bullet(doc, bold_part, text):
    """Add a bullet point with optional bold prefix."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.left_indent = Pt(14)
    p.paragraph_format.first_line_indent = Pt(-10)

    run = p.add_run("- ")
    run.font.size = Pt(8.5)
    run.font.name = "Times New Roman"

    if bold_part:
        run_b = p.add_run(bold_part + " ")
        run_b.font.size = Pt(8.5)
        run_b.font.bold = True
        run_b.font.name = "Times New Roman"

    run_t = p.add_run(text)
    run_t.font.size = Pt(8.5)
    run_t.font.name = "Times New Roman"
    return p


def add_numbered_item(doc, number, text):
    """Add a numbered item."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.left_indent = Pt(20)
    p.paragraph_format.first_line_indent = Pt(-14)

    run_n = p.add_run(f"{number}) ")
    run_n.font.size = Pt(8.5)
    run_n.font.name = "Times New Roman"

    run_t = p.add_run(text)
    run_t.font.size = Pt(8.5)
    run_t.font.name = "Times New Roman"
    return p


def add_reference(doc, text):
    """Add a reference entry."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.left_indent = Pt(14)
    p.paragraph_format.first_line_indent = Pt(-14)
    run = p.add_run(text)
    run.font.size = Pt(8)
    run.font.name = "Times New Roman"
    return p


def generate_paper():
    doc = Document()

    # ========== CONFIGURE DEFAULT SECTION AS 1-COLUMN FOR TITLE ==========
    section = doc.sections[0]
    make_section_one_col(section)

    # Remove default empty paragraph
    if doc.paragraphs:
        doc.paragraphs[0]._element.getparent().remove(doc.paragraphs[0]._element)

    # ========== TITLE ==========
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(
        "Intelligent Cognitive State Inference and Adaptive "
        "Pedagogical Mediation in Browser-Based Distance Learning Platforms"
    )
    run.font.size = Pt(18)
    run.font.bold = True
    run.font.name = "Times New Roman"

    # Author
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("Priyansh Kabra")
    run.font.size = Pt(11)
    run.font.name = "Times New Roman"

    # Affiliation
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run("Department of Computer Science and Engineering")
    run.font.size = Pt(9)
    run.font.italic = True
    run.font.name = "Times New Roman"

    # Email
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("kabrapriyansh12@gmail.com")
    run.font.size = Pt(9)
    run.font.name = "Times New Roman"

    # ========== ABSTRACT (still 1-column) ==========
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("Abstract")
    run.font.size = Pt(9)
    run.font.bold = True
    run.font.name = "Times New Roman"

    abstract_text = (
        "Contemporary distance learning ecosystems rely predominantly on superficial "
        "completion indicators such as video consumption percentages and assessment "
        "submission timestamps to approximate learner involvement, thereby failing to "
        "capture the nuanced cognitive processing underlying each study session. This "
        "manuscript introduces a comprehensive monitoring architecture that harvests "
        "granular interaction telemetry from browser-based educational activities via "
        "a lightweight Chrome extension, maps each observational record to one of "
        "four discrete cognitive conditions -- attentive, wandering, perplexed, or "
        "disengaged -- through trained ensemble and recurrent classification pipelines, "
        "and orchestrates condition-specific pedagogical mediations in real time. "
        "The framework incorporates individualized behavioral baseline calibration, "
        "a continuous dynamic engagement metric with exponential temporal attenuation, "
        "progressive per-learner model refinement through incremental retraining, and "
        "a deterministic rule-driven response generator. A behaviorally grounded "
        "synthetic corpus comprising 40,000 annotated observation vectors distributed "
        "across 200 simulated learner profiles supports initial classifier development, "
        "while the system architecture accommodates seamless transition to authentic "
        "operational data. Comparative evaluation of three classifier families reveals "
        "that gradient-boosted trees attain 96.60% classification accuracy with 0.9660 "
        "weighted F1, followed by bagged decision forests at 95.84% and gated recurrent "
        "units at 91.69%. The operational platform integrates a cloud-hosted analytics "
        "console backed by managed PostgreSQL, enabling remote pedagogical oversight "
        "of learner engagement trajectories."
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.right_indent = Pt(18)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(abstract_text)
    run.font.size = Pt(9)
    run.font.italic = True
    run.font.name = "Times New Roman"

    # Keywords
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.right_indent = Pt(18)
    p.paragraph_format.space_after = Pt(8)
    run_k = p.add_run("Keywords: ")
    run_k.font.size = Pt(9)
    run_k.font.bold = True
    run_k.font.name = "Times New Roman"
    run_v = p.add_run(
        "cognitive state inference, learner engagement analytics, "
        "behavioral telemetry, ensemble classification, browser-based monitoring, "
        "adaptive pedagogical mediation, personalized learning"
    )
    run_v.font.size = Pt(9)
    run_v.font.italic = True
    run_v.font.name = "Times New Roman"

    # ========== SWITCH TO 2-COLUMN LAYOUT ==========
    add_continuous_section_break(doc, num_cols=2)

    # ========== I. INTRODUCTION ==========
    add_section_heading(doc, "I. INTRODUCTION")

    add_body_text(doc,
        "The proliferation of internet-mediated instruction over the preceding "
        "decade has surfaced a critical observability deficit: instructors delivering "
        "curricular material through digital channels are deprived of the spontaneous "
        "perceptual cues that physical classroom settings inherently supply. Within "
        "a conventional lecture hall, an educator can discern glazed expressions, "
        "restless posture shifts, or furrowed brows and modulate delivery "
        "accordingly. Digital delivery mechanisms eliminate these non-verbal "
        "channels, constraining educators to retrospective indicators such as "
        "assignment completion timestamps, assessment scores, and aggregate "
        "platform dwell durations -- none of which illuminate the moment-to-moment "
        "cognitive trajectory of the individual learner."
    )

    add_body_text(doc,
        "This observability gap carries tangible pedagogical consequences. "
        "A learner who repeatedly rewinds a video segment due to comprehension "
        "difficulty receives no differentiated support compared to one progressing "
        "fluently. A disengaged learner who has already internalized the presented "
        "material continues at an identical pace as one genuinely absorbing new "
        "concepts. Without awareness of cognitive condition, the platform administers "
        "uniform treatment to heterogeneous learner populations, forfeiting "
        "opportunities for timely, condition-appropriate instructional adjustments."
    )

    add_body_text(doc,
        "Prior approaches to this challenge bifurcate into two principal "
        "categories. The first leverages physiological instrumentation including "
        "electrooculography, electroencephalographic headbands, and galvanic skin "
        "conductance monitors, which yield rich neurophysiological signals but impose "
        "hardware prerequisites that preclude large-scale naturalistic deployment [1]. "
        "The second category analyzes coarse digital footprints such as login "
        "frequency, page residence duration, and cumulative click tallies, which "
        "correlate weakly with genuine cognitive involvement and lack the temporal "
        "resolution necessary for real-time condition-level discrimination [2]."
    )

    add_body_text(doc,
        "The present work occupies a strategically productive intermediate "
        "position. It harvests behavioral telemetry that emerges organically during "
        "browser-mediated study activities -- including tab alternation patterns, "
        "cursor displacement trajectories, interaction frequency profiles, "
        "video manipulation behaviors (segment repetitions, forward jumps, "
        "velocity adjustments), quiescent intervals, suspension durations, and "
        "browser departure episodes -- subsequently mapping these composite signals "
        "to four cognitive conditions through supervised classification pipelines. "
        "The architecture demands no specialized apparatus beyond the Chrome "
        "browser already employed for educational access, yet delivers substantially "
        "richer engagement insight than conventional platform-level analytics."
    )

    add_body_text_no_indent(doc, "The principal contributions of this work encompass:")

    add_numbered_item(doc, 1,
        "A behavioral telemetry acquisition subsystem realized as a Chrome Manifest V3 "
        "extension capturing eight distinct interaction channels with per-snapshot temporal granularity.")
    add_numbered_item(doc, 2,
        "A dynamic engagement metric formulation combining weighted behavioral contributions, "
        "individualized baseline calibration, exponential temporal attenuation, and rolling "
        "stabilization to yield a continuous 0-100 score.")
    add_numbered_item(doc, 3,
        "A feature transformation pipeline expanding 7 raw behavioral channels into 76 "
        "classification-ready dimensions through temporal lags, rolling aggregates, cross-signal "
        "products, and learner-level standardization.")
    add_numbered_item(doc, 4,
        "Systematic comparison of three classification architectures on a balanced synthetic "
        "corpus of 40,000 annotated observations spanning 200 learner profiles.")
    add_numbered_item(doc, 5,
        "A progressive personalization mechanism training per-learner classifiers upon "
        "accumulation of sufficient individual behavioral history with automatic periodic refinement.")
    add_numbered_item(doc, 6,
        "A fully deployed operational platform integrating telemetry capture, real-time inference, "
        "adaptive mediation, cloud-hosted persistence, and a seven-view analytics console for educator oversight.")

    # ========== II. LITERATURE SURVEY ==========
    add_section_heading(doc, "II. LITERATURE SURVEY")

    add_body_text(doc,
        "Engagement detection in digital educational settings has been "
        "investigated through multiple sensing modalities. Neurophysiological "
        "methods utilizing EEG waveform analysis have demonstrated capacity to "
        "differentiate attentive from inattentive mental states with accuracies "
        "surpassing 85% under controlled laboratory protocols [1]. Nevertheless, "
        "such approaches necessitate dedicated sensor apparatus and constrained "
        "recording environments that resist generalization to domestic online "
        "study contexts."
    )

    add_body_text(doc,
        "Visual computing techniques analyzing webcam feeds to interpret "
        "facial muscle activations, cranial orientation, and oculomotor direction "
        "have produced encouraging engagement estimation outcomes [3]. Whitehill "
        "and colleagues established automated engagement recognition from "
        "facial geometric features, while Dewan and collaborators surveyed "
        "multimodal fusion strategies combining physiological and behavioral "
        "channels [4]. These visual methods introduce substantial privacy "
        "considerations and presuppose consistent camera availability, which "
        "many learners decline to provide."
    )

    add_body_text(doc,
        "Interaction log analysis represents the least invasive approach "
        "category. Baker and colleagues pioneered detection of task-avoidant "
        "behavior from intelligent tutoring system interaction records [5]. "
        "Subsequent investigations have applied statistical learning to "
        "learning management system logs for at-risk learner identification, "
        "though these typically operate at coarse temporal scales (per-session "
        "or per-week) rather than the per-snapshot resolution essential for "
        "immediate intervention [6]."
    )

    add_body_text(doc,
        "The present framework distinguishes itself from antecedent work "
        "along four dimensions. First, it operates at the browser stratum "
        "rather than within any specific educational platform, conferring "
        "platform-agnostic applicability. Second, it resolves four discrete "
        "cognitive conditions rather than binary engaged/disengaged "
        "categorization. Third, it introduces individualized behavioral "
        "baseline calibration ensuring that personal behavioral norms rather "
        "than population-level averages govern classification. Fourth, it "
        "incorporates temporal sequence processing through both engineered "
        "lagged features and recurrent neural architectures, capturing "
        "multi-snapshot patterns such as progressive confusion accumulation "
        "that single-observation approaches cannot detect."
    )

    # ========== III. SYSTEM ARCHITECTURE ==========
    add_section_heading(doc, "III. SYSTEM ARCHITECTURE")

    add_body_text(doc,
        "The platform comprises four cooperating subsystems interconnected "
        "through a RESTful API stratum. The architectural decomposition "
        "enforces separation of concerns while supporting real-time "
        "bidirectional information flow between the client-side telemetry "
        "collector and the server-side analytical engine."
    )

    add_subsection_heading(doc, "A. Telemetry Acquisition Stratum")
    add_body_text(doc,
        "A Chrome Manifest V3 browser extension captures behavioral telemetry "
        "through a coordinated pair of execution contexts. A persistent background "
        "service worker orchestrates session lifecycle management, snapshot "
        "scheduling at 30-second intervals, idle state detection via the Chrome "
        "Idle API with a 60-second inactivity threshold, tab alternation counting "
        "through the tabs.onActivated listener, and browser departure measurement "
        "through the windows.onFocusChanged handler. A companion content script "
        "injected into active web pages monitors cursor click events, cursor "
        "displacement accumulation in pixels, and video element interactions "
        "including backward seeks (replays), forward seeks (skips), playback "
        "velocity modifications, and pause/resume cycles."
    )

    add_subsection_heading(doc, "B. Inference and Processing Stratum")
    add_body_text(doc,
        "A Flask application server exposes eleven REST API endpoints servicing "
        "learner registration, credential verification, snapshot ingestion, session "
        "lifecycle management, and historical data retrieval. Upon receipt of each "
        "behavioral snapshot payload, the backend computes the dynamic engagement "
        "metric, executes the primary gradient-boosted classifier (or a per-learner "
        "personalized model when available), refreshes the learner's behavioral "
        "baseline statistics, evaluates retraining eligibility criteria, and "
        "returns the classification outcome within the identical request-response "
        "transaction."
    )

    add_subsection_heading(doc, "C. Persistence Stratum")
    add_body_text(doc,
        "A dual-mode database abstraction layer automatically selects between "
        "SQLite for local development workflows and Neon PostgreSQL for cloud "
        "deployment based on environment variable presence. Five normalized "
        "relational tables persist the complete system state: observation records "
        "(snapshots), session summaries, learner behavioral baselines, "
        "authentication credentials, and learner personalization profiles. The "
        "schema encompasses 58 columns distributed across these five entities."
    )

    add_subsection_heading(doc, "D. Visualization and Analytics Stratum")
    add_body_text(doc,
        "A Streamlit-based analytics console provides password-protected, "
        "seven-view educator oversight deployed on Streamlit Community Cloud. "
        "The console connects to the identical cloud database instance utilized "
        "by the processing backend, ensuring analytical views reflect the same "
        "data informing real-time classification decisions."
    )

    # ========== IV. BEHAVIORAL TELEMETRY ACQUISITION ==========
    add_section_heading(doc, "IV. BEHAVIORAL TELEMETRY ACQUISITION")

    add_body_text(doc,
        "The Chrome extension harvests eight behavioral channels organized "
        "across two execution contexts. Table I enumerates each channel, "
        "its capture mechanism, and its cognitive relevance within the "
        "four-state classification framework."
    )

    add_table_ieee(doc,
        headers=["Signal", "Capture Mechanism", "Cognitive Relevance"],
        rows=[
            ["Tab switches", "tabs.onActivated, visibility API", "Wandering attention"],
            ["Idle duration", "Chrome Idle API + interaction delta", "Disengagement, confusion"],
            ["Pause duration", "Video pause/play events", "Note-taking, processing"],
            ["Away duration", "windows.onFocusChanged", "Complete departure"],
            ["Click count", "mousedown listener", "Active involvement"],
            ["Cursor travel", "mousemove accumulation", "Sustained attention"],
            ["Segment replays", "Video seeked (backward)", "Comprehension difficulty"],
            ["Segment skips", "Video seeked (forward)", "Boredom, familiarity"],
        ],
        caption="TABLE I: Behavioral Channels Captured by the Chrome Extension"
    )

    add_body_text(doc,
        "The background service worker maintains a cumulative session "
        "state object across snapshot boundaries. When the browser window "
        "relinquishes operating system focus, the worker timestamps the "
        "departure instant and increments the tab alternation counter. Upon "
        "focus restoration, it closes the departure interval and resets the "
        "idle accumulator to prevent conflation of external application "
        "usage with in-browser inactivity."
    )

    add_body_text(doc,
        "The content script implements a resilient message-passing protocol "
        "that tolerates transient Manifest V3 service worker suspensions and "
        "restarts. Context invalidation occurs only when the extension is "
        "genuinely uninstalled or reloaded, not during routine service worker "
        "lifecycle events. Behavioral data is aggregated into snapshots at "
        "configurable intervals and transmitted to the backend through the "
        "/api/snapshot endpoint as JSON payloads."
    )

    # ========== V. CORPUS CONSTRUCTION ==========
    add_section_heading(doc, "V. CORPUS CONSTRUCTION AND VALIDATION")

    add_subsection_heading(doc, "A. Synthetic Corpus Generation")
    add_body_text(doc,
        "Acquiring ground-truth cognitive condition annotations at scale would "
        "necessitate concurrent think-aloud protocols or expert behavioral coding "
        "for each study session -- an approach whose cost scales prohibitively. "
        "Accordingly, a synthetic training corpus is constructed using behaviorally "
        "grounded generative rules parameterized by established cognitive-behavioral "
        "correlates."
    )

    add_body_text(doc,
        "The generator produces 40,000 observation vectors distributed uniformly "
        "across four cognitive condition classes (10,000 per class: attentive, "
        "wandering, perplexed, disengaged) involving 200 simulated learner profiles "
        "across approximately 4,500 study sessions. Each synthetic learner receives "
        "a unique behavioral baseline profile comprising nine personalization "
        "parameters: characteristic interaction rate, cursor activity tendency, "
        "tab alternation propensity, segment repetition tendency, skip tolerance, "
        "idle baseline duration, preferred playback velocity, cognitive state "
        "persistence probability, and preferred study period."
    )

    add_body_text_no_indent(doc, "Condition-specific distributional rules modulate feature sampling relative to each learner's personal baseline profile:")

    add_bullet(doc, "Attentive:", "Suppressed tab alternation (0.3x tendency), compressed idle intervals (0.5x baseline), elevated interaction and cursor activity (1.2-1.3x baseline), minimal segment manipulation, velocity near unity.")
    add_bullet(doc, "Wandering:", "Amplified tab alternation (3.0x tendency), moderate idle accumulation, substantially reduced interaction activity (0.4x), diminished cursor displacement (0.5x).")
    add_bullet(doc, "Perplexed:", "Moderate tab alternation, extended idle intervals (2.0x baseline), reduced interaction activity, amplified segment repetitions (2.5x tendency), reduced playback velocity.")
    add_bullet(doc, "Disengaged:", "Moderate tab alternation, extended idle accumulation (2.5x), minimal interaction activity (0.3x), amplified segment skipping (2.5x tolerance), elevated playback velocity.")

    add_body_text(doc,
        "Temporal coherence within sessions is enforced through a Markov state "
        "persistence mechanism: each successive snapshot retains the preceding "
        "cognitive condition with probability 0.6-0.9 (per learner profile), with "
        "state transitions following behaviorally plausible transition matrices."
    )

    add_subsection_heading(doc, "B. Corpus Validation Protocol")
    add_body_text(doc,
        "The generated corpus undergoes a six-point statistical validation "
        "regimen: (1) completeness verification confirming zero missing values "
        "across all 40,000 records; (2) range validation confirming all features "
        "reside within physically plausible bounds; (3) class equilibrium "
        "verification confirming exact 10,000-record-per-class distribution; "
        "(4) temporal ordering confirmation within sessions; (5) per-learner "
        "consistency validation against assigned baseline profiles; and (6) "
        "feature discriminability testing via one-way ANOVA confirming "
        "statistically significant inter-class differences (p < 0.05) for "
        "every behavioral feature."
    )

    # ========== VI. FEATURE ENGINEERING ==========
    add_section_heading(doc, "VI. FEATURE TRANSFORMATION AND ENGAGEMENT METRIC")

    add_subsection_heading(doc, "A. Feature Transformation Pipeline")
    add_body_text(doc,
        "The raw corpus contains 7 behavioral dimensions per observation. "
        "The feature transformation module expands these into 76 classification-"
        "ready dimensions through five transformation categories:"
    )

    add_bullet(doc, "Temporal Lag Features (30 dimensions):",
        "For each of 6 core behavioral channels, values from the preceding 5 snapshots within the same session are captured, enabling tree-based classifiers to detect within-session behavioral trajectories.")
    add_bullet(doc, "Rolling Aggregate Features (18 dimensions):",
        "A 3-snapshot sliding window computes arithmetic mean, standard deviation, and maximum for each core channel, capturing short-horizon behavioral volatility patterns.")
    add_bullet(doc, "First-Order Difference Features (6 dimensions):",
        "Consecutive snapshot differences for each core channel capture behavioral acceleration and deceleration dynamics.")
    add_bullet(doc, "Cross-Signal Product Features (5 dimensions):",
        "Multiplicative combinations designed to amplify cognitively meaningful behavioral co-occurrences: perplexity signal (idle x replays), disengagement signal (idle x skips x speed excess), wandering signal (tabs / (clicks+1)), involvement signal (clicks x cursor / 1000), and activity ratio.")
    add_bullet(doc, "Learner-Level Deviation Features (7 dimensions):",
        "Z-score standardization of each channel against the individual learner's historical distribution, quantifying atypicality relative to personal behavioral norms.")

    add_body_text(doc,
        "Additionally, session position features (normalized progress within "
        "session and discrete session phase encoding) provide contextual "
        "information regarding observation timing within the study session."
    )

    add_subsection_heading(doc, "B. Dynamic Engagement Metric")
    add_body_text(doc,
        "The engagement metric yields a continuous 0-100 value for each "
        "observation through a five-stage computation procedure: "
        "(1) Base initialization at 70 representing neutral involvement. "
        "(2) Weighted signal contribution where each behavioral channel "
        "modifies the base according to configured coefficients: tab "
        "alternations (-3.0 per event), idle duration (-0.15 per second), "
        "click interactions (+0.3 per event), cursor displacement (+0.005 "
        "per pixel), segment repetitions (-1.5 per event), segment skips "
        "(-2.5 per event), and velocity deviation from unity (-10.0 per unit). "
        "(3) Baseline calibration expressing signals as deviations from personal "
        "historical means when a learner baseline exists. "
        "(4) Temporal attenuation with decay factor alpha = 0.85 per interval "
        "giving greater weight to recent behavioral observations. "
        "(5) Rolling stabilization through 3-snapshot averaging followed by "
        "range clamping to [0, 100]."
    )

    add_body_text_no_indent(doc,
        "The engagement metric for observation t is formalized as:"
    )

    # Equation
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("S(t) = clamp( (1/W) * ")
    run.font.size = Pt(10)
    run.font.italic = True
    run.font.name = "Times New Roman"
    run2 = p.add_run("sum")
    run2.font.size = Pt(10)
    run2.font.name = "Times New Roman"
    run3 = p.add_run("[alpha^i * f(t-i)], 0, 100 )       (1)")
    run3.font.size = Pt(10)
    run3.font.italic = True
    run3.font.name = "Times New Roman"

    add_body_text(doc,
        "where f(t) denotes the raw weighted score at time t, alpha = 0.85 "
        "represents the temporal attenuation coefficient, and W = 3 specifies "
        "the stabilization window breadth."
    )

    # ========== VII. CLASSIFICATION MODELS ==========
    add_section_heading(doc, "VII. CLASSIFICATION ARCHITECTURES")

    add_body_text(doc,
        "Three classification architectures are trained and evaluated on the "
        "transformed corpus using an 80/20 stratified partition with 5-fold "
        "stratified cross-validation."
    )

    add_subsection_heading(doc, "A. Bagged Decision Forest (Random Forest)")
    add_body_text(doc,
        "An ensemble of 200 independently grown decision trees is configured "
        "with maximum depth 20, minimum partition threshold 5 observations, "
        "minimum leaf population 2, and balanced class weighting. The model "
        "consumes the complete 76-dimension transformed feature space. Feature "
        "importance extraction using the mean impurity reduction criterion "
        "reveals that temporal lag features of tab alternation and the "
        "perplexity/wandering cross-signal products rank among the most "
        "discriminative dimensions."
    )

    add_subsection_heading(doc, "B. Gradient-Boosted Trees (XGBoost)")
    add_body_text(doc,
        "A gradient-boosted ensemble of 200 sequential trees is configured "
        "with maximum depth 8, shrinkage rate 0.1, row subsampling fraction "
        "0.8, and column subsampling fraction 0.8 per tree. The multi-class "
        "soft probability objective with four output categories drives the "
        "boosting iterations. This architecture achieves the highest "
        "discriminative performance among the three candidates and is "
        "therefore designated as the primary real-time inference model "
        "deployed within the processing backend."
    )

    add_subsection_heading(doc, "C. Gated Recurrent Network (LSTM)")
    add_body_text(doc,
        "A Long Short-Term Memory network processes ordered sequences of "
        "5 consecutive observations, each represented by 8 raw features "
        "(7 behavioral channels plus the engagement metric). The architecture "
        "comprises two stacked LSTM layers (128 and 64 recurrent units "
        "respectively) with dropout regularization (0.3 feed-forward, 0.2 "
        "recurrent), batch normalization after each recurrent layer, "
        "a 64-unit dense projection with ReLU activation, and a 4-unit "
        "softmax output layer. Optimization employs Adam (learning rate "
        "0.001) with early termination (patience 5 epochs) on a 20% "
        "validation partition, maximum 50 epochs, batch size 64."
    )

    add_body_text(doc,
        "The recurrent architecture operates on raw temporal sequences "
        "without engineered features, relying on its gated memory mechanisms "
        "to discover temporal dependencies directly from ordered behavioral "
        "data. While it does not match the tree-based models in aggregate "
        "accuracy, it captures sequential patterns such as progressive "
        "perplexity accumulation across consecutive observations that "
        "complement the feature-engineered approach."
    )

    # ========== VIII. PERSONALIZATION ==========
    add_section_heading(doc, "VIII. PER-LEARNER MODEL PERSONALIZATION")

    add_body_text(doc,
        "The global classifiers are optimized across the full population of "
        "synthetic learner profiles. However, individual learners may exhibit "
        "behavioral signatures that deviate substantially from population "
        "norms. A learner who habitually alternates tabs at elevated frequency "
        "may appear wandering to a population-calibrated model even when "
        "genuinely attentive. The following progressive personalization "
        "pipeline addresses this limitation:"
    )

    add_bullet(doc, "Activation Criteria:",
        "A personal model is constructed only after the learner accumulates a minimum of 300 observations spanning at least 3 distinct cognitive condition classes with no fewer than 15 observations per represented class.")
    add_bullet(doc, "Feature Construction:",
        "The personal model's input matrix is derived exclusively from the individual learner's observation history, with rolling statistics and deviation features computed against that learner's own distributional parameters.")
    add_bullet(doc, "Training Configuration:",
        "A dedicated Random Forest classifier (100 trees, depth 12, balanced weighting) is fitted to the personal data and serialized for persistent storage. A minimum 5-fold cross-validation F1 threshold of 0.60 gates model acceptance.")
    add_bullet(doc, "Incremental Refinement:",
        "After initial 300-observation training, the model undergoes retraining every 50 new observations to incorporate evolving behavioral patterns.")
    add_bullet(doc, "Graceful Degradation:",
        "When the personal model is absent or when accumulated data lacks sufficient class diversity, the system seamlessly reverts to the global gradient-boosted classifier.")

    # ========== IX. ADAPTIVE ENGINE ==========
    add_section_heading(doc, "IX. ADAPTIVE MEDIATION ENGINE")

    add_body_text(doc,
        "The adaptive mediation module translates cognitive condition "
        "classifications and engagement metric values into pedagogical "
        "actions through a deterministic rule-based intervention generator "
        "with configurable activation thresholds."
    )

    add_table_ieee(doc,
        headers=["Condition", "Trigger Criteria", "Mediation Action"],
        rows=[
            ["Perplexed", "Score < 40, replays > 3", "Display contextual hint"],
            ["Disengaged", "Score < 35, skips > 3", "Suggest advanced content"],
            ["Wandering", "Score < 30, tabs > 5", "Deliver refocus prompt"],
            ["Critical", "Score < 20 (any state)", "Alert instructor directly"],
        ],
        caption="TABLE II: Adaptive Mediation Mapping"
    )

    add_body_text(doc,
        "The engine maintains a circular buffer of the 10 most recent "
        "condition observations per learner. Pattern detection logic "
        "identifies sustained adverse trajectories, including three "
        "consecutive perplexed classifications, monotonically declining "
        "engagement scores across five observations, and four non-attentive "
        "conditions within the most recent five snapshots. These temporal "
        "patterns trigger escalated mediation even when individual "
        "observations fall marginally above their respective activation "
        "thresholds. Mediations are prioritized by severity (critical > "
        "wandering > disengaged > perplexed) ensuring the most urgent "
        "response takes precedence under concurrent condition satisfaction."
    )

    # ========== X. ANALYTICS CONSOLE ==========
    add_section_heading(doc, "X. ANALYTICS CONSOLE")

    add_body_text(doc,
        "The Streamlit-based analytics console furnishes educators with a "
        "password-protected monitoring interface comprising seven functional "
        "views:"
    )

    add_numbered_item(doc, 1,
        "Aggregate Overview: Population-wide statistics including enrolled learner count, cumulative observation volume, mean engagement score, predominant cognitive condition, and temporal breakdowns. Visualizations include engagement score distribution histograms and cognitive condition proportion charts.")
    add_numbered_item(doc, 2,
        "Learner Roster: Sortable listing displaying per-learner mean engagement score, observation count, dominant condition, detected study pattern, and mean behavioral metrics with miniature progress indicators.")
    add_numbered_item(doc, 3,
        "Individual Analysis: Comprehensive per-learner analytics including engagement score time series, condition transition timelines, behavioral radar charts comparing individual profiles against population means, and session-level breakdowns.")
    add_numbered_item(doc, 4,
        "Real-Time Monitor: Auto-refreshing display of currently active learners with latest engagement scores, predicted cognitive conditions, and recent behavioral readings with sparkline trajectory visualization.")
    add_numbered_item(doc, 5,
        "Personalization Status: Training status for per-learner models including sample volumes, class distributions, and cross-validation accuracy comparisons against the global classifier.")
    add_numbered_item(doc, 6,
        "Classifier Comparison: Side-by-side evaluation of all three global classifiers with accuracy, F1 scores, per-class precision/recall, confusion matrices, ROC curves, and feature importance rankings.")
    add_numbered_item(doc, 7,
        "Corpus Explorer: Interactive exploration of the training corpus with descriptive statistics, correlation heatmaps, and filterable data tables.")

    # ========== XI. EXPERIMENTAL RESULTS ==========
    add_section_heading(doc, "XI. EXPERIMENTAL EVALUATION")

    add_subsection_heading(doc, "A. Aggregate Classification Performance")
    add_body_text(doc,
        "Table III reports the performance of each classification architecture "
        "on the held-out evaluation partition (8,000 observations, 2,000 per "
        "cognitive condition class)."
    )

    add_table_ieee(doc,
        headers=["Architecture", "Accuracy", "F1 (Weighted)", "CV Accuracy"],
        rows=[
            ["Bagged Forest", "95.84%", "0.9584", "95.72%"],
            ["Gradient Boosted*", "96.60%", "0.9660", "96.61%"],
            ["Gated Recurrent", "91.69%", "0.9167", "---"],
        ],
        caption="TABLE III: Classification Performance Summary"
    )

    p = add_body_text_no_indent(doc, "* Designates the selected primary inference model.")
    p.runs[0].font.size = Pt(8)
    p.runs[0].font.italic = True

    add_subsection_heading(doc, "B. Per-Class Discrimination Analysis")
    add_body_text(doc,
        "Table IV presents per-class F1 scores for each architecture, "
        "revealing consistent patterns across all three classifier families."
    )

    add_table_ieee(doc,
        headers=["Architecture", "Attentive", "Perplexed", "Disengaged", "Wandering"],
        rows=[
            ["Bagged Forest", "0.983", "0.983", "0.940", "0.927"],
            ["Grad. Boosted", "0.988", "0.988", "0.949", "0.938"],
            ["Gated Recurrent", "0.981", "0.959", "0.879", "0.847"],
        ],
        caption="TABLE IV: Per-Class F1 Scores"
    )

    add_body_text(doc,
        "All three architectures achieve their strongest discrimination on "
        "the attentive and perplexed classes and their weakest on the "
        "wandering class. This asymmetry stems from behavioral overlap "
        "between wandering and disengaged conditions: both manifest reduced "
        "interaction frequency and elevated idle accumulation, with the "
        "distinguishing factor being primarily tab alternation frequency "
        "and skip behavior -- signals that can co-occur across both conditions."
    )

    add_body_text(doc,
        "The attentive and perplexed classes exhibit strongly divergent "
        "behavioral signatures enabling reliable separation: attentive "
        "learners demonstrate elevated cursor activity with minimal segment "
        "repetitions, while perplexed learners show amplified repetition "
        "counts with diminished cursor displacement and extended idle "
        "durations."
    )

    add_subsection_heading(doc, "C. Cross-Validation Stability Analysis")
    add_body_text(doc,
        "The bagged forest and gradient-boosted architectures demonstrate "
        "high cross-validation stability with standard deviations of 0.0017 "
        "and 0.002, respectively, across 5 stratified folds. These narrow "
        "confidence intervals indicate absence of overfitting to particular "
        "data partitions and confirm that the engineered feature space "
        "provides consistent discriminative capacity across different "
        "subsets of the learner population."
    )

    add_subsection_heading(doc, "D. Architectural Comparison Analysis")
    add_body_text(doc,
        "The gated recurrent architecture's lower accuracy (91.69% versus "
        "96.60% for the gradient-boosted model) is attributable to two "
        "principal factors. First, it operates on merely 8 raw dimensions "
        "per temporal step, while the tree-based architectures benefit from "
        "76 engineered dimensions that encode temporal patterns explicitly "
        "through lag values and rolling aggregates. Second, the fixed "
        "sequence length of 5 observations constrains the temporal horizon "
        "the recurrent network can observe, whereas equivalent information "
        "is available to tree models through the 5-step lagged features "
        "without architectural processing constraints."
    )

    add_body_text(doc,
        "Despite this accuracy differential, the gated recurrent "
        "architecture retains value as a complementary model because it "
        "processes raw temporal sequences without manual feature engineering "
        "-- an advantage when the system encounters behavioral patterns not "
        "anticipated during feature design. Training terminated after 33 "
        "epochs via early stopping with final validation accuracy of 90.97%."
    )

    # ========== XII. ETHICAL CONSIDERATIONS ==========
    add_section_heading(doc, "XII. ETHICAL CONSIDERATIONS AND PRIVACY SAFEGUARDS")

    add_body_text_no_indent(doc,
        "The system incorporates several privacy-preserving architectural decisions:"
    )

    add_bullet(doc, "Navigation Opacity:",
        "The extension captures aggregate behavioral counts (e.g., '5 tab alternations') but never records which external destinations the learner visited, preserving browsing history confidentiality.")
    add_bullet(doc, "Consent-Gated Activation:",
        "Learners manually initiate and terminate each monitoring session. No background telemetry collection occurs without explicit voluntary action.")
    add_bullet(doc, "Bidirectional Transparency:",
        "Learners view their own real-time engagement scores and behavioral breakdowns through the extension interface, ensuring the monitoring process remains visible and comprehensible.")
    add_bullet(doc, "Data Minimization:",
        "Only behavioral signal counts and derived metrics are persisted. No keystroke content, screen recordings, camera feeds, or personally identifiable information beyond the self-selected learner identifier is captured.")
    add_bullet(doc, "Local-First Architecture:",
        "The default configuration persists all data locally. Cloud database connectivity is optional and requires explicit institutional configuration.")

    # ========== XIII. CONCLUSION ==========
    add_section_heading(doc, "XIII. CONCLUSION AND FUTURE DIRECTIONS")

    add_body_text(doc,
        "This manuscript presented a complete cognitive state monitoring "
        "architecture that addresses the observability deficit in browser-"
        "based distance learning environments. By harvesting eight behavioral "
        "channels through a lightweight browser extension and mapping them to "
        "four cognitive conditions through ensemble and recurrent classifiers, "
        "the platform provides educators with real-time visibility into "
        "engagement quality -- distinguishing not merely whether learners are "
        "present but how they are cognitively processing the instructional "
        "material."
    )

    add_body_text(doc,
        "The gradient-boosted tree classifier achieved 96.60% accuracy "
        "with 0.9660 weighted F1 score, establishing that browser-level "
        "behavioral telemetry provides sufficient discriminative information "
        "for reliable four-class cognitive condition classification. The "
        "per-learner personalization mechanism ensures classification adapts "
        "to individual behavioral norms progressively, and the adaptive "
        "mediation engine translates inferences into actionable pedagogical "
        "interventions in real time."
    )

    add_body_text(doc,
        "Several promising directions warrant subsequent investigation. "
        "First, incorporation of gaze tracking through standard webcams "
        "as a supplementary input modality could sharpen discrimination "
        "between the wandering and disengaged conditions, which presently "
        "exhibit the highest behavioral overlap. Second, a reinforcement "
        "learning formulation for intervention selection, optimizing not "
        "only which mediation to deliver but when to deliver it based on "
        "observed learner responses to prior mediations, could supersede "
        "the current deterministic engine. Third, integration with "
        "institutional learning management systems would enable correlation "
        "of real-time cognitive condition classifications with longitudinal "
        "academic outcomes. Fourth, an online model refinement pipeline "
        "continuously updating the global classifier as authentic learner "
        "data accumulates would progressively reduce dependence on synthetic "
        "pre-training data. Finally, extending the telemetry acquisition "
        "layer to mobile educational platforms through companion applications "
        "would broaden applicability to tablet-based instructional contexts."
    )

    # ========== REFERENCES ==========
    add_section_heading(doc, "REFERENCES")

    refs = [
        '[1] Y. Wang, Z. Wang, and S. Cheng, "Attention-level evaluation based on EEG signals for learning environments," IEEE Access, vol. 7, pp. 145847-145858, 2019.',
        '[2] C. Romero and S. Ventura, "Educational data mining and learning analytics: An updated survey," WIREs Data Mining and Knowledge Discovery, vol. 10, no. 3, e1355, 2020.',
        '[3] J. Whitehill, Z. Serpell, Y.-C. Lin, A. Foster, and J. R. Movellan, "The faces of engagement: Automatic recognition of student engagement from facial expressions," IEEE Trans. Affective Computing, vol. 5, no. 1, pp. 86-98, 2014.',
        '[4] M. A. A. Dewan, M. Murshed, and F. Lin, "Engagement detection in online learning: A review," Smart Learning Environments, vol. 6, no. 1, pp. 1-20, 2019.',
        '[5] R. S. Baker, A. T. Corbett, K. R. Koedinger, and A. Z. Wagner, "Off-task behavior in the cognitive tutor classroom: When students game the system," in Proc. SIGCHI Conf. Human Factors in Computing Systems, pp. 383-390, 2004.',
        '[6] D. Gasevic, S. Dawson, and G. Siemens, "Let\'s not forget: Learning analytics are about learning," TechTrends, vol. 59, no. 1, pp. 64-71, 2015.',
        '[7] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, pp. 785-794, 2016.',
        '[8] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.',
        '[9] L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.',
        '[10] A. L. Dyckhoff, D. Zielke, M. Bultmann, M. A. Chatti, and U. Schroeder, "Design and implementation of a learning analytics toolkit for teachers," Educational Technology and Society, vol. 15, no. 3, pp. 58-76, 2012.',
        '[11] S. K. D\'Mello, S. D. Craig, A. Witherspoon, B. McDaniel, and A. Graesser, "Automatic detection of learner affect from conversational cues," User Modeling and User-Adapted Interaction, vol. 18, no. 1, pp. 45-80, 2008.',
        '[12] P. Goldberg et al., "Attentive or not? Toward a machine learning approach to assessing students visible engagement," Educational Psychology Review, vol. 33, no. 1, pp. 27-49, 2021.',
    ]
    for ref in refs:
        add_reference(doc, ref)

    # ========== FINAL SECTION PROPERTIES (for the last section) ==========
    # Make the final section also 2-column
    last_section = doc.sections[-1]
    make_section_two_col(last_section)

    # ========== SAVE ==========
    output_dir = os.path.dirname(os.path.abspath(__file__))
    docx_path = os.path.join(output_dir, "IEEE_Research_Paper.docx")
    doc.save(docx_path)
    print(f"DOCX saved to: {docx_path}")

    # Convert to PDF
    try:
        from docx2pdf import convert
        pdf_path = os.path.join(output_dir, "IEEE_Research_Paper.pdf")
        print("Converting to PDF via Microsoft Word...")
        convert(docx_path, pdf_path)
        print(f"PDF saved to: {pdf_path}")
    except Exception as e:
        print(f"PDF conversion note: {e}")
        print("The .docx file is ready. Open in Word and use File > Save As > PDF.")

    return docx_path


if __name__ == "__main__":
    path = generate_paper()
    print(f"\nDone: {path}")
