"""
IEEE-Format 2-Column Research Paper Generator
Generates a professional PDF using fpdf2 with dual-column layout.
"""

from fpdf import FPDF
import os
import textwrap
import re

class IEEEPaper(FPDF):
    """Custom PDF class for IEEE-style 2-column layout."""

    def __init__(self):
        super().__init__('P', 'mm', 'Letter')
        self.set_auto_page_break(auto=True, margin=20)
        self.col_width = 82  # mm per column
        self.col_gap = 6     # mm gap between columns
        self.left_margin_val = 15
        self.current_col = 0  # 0 = left, 1 = right
        self.col_y = [0, 0]   # track y position per column
        self.in_two_col = False
        self.page_bottom = 257  # mm from top
        self.ref_counter = 0

    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 10, str(self.page_no()), align='C')

    def write_title_block(self, title, authors, affiliation, email):
        """Write the title section (full width)."""
        self.set_font('Helvetica', 'B', 16)
        self.multi_cell(0, 7, title, align='C')
        self.ln(4)
        self.set_font('Helvetica', '', 11)
        self.cell(0, 5, authors, align='C', new_x="LMARGIN", new_y="NEXT")
        self.set_font('Helvetica', 'I', 9)
        self.cell(0, 5, affiliation, align='C', new_x="LMARGIN", new_y="NEXT")
        self.set_font('Helvetica', '', 9)
        self.cell(0, 5, email, align='C', new_x="LMARGIN", new_y="NEXT")
        self.ln(4)

    def start_two_col(self):
        """Begin two-column mode."""
        self.in_two_col = True
        self.current_col = 0
        self.col_y = [self.get_y(), self.get_y()]

    def get_col_x(self, col):
        if col == 0:
            return self.left_margin_val
        else:
            return self.left_margin_val + self.col_width + self.col_gap

    def switch_to_col(self, col):
        self.current_col = col
        self.set_xy(self.get_col_x(col), self.col_y[col])

    def check_col_break(self, needed_height=10):
        """Check if we need to switch columns or pages."""
        if self.get_y() + needed_height > self.page_bottom:
            if self.current_col == 0:
                # Switch to right column
                self.current_col = 1
                self.set_xy(self.get_col_x(1), self.col_y[1])
                if self.get_y() + needed_height > self.page_bottom:
                    self.add_page()
                    self.col_y = [self.t_margin + 2, self.t_margin + 2]
                    self.current_col = 0
                    self.set_xy(self.get_col_x(0), self.col_y[0])
            else:
                self.add_page()
                self.col_y = [self.t_margin + 2, self.t_margin + 2]
                self.current_col = 0
                self.set_xy(self.get_col_x(0), self.col_y[0])

    def write_in_col(self, text, font='Helvetica', style='', size=9, align='J', line_height=3.8):
        """Write text in the current column."""
        self.set_font(font, style, size)
        x = self.get_col_x(self.current_col)

        lines = []
        for paragraph in text.split('\n'):
            if paragraph.strip() == '':
                lines.append('')
                continue
            # Word wrap to column width
            words = paragraph.split()
            current_line = ''
            for word in words:
                test = current_line + ' ' + word if current_line else word
                if self.get_string_width(test) <= self.col_width - 2:
                    current_line = test
                else:
                    if current_line:
                        lines.append(current_line)
                    current_line = word
            if current_line:
                lines.append(current_line)

        for line in lines:
            self.check_col_break(line_height + 1)
            self.set_x(x)
            if line == '':
                self.ln(line_height * 0.6)
            else:
                self.cell(self.col_width, line_height, line, new_x="LMARGIN", new_y="NEXT")
            self.col_y[self.current_col] = self.get_y()

    def write_section_header(self, number, title):
        """Write a section header in IEEE style."""
        self.check_col_break(12)
        self.ln(2)
        self.col_y[self.current_col] = self.get_y()
        x = self.get_col_x(self.current_col)
        self.set_x(x)
        self.set_font('Helvetica', 'B', 10)
        header_text = f"{number}. {title.upper()}" if number else title.upper()
        self.cell(self.col_width, 5, header_text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
        self.col_y[self.current_col] = self.get_y()

    def write_subsection_header(self, label, title):
        """Write a subsection header."""
        self.check_col_break(10)
        self.ln(1.5)
        self.col_y[self.current_col] = self.get_y()
        x = self.get_col_x(self.current_col)
        self.set_x(x)
        self.set_font('Helvetica', 'I', 9.5)
        self.cell(self.col_width, 4.5, f"{label} {title}", new_x="LMARGIN", new_y="NEXT")
        self.ln(0.8)
        self.col_y[self.current_col] = self.get_y()

    def write_abstract(self, text):
        """Write the abstract section (full width, indented)."""
        self.set_font('Helvetica', 'B', 9)
        self.cell(0, 5, 'Abstract', new_x="LMARGIN", new_y="NEXT")
        indent = 8
        self.set_font('Helvetica', 'I', 9)
        self.set_x(self.l_margin + indent)
        self.multi_cell(self.epw - 2 * indent, 4, text, align='J')
        self.ln(2)

    def write_keywords(self, keywords):
        """Write keywords section."""
        self.set_font('Helvetica', 'B', 9)
        kw_label = 'Keywords: '
        self.set_x(self.l_margin + 8)
        w1 = self.get_string_width(kw_label)
        self.cell(w1, 4, kw_label)
        self.set_font('Helvetica', 'I', 9)
        self.multi_cell(self.epw - 16 - w1, 4, keywords)
        self.ln(3)

    def write_table(self, headers, rows, col_widths=None, title=None, font_size=7.5):
        """Write a table in the current column."""
        self.check_col_break(8 + len(rows) * 4.5)
        x_start = self.get_col_x(self.current_col)

        if title:
            self.set_x(x_start)
            self.set_font('Helvetica', 'B', 8)
            self.cell(self.col_width, 4, title, align='C', new_x="LMARGIN", new_y="NEXT")
            self.ln(1)
            self.col_y[self.current_col] = self.get_y()

        if col_widths is None:
            col_widths = [self.col_width / len(headers)] * len(headers)

        row_h = 4.2

        # Header
        self.set_x(x_start)
        self.set_font('Helvetica', 'B', font_size)
        # Top line
        self.line(x_start, self.get_y(), x_start + sum(col_widths), self.get_y())
        self.ln(0.5)
        self.set_x(x_start)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], row_h, h, align='C')
        self.ln(row_h)
        # Line under header
        self.line(x_start, self.get_y(), x_start + sum(col_widths), self.get_y())
        self.ln(0.5)

        # Rows
        self.set_font('Helvetica', '', font_size)
        for row in rows:
            self.check_col_break(row_h + 1)
            self.set_x(x_start)
            for i, cell_val in enumerate(row):
                a = 'C' if i > 0 else 'L'
                self.cell(col_widths[i], row_h, str(cell_val), align=a)
            self.ln(row_h)

        # Bottom line
        self.line(x_start, self.get_y(), x_start + sum(col_widths), self.get_y())
        self.ln(2)
        self.col_y[self.current_col] = self.get_y()

    def write_equation(self, eq_text, eq_num=None):
        """Write a centered equation in the column."""
        self.check_col_break(8)
        x = self.get_col_x(self.current_col)
        self.set_x(x)
        self.set_font('Helvetica', 'I', 9)
        if eq_num:
            self.cell(self.col_width - 15, 6, eq_text, align='C')
            self.set_font('Helvetica', '', 9)
            self.cell(15, 6, f"({eq_num})", align='R', new_x="LMARGIN", new_y="NEXT")
        else:
            self.cell(self.col_width, 6, eq_text, align='C', new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
        self.col_y[self.current_col] = self.get_y()

    def write_bullet(self, bold_part, text, indent=3):
        """Write a bullet point."""
        self.check_col_break(8)
        x = self.get_col_x(self.current_col) + indent
        self.set_x(x)
        self.set_font('Helvetica', '', 8)
        bullet = "- "
        bw = self.get_string_width(bullet)
        self.cell(bw, 3.5, bullet)

        if bold_part:
            self.set_font('Helvetica', 'B', 8)
            bpw = self.get_string_width(bold_part + " ")
            self.cell(bpw, 3.5, bold_part + " ")

        self.set_font('Helvetica', '', 8)
        remaining_w = self.col_width - indent - bw - (bpw if bold_part else 0) - 2

        # Word wrap remaining text
        words = text.split()
        current_line = ''
        first = True
        for word in words:
            test = current_line + ' ' + word if current_line else word
            w = remaining_w if first else self.col_width - indent - 4
            if self.get_string_width(test) <= w:
                current_line = test
            else:
                if first:
                    self.cell(remaining_w, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")
                    first = False
                else:
                    self.set_x(x + 4)
                    self.cell(w, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")
                current_line = word
        if current_line:
            if first:
                self.cell(remaining_w, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")
            else:
                self.set_x(x + 4)
                self.cell(self.col_width - indent - 4, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")

        self.ln(0.8)
        self.col_y[self.current_col] = self.get_y()

    def write_numbered_item(self, number, text, indent=3):
        """Write a numbered item."""
        self.check_col_break(8)
        x = self.get_col_x(self.current_col) + indent
        self.set_x(x)
        self.set_font('Helvetica', '', 8)
        num_str = f"{number}) "
        nw = self.get_string_width(num_str)
        self.cell(nw, 3.5, num_str)

        remaining_w = self.col_width - indent - nw - 2
        words = text.split()
        current_line = ''
        first = True
        for word in words:
            test = current_line + ' ' + word if current_line else word
            w = remaining_w if first else self.col_width - indent - 4
            if self.get_string_width(test) <= w:
                current_line = test
            else:
                if first:
                    self.cell(remaining_w, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")
                    first = False
                else:
                    self.set_x(x + 4)
                    self.cell(w, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")
                current_line = word
        if current_line:
            if first:
                self.cell(remaining_w, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")
            else:
                self.set_x(x + 4)
                self.cell(self.col_width - indent - 4, 3.5, current_line, new_x="LMARGIN", new_y="NEXT")

        self.ln(0.8)
        self.col_y[self.current_col] = self.get_y()


def generate_paper():
    pdf = IEEEPaper()
    pdf.add_page()
    pdf.set_margins(15, 12, 15)
    pdf.set_y(12)

    # ===== TITLE BLOCK =====
    pdf.write_title_block(
        "Intelligent Cognitive State Inference and Adaptive\nPedagogical Mediation in Browser-Based\nDistance Learning Platforms",
        "Priyansh Kabra",
        "Department of Computer Science and Engineering",
        "kabrapriyansh12@gmail.com"
    )

    # ===== ABSTRACT =====
    abstract = (
        "Contemporary distance learning ecosystems rely predominantly on superficial "
        "completion indicators such as video consumption percentages and assessment "
        "submission timestamps to approximate learner involvement, thereby failing to "
        "capture the nuanced cognitive processing underlying each study session. This "
        "manuscript introduces a comprehensive monitoring architecture that harvests "
        "granular interaction telemetry from browser-based educational activities via "
        "a lightweight Chrome extension, maps each observational record to one of "
        "four discrete cognitive conditions (attentive, wandering, perplexed, or "
        "disengaged) through trained ensemble and recurrent classification pipelines, "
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
    pdf.write_abstract(abstract)

    keywords = ("cognitive state inference, learner engagement analytics, "
                "behavioral telemetry, ensemble classification, browser-based monitoring, "
                "adaptive pedagogical mediation, personalized learning")
    pdf.write_keywords(keywords)

    # ===== START TWO-COLUMN =====
    pdf.start_two_col()

    # ===== I. INTRODUCTION =====
    pdf.write_section_header("I", "Introduction")

    pdf.write_in_col(
        "The proliferation of internet-mediated instruction over the preceding "
        "decade has surfaced a critical observability deficit: instructors delivering "
        "curricular material through digital channels are deprived of the spontaneous "
        "perceptual cues that physical classroom settings inherently supply. Within "
        "a conventional lecture hall, an educator can discern glazed expressions, "
        "restless posture shifts, or furrowed brows and modulate delivery "
        "accordingly. Digital delivery mechanisms eliminate these non-verbal "
        "channels, constraining educators to retrospective indicators such as "
        "assignment completion timestamps, assessment scores, and aggregate "
        "platform dwell durations, none of which illuminate the moment-to-moment "
        "cognitive trajectory of the individual learner."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
        "This observability gap carries tangible pedagogical consequences. "
        "A learner who repeatedly rewinds a video segment due to comprehension "
        "difficulty receives no differentiated support compared to one progressing "
        "fluently. A disengaged learner who has already internalized the presented "
        "material continues at an identical pace as one genuinely absorbing new "
        "concepts. Without awareness of cognitive condition, the platform administers "
        "uniform treatment to heterogeneous learner populations, forfeiting "
        "opportunities for timely, condition-appropriate instructional adjustments."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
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
    pdf.write_in_col("")
    pdf.write_in_col(
        "The present work occupies a strategically productive intermediate "
        "position. It harvests behavioral telemetry that emerges organically during "
        "browser-mediated study activities, including tab alternation patterns, "
        "cursor displacement trajectories, interaction frequency profiles, "
        "video manipulation behaviors (segment repetitions, forward jumps, "
        "velocity adjustments), quiescent intervals, suspension durations, and "
        "browser departure episodes, subsequently mapping these composite signals "
        "to four cognitive conditions through supervised classification pipelines. "
        "The architecture demands no specialized apparatus beyond the Chrome "
        "browser already employed for educational access, yet delivers substantially "
        "richer engagement insight than conventional platform-level analytics."
    )
    pdf.write_in_col("")
    pdf.write_in_col("The principal contributions of this work encompass:")
    pdf.write_in_col("")

    contributions = [
        ("1)", "A behavioral telemetry acquisition subsystem realized as a Chrome Manifest V3 extension capturing eight distinct interaction channels with per-snapshot temporal granularity."),
        ("2)", "A dynamic engagement metric formulation combining weighted behavioral contributions, individualized baseline calibration, exponential temporal attenuation, and rolling stabilization to yield a continuous 0-100 score."),
        ("3)", "A feature transformation pipeline expanding 7 raw behavioral channels into 76 classification-ready dimensions through temporal lags, rolling aggregates, cross-signal products, and learner-level standardization."),
        ("4)", "Systematic comparison of three classification architectures on a balanced synthetic corpus of 40,000 annotated observations spanning 200 learner profiles."),
        ("5)", "A progressive personalization mechanism training per-learner classifiers upon accumulation of sufficient individual behavioral history with automatic periodic refinement."),
        ("6)", "A fully deployed operational platform integrating telemetry capture, real-time inference, adaptive mediation, cloud-hosted persistence, and a seven-view analytics console for educator oversight.")
    ]
    for num, text in contributions:
        pdf.write_numbered_item(num, text)

    # ===== II. RELATED WORK =====
    pdf.write_section_header("II", "Literature Survey")

    pdf.write_in_col(
        "Engagement detection in digital educational settings has been "
        "investigated through multiple sensing modalities. Neurophysiological "
        "methods utilizing EEG waveform analysis have demonstrated capacity to "
        "differentiate attentive from inattentive mental states with accuracies "
        "surpassing 85% under controlled laboratory protocols [1]. Nevertheless, "
        "such approaches necessitate dedicated sensor apparatus and constrained "
        "recording environments that resist generalization to domestic online "
        "study contexts."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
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
    pdf.write_in_col("")
    pdf.write_in_col(
        "Interaction log analysis represents the least invasive approach "
        "category. Baker and colleagues pioneered detection of task-avoidant "
        "behavior from intelligent tutoring system interaction records [5]. "
        "Subsequent investigations have applied statistical learning to "
        "learning management system logs for at-risk learner identification, "
        "though these typically operate at coarse temporal scales (per-session "
        "or per-week) rather than the per-snapshot resolution essential for "
        "immediate intervention [6]."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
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

    # ===== III. SYSTEM ARCHITECTURE =====
    pdf.write_section_header("III", "System Architecture")

    pdf.write_in_col(
        "The platform comprises four cooperating subsystems interconnected "
        "through a RESTful API stratum. The architectural decomposition "
        "enforces separation of concerns while supporting real-time "
        "bidirectional information flow between the client-side telemetry "
        "collector and the server-side analytical engine."
    )
    pdf.write_in_col("")

    pdf.write_subsection_header("A.", "Telemetry Acquisition Stratum")
    pdf.write_in_col(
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
    pdf.write_in_col("")

    pdf.write_subsection_header("B.", "Inference and Processing Stratum")
    pdf.write_in_col(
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
    pdf.write_in_col("")

    pdf.write_subsection_header("C.", "Persistence Stratum")
    pdf.write_in_col(
        "A dual-mode database abstraction layer automatically selects between "
        "SQLite for local development workflows and Neon PostgreSQL for cloud "
        "deployment based on environment variable presence. Five normalized "
        "relational tables persist the complete system state: observation records "
        "(snapshots), session summaries, learner behavioral baselines, "
        "authentication credentials, and learner personalization profiles. The "
        "schema encompasses 58 columns distributed across these five entities."
    )
    pdf.write_in_col("")

    pdf.write_subsection_header("D.", "Visualization and Analytics Stratum")
    pdf.write_in_col(
        "A Streamlit-based analytics console provides password-protected, "
        "seven-view educator oversight deployed on Streamlit Community Cloud. "
        "The console connects to the identical cloud database instance utilized "
        "by the processing backend, ensuring analytical views reflect the same "
        "data informing real-time classification decisions."
    )

    # ===== IV. BEHAVIORAL TELEMETRY ACQUISITION =====
    pdf.write_section_header("IV", "Behavioral Telemetry Acquisition")

    pdf.write_in_col(
        "The Chrome extension harvests eight behavioral channels organized "
        "across two execution contexts. Table I enumerates each channel, "
        "its capture mechanism, and its cognitive relevance within the "
        "four-state classification framework."
    )
    pdf.write_in_col("")

    # Table I
    pdf.write_table(
        headers=["Signal", "Mechanism", "Cognitive Link"],
        rows=[
            ["Tab switches", "tabs.onActivated", "Wandering attention"],
            ["Idle duration", "Idle API + delta", "Disengagement"],
            ["Pause duration", "Video pause/play", "Note-taking"],
            ["Away duration", "Focus changed", "Complete departure"],
            ["Click count", "mousedown events", "Active involvement"],
            ["Cursor travel", "mousemove accum.", "Sustained attention"],
            ["Segment replays", "seeked (backward)", "Comprehension gap"],
            ["Segment skips", "seeked (forward)", "Familiarity/boredom"],
        ],
        col_widths=[20, 27, 33],
        title="TABLE I: Behavioral Channels Captured by the Extension"
    )

    pdf.write_in_col(
        "The background service worker maintains a cumulative session "
        "state object across snapshot boundaries. When the browser window "
        "relinquishes operating system focus, the worker timestamps the "
        "departure instant and increments the tab alternation counter. Upon "
        "focus restoration, it closes the departure interval and resets the "
        "idle accumulator to prevent conflation of external application "
        "usage with in-browser inactivity. The content script implements "
        "a resilient message-passing protocol that tolerates transient "
        "Manifest V3 service worker suspensions and restarts, maintaining "
        "telemetry continuity across these architectural interruptions."
    )

    # ===== V. CORPUS CONSTRUCTION AND VALIDATION =====
    pdf.write_section_header("V", "Corpus Construction and Validation")

    pdf.write_subsection_header("A.", "Synthetic Corpus Generation")
    pdf.write_in_col(
        "Acquiring ground-truth cognitive condition annotations at scale would "
        "necessitate concurrent think-aloud protocols or expert behavioral coding "
        "for each study session, an approach whose cost scales prohibitively. "
        "Accordingly, we construct a synthetic training corpus using behaviorally "
        "grounded generative rules parameterized by established cognitive-behavioral "
        "correlates."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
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
    pdf.write_in_col("")
    pdf.write_in_col(
        "Condition-specific distributional rules modulate feature sampling "
        "relative to each learner's personal baseline profile:"
    )
    pdf.write_in_col("")

    pdf.write_bullet("Attentive:", "Suppressed tab alternation (0.3x tendency), compressed idle intervals (0.5x baseline), elevated interaction and cursor activity (1.2-1.3x baseline), minimal segment manipulation, velocity near unity.")
    pdf.write_bullet("Wandering:", "Amplified tab alternation (3.0x tendency), moderate idle accumulation, substantially reduced interaction activity (0.4x), diminished cursor displacement (0.5x).")
    pdf.write_bullet("Perplexed:", "Moderate tab alternation, extended idle intervals (2.0x baseline), reduced interaction activity, amplified segment repetitions (2.5x tendency), reduced playback velocity.")
    pdf.write_bullet("Disengaged:", "Moderate tab alternation, extended idle accumulation (2.5x), minimal interaction activity (0.3x), amplified segment skipping (2.5x tolerance), elevated playback velocity.")

    pdf.write_in_col("")
    pdf.write_in_col(
        "Temporal coherence within sessions is enforced through a Markov state "
        "persistence mechanism: each successive snapshot retains the preceding "
        "cognitive condition with probability 0.6-0.9 (per learner profile), with "
        "state transitions following behaviorally plausible transition matrices."
    )

    pdf.write_subsection_header("B.", "Corpus Validation Protocol")
    pdf.write_in_col(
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

    # ===== VI. FEATURE ENGINEERING AND ENGAGEMENT METRIC =====
    pdf.write_section_header("VI", "Feature Transformation and Engagement Metric")

    pdf.write_subsection_header("A.", "Feature Transformation Pipeline")
    pdf.write_in_col(
        "The raw corpus contains 7 behavioral dimensions per observation. "
        "The feature transformation module expands these into 76 classification-"
        "ready dimensions through five transformation categories:"
    )
    pdf.write_in_col("")

    pdf.write_bullet("Temporal Lag Features (30 dimensions):", "For each of 6 core behavioral channels, values from the preceding 5 snapshots within the same session are captured, enabling tree-based classifiers to detect within-session behavioral trajectories.")
    pdf.write_bullet("Rolling Aggregate Features (18 dimensions):", "A 3-snapshot sliding window computes arithmetic mean, standard deviation, and maximum for each core channel, capturing short-horizon behavioral volatility patterns.")
    pdf.write_bullet("First-Order Difference Features (6 dimensions):", "Consecutive snapshot differences for each core channel capture behavioral acceleration and deceleration dynamics.")
    pdf.write_bullet("Cross-Signal Product Features (5 dimensions):", "Multiplicative combinations designed to amplify cognitively meaningful behavioral co-occurrences: perplexity signal (idle x replays), disengagement signal (idle x skips x speed excess), wandering signal (tabs / (clicks+1)), involvement signal (clicks x cursor / 1000), and activity ratio.")
    pdf.write_bullet("Learner-Level Deviation Features (7 dimensions):", "Z-score standardization of each channel against the individual learner's historical distribution, quantifying atypicality relative to personal behavioral norms.")

    pdf.write_in_col("")
    pdf.write_in_col(
        "Additionally, session position features (normalized progress within "
        "session and discrete session phase encoding) provide contextual "
        "information regarding observation timing within the study session."
    )

    pdf.write_subsection_header("B.", "Dynamic Engagement Metric")
    pdf.write_in_col(
        "The engagement metric yields a continuous 0-100 value for each "
        "observation through a five-stage computation procedure:"
    )
    pdf.write_in_col("")
    pdf.write_in_col(
        "(1) Base initialization at 70 (neutral involvement). "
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
    pdf.write_in_col("")
    pdf.write_in_col("The engagement metric for observation t is formalized as:")
    pdf.write_in_col("")
    pdf.write_equation("S(t) = clamp( (1/W) * sum[alpha^i * f(t-i)], 0, 100 )", "1")
    pdf.write_in_col("")
    pdf.write_in_col(
        "where f(t) denotes the raw weighted score at time t, alpha = 0.85 "
        "represents the temporal attenuation coefficient, and W = 3 specifies "
        "the stabilization window breadth."
    )

    # ===== VII. CLASSIFICATION ARCHITECTURES =====
    pdf.write_section_header("VII", "Classification Architectures")

    pdf.write_in_col(
        "Three classification architectures are trained and evaluated on the "
        "transformed corpus using an 80/20 stratified partition with 5-fold "
        "stratified cross-validation."
    )
    pdf.write_in_col("")

    pdf.write_subsection_header("A.", "Bagged Decision Forest (Random Forest)")
    pdf.write_in_col(
        "An ensemble of 200 independently grown decision trees is configured "
        "with maximum depth 20, minimum partition threshold 5 observations, "
        "minimum leaf population 2, and balanced class weighting. The model "
        "consumes the complete 76-dimension transformed feature space. Feature "
        "importance extraction using the mean impurity reduction criterion "
        "reveals that temporal lag features of tab alternation and the "
        "perplexity/wandering cross-signal products rank among the most "
        "discriminative dimensions."
    )
    pdf.write_in_col("")

    pdf.write_subsection_header("B.", "Gradient-Boosted Trees (XGBoost)")
    pdf.write_in_col(
        "A gradient-boosted ensemble of 200 sequential trees is configured "
        "with maximum depth 8, shrinkage rate 0.1, row subsampling fraction "
        "0.8, and column subsampling fraction 0.8 per tree. The multi-class "
        "soft probability objective with four output categories drives the "
        "boosting iterations. This architecture achieves the highest "
        "discriminative performance among the three candidates and is "
        "therefore designated as the primary real-time inference model "
        "deployed within the processing backend."
    )
    pdf.write_in_col("")

    pdf.write_subsection_header("C.", "Gated Recurrent Network (LSTM)")
    pdf.write_in_col(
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
    pdf.write_in_col("")
    pdf.write_in_col(
        "The recurrent architecture operates on raw temporal sequences "
        "without engineered features, relying on its gated memory mechanisms "
        "to discover temporal dependencies directly from ordered behavioral "
        "data. While it does not match the tree-based models in aggregate "
        "accuracy, it captures sequential patterns such as progressive "
        "perplexity accumulation across consecutive observations that "
        "complement the feature-engineered approach."
    )

    # ===== VIII. PER-LEARNER MODEL PERSONALIZATION =====
    pdf.write_section_header("VIII", "Per-Learner Model Personalization")

    pdf.write_in_col(
        "The global classifiers are optimized across the full population of "
        "synthetic learner profiles. However, individual learners may exhibit "
        "behavioral signatures that deviate substantially from population "
        "norms. A learner who habitually alternates tabs at elevated frequency "
        "may appear wandering to a population-calibrated model even when "
        "genuinely attentive. The following progressive personalization "
        "pipeline addresses this limitation:"
    )
    pdf.write_in_col("")

    pdf.write_bullet("Activation Criteria:", "A personal model is constructed only after the learner accumulates a minimum of 300 observations spanning at least 3 distinct cognitive condition classes with no fewer than 15 observations per represented class.")
    pdf.write_bullet("Feature Construction:", "The personal model's input matrix is derived exclusively from the individual learner's observation history, with rolling statistics and deviation features computed against that learner's own distributional parameters.")
    pdf.write_bullet("Training Configuration:", "A dedicated Random Forest classifier (100 trees, depth 12, balanced weighting) is fitted to the personal data and serialized for persistent storage. A minimum 5-fold cross-validation F1 threshold of 0.60 gates model acceptance.")
    pdf.write_bullet("Incremental Refinement:", "After initial 300-observation training, the model undergoes retraining every 50 new observations to incorporate evolving behavioral patterns.")
    pdf.write_bullet("Graceful Degradation:", "When the personal model is absent or when accumulated data lacks sufficient class diversity, the system seamlessly reverts to the global gradient-boosted classifier.")

    # ===== IX. ADAPTIVE MEDIATION ENGINE =====
    pdf.write_section_header("IX", "Adaptive Mediation Engine")

    pdf.write_in_col(
        "The adaptive mediation module translates cognitive condition "
        "classifications and engagement metric values into pedagogical "
        "actions through a deterministic rule-based intervention generator "
        "with configurable activation thresholds."
    )
    pdf.write_in_col("")

    # Table II
    pdf.write_table(
        headers=["Condition", "Trigger Criteria", "Mediation Action"],
        rows=[
            ["Perplexed", "Score < 40, replays > 3", "Display contextual hint"],
            ["Disengaged", "Score < 35, skips > 3", "Suggest advanced content"],
            ["Wandering", "Score < 30, tabs > 5", "Deliver refocus prompt"],
            ["Critical", "Score < 20 (any state)", "Alert instructor directly"],
        ],
        col_widths=[18, 30, 32],
        title="TABLE II: Adaptive Mediation Mapping"
    )

    pdf.write_in_col(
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

    # ===== X. ANALYTICS CONSOLE =====
    pdf.write_section_header("X", "Analytics Console")

    pdf.write_in_col(
        "The Streamlit-based analytics console furnishes educators with a "
        "password-protected monitoring interface comprising seven functional "
        "views:"
    )
    pdf.write_in_col("")

    pdf.write_numbered_item(1, "Aggregate Overview: Population-wide statistics including enrolled learner count, cumulative observation volume, mean engagement score, predominant cognitive condition, and temporal breakdowns. Visualizations include engagement score distribution histograms and cognitive condition proportion charts.")
    pdf.write_numbered_item(2, "Learner Roster: Sortable listing displaying per-learner mean engagement score, observation count, dominant condition, detected study pattern, and mean behavioral metrics with miniature progress indicators.")
    pdf.write_numbered_item(3, "Individual Analysis: Comprehensive per-learner analytics including engagement score time series, condition transition timelines, behavioral radar charts comparing individual profiles against population means, and session-level breakdowns.")
    pdf.write_numbered_item(4, "Real-Time Monitor: Auto-refreshing display of currently active learners with latest engagement scores, predicted cognitive conditions, and recent behavioral readings with sparkline trajectory visualization.")
    pdf.write_numbered_item(5, "Personalization Status: Training status for per-learner models including sample volumes, class distributions, and cross-validation accuracy comparisons against the global classifier.")
    pdf.write_numbered_item(6, "Classifier Comparison: Side-by-side evaluation of all three global classifiers with accuracy, F1 scores, per-class precision/recall, confusion matrices, ROC curves, and feature importance rankings.")
    pdf.write_numbered_item(7, "Corpus Explorer: Interactive exploration of the training corpus with descriptive statistics, correlation heatmaps, and filterable data tables.")

    # ===== XI. EXPERIMENTAL RESULTS =====
    pdf.write_section_header("XI", "Experimental Evaluation")

    pdf.write_subsection_header("A.", "Aggregate Classification Performance")
    pdf.write_in_col(
        "Table III reports the performance of each classification architecture "
        "on the held-out evaluation partition (8,000 observations, 2,000 per "
        "cognitive condition class)."
    )
    pdf.write_in_col("")

    # Table III
    pdf.write_table(
        headers=["Architecture", "Accuracy", "F1 (Wtd)", "CV Acc."],
        rows=[
            ["Bagged Forest", "95.84%", "0.9584", "95.72%"],
            ["Gradient Boosted*", "96.60%", "0.9660", "96.61%"],
            ["Gated Recurrent", "91.69%", "0.9167", "---"],
        ],
        col_widths=[24, 18, 18, 18],
        title="TABLE III: Classification Performance Summary"
    )
    pdf.write_in_col("* Designates the selected primary inference model.")
    pdf.write_in_col("")

    pdf.write_subsection_header("B.", "Per-Class Discrimination Analysis")
    pdf.write_in_col(
        "Table IV presents per-class F1 scores for each architecture, "
        "revealing consistent patterns across all three classifier families."
    )
    pdf.write_in_col("")

    # Table IV
    pdf.write_table(
        headers=["Architecture", "Attentive", "Perplexed", "Disengaged", "Wandering"],
        rows=[
            ["Bagged Forest", "0.983", "0.983", "0.940", "0.927"],
            ["Grad. Boosted", "0.988", "0.988", "0.949", "0.938"],
            ["Gated Recurrent", "0.981", "0.959", "0.879", "0.847"],
        ],
        col_widths=[22, 15, 15, 15, 15],
        title="TABLE IV: Per-Class F1 Scores"
    )

    pdf.write_in_col(
        "All three architectures achieve their strongest discrimination on "
        "the attentive and perplexed classes and their weakest on the "
        "wandering class. This asymmetry stems from behavioral overlap "
        "between wandering and disengaged conditions: both manifest reduced "
        "interaction frequency and elevated idle accumulation, with the "
        "distinguishing factor being primarily tab alternation frequency "
        "and skip behavior, signals that can co-occur across both conditions."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
        "The attentive and perplexed classes exhibit strongly divergent "
        "behavioral signatures enabling reliable separation: attentive "
        "learners demonstrate elevated cursor activity with minimal segment "
        "repetitions, while perplexed learners show amplified repetition "
        "counts with diminished cursor displacement and extended idle "
        "durations."
    )

    pdf.write_subsection_header("C.", "Cross-Validation Stability Analysis")
    pdf.write_in_col(
        "The bagged forest and gradient-boosted architectures demonstrate "
        "high cross-validation stability with standard deviations of 0.0017 "
        "and 0.002, respectively, across 5 stratified folds. These narrow "
        "confidence intervals indicate absence of overfitting to particular "
        "data partitions and confirm that the engineered feature space "
        "provides consistent discriminative capacity across different "
        "subsets of the learner population."
    )

    pdf.write_subsection_header("D.", "Architectural Comparison Analysis")
    pdf.write_in_col(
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
    pdf.write_in_col("")
    pdf.write_in_col(
        "Despite this accuracy differential, the gated recurrent "
        "architecture retains value as a complementary model because it "
        "processes raw temporal sequences without manual feature engineering, "
        "an advantage when the system encounters behavioral patterns not "
        "anticipated during feature design. Training terminated after 33 "
        "epochs via early stopping with final validation accuracy of 90.97%."
    )

    # ===== XII. ETHICAL CONSIDERATIONS =====
    pdf.write_section_header("XII", "Ethical Considerations and Privacy Safeguards")

    pdf.write_in_col(
        "The system incorporates several privacy-preserving architectural "
        "decisions:"
    )
    pdf.write_in_col("")

    pdf.write_bullet("Navigation Opacity:", "The extension captures aggregate behavioral counts (e.g., '5 tab alternations') but never records which external destinations the learner visited, preserving browsing history confidentiality.")
    pdf.write_bullet("Consent-Gated Activation:", "Learners manually initiate and terminate each monitoring session. No background telemetry collection occurs without explicit voluntary action.")
    pdf.write_bullet("Bidirectional Transparency:", "Learners view their own real-time engagement scores and behavioral breakdowns through the extension interface, ensuring the monitoring process remains visible and comprehensible.")
    pdf.write_bullet("Data Minimization:", "Only behavioral signal counts and derived metrics are persisted. No keystroke content, screen recordings, camera feeds, or personally identifiable information beyond the self-selected learner identifier is captured.")
    pdf.write_bullet("Local-First Architecture:", "The default configuration persists all data locally. Cloud database connectivity is optional and requires explicit institutional configuration.")

    # ===== XIII. CONCLUSION AND FUTURE DIRECTIONS =====
    pdf.write_section_header("XIII", "Conclusion and Future Directions")

    pdf.write_in_col(
        "This manuscript presented a complete cognitive state monitoring "
        "architecture that addresses the observability deficit in browser-"
        "based distance learning environments. By harvesting eight behavioral "
        "channels through a lightweight browser extension and mapping them to "
        "four cognitive conditions through ensemble and recurrent classifiers, "
        "the platform provides educators with real-time visibility into "
        "engagement quality, distinguishing not merely whether learners are "
        "present but how they are cognitively processing the instructional "
        "material."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
        "The gradient-boosted tree classifier achieved 96.60% accuracy "
        "with 0.9660 weighted F1 score, establishing that browser-level "
        "behavioral telemetry provides sufficient discriminative information "
        "for reliable four-class cognitive condition classification. The "
        "per-learner personalization mechanism ensures classification adapts "
        "to individual behavioral norms progressively, and the adaptive "
        "mediation engine translates inferences into actionable pedagogical "
        "interventions in real time."
    )
    pdf.write_in_col("")
    pdf.write_in_col(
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

    # ===== REFERENCES =====
    pdf.write_section_header("", "References")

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
        '[10] A. L. Dyckhoff, D. Zielke, M. Bultmann, M. A. Chatti, and U. Schroeder, "Design and implementation of a learning analytics toolkit for teachers," Educational Technology & Society, vol. 15, no. 3, pp. 58-76, 2012.',
        '[11] S. K. D\'Mello, S. D. Craig, A. Witherspoon, B. McDaniel, and A. Graesser, "Automatic detection of learner\'s affect from conversational cues," User Modeling and User-Adapted Interaction, vol. 18, no. 1, pp. 45-80, 2008.',
        '[12] P. Goldberg, T. Sumer, K. Sturmer, W. Wagner, R. Gollner, and T. Trautwein, "Attentive or not? Toward a machine learning approach to assessing students\' visible engagement," Educational Psychology Review, vol. 33, no. 1, pp. 27-49, 2021.',
    ]

    for ref in refs:
        pdf.write_in_col(ref, size=7.5, line_height=3.2)
        pdf.write_in_col("", size=7.5, line_height=1.5)

    # Save
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IEEE_Research_Paper.pdf")
    pdf.output(output_path)
    print(f"PDF saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    path = generate_paper()
    print(f"Successfully generated: {path}")
